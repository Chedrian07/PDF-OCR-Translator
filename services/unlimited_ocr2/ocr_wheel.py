"""Build the hash-checked, OCR-only SGLang wheel using the Python standard library."""

from __future__ import annotations

import argparse
import ast
import base64
import csv
import hashlib
import io
import json
import re
import subprocess
import tempfile
import urllib.parse
import urllib.request
import zipfile
from datetime import date
from email.parser import BytesParser
from pathlib import Path

SERVICE = Path(__file__).resolve().parent
BUILD = "1ocr"


def requirements(text: str) -> list[str]:
    result, pending = [], []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pending.append(line.removesuffix("\\").rstrip())
        if not line.endswith("\\"):
            result.append(" ".join(pending))
            pending = []
    if pending:
        raise ValueError("Unfinished locked requirement")
    return result


def source_reference(canonical: str, launcher: str) -> tuple[str, str, str]:
    entries = requirements(canonical)
    if len(entries) != 1 or not entries[0].startswith("sglang[fastokens] @ "):
        raise ValueError("Expected exactly the official SGLang source wheel")
    spec = entries[0]
    url = urllib.parse.urlsplit(spec.removeprefix("sglang[fastokens] @ "))
    wheel = re.fullmatch(
        r"/baidu/Unlimited-OCR-2/resolve/([0-9a-f]{40})/wheel/sglang-(.+)-py3-none-any\.whl",
        urllib.parse.unquote(url.path),
    )
    fragment = re.fullmatch(r"sha256=([0-9a-f]{64})", url.fragment)
    revisions = [
        ast.literal_eval(node.value)
        for node in ast.parse(launcher).body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "REVISION"
            for target in node.targets
        )
    ]
    if (
        url.scheme != "https"
        or url.netloc != "huggingface.co"
        or url.query
        or not wheel
        or not fragment
        or revisions != [wheel[1]]
        or not re.fullmatch(r"[A-Za-z0-9.+]+", wheel[2])
    ):
        raise ValueError(
            "Custom wheel must retain the official immutable URL and SHA-256 pin"
        )
    return urllib.parse.urlunsplit(url._replace(fragment="")), fragment[1], wheel[2]


def validate_reviewed_wheel(policy: dict, digest: str, version: str) -> None:
    if policy.get("reviewed_wheel") != {"version": version, "sha256": digest}:
        raise ValueError(
            "Custom wheel changed; re-review the OCR runtime and its dependency pins"
        )


def verified_wheel_version(path: Path, digest: str, expected: str) -> str:
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != digest:
        raise ValueError("Custom wheel SHA-256 mismatch")
    with zipfile.ZipFile(path) as archive:
        metadata = [
            item
            for item in archive.infolist()
            if item.filename.endswith(".dist-info/METADATA")
        ]
        if len(metadata) != 1 or metadata[0].file_size > 1024 * 1024:
            raise ValueError("Custom wheel must contain one bounded METADATA record")
        message = BytesParser().parsebytes(archive.read(metadata[0]))
    if message.get_all("Name") != ["sglang"] or message.get_all("Version") != [
        expected
    ]:
        raise ValueError("Custom wheel METADATA does not match its pinned identity")
    return expected


def accepted_risks(policy: dict, locked: list[str]) -> list[dict]:
    """Return the reviewed advisories that the package index audit may ignore.

    Each entry names one exact pin, so changing that package in the lock voids it.
    The review date is only checked for its format here: the image build and the
    release check call this too and must not start failing on a calendar date.
    scripts/audit_unlimited_ocr2.py enforces the date.
    """
    risks = policy.get("accepted_risks", [])
    fields = {"id", "package", "version", "reason", "review_by"}
    if not isinstance(risks, list) or any(
        not isinstance(risk, dict)
        or set(risk) != fields
        or not all(isinstance(value, str) and value.strip() for value in risk.values())
        for risk in risks
    ):
        raise ValueError(f"Accepted risks need exactly these text fields: {sorted(fields)}")
    if len({risk["id"] for risk in risks}) != len(risks):
        raise ValueError("Accepted risks must not repeat an advisory id")
    pins = {line.split(" ", 1)[0].lower() for line in locked}
    for risk in risks:
        if not re.fullmatch(
            r"CVE-\d{4}-\d{4,}|PYSEC-\d{4}-\d+|GHSA(?:-[0-9a-z]{4}){3}", risk["id"]
        ):
            raise ValueError(f"Not an advisory id: {risk['id']}")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", risk["review_by"]):
            raise ValueError(f"{risk['id']}: review_by must be YYYY-MM-DD")
        date.fromisoformat(risk["review_by"])
        pin = f"{risk['package']}=={risk['version']}".lower()
        if pin.startswith("sglang==") or pin not in pins:
            raise ValueError(f"{risk['id']}: {pin} is not an index package in the lock; review it again")
    return risks


def validate_policy(policy: dict, locked: list[str]) -> None:
    if "advisories" in policy or "expires" in policy:
        raise ValueError("The expired DiskCache exemption cannot be reused")
    names = set()
    for line in locked:
        pin = re.fullmatch(r"([\w.-]+)==\S+(?: --hash=sha256:[0-9a-f]{64})+", line)
        if not pin or pin[1].lower() in names:
            raise ValueError("Expected unique hash-pinned packages in the OCR-only lock")
        names.add(pin[1].lower())
    if "msgspec" not in names or {"orjson", "diskcache", "outlines"}.intersection(names):
        raise ValueError("Unexpected dependency in the OCR-only lock")
    if locked_digest(locked, policy["reviewed_wheel"]["version"]) != policy.get("ocr_wheel_sha256"):
        raise ValueError("The OCR build hash differs from the reviewed pin")
    accepted_risks(policy, locked)


def locked_digest(locked: list[str], version: str) -> str:
    pins = [line for line in locked if line.lower().startswith("sglang==")]
    match = re.fullmatch(
        rf"sglang=={re.escape(version)} --hash=sha256:([0-9a-f]{{64}})", pins[0]
    ) if len(pins) == 1 else None
    if not match:
        raise ValueError("Expected one hash-pinned OCR build of the reviewed SGLang version")
    return match[1]


def read_pins():
    policy = json.loads((SERVICE / "audit-policy.json").read_bytes())
    ref = source_reference(
        (SERVICE / "requirements.in").read_text(), (SERVICE / "launch.py").read_text()
    )
    validate_reviewed_wheel(policy, ref[1], ref[2])
    return policy, ref


def _replace_imports(code: bytes) -> bytes:
    """Replace only the import forms and JSON options in the reviewed wheel."""
    if b"import orjson\n" in code:
        code = code.replace(b"import orjson\n", b"from sglang import _ocr_json\n")
        code = code.replace(b"option=orjson.OPT_SORT_KEYS", b'order="sorted"')
        code = code.replace(
            b"ORJSON_RESPONSE_OPTIONS = orjson.OPT_NON_STR_KEYS | orjson.OPT_SERIALIZE_NUMPY\n",
            b"",
        ).replace(b", option=ORJSON_RESPONSE_OPTIONS", b"")
        code = re.sub(rb"\borjson\.", b"_ocr_json.", code)
    # FastAPI's ORJSONResponse has its own import of orjson. Replace the class
    # at the SGLang call sites as well, including function-local imports.
    return re.sub(
        rb"^( *)from fastapi.responses import ORJSONResponse(?:, ([^\n]+))?$",
        lambda m: (
            m[1] + b"from sglang._ocr_json import OCRJSONResponse as ORJSONResponse"
            + (b"\n" + m[1] + b"from fastapi.responses import " + m[2] if m[2] else b"")
        ),
        code, flags=re.MULTILINE,
    )


def _write_wheel(source: Path, target: Path, version: str) -> None:
    """Use fixed ZIP fields and uncompressed entries for reproducible SHA-256."""
    dist = f"sglang-{version}.dist-info/"
    record = io.StringIO(newline="")
    rows = csv.writer(record, lineterminator="\n")
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(target, "w") as output:
        def write(name: str, data: bytes, mode: int = 0o100644):
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = mode << 16
            output.writestr(entry, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
            rows.writerow([name, "sha256=" + digest.decode("ascii"), len(data)])

        for item in original.infolist():
            name = item.filename
            if name == dist + "RECORD":
                continue
            data = original.read(item)
            if name == dist + "METADATA":
                for dep in (b"orjson", b"outlines==0.1.11"):
                    requirement = b"Requires-Dist: " + dep + b"\n"
                    if data.count(requirement) != 1:
                        raise ValueError("SGLang dependencies changed; review the OCR build")
                    data = data.replace(requirement, b"")
                if b"Requires-Dist: msgspec\n" not in data:
                    raise ValueError("Missing msgspec dependency")
            elif name == dist + "WHEEL":
                data = data.rstrip() + f"\nBuild: {BUILD}\n\n".encode()
            elif name.endswith(".py") and (b"orjson" in data or b"ORJSONResponse" in data):
                changed = _replace_imports(data)
                if changed != data:
                    data = b"# Modified for PDF-OCR-Translator: use msgspec for JSON.\n" + changed
            write(name, data, item.external_attr >> 16)
        write("sglang/_ocr_json.py", (SERVICE / "ocr_json.py").read_bytes())
        rows.writerow([dist + "RECORD", "", ""])
        write(dist + "RECORD", record.getvalue().encode())


def build(directory: Path, *, source: Path | None = None, relock: bool = False) -> Path:
    policy, (url, upstream_digest, version) = read_pins()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"sglang-{version}-{BUILD}-py3-none-any.whl"
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        if source is None:
            source = Path(tmp) / "upstream.whl"
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read(64 * 1024**2 + 1)
                if len(data) > 64 * 1024**2:
                    raise ValueError("SGLang wheel exceeds the reviewed size limit")
                source.write_bytes(data)
        verified_wheel_version(source, upstream_digest, version)
        candidate = Path(tmp) / target.name
        _write_wheel(source, candidate, version)
        if not relock:
            locked = requirements((SERVICE / "requirements.lock").read_text())
            validate_policy(policy, locked)
            verified_wheel_version(candidate, locked_digest(locked, version), version)
        candidate.replace(target)
    return target


def update_lock(directory: Path, source: Path | None) -> None:
    """Resolve from the actual local build while preserving unrelated pins."""
    _, (_, _, version) = read_pins()
    result = build(directory, source=source, relock=True)
    lock = SERVICE / "requirements.lock"
    with tempfile.TemporaryDirectory() as tmp:
        candidate = Path(tmp) / "requirements.lock"
        candidate.write_bytes(lock.read_bytes())
        subprocess.run(
            [
                "uv", "pip", "compile", "-", "--find-links", str(directory),
                "--override", str(SERVICE / "overrides.txt"), "--python-version", "3.12",
                "--generate-hashes", "--upgrade-package", "sglang", "--quiet",
                "--custom-compile-command", "python3 services/unlimited_ocr2/ocr_wheel.py --relock",
                "-o", str(candidate),
            ],
            input=f"sglang[fastokens]=={version}\n", text=True, check=True,
        )
        digest = locked_digest(requirements(candidate.read_text()), version)
        verified_wheel_version(result, digest, version)
        lock.write_bytes(candidate.read_bytes())
        print(f"Review and pin the OCR wheel SHA-256 in audit-policy.json: {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="Build and verify the locked OCR wheel")
    action.add_argument("--relock", action="store_true", help="Regenerate the service lock with uv")
    parser.add_argument("--source", type=Path, help="Already downloaded official wheel")
    args = parser.parse_args()
    if args.relock:
        with tempfile.TemporaryDirectory() as tmp:
            update_lock(Path(tmp), args.source)
    else:
        print(build(args.out, source=args.source))
