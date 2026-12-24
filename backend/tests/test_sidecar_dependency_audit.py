"""The pinned OCR wheel is audited without exemptions; index packages only with reviewed ones."""

import ast
import base64
import csv
import hashlib
import importlib.util
import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
SERVICE = REPO / "services/unlimited_ocr2"
spec = importlib.util.spec_from_file_location(
    "_test_sidecar_audit", REPO / "scripts/audit_unlimited_ocr2.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
builder = audit.ocr_wheel


@pytest.fixture
def policy():
    return json.loads((SERVICE / "audit-policy.json").read_text())


def test_ocr_only_lock_uses_msgspec_and_excludes_unused_or_unpatched_packages(policy):
    assert "advisories" not in policy and "expires" not in policy
    locked = builder.requirements((SERVICE / "requirements.lock").read_text())
    names = {line.split("==")[0] for line in locked}
    assert "msgspec" in names
    assert not names.intersection({"orjson", "diskcache", "outlines"})
    assert builder.validate_policy(policy, locked) is None


@pytest.mark.parametrize("entry", ["orjson==3.13.0", "diskcache==5.6.4", "Outlines==0.1.11"])
def test_audit_rejects_reintroducing_excluded_packages(policy, entry):
    locked = builder.requirements((SERVICE / "requirements.lock").read_text())
    with pytest.raises(ValueError, match="OCR-only"):
        builder.validate_policy(policy, [*locked, entry + " --hash=sha256:" + "0" * 64])


@pytest.mark.parametrize("field", ["advisories", "expires"])
def test_cannot_reenable_the_retired_diskcache_exception(policy, field):
    policy[field] = "unexpected"
    with pytest.raises(ValueError, match="exemption"):
        builder.validate_policy(policy, ["diskcache==5.6.4"])


def _risk(**changes):
    return {
        "id": "CVE-2026-0001", "package": "example", "version": "1.0",
        "reason": "The service never calls it.", "review_by": "2027-01-01", **changes,
    }


LOCKED = ["example==1.0 --hash=sha256:" + "0" * 64, "sglang==9 --hash=sha256:" + "1" * 64]


def test_accepted_risk_is_tied_to_the_exact_locked_version():
    risks = [_risk()]
    assert builder.accepted_risks({"accepted_risks": risks}, LOCKED) == risks
    assert builder.accepted_risks({}, LOCKED) == []
    upgraded = [LOCKED[0].replace("==1.0", "==1.1"), LOCKED[1]]
    with pytest.raises(ValueError, match="review it again"):
        builder.accepted_risks({"accepted_risks": risks}, upgraded)


@pytest.mark.parametrize("changes", [
    {"id": "CVE-2026-*"}, {"id": "--strict"}, {"reason": "  "}, {"version": "2.0"},
    {"review_by": "2027-13-01"}, {"review_by": "20270101"}, {"review_by": 20270101},
    {"package": "sglang", "version": "9"}, {"package": "missing"}, {"extra": "field"},
])
def test_accepted_risk_rejects_incomplete_or_unlocked_entries(changes):
    with pytest.raises(ValueError):
        builder.accepted_risks({"accepted_risks": [_risk(**changes)]}, LOCKED)


@pytest.mark.parametrize("risks", [{}, ["CVE-2026-0001"], [{"id": "CVE-2026-0001"}], [_risk(), _risk()]])
def test_accepted_risks_must_be_a_list_of_unique_complete_entries(risks):
    with pytest.raises(ValueError):
        builder.accepted_risks({"accepted_risks": risks}, LOCKED)


def test_policy_validation_covers_accepted_risks_but_not_their_date(policy):
    """The image build and the release check validate the policy, so a date must not break them."""
    locked = builder.requirements((SERVICE / "requirements.lock").read_text())
    policy["accepted_risks"][0]["review_by"] = "2020-01-01"
    assert builder.validate_policy(policy, locked) is None
    policy["accepted_risks"][0]["version"] = "0.0.1"
    with pytest.raises(ValueError, match="review it again"):
        builder.validate_policy(policy, locked)


def test_overdue_risk_is_no_longer_ignored():
    risks = [_risk(), _risk(id="CVE-2026-0002", review_by="2027-02-01")]
    assert audit.risk_arguments(risks, "2026-12-31") == (
        ["--ignore-vuln", "CVE-2026-0001", "--ignore-vuln", "CVE-2026-0002"], [])
    assert audit.risk_arguments(risks, "2027-01-01") == (
        ["--ignore-vuln", "CVE-2026-0002"], ["CVE-2026-0001"])


def test_custom_wheel_pin_matches_canonical_input_and_launcher_revision():
    policy, (url, digest, version) = builder.read_pins()
    assert version == "0.5.20.dev13+g75b9b06b02"
    assert digest == "576c71dab3cacad843f6870739494e13b2e8169a69cc038f84395d6503e801ea"
    assert "c14071b549f4fcab10909f3c4acc6a2edb366947/wheel/" in url
    locked = builder.requirements((SERVICE / "requirements.lock").read_text())
    assert builder.locked_digest(locked, version) == policy["ocr_wheel_sha256"] != digest


def test_custom_wheel_lock_cannot_substitute_another_url_or_hash(policy):
    canonical = (SERVICE / "requirements.in").read_text()
    launcher = (SERVICE / "launch.py").read_text()
    for replacement in ("http://huggingface.co", "https://other.example"):
        with pytest.raises(ValueError):
            builder.source_reference(canonical.replace("https://huggingface.co", replacement), launcher)
    with pytest.raises(ValueError):
        builder.source_reference(canonical, launcher.replace("c14071b5", "d14071b5"))
    lock = (SERVICE / "requirements.lock").read_text()
    digest = policy["ocr_wheel_sha256"]
    for value in ("1" * 64, digest + " --hash=sha256:" + "2" * 64):
        with pytest.raises(ValueError, match="hash"):
            builder.validate_policy(policy, builder.requirements(lock.replace(digest, value)))


@pytest.mark.parametrize("change", ["digest", "version", "both"])
def test_review_does_not_follow_a_consistently_relocked_custom_wheel(policy, change):
    canonical = (SERVICE / "requirements.in").read_text()
    launcher = (SERVICE / "launch.py").read_text()
    old_revision = "c14071b549f4fcab10909f3c4acc6a2edb366947"
    canonical = canonical.replace(old_revision, "2" * 40)
    launcher = launcher.replace(old_revision, "2" * 40)
    if change in ("digest", "both"):
        canonical = canonical.replace(policy["reviewed_wheel"]["sha256"], "1" * 64)
    if change in ("version", "both"):
        old = policy["reviewed_wheel"]["version"].replace("+", "%2B")
        canonical = canonical.replace(old, "0.5.21")
    _, digest, version = builder.source_reference(canonical, launcher)
    with pytest.raises(ValueError, match="re-review"):
        builder.validate_reviewed_wheel(policy, digest, version)


def test_reviewed_wheel_policy_requires_both_identity_fields(policy):
    wheel = policy["reviewed_wheel"]
    builder.validate_reviewed_wheel(policy, wheel["sha256"], wheel["version"])
    del policy["reviewed_wheel"]["sha256"]
    with pytest.raises(ValueError, match="re-review"):
        builder.validate_reviewed_wheel(policy, wheel.get("sha256", ""), wheel["version"])


@pytest.mark.parametrize(
    "name,version",
    [("sglang", "0.5.20.dev13+g75b9b06b02"), ("other", "1.0"), ("sglang", "0.5.9")],
)
def test_custom_wheel_metadata_identity_and_bytes_are_both_verified(
    tmp_path, name, version
):
    wheel = tmp_path / "custom.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            "sglang.dist-info/METADATA", f"Name: {name}\nVersion: {version}\n"
        )
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    expected = "0.5.20.dev13+g75b9b06b02"
    if name == "sglang" and version == expected:
        assert builder.verified_wheel_version(wheel, digest, expected) == expected
    else:
        with pytest.raises(ValueError, match="METADATA"):
            builder.verified_wheel_version(wheel, digest, expected)
    with pytest.raises(ValueError, match="SHA-256"):
        builder.verified_wheel_version(wheel, "0" * 64, expected)


def test_custom_and_index_audits_are_strict_and_no_blanket_ignores_are_used(
    monkeypatch, policy,
):
    calls = []
    builds = []
    monkeypatch.setattr(builder, "build", lambda folder: builds.append(folder))
    # The real review dates must not turn this test red on a calendar day.
    monkeypatch.setattr(audit, "risk_arguments", lambda risks, _today: (
        [arg for risk in risks for arg in ("--ignore-vuln", risk["id"])], []))

    def run(command, **kwargs):
        requirements = Path(command[command.index("-r") + 1]).read_text()
        calls.append((command, requirements))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(audit.subprocess, "run", run)
    assert audit.main() == 0
    assert len(builds) == 1 and len(calls) == 2
    for command, _ in calls:
        assert (
            "--strict" in command
            and "--disable-pip" in command
            and "--no-deps" in command
        )
        assert "--ignore-unfixed" not in command
    index, custom = calls
    assert " @ " not in index[1] and "--hash=sha256:" in index[1]
    assert custom[1] == "sglang==0.5.20.dev13+g75b9b06b02\n"
    assert custom[0][custom[0].index("--vulnerability-service") + 1] == "osv"
    assert "--ignore-vuln" not in custom[0]
    ignored = [index[0][i + 1] for i, arg in enumerate(index[0]) if arg == "--ignore-vuln"]
    assert ignored == [risk["id"] for risk in policy["accepted_risks"]]
    expected = builder.requirements((SERVICE / "requirements.lock").read_text())
    assert index[1].splitlines() == [req for req in expected if not req.startswith("sglang==")]
    assert "msgspec==" in index[1]
    backend_script = (REPO / "scripts/dependency_audit.sh").read_text()
    assert (
        "PYSEC-2026-2447" not in backend_script
        and "CVE-2025-69872" not in backend_script
    )


@pytest.mark.parametrize("returncodes,overdue,expected", [
    ((0, 0), [], 0), ((1, 0), [], 1), ((0, 1), [], 1), ((0, 0), ["CVE-2026-0001"], 1),
])
def test_audit_runs_both_scans_and_fails_on_either_or_on_an_overdue_review(
    monkeypatch, returncodes, overdue, expected,
):
    codes = iter(returncodes)
    monkeypatch.setattr(builder, "build", lambda folder: None)
    monkeypatch.setattr(audit, "risk_arguments", lambda *_: ([], overdue))
    monkeypatch.setattr(
        audit.subprocess, "run", lambda *_args, **_kw: SimpleNamespace(returncode=next(codes)))
    assert audit.main() == expected
    assert next(codes, None) is None, "both scans must run"


def test_ocr_build_is_reproducible_and_preserves_the_model_and_license(tmp_path):
    original = tmp_path / "original.whl"
    version = "1.0"
    dist = "sglang-1.0.dist-info/"
    with zipfile.ZipFile(original, "w") as archive:
        archive.writestr(dist + "METADATA", (
            "Name: sglang\nVersion: 1.0\nRequires-Dist: orjson\nRequires-Dist: msgspec\n"
            "Requires-Dist: outlines==0.1.11\nRequires-Dist: torch\n"
        ))
        archive.writestr(dist + "WHEEL", "Wheel-Version: 1.0\nTag: py3-none-any\n")
        archive.writestr(dist + "licenses/LICENSE", b"original license\n")
        archive.writestr(dist + "RECORD", b"old record\n")
        archive.writestr("sglang/models/ocr.py", b"MODEL_CODE = True\n")
        archive.writestr("sglang/http.py", (
            "import orjson\nfrom fastapi.responses import ORJSONResponse, Response\n"
            "def f(data):\n    from fastapi.responses import ORJSONResponse\n"
            "    return ORJSONResponse(orjson.loads(data))\n"
            "def cache(obj): return orjson.dumps(obj, option=orjson.OPT_SORT_KEYS)\n"
        ))
    first, second = tmp_path / "a.whl", tmp_path / "b.whl"
    for path in (first, second):
        builder._write_wheel(original, path, version)
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as archive:
        assert archive.testzip() is None
        assert archive.read(dist + "licenses/LICENSE") == b"original license\n"
        assert archive.read("sglang/models/ocr.py") == b"MODEL_CODE = True\n"
        meta = archive.read(dist + "METADATA")
        assert b"orjson" not in meta and b"outlines" not in meta
        assert b"Requires-Dist: msgspec" in meta and b"Requires-Dist: torch" in meta
        assert b"Build: 1ocr" in archive.read(dist + "WHEEL")
        source = archive.read("sglang/http.py")
        ast.parse(source)
        assert b"import orjson" not in source and b"fastapi.responses import ORJSONResponse" not in source
        assert b"from fastapi.responses import Response" in source
        assert b'order="sorted"' in source
        assert archive.read("sglang/_ocr_json.py") == (SERVICE / "ocr_json.py").read_bytes()
        records = list(csv.reader(io.StringIO(archive.read(dist + "RECORD").decode())))
        assert [row[0] for row in records] == archive.namelist()
        assert records[-1] == [dist + "RECORD", "", ""]
        for name, digest, size in records[:-1]:
            raw = archive.read(name)
            expected = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip("=")
            assert digest == "sha256=" + expected and len(raw) == int(size)


def test_rejects_modified_upstream_before_building(monkeypatch, tmp_path):
    src = tmp_path / "bad.whl"
    src.write_bytes(b"not the reviewed upstream")
    monkeypatch.setattr(builder, "_write_wheel", lambda *_: pytest.fail("unexpected transformation"))
    with pytest.raises(ValueError, match="SHA-256"):
        builder.build(tmp_path / "out", source=src)
    assert not list((tmp_path / "out").iterdir())
