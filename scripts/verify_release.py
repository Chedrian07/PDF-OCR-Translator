"""Check the release tag, distributable packages and pinned OCR service offline."""

import ast
import json
import os
import re
import tomllib
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


def constant(path: Path, name: str) -> str:
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"{name} missing in {path}")


def verify(tag: str, ref_type: str) -> None:
    if ref_type != "tag" or not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag):
        raise ValueError("Run a release on a version tag such as v0.1.0")
    versions = {
        name: tomllib.loads((ROOT / name / "pyproject.toml").read_text())["project"]["version"]
        for name in ("backend", "native")
    }
    versions["frontend"] = json.loads((ROOT / "frontend/package.json").read_text())["version"]
    for package, version in versions.items():
        if version != tag[1:]:
            raise ValueError(f"{package} version {version} does not match {tag}")

    service = ROOT / "services/unlimited_ocr2"
    model = constant(service / "launch.py", "MODEL_ID")
    revision = constant(service / "launch.py", "REVISION")
    if (model != "baidu/Unlimited-OCR-2" or not re.fullmatch("[0-9a-f]{40}", revision)
            or revision != constant(ROOT / "backend/app/config.py", "_DEFAULT_REVISION")):
        raise ValueError("OCR model or revision mismatch")
    wheel = (service / "requirements.in").read_text().strip().split(" @ ")[-1]
    prefix = f"https://huggingface.co/{model}/resolve/{revision}/wheel/sglang-"
    match = re.fullmatch(re.escape(prefix) + r"([^/]+)-py3-none-any.whl#sha256=([a-f0-9]{64})", wheel)
    lock = (service / "requirements.lock").read_text()
    if not match or f"sglang @ {wheel}" not in lock or f"--hash=sha256:{match[2]}" not in lock:
        raise ValueError("SGLang wheel or checksum mismatch")
    runtime = unquote(match[1])
    adapter = (ROOT / "backend/app/engine/sglang.py").read_text()
    if f"sglang-{runtime}" not in adapter:
        raise ValueError("SGLang runtime mismatch")
    print(f"{tag} verified with {model}@{revision} and SGLang {runtime}")


if __name__ == "__main__":
    verify(os.environ.get("RELEASE_TAG", ""), os.environ.get("REF_TYPE", ""))
