"""The deployed API must identify the same version as the release package."""

import tomllib
from pathlib import Path

from app import __version__


def test_openapi_reports_package_version(client):
    metadata = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    )
    assert __version__ == metadata["project"]["version"]
    assert client.get("/openapi.json").json()["info"]["version"] == __version__


def test_real_release_verifier():
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    verifier = "scripts/verify_release.py"
    for workflow in ["ci", "release"]:
        assert verifier in (root / f".github/workflows/{workflow}.yml").read_text()
    for ref, tag, valid in [
        ("tag", f"v{__version__}", True),
        ("branch", f"v{__version__}", False),
        ("tag", "v1.2", False),
        ("tag", "v99.9.8", False),
    ]:
        result = subprocess.run(
            [sys.executable, verifier], cwd=root, capture_output=True, text=True,
            env={**os.environ, "REF_TYPE": ref, "RELEASE_TAG": tag}, timeout=10,
        )
        assert (result.returncode == 0) is valid, result.stderr
