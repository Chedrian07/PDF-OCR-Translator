"""Verify both SGLang wheel hashes and audit the installed OCR service lock.

The custom build retains the upstream SGLang version for the OSV query. All
other packages, including the JSON codec, are checked against the PyPI index.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

SERVICE = Path(__file__).resolve().parents[1] / "services/unlimited_ocr2"
sys.path.insert(0, str(SERVICE))
import ocr_wheel  # noqa: E402

PIP_AUDIT = "pip-audit==2.10.1"


def main() -> int:
    policy, (_, _, version) = ocr_wheel.read_pins()
    locked = ocr_wheel.requirements((SERVICE / "requirements.lock").read_text())
    ocr_wheel.validate_policy(policy, locked)
    with tempfile.TemporaryDirectory(prefix="uocr2-audit-") as directory:
        directory = Path(directory)
        ocr_wheel.build(directory)
        index_requirements = directory / "index.txt"
        index_requirements.write_text(
            "\n".join(item for item in locked if not item.startswith("sglang==")) + "\n"
        )
        custom_requirements = directory / "custom.txt"
        custom_requirements.write_text(f"sglang=={version}\n")
        base = ["uvx", PIP_AUDIT, "--disable-pip", "--no-deps", "--strict"]
        index_result = subprocess.run(
            [*base, "-r", str(index_requirements)], check=False
        )
        print(
            f"Auditing hash-verified custom wheel: sglang=={version} (OSV)", flush=True
        )
        custom_result = subprocess.run(
            [
                *base,
                "-r",
                str(custom_requirements),
                "--vulnerability-service",
                "osv",
            ],
            check=False,
        )
        return 1 if index_result.returncode or custom_result.returncode else 0


if __name__ == "__main__":
    raise SystemExit(main())
