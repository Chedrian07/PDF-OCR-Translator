"""Verify both SGLang wheel hashes and audit the installed OCR service lock.

The custom build retains the upstream SGLang version for the OSV query. All
other packages, including the JSON codec, are checked against the PyPI index.
Only the advisories in ACCEPTED are skipped, and only for the pins named there.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path

SERVICE = Path(__file__).resolve().parents[1] / "services/unlimited_ocr2"
sys.path.insert(0, str(SERVICE))
import ocr_wheel  # noqa: E402

PIP_AUDIT = "pip-audit==2.10.1"
# None of the locked packages that depend on Pillow calls ImageMath, and the service never
# runs `transformers serve`.
# The backend accepts the same advisories until the same date (dependency_audit.sh).
ACCEPTED = {
    "CVE-2026-137940": "pillow==13.0.0",  # ImageMath crash; no fixed release yet
    "CVE-2026-145808": "transformers==5.12.1",  # serve command; the SGLang wheel needs 5.12.1
}
REVIEW_BY = date(2027, 4, 1)


def accepted_advisories(locked: list[str], today: date | None = None) -> list[str]:
    if (today or datetime.now(timezone.utc).date()) >= REVIEW_BY:
        raise ValueError(f"The accepted advisories expired on {REVIEW_BY}; review them again")
    pins = {line.split()[0].lower() for line in locked}
    moved = sorted(pin for pin in ACCEPTED.values() if pin not in pins)
    if moved:
        raise ValueError(f"Advisories were accepted only for {moved}; review the new version")
    return sorted(ACCEPTED)


def main() -> int:
    policy, (_, _, version) = ocr_wheel.read_pins()
    locked = ocr_wheel.requirements((SERVICE / "requirements.lock").read_text())
    ocr_wheel.validate_policy(policy, locked)
    ignored = [arg for item in accepted_advisories(locked) for arg in ("--ignore-vuln", item)]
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
            [*base, *ignored, "-r", str(index_requirements)], check=False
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
