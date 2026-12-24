"""Verify both SGLang wheel hashes and audit the installed OCR service lock.

The custom build retains the upstream SGLang version for the OSV query. All
other packages, including the JSON codec, are checked against the PyPI index.
The index audit ignores only the accepted_risks in audit-policy.json, and only
until their review date. The custom wheel audit has no exemptions.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

SERVICE = Path(__file__).resolve().parents[1] / "services/unlimited_ocr2"
sys.path.insert(0, str(SERVICE))
import ocr_wheel  # noqa: E402

PIP_AUDIT = "pip-audit==2.10.1"


def risk_arguments(risks: list[dict], today: str) -> tuple[list[str], list[str]]:
    """Return the --ignore-vuln arguments and the ids whose review date has passed."""
    arguments, overdue = [], []
    for risk in risks:
        if risk["review_by"] <= today:
            overdue.append(risk["id"])
            continue
        arguments += ["--ignore-vuln", risk["id"]]
        print(
            f"Accepted until {risk['review_by']}: {risk['id']} in "
            f"{risk['package']}=={risk['version']}. {risk['reason']}",
            flush=True,
        )
    return arguments, overdue


def main() -> int:
    policy, (_, _, version) = ocr_wheel.read_pins()
    locked = ocr_wheel.requirements((SERVICE / "requirements.lock").read_text())
    ocr_wheel.validate_policy(policy, locked)
    ignored, overdue = risk_arguments(
        ocr_wheel.accepted_risks(policy, locked),
        datetime.now(timezone.utc).date().isoformat(),
    )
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
            [*base, "-r", str(index_requirements), *ignored], check=False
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
    if overdue:
        print(
            f"The review date has passed for {', '.join(overdue)}. Upgrade the package, or "
            "review the risk again and move the date in audit-policy.json.",
            file=sys.stderr,
        )
    return 1 if overdue or index_result.returncode or custom_result.returncode else 0


if __name__ == "__main__":
    raise SystemExit(main())
