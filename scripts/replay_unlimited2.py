#!/usr/bin/env python3
"""Replay frozen v2 outputs through isolated HTTP jobs. No model or external requests."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import resource
import sys
import tempfile
import time
import zipfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from mock_llm import _source_only, _translate


def replay(root: Path, output: Path, data: Path):
    os.environ.update(
        DISABLE_DOTENV="1", OCR_TEST_MODE="1", DATA_DIR=str(data), PDF_WORKER_MODE="process",
        OPENAI_BASE_URL="http://127.0.0.1:9/v1", OPENAI_API_KEY="mock-only",
        OPENAI_MODEL="mock-only", TRANSLATE_API_MODE="responses", TRANSLATE_CONCURRENCY="1",
        TRANSLATE_CONTEXT="0", TRANSLATE_MAX_RETRIES="0",
    )
    sys.path.insert(0, str(root / "backend"))
    import pymupdf
    from fastapi.testclient import TestClient
    from PIL import Image

    from app.config import Settings
    from app.engine.postprocess import save_results_multi
    from app.main import create_app
    from app.translate.client import OpenAICompatClient

    samples = root / "benchmark_docs/unlimited2"
    app = create_app(Settings(
        engine="fake", device="cpu", data_dir=data, preload_model=False, render_dpi=100,
        pages_per_chunk=8, ocr_fidelity_threshold=0.0, frontend_dir=root / "frontend",
    ))
    calls = 0

    def complete(_self, system, user, **kwargs):
        nonlocal calls
        calls += 1
        return "[]" if "용어집 편집자" in system else _translate(_source_only(user), 1.0)

    def ocr(paths, out, sink, cancel):
        start = int(paths[0].stem.split("_")[-1]) - 1
        folder = candidate if count <= 8 else candidate / f"chunk-{start // 8}"
        raw = json.loads((folder / "raw_pages.json").read_text())["pages"]
        assert len(raw) == len(paths)
        text = "<PAGE>" + "<PAGE>".join(raw)
        sink.on_text(text)
        with ExitStack() as stack:
            images = [stack.enter_context(Image.open(p)) for p in paths]
            return save_results_multi(text, images, out)

    def fetch(route, expected=200):
        response = client.get(base + route)
        assert response.status_code == expected, (route, response.status_code, response.text[:300])
        return response

    def wait(route, pending):
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            state = fetch(route).json()
            if state["status"] not in pending:
                assert state["status"] == "done", state.get("error")
                return state
            time.sleep(0.05)
        raise TimeoutError(route)

    results = {}
    with patch.object(OpenAICompatClient, "complete", complete), patch.object(app.state.engine, "run_multi", ocr), TestClient(app, base_url="http://127.0.0.1") as client:
        for name in ("en-mixed", "scan", "ko-report", "columns", "long-32"):
            calls = 0
            candidate = samples / "results/2026-10-31" / name / "candidate"
            pdf = (samples / f"{name}.pdf").read_bytes()
            measured = json.loads((candidate / "measurements.json").read_bytes())
            assert hashlib.sha256(pdf).hexdigest() == measured["pdf_sha256"]
            count = measured["pages"]
            t = time.perf_counter()
            created = client.post("/api/jobs", files={"file": (f"{name}.pdf", pdf, "application/pdf")})
            assert created.status_code == 202, created.text
            base = "/api/jobs/" + created.json()["job_id"]
            job = wait("", {"queued", "running"})
            finish = time.perf_counter()
            row = {"pages": count, "replay_s": round(finish - t, 3), "warnings": len(job["warnings"])}
            assert fetch("/viewer-manifest").json()["document"]["ready_page_count"] == count
            assert client.post(base + "/translate", json={"lang": "ko", "force": False}).status_code == 202
            state = wait("/translate/state", {"running", "none"})
            translated = time.perf_counter()
            row.update(mock_calls=calls, mock_s=round(translated - finish, 3))
            report = fetch("/translate/report").json()
            row.update({key: report.get(key) for key in ["translated", "cached", "skipped"]})
            row["kept"] = len(report["kept_original"])
            assert row["translated"] + row["cached"] + row["kept"] == state["total"]
            for suffix in ("", "?lang=ko"):
                text = fetch("/markdown" + suffix).text
                assert text.strip()
                html = fetch("/document.html" + suffix).text
                assert "/api/jobs/" not in html
                assert html.count("data:image/png;base64,") == count
                row["translated_md" if suffix else "source_md"] = hashlib.sha256(text.encode()).hexdigest()
                # Every title block is a Markdown heading, in the source and in the translation.
                titles = len(fetch("/outline" + suffix).json()["items"])
                assert len(re.findall(r"^#{1,6} \S", text, re.MULTILINE)) == titles, name
                row["headings"] = titles
            for scope in ("all", "original"):
                with zipfile.ZipFile(io.BytesIO(fetch("/archive?scope=" + scope).content)) as z:
                    assert z.testzip() is None and "result.md" in z.namelist()
                    if scope == "all":
                        assert "result.ko.md" in z.namelist()
                    else:
                        assert len([p for p in z.namelist() if p.startswith("pages/")]) == count
                        row["figures"] = sum(f.startswith("images/") for f in z.namelist())
                    for file in [p for p in z.namelist() if p.endswith(".md")]:
                        assert all(p in z.namelist() for p in re.findall(
                            r"!\[[^\]]*\]\((images/[^)]+)\)", z.read(file).decode(),
                        ))
            for view in ("single", "dual"):
                response = fetch("/pdf?lang=ko&view=" + view)
                with pymupdf.open(stream=response.content, filetype="pdf") as result:
                    assert len(result) == count
                    row[view] = len(result)
            fetch("/pdf/report?lang=ko")
            row["exports_s"] = round(time.perf_counter() - translated, 3)
            row["peak_parent_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            results[name] = row
            output.write_text(json.dumps(results, indent=2) + "\n")
            print(name, row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="uocr-replay-") as tmp:
        replay(args.root.resolve(), args.out, Path(tmp))
