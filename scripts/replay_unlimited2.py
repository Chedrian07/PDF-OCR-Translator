#!/usr/bin/env python3
"""Replay frozen v2 outputs through isolated HTTP jobs. No model or external requests.

--check compares the replay with a committed baseline, scores the replayed Markdown against
the truth files and exits 1 with the differences. --update writes the expected values of the
baseline anew and never its quality minimums. benchmark_docs/unlimited2/replay/README.md
says when rewriting is legitimate.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import re
import resource
import sys
import tempfile
import time
import traceback
import zipfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from mock_llm import _source_only, _translate
from score_unlimited2 import annotated_quality, figure_overlap, relative_box, text_scores

DOCUMENTS = ("en-mixed", "scan", "ko-report", "columns", "long-32")
BASELINE = "benchmark_docs/unlimited2/replay/baseline.json"
# What the product wrote. Times, memory and anything that depends on the machine, its fonts
# or library versions stay out.
COMPARED = (
    "pages", "source_md", "translated_md", "headings", "figures", "translated", "cached",
    "skipped", "kept", "mock_calls", "single", "dual", "warnings",
)


def differences(expected: dict, rows: dict) -> list[str]:
    lines = []
    for name in dict.fromkeys([*expected, *rows]):
        want, got = expected.get(name), rows.get(name)
        if want is None or got is None:
            lines.append(f"{name} · 문서: 기대 {'없음' if want is None else '있음'}, "
                         f"실제 {'없음' if got is None else '있음'}")
            continue
        lines += [f"{name} · {field}: 기대 {want.get(field)}, 실제 {got.get(field)}"
                  for field in COMPARED if want.get(field) != got.get(field)]
    return lines


def shortfalls(minimums: dict, quality: dict) -> list[str]:
    """Scores below "min_<metric>" or above "max_<metric>". A score that is gone fails too."""
    lines = []
    for name, measured in quality.items():
        limits = minimums.get(name)
        if not limits:
            lines.append(f"{name} · 품질 하한이 기준 파일에 없습니다")
            continue
        for key, limit in limits.items():
            bound, metric = key.split("_", 1)
            upper = {"max": True, "min": False}[bound]
            value = measured.get(metric)
            if value is None or (value > limit if upper else value < limit):
                lines.append(f"{name} · {metric}: {'상한' if upper else '하한'} {limit}, 실제 {value}")
    return lines


def require_korean_font(explicit: str) -> None:
    """Without one the export falls back to a built-in font and the PDF step proves little."""
    from app.pipeline.pdf_export.fonts import _resolve_font

    if _resolve_font(explicit)[0] is None:
        raise SystemExit(
            "한글 폰트를 찾지 못해 PDF 단계를 확인할 수 없습니다 — fonts-noto-cjk를 설치하거나 "
            "(apt-get install fonts-noto-cjk) PDF_EXPORT_FONT에 한글 폰트 파일을 지정하세요"
        )


def describe(error: Exception) -> str:
    own = [f for f in traceback.extract_tb(error.__traceback__) if f.filename == __file__]
    where = f" (replay_unlimited2.py:{own[-1].lineno} `{own[-1].line}`)" if own else ""
    return f"{type(error).__name__}: {str(error)[:300]}{where}"


def replay(root: Path, output: Path | None, data: Path, check: bool = False):
    """Rows per document. With ``check`` failures are recorded instead of raised and the
    replayed result is scored: returns (rows, quality, failure lines, skipped names)."""
    font = os.environ.get("PDF_EXPORT_FONT", "").strip()
    # Settings left in the shell must not change the output.
    for key in [k for k in os.environ
                if k.startswith(("TRANSLATE_", "OPENAI_", "LLM_", "OLLAMA_", "PDF_"))]:
        del os.environ[key]
    os.environ.update(
        DISABLE_DOTENV="1", OCR_TEST_MODE="1", DATA_DIR=str(data), PDF_WORKER_MODE="process",
        OPENAI_BASE_URL="http://127.0.0.1:9/v1", OPENAI_API_KEY="mock-only",
        OPENAI_MODEL="mock-only", TRANSLATE_API_MODE="responses", TRANSLATE_CONCURRENCY="1",
        TRANSLATE_CONTEXT="0", TRANSLATE_MAX_RETRIES="0",
    )
    sys.path.insert(0, str(root / "backend"))
    import pymupdf
    from fastapi.testclient import TestClient
    from PIL import Image, ImageChops, ImageStat

    from app.config import Settings
    from app.engine.postprocess import save_results_multi
    from app.main import create_app
    from app.translate.client import OpenAICompatClient

    if check:
        require_korean_font(font)
    samples = root / "benchmark_docs/unlimited2"
    app = create_app(Settings(
        engine="fake", device="cpu", data_dir=data, preload_model=False, render_dpi=100,
        pages_per_chunk=8, ocr_fidelity_threshold=0.0, frontend_dir=root / "frontend",
        pdf_export_font=font,
    ))
    calls = 0
    base, candidate, count = "", samples, 0
    results, quality, errors, broken = {}, {}, {}, []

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

    def holds(name, field, expected, got, why):
        """An invariant of the replay. A check goes on, so that the other values are compared."""
        if got != expected:
            assert check, (name, field, expected, got)
            broken.append(f"{name} · {field}({why}): 기대 {expected}, 실제 {got}")

    def shows_its_page(z, file, box):
        """Whether a published crop holds the pixels of its box on the page in its name."""
        page = f"pages/page_{file[1:5]}.png"
        if f"images/{file}" not in z.namelist() or page not in z.namelist():
            return False
        with Image.open(z.open(page)) as whole, Image.open(z.open(f"images/{file}")) as crop:
            region = whole.convert("RGB").crop([box[key] for key in ("x1", "y1", "x2", "y2")])
            if region.size != crop.size:
                return False
            # JPEG loss stays below 3 of 255 per channel on these figures.
            return max(ImageStat.Stat(ImageChops.difference(region, crop.convert("RGB"))).mean) < 10

    def document(name):
        nonlocal calls, base, candidate, count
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
        if check and job["warnings"]:
            print(name, "warnings:", job["warnings"], flush=True)
        row = {"pages": count, "replay_s": round(finish - t, 3), "warnings": len(job["warnings"])}
        row["pages"] = fetch("/viewer-manifest").json()["document"]["ready_page_count"]
        holds(name, "pages", count, row["pages"], "원본 쪽수와 다름")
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
            if not suffix:
                source = text
            html = fetch("/document.html" + suffix).text
            assert "/api/jobs/" not in html
            assert html.count("data:image/png;base64,") == count
            row["translated_md" if suffix else "source_md"] = hashlib.sha256(text.encode()).hexdigest()
            # Every title block is a Markdown heading, in the source and in the translation.
            titles = len(fetch("/outline" + suffix).json()["items"])
            row["headings"] = len(re.findall(r"^#{1,6} \S", text, re.MULTILINE))
            holds(name, "headings", titles, row["headings"],
                  "목차와 다름, 번역" if suffix else "목차와 다름")
        for scope in ("all", "original"):
            with zipfile.ZipFile(io.BytesIO(fetch("/archive?scope=" + scope).content)) as z:
                assert z.testzip() is None and "result.md" in z.namelist()
                if scope == "all":
                    assert "result.ko.md" in z.namelist()
                    published = (json.loads(z.read("images/boxes.json"))
                                 if "images/boxes.json" in z.namelist() else {})
                else:
                    assert len([p for p in z.namelist() if p.startswith("pages/")]) == count
                    row["figures"] = sum(f.startswith("images/") for f in z.namelist())
                    holds(name, "figures", row["figures"],
                          sum(shows_its_page(z, file, box) for file, box in published.items()),
                          "원본 쪽의 상자 위치와 다른 그림")
                for file in [p for p in z.namelist() if p.endswith(".md")]:
                    assert all(p in z.namelist() for p in re.findall(
                        r"!\[[^\]]*\]\((images/[^)]+)\)", z.read(file).decode(),
                    ))
        for view in ("single", "dual"):
            response = fetch("/pdf?lang=ko&view=" + view)
            with pymupdf.open(stream=response.content, filetype="pdf") as result:
                row[view] = len(result)
                holds(name, view, count, row[view], "원본 쪽수와 다름")
        fetch("/pdf/report?lang=ko")
        row["exports_s"] = round(time.perf_counter() - translated, 3)
        row["peak_parent_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if check:
            figures = {}
            for file, box in published.items():
                figures.setdefault(int(file[1:5]) - 1, []).append(relative_box(box))
            truth = json.loads((samples / f"{name}.truth.json").read_text())
            annotated = annotated_quality(source, json.loads((samples / f"{name}.eval-v1.json").read_text()))
            quality[name] = {
                **text_scores(source, truth),
                "figure_mean_iou": figure_overlap(figures, truth),
                **{key: annotated[key] for key in (
                    "correct_cells", "exact_numeric_cells", "exact_tables", "matched_equations")},
                # A crop can exist while its link is gone from the text.
                "figure_links": len(re.findall(r"!\[[^\]]*\]\(images/", source)),
                "headings": row["headings"],
            }
        return row

    with patch.object(OpenAICompatClient, "complete", complete), patch.object(app.state.engine, "run_multi", ocr), TestClient(app, base_url="http://127.0.0.1") as client:
        for name in DOCUMENTS:
            try:
                results[name] = document(name)
            except Exception as error:
                if not check:
                    raise
                errors[name] = describe(error)
                continue
            if output is not None:
                output.write_text(json.dumps(results, indent=2) + "\n")
            shown = results[name] if not check else {
                key: value for key, value in quality[name].items() if key != "table_shapes"}
            print(name, shown, flush=True)
    broken += [f"{name} · 재생 실패: {message}" for name, message in errors.items()]
    return results, quality, broken, set(errors)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, help="write the measured rows, with times and memory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", nargs="?", const="", metavar="BASELINE", help=f"default: {BASELINE}")
    mode.add_argument("--update", nargs="?", const="", metavar="BASELINE", help=f"default: {BASELINE}")
    args = parser.parse_args(argv)
    chosen = args.check if args.check is not None else args.update
    if chosen is None and args.out is None:
        parser.error("--out, --check, --update 중 하나가 필요합니다")
    root = args.root.resolve()
    with tempfile.TemporaryDirectory(prefix="uocr-replay-") as tmp:
        if chosen is None:
            replay(root, args.out, Path(tmp) / "data")
            return
        path = Path(chosen) if chosen else root / BASELINE
        if not path.is_file():
            parser.error(f"기준 파일이 없습니다: {path}")
        baseline = json.loads(path.read_text(encoding="utf-8"))
        logging.disable(logging.INFO)  # keep the differences readable
        rows, quality, failed, stopped = replay(root, args.out, Path(tmp) / "data", check=True)

    changed = differences(
        {name: row for name, row in baseline["expected"].items() if name not in stopped}, rows)
    low = shortfalls(baseline["minimums"], quality)
    if args.update is not None:
        if failed or low:
            print("\n".join([*failed, *low, f"기준을 고치지 않았습니다: {path}"]))
            sys.exit(1)
        if not changed:
            print(f"바뀐 값이 없습니다: {path}")
            return
        baseline["expected"] = {name: {field: row[field] for field in COMPARED}
                                for name, row in rows.items()}
        path.write_text(json.dumps(baseline, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("\n".join([f"기준을 다시 썼습니다: {path} — 받아들인 변화:", *changed]))
        return
    if failed or changed or low:
        if failed or changed:
            print("\n".join([f"재생 결과가 기준과 다릅니다: {path}", *failed, *changed]))
        if low:
            print("\n".join(["품질 하한에 못 미칩니다:", *low]))
        print("의도한 출력 변화일 때만 benchmark_docs/unlimited2/replay/README.md에 따라 기준을 다시 씁니다.")
        sys.exit(1)
    print(f"재생 결과가 기준과 같고 품질 하한을 지킵니다: {path}")


if __name__ == "__main__":
    main()
