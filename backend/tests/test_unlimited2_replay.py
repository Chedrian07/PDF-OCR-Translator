"""녹화한 v2 출력 재생(scripts/replay_unlimited2.py)의 기준 비교·품질 하한.

전체 재생은 CI의 별도 단계가 돌린다 — 여기서는 문서를 골라 같은 main()을 돌리고,
비교·하한 판정은 재생 없이 확인한다.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pymupdf
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
BASELINE = ROOT / "benchmark_docs/unlimited2/replay/baseline.json"
# 손상을 심는 prelude가 app을 import할 수 있게 한다
_PATHS = f"import sys; sys.path.insert(0, {str(ROOT / 'backend')!r});"
_RUN = (
    "import sys, replay_unlimited2 as replay;"
    "replay.DOCUMENTS = tuple(sys.argv[1].split(','));"
    "replay.main(sys.argv[2:])"
)


@pytest.fixture(scope="module")
def korean_font(tmp_path_factory) -> str:
    """CJK 글꼴을 깔지 않은 기계에서도 돌도록 PyMuPDF 내장 글꼴을 파일로 꺼낸다."""
    path = tmp_path_factory.mktemp("font") / "korea.ttf"
    path.write_bytes(pymupdf.Font("korea").buffer)
    return str(path)


@pytest.fixture
def run(tmp_path, korean_font):
    def run(documents, *args, prelude=""):
        env = {**os.environ, "PYTHONPATH": str(SCRIPTS), "TMPDIR": str(tmp_path),
               "PDF_EXPORT_FONT": korean_font,
               # 셸에 남은 번역 설정이 결과를 바꾸지 않아야 한다
               "TRANSLATE_CONTEXT": "2", "OPENAI_MODEL": "something-else"}
        return subprocess.run(
            [sys.executable, "-c", _PATHS + prelude + _RUN, documents, *args],
            env=env, cwd=tmp_path, capture_output=True, text=True, timeout=300,
        )

    return run


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("_replay_unlimited2", SCRIPTS / "replay_unlimited2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _baseline(tmp_path, *documents) -> tuple[Path, dict]:
    full = json.loads(BASELINE.read_text(encoding="utf-8"))
    for key in ("expected", "minimums"):
        full[key] = {name: full[key][name] for name in documents}
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
    return path, full


def _rewrite(path: Path, data: dict) -> str:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path.read_text(encoding="utf-8")


def test_check_passes_on_the_committed_baseline(run, tmp_path):
    path, _ = _baseline(tmp_path, "en-mixed", "columns")
    result = run("en-mixed,columns", "--check", str(path))
    assert result.returncode == 0, result.stdout + result.stderr


def test_check_names_document_field_expected_and_got(run, tmp_path):
    path, data = _baseline(tmp_path, "en-mixed", "columns")
    real = data["expected"]["en-mixed"]["source_md"]
    data["expected"]["en-mixed"]["source_md"] = "0" * 64
    data["expected"]["columns"]["mock_calls"] = 999
    data["minimums"]["columns"]["min_reading_order_landmarks_found"] = 17
    before = _rewrite(path, data)
    result = run("en-mixed,columns", "--check", str(path))
    assert result.returncode == 1, result.stdout + result.stderr
    assert f"en-mixed · source_md: 기대 {'0' * 64}, 실제 {real}" in result.stdout
    assert "columns · mock_calls: 기대 999, 실제 " in result.stdout
    assert "columns · reading_order_landmarks_found: 하한 17, 실제 16" in result.stdout
    assert path.read_text(encoding="utf-8") == before  # 확인은 기준을 고치지 않는다


def test_a_document_that_cannot_be_replayed_is_reported_not_raised(run, tmp_path):
    path, _ = _baseline(tmp_path, "columns")
    result = run("columns,no-such-document", "--check", str(path))
    assert result.returncode == 1, result.stdout + result.stderr
    assert "no-such-document · 재생 실패: FileNotFoundError" in result.stdout
    assert "Traceback" not in result.stderr


def test_a_lost_heading_is_reported_with_both_counts(run, tmp_path):
    # 목차와 Markdown 제목 수가 어긋나도 재생을 끊지 않고 값으로 보고한다
    path, data = _baseline(tmp_path, "columns")
    before = _rewrite(path, data)
    damaged = (
        "import app.engine.postprocess as postprocess;"
        "postprocess._heading = lambda text, level: text;"
    )
    result = run("columns", "--check", str(path), prelude=damaged)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "columns · headings: 기대 1, 실제 0" in result.stdout
    assert "columns · headings(목차와 다름): 기대 1, 실제 0" in result.stdout
    assert "columns · source_md: 기대 " in result.stdout  # 나머지 값도 계속 비교한다
    result = run("columns", "--update", str(path), prelude=damaged)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "columns · headings(목차와 다름): 기대 1, 실제 0" in result.stdout
    assert path.read_text(encoding="utf-8") == before


def test_a_lost_pdf_page_is_reported_with_both_counts(run, tmp_path):
    path, data = _baseline(tmp_path, "en-mixed")
    before = _rewrite(path, data)
    damaged = (
        "\nimport pymupdf\n"
        "real = pymupdf.open\n"
        "def one_page_short(*args, **kwargs):\n"
        "    doc = real(*args, **kwargs)\n"
        "    if kwargs.get('stream') is not None and kwargs.get('filetype') == 'pdf':\n"
        "        doc.delete_page(-1)\n"
        "    return doc\n"
        "pymupdf.open = one_page_short\n"
    )
    result = run("en-mixed", "--update", str(path), prelude=damaged)
    assert result.returncode == 1, result.stdout + result.stderr
    for view in ("single", "dual"):
        assert f"en-mixed · {view}(원본 쪽수와 다름): 기대 2, 실제 1" in result.stdout
    assert path.read_text(encoding="utf-8") == before
    result = run("en-mixed", "--check", str(path), prelude=damaged)
    assert "en-mixed · single: 기대 2, 실제 1" in result.stdout, result.stdout + result.stderr


def test_update_refuses_markdown_that_lost_its_figures(run, tmp_path):
    # 그림 파일은 그대로 잘려 나오고 본문의 링크만 사라진다 — 파일 수로는 알 수 없다
    path, data = _baseline(tmp_path, "en-mixed")
    before = _rewrite(path, data)
    damaged = (
        "import app.engine.postprocess as postprocess;"
        "page = postprocess._page_markdown;"
        "postprocess._page_markdown = lambda output, prefix='':"
        " __import__('re').sub(r'!\\[\\]\\([^)]*\\)\\n*', '', page(output, prefix));"
    )
    result = run("en-mixed", "--update", str(path), prelude=damaged)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "en-mixed · figure_links: 하한 2, 실제 0" in result.stdout
    assert path.read_text(encoding="utf-8") == before


def test_update_rewrites_expected_values_and_keeps_the_minimums(run, tmp_path):
    path, data = _baseline(tmp_path, "columns")
    original = json.loads(json.dumps(data))
    data["expected"]["columns"]["translated_md"] = "0" * 64
    _rewrite(path, data)
    result = run("columns", "--update", str(path))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "columns · translated_md: 기대 " + "0" * 64 in result.stdout  # 무엇을 받아들였는지
    assert json.loads(path.read_text(encoding="utf-8")) == original


def test_update_refuses_output_below_the_minimums(run, tmp_path):
    path, data = _baseline(tmp_path, "columns")
    data["expected"]["columns"]["translated_md"] = "0" * 64
    data["minimums"]["columns"]["min_reading_order_landmarks_found"] = 17
    before = _rewrite(path, data)
    result = run("columns", "--update", str(path))
    assert result.returncode == 1, result.stdout + result.stderr
    assert "reading_order_landmarks_found: 하한 17" in result.stdout
    assert path.read_text(encoding="utf-8") == before


def test_every_compared_field_is_reported(replay):
    row = {field: 1 for field in replay.COMPARED}
    for field in replay.COMPARED:
        assert replay.differences({"doc": row}, {"doc": {**row, field: 2}}) == [f"doc · {field}: 기대 1, 실제 2"]
    # 시간·메모리는 비교하지 않는다
    assert replay.differences({"doc": row}, {"doc": {**row, "replay_s": 9.9, "peak_parent_kib": 1}}) == []
    assert replay.differences({"doc": row}, {}) == ["doc · 문서: 기대 있음, 실제 없음"]
    assert replay.differences({}, {"doc": row}) == ["doc · 문서: 기대 없음, 실제 있음"]


def test_minimums_fail_on_any_loss(replay):
    minimums = {"doc": {"max_normalized_alphanumeric_cer": 0.01, "min_correct_cells": 12,
                        "min_figure_mean_iou": 0.9}}
    good = {"normalized_alphanumeric_cer": 0.01, "correct_cells": 12, "figure_mean_iou": 0.9}
    assert replay.shortfalls(minimums, {"doc": good}) == []
    assert replay.shortfalls(minimums, {"doc": {**good, "normalized_alphanumeric_cer": 0.02}}) == [
        "doc · normalized_alphanumeric_cer: 상한 0.01, 실제 0.02"]
    assert replay.shortfalls(minimums, {"doc": {**good, "correct_cells": 11}}) == [
        "doc · correct_cells: 하한 12, 실제 11"]
    # 그림이 모두 사라지면 점수가 0이거나 없다 — 둘 다 실패
    assert replay.shortfalls(minimums, {"doc": {**good, "figure_mean_iou": None}}) == [
        "doc · figure_mean_iou: 하한 0.9, 실제 None"]
    assert replay.shortfalls({}, {"doc": good}) == ["doc · 품질 하한이 기준 파일에 없습니다"]


def test_missing_korean_font_is_named(replay, monkeypatch):
    from app.pipeline.pdf_export import fonts

    monkeypatch.setattr(fonts, "_resolve_font", lambda *args, **kwargs: (None, "korea"))
    with pytest.raises(SystemExit) as stop:
        replay.require_korean_font("")
    assert "fonts-noto-cjk" in str(stop.value) and "PDF_EXPORT_FONT" in str(stop.value)
