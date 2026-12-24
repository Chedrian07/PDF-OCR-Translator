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
               # 셸에 남은 설정이 결과를 바꾸지 않아야 한다 — 이 상한이 남으면 업로드부터 실패한다
               "PDF_PAGE_TIMEOUT_S": "0.001"}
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


def test_a_changed_value_alone_fails_the_check(run, tmp_path):
    path, data = _baseline(tmp_path, "columns")
    data["expected"]["columns"]["source_md"] = "0" * 64
    _rewrite(path, data)
    result = run("columns", "--check", str(path))
    assert result.returncode == 1, result.stdout + result.stderr
    assert "columns · source_md: 기대 " in result.stdout
    assert "품질 하한에 못 미칩니다" not in result.stdout


def test_a_score_below_its_minimum_alone_fails_the_check(run, tmp_path):
    # 회귀 뒤에 해시만 손으로 고쳐 넣은 기준 — 값은 모두 같고 하한만 어긋난다
    path, data = _baseline(tmp_path, "columns")
    data["minimums"]["columns"]["min_reading_order_landmarks_found"] = 17
    _rewrite(path, data)
    result = run("columns", "--check", str(path))
    assert result.returncode == 1, result.stdout + result.stderr
    assert "columns · reading_order_landmarks_found: 하한 17, 실제 16" in result.stdout
    assert "재생 결과가 기준과 다릅니다" not in result.stdout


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
    assert result.returncode == 1, result.stdout + result.stderr
    assert "en-mixed · single: 기대 2, 실제 1" in result.stdout


def test_a_lost_page_image_is_reported_with_both_counts(run, tmp_path):
    path, data = _baseline(tmp_path, "en-mixed")
    before = _rewrite(path, data)
    damaged = "from app.pipeline import artifacts; artifacts.display_failures = lambda pages: {1};"
    result = run("en-mixed", "--update", str(path), prelude=damaged)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "en-mixed · pages(원본 쪽수와 다름): 기대 2, 실제 1" in result.stdout
    assert path.read_text(encoding="utf-8") == before


_SWAP_FIGURES = """
from app.pipeline.merge import IncrementalMerger
move = IncrementalMerger._move_chunk_files
def swapped(self, *args, **kwargs):
    move(self, *args, **kwargs)
    first, second = (self.images_dir / f"p000{n}_0.jpg" for n in (1, 2))
    kept = first.read_bytes()
    first.write_bytes(second.read_bytes())
    second.write_bytes(kept)
    if SWAP_BOXES:
        boxes = self.figure_boxes
        boxes[first.name], boxes[second.name] = boxes[second.name], boxes[first.name]
        self._write_boxes()
IncrementalMerger._move_chunk_files = swapped
"""


@pytest.mark.parametrize("swap_boxes", [True, False], ids=["files-and-boxes", "files-only"])
def test_figures_published_under_another_page_are_reported(run, tmp_path, swap_boxes):
    # 파일 수·링크 이름·Markdown은 그대로다 — 병합이 내놓은 상자와 픽셀을 봐야 안다
    path, data = _baseline(tmp_path, "en-mixed")
    before = _rewrite(path, data)
    for mode in ("--check", "--update"):
        result = run("en-mixed", mode, str(path),
                     prelude=f"\nSWAP_BOXES = {swap_boxes}{_SWAP_FIGURES}")
        assert result.returncode == 1, result.stdout + result.stderr
        # 상자까지 바뀌면 크기는 서로 맞고 픽셀만 원본 쪽과 다르다
        assert "en-mixed · figures(원본 쪽의 상자 위치와 다른 그림): 기대 2, 실제 0" in result.stdout
        assert ("en-mixed · figure_mean_iou: 하한 0.98, 실제 0." in result.stdout) == swap_boxes
        assert "en-mixed · source_md" not in result.stdout
        assert path.read_text(encoding="utf-8") == before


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


def test_missing_korean_font_is_named(run, tmp_path):
    path, _ = _baseline(tmp_path, "columns")
    # 기계에 깔린 글꼴과 무관하게 — 후보를 모두 못 찾은 상태
    missing = (
        "from app.pipeline.pdf_export import fonts;"
        "fonts._resolve_font = lambda *args, **kwargs: (None, 'korea');"
    )
    result = run("columns", "--check", str(path), prelude=missing)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "fonts-noto-cjk" in result.stderr and "PDF_EXPORT_FONT" in result.stderr
    assert "Traceback" not in result.stderr
