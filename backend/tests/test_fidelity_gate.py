"""페이지 OCR 충실도 게이트 — 열화 탐지 · 단독 재처리 · 채택 판정.

멀티페이지 추론은 8쪽을 한 컨텍스트에 넣는데, 모델(sliding_window=128, 12층 MoE)은
그 범위에 걸친 구조 기록을 유지할 수단이 없다. 46쪽 논문 실측:

    p34, p39 → 프로덕션 **0자**, 같은 페이지를 단독 실행하면 0.945 / 0.972
    p38      → 프로덕션 0.409, 단독 0.971

여기 테스트는 그 결함의 최소 재현이다: multi에서 특정 페이지를 유실하고 single에서는
정상으로 읽는 가짜 엔진을 두고, 게이트가 (1) 그 페이지만 골라 (2) 다시 돌리고
(3) 실제로 나아졌을 때만 채택하며 (4) 라이브 프레이밍을 깨지 않는지 본다.
"""

import json
import queue
import re
import threading

import pymupdf
import pytest
from PIL import Image

from app.config import Settings
from app.engine.fake import FakeEngine
from app.engine.postprocess import BlockStream, save_results_multi, save_results_single
from app.jobs import EventBroker, JobStore
from app.pipeline.fidelity import (
    MIN_TRUTH_CHARS,
    evaluate_layout_pages,
    normalize,
    score,
)
from app.pipeline.runner import execute_job

PAGE_MARKER = "<PAGE>"

# 게이트는 정답 텍스트가 MIN_TRUTH_CHARS 이상일 때만 판정한다. conftest의
# make_pdf_bytes는 쪽당 ~60자라 판정 불가로 빠지므로 전용 픽스처를 쓴다.
_PARAGRAPH = (
    "CyberGym evaluates agentic security by asking models to reproduce known "
    "vulnerabilities from real open source projects. Each instance ships the "
    "pre-patch codebase, a textual description of the flaw, and a reference "
    "proof of concept that triggers the sanitizer. The benchmark reports the "
    "success rate over instances where the agent produced a crashing input."
)


def make_texty_pdf(pages: int) -> bytes:
    """쪽마다 충분한 텍스트 레이어를 가진 born-digital PDF."""
    import fitz

    doc = fitz.open()
    for i in range(pages):
        page = doc.new_page(width=595, height=842)
        page.insert_textbox(
            fitz.Rect(50, 60, 545, 760),
            f"Page {i + 1} of the evaluation appendix. {_PARAGRAPH}",
            fontsize=11,
        )
    data = doc.tobytes()
    doc.close()
    return data


def page_truth(index: int) -> str:
    return f"Page {index} of the evaluation appendix. {_PARAGRAPH}"


class PageDroppingEngine(FakeEngine):
    """multi에서 지정 페이지를 유실하고, single에서는 정상으로 읽는 엔진.

    실제 모델의 결함을 그대로 흉내낸다 — 모델이 그 페이지를 **못 읽는 게 아니라**
    청크 안에서 놓친다. `single_calls`로 게이트가 어떤 페이지를 다시 돌렸는지 본다.
    """

    def __init__(self, drop_pages=(), *, single_also_bad=(), single_raises=()):
        super().__init__(delay=0.0)
        self.drop_pages = set(drop_pages)
        self.single_also_bad = set(single_also_bad)
        self.single_raises = set(single_raises)
        self.single_calls: list[int] = []
        self.multi_calls = 0

    @staticmethod
    def _page_of(image_path) -> int:
        return int(str(image_path.stem).rsplit("_", 1)[-1])

    def _raw(self, page: int, *, degraded: bool) -> tuple[str, str]:
        if degraded:
            # 페이지 유실 — 머리글 한 줄만 남는다(프로덕션 p34/p39의 형태).
            body = ""
        else:
            body = page_truth(page)
        md = f"# page {page}\n\n{body}\n"
        raw = f"<|det|>text [60, 60, 930, 900]<|/det|>{body}"
        return md, raw

    # 실엔진은 **모델의 원출력**(grounding 태그 포함)을 스트리밍하고 후처리된
    # 마크다운을 반환한다. 라이브 박스는 그 태그에서 나오므로 그 형태를 지킨다.
    def run_multi(self, image_paths, out_dir, sink, cancel):
        self.multi_calls += 1
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        parts, raws = [], []
        for image_path in image_paths:
            page = self._page_of(image_path)
            md, raw = self._raw(page, degraded=page in self.drop_pages)
            sink.on_text(PAGE_MARKER + "\n")
            sink.on_text(raw)
            parts.append(md)
            raws.append(raw)
        self._write_raw_pages(out_dir, raws)
        return PAGE_MARKER + "\n" + f"\n{PAGE_MARKER}\n".join(parts)

    def run_single(self, image_path, out_dir, sink, cancel):
        page = self._page_of(image_path)
        self.single_calls.append(page)
        if page in self.single_raises:
            raise RuntimeError(f"모의 단독 재처리 실패 (page {page})")
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        md, raw = self._raw(page, degraded=page in self.single_also_bad)
        self._write_raw_pages(out_dir, [raw])
        sink.on_text(raw)
        return md


def run_job(tmp_path, engine, *, pages=4, pages_per_chunk=4, pdf=None, **overrides):
    store = JobStore(tmp_path / "jobs")
    broker = EventBroker()
    job = store.create("doc.pdf", "multi", dpi=72)
    (job.dir / "source.pdf").write_bytes(pdf or make_texty_pdf(pages))
    settings = Settings(
        engine="fake", device="cpu", data_dir=tmp_path / "data",
        preload_model=False, fake_delay=0.0, pages_per_chunk=pages_per_chunk,
        **overrides,
    )
    q = broker.subscribe(job.id)
    engine.load()
    execute_job(job, store, broker, engine, settings, threading.Event())
    events = []
    while True:
        try:
            events.append(q.get_nowait())
        except queue.Empty:
            break
    return job, events


def stream_text(events) -> str:
    return "".join(d["text"] for e, d in events if e == "token" and "text" in d)


# ── 지표 ────────────────────────────────────────────────────────────────


def test_score_is_insensitive_to_global_reordering():
    """표는 셀 순서가 PDF 읽기 순서와 다르다 — 순서 민감 지표는 표에서 오탐한다.

    실측 p18은 정상인데 difflib ratio가 0.292였다. 문자 bigram 다중집합은 같은 내용을
    다르게 배열해도 점수를 유지한다.
    """
    cells = ["alpha beta", "gamma delta", "epsilon zeta", "eta theta"]
    truth = normalize(" ".join(cells))
    shuffled = normalize(" ".join(reversed(cells)))
    assert score(truth, shuffled) > 0.90


def test_score_catches_missing_and_inflated_content():
    truth = normalize(_PARAGRAPH)
    assert score(truth, "") == pytest.approx(0.0)
    assert score(truth, normalize(_PARAGRAPH[: len(_PARAGRAPH) // 2])) < 0.75
    # 같은 문장을 네 번 반복 — 과생성도 점수를 떨어뜨려야 한다(팽창 페널티)
    assert score(truth, normalize(_PARAGRAPH * 4)) < 0.75
    assert score(truth, truth) == pytest.approx(1.0)


def test_score_is_sensitive_to_loss_where_dice_is_not():
    """대칭 지표(Dice)를 버린 이유 — 3분의 1이 빠져도 Dice는 임계값을 통과한다.

    실측(게이트 적용 실행의 p18): 표 내용 33% 유실. Dice 0.702 vs containment 0.587.
    """
    truth = normalize(_PARAGRAPH * 3)
    kept = normalize(_PARAGRAPH * 2)          # 3분의 1 유실
    got = score(truth, kept)
    dice = 2 * 0.667 / (1 + 0.667)            # 같은 상황의 Dice 근사
    assert got < 0.70 < dice, (got, dice)


def test_html_whitelist_keeps_angle_brackets_in_code():
    """범용 `<[^>]*>`는 **정답**을 파괴한다 — 코드의 꺾쇠는 태그가 아니다.

    실측 p33: 정답 2,532자 → 866자(65.8% 증발). 줄을 이어 붙인 뒤 적용하면 한 줄의
    `<`가 수십 줄 뒤의 `>`까지 삼킨다. 태그 이름 화이트리스트로 묶어야 한다.
    """
    code = "#include <AK/Debug.h> Vector<Component> read_value<BigEndian<u16>>(x)"
    kept = normalize(code)
    # 비교는 글자·숫자만(소문자)으로 한다 — 꺾쇠 안의 이름이 살아남으면 된다
    assert "akdebugh" in kept and "component" in kept and "bigendian" in kept
    # 모델이 내는 표 마크업은 그대로 제거된다
    assert normalize("<table><tr><td>a</td></tr></table>") == "a"
    # 여러 줄을 가로지르는 삼킴이 없다
    assert "keepme" in normalize("x < 3 and\nkeepme\ny > 4")


def test_chart_blocks_are_excluded_from_the_truth(tmp_path):
    """`image`만 보면 차트가 빠진다 — 실측 이 논문은 image 12개 + chart 7개다.

    chart 4개로만 이루어진 p25는 전사가 완벽한데도 차트 안 텍스트가 정답에 남아
    0.729로 떨어졌다(임계 0.70과 간격 0.029).
    """
    import fitz
    import pymupdf

    from app.pipeline.fidelity import truth_text

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(fitz.Rect(50, 60, 545, 300), _PARAGRAPH, fontsize=11)
    page.insert_textbox(fitz.Rect(50, 500, 545, 700), "AXIS LABEL IN CHART", fontsize=11)
    page.draw_rect(fitz.Rect(60, 480, 540, 720), color=(0, 0, 0), fill=(0.95, 0.95, 0.95))
    path = tmp_path / "chart.pdf"
    doc.save(path)
    doc.close()

    opened = pymupdf.open(path)
    try:
        masked = truth_text(pymupdf, opened[0], [{"type": "chart", "bbox": [50, 560, 950, 850]}])
        assert "AXIS LABEL" not in masked
        assert "CyberGym" in masked
    finally:
        opened.close()


def test_short_pages_are_not_judged(tmp_path):
    """정답이 빈약한 페이지(표지·백지)는 판정하지 않는다 — None은 실패가 아니다."""
    import fitz

    doc = fitz.open()
    doc.new_page(width=595, height=842).insert_text((72, 80), "Title", fontsize=24)
    path = tmp_path / "short.pdf"
    doc.save(path)
    doc.close()
    layout = [{"page": 1, "blocks": [{"type": "text", "content": "Title"}]}]
    (result,) = evaluate_layout_pages(path, layout)
    assert not result.measurable
    assert result.truth_chars < MIN_TRUTH_CHARS


def test_missing_pdf_disables_the_gate(tmp_path):
    """스캔 PDF·원본 부재는 '판정 불가'지 실패가 아니다."""
    layout = [{"page": 1, "blocks": [{"type": "text", "content": "x" * 500}]}]
    (result,) = evaluate_layout_pages(tmp_path / "nope.pdf", layout)
    assert not result.measurable


def test_figure_text_is_excluded_from_the_truth(tmp_path):
    """모델이 그림으로 분류한 영역의 PDF 텍스트는 정답에서 빠져야 한다.

    빼지 않으면 그림이 큰 페이지가 전부 열화로 보인다.
    """
    import fitz
    import pymupdf

    from app.pipeline.fidelity import truth_text

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(fitz.Rect(50, 60, 545, 300), _PARAGRAPH, fontsize=11)
    page.insert_textbox(fitz.Rect(50, 500, 545, 700), "LEGEND INSIDE FIGURE", fontsize=11)
    # 원본에 **실제 그림**을 그린다 — 게이트는 모델의 그림 분류를 PDF로 검증한다
    # (그리지 않으면 "놓친 페이지를 전면 그림이라 우기는" 경우와 구별되지 않는다).
    page.draw_rect(fitz.Rect(60, 480, 540, 720), color=(0, 0, 1), fill=(0.9, 0.9, 1))
    path = tmp_path / "fig.pdf"
    doc.save(path)
    doc.close()

    opened = pymupdf.open(path)
    try:
        # 그림 블록 없이는 범례가 정답에 들어간다
        plain = truth_text(pymupdf, opened[0], [])
        assert "LEGEND" in plain
        # 아래쪽을 image 블록으로 선언하면 빠진다 (0-999 정규화 좌표)
        figure = [{"type": "image", "bbox": [50, 560, 950, 850]}]
        masked = truth_text(pymupdf, opened[0], figure)
        assert "LEGEND" not in masked
        assert "CyberGym" in masked
    finally:
        opened.close()


# ── 게이트 통합 ─────────────────────────────────────────────────────────


def test_dropped_page_is_detected_and_repaired(tmp_path):
    """청크가 통째로 놓친 페이지를 게이트가 골라내 단독으로 복구한다."""
    engine = PageDroppingEngine(drop_pages={3})
    job, events = run_job(tmp_path, engine, pages=4, pages_per_chunk=4)

    assert engine.single_calls == [3], engine.single_calls
    result = (job.dir / "result.md").read_text(encoding="utf-8")
    assert page_truth(3) in result
    layout = json.loads((job.dir / "layout.json").read_text(encoding="utf-8"))
    page3 = [p for p in layout if p["page"] == 3][0]
    assert any(page_truth(3) in (b.get("content") or "") for b in page3["blocks"])
    # 고쳐서 채택한 경위는 참고다 — 남은 품질 저하가 없으니 경고(degraded)가 아니다
    assert any("충실도" in n and "채택" in n for n in job.notices), job.notices
    assert not any("충실도" in w for w in job.warnings), job.warnings


def test_only_degraded_pages_are_rerun(tmp_path):
    """정상 페이지는 건드리지 않는다 — 재처리는 비싸다."""
    engine = PageDroppingEngine(drop_pages={2})
    job, _events = run_job(tmp_path, engine, pages=5, pages_per_chunk=5)
    assert engine.single_calls == [2], engine.single_calls


def test_no_degraded_pages_means_no_reruns(tmp_path):
    engine = PageDroppingEngine()
    job, _events = run_job(tmp_path, engine, pages=4, pages_per_chunk=4)
    assert engine.single_calls == []
    assert not any("충실도" in m for m in job.warnings + job.notices), (job.warnings, job.notices)


def client_view(events) -> str:
    """클라이언트가 최종적으로 보게 되는 스트림 — reset을 실제로 적용해 재구성한다.

    프런트(frontend/js/core.js truncateRawToPage)는 reset{from_page}에서 그 페이지의
    마커 **앞**까지 잘라낸다. 서버 프레이밍이 옳은지는 이 재구성본에서만 드러난다.
    """
    text = ""
    for name, data in events:
        if name == "token" and "text" in data:
            text += data["text"]
        elif name == "reset":
            keep = int(data["from_page"]) - 1
            parts = text.split(PAGE_MARKER)
            text = PAGE_MARKER.join(parts[: keep + 1])
    return text


def test_repair_keeps_one_segment_per_page(tmp_path):
    """복구가 라이브 프레이밍을 깨면 안 된다 — 이후 전 페이지의 박스가 밀린다.

    reset을 실제로 적용한 뒤의 스트림이 "k번째 <PAGE> == 페이지 k"를 지켜야 한다.
    """
    engine = PageDroppingEngine(drop_pages={2})
    job, events = run_job(tmp_path, engine, pages=4, pages_per_chunk=4)
    resets = [d for e, d in events if e == "reset"]
    assert resets, "열화 페이지를 물리는 reset이 없다"
    assert resets[0]["from_page"] == 2, resets

    segments = client_view(events).split(PAGE_MARKER)
    assert len(segments) == 5, [s[:40] for s in segments]
    assert not segments[0].strip(), segments[0][:80]
    for page in range(1, 5):
        # 되감긴 뒤 재발행된 페이지는 마크다운이 아니라 grounding 원문으로 온다
        # (박스 귀속을 지키기 위해) — 두 형식 모두 그 페이지의 본문을 담는다.
        assert page_truth(page) in segments[page], (page, segments[page][:120])
        for other in range(1, 5):
            if other != page:
                assert page_truth(other) not in segments[page], (
                    f"세그먼트 {page}가 페이지 {other} 내용을 함께 담고 있다"
                )
    # 복구된 2쪽 본문이 라이브에도 들어가 있어야 한다
    assert page_truth(2) in segments[2]
    # 최종 산출물의 페이지 수 계약도 함께
    assert len((job.dir / "result.md").read_text(encoding="utf-8").split("\n\n---\n\n")) == 4


def test_rejected_retry_keeps_the_original_page(tmp_path):
    """재처리가 나아지지 않으면 원래 결과를 지킨다 — 게이트는 손해를 끼치면 안 된다."""
    engine = PageDroppingEngine(drop_pages={3}, single_also_bad={3})
    job, _events = run_job(tmp_path, engine, pages=4, pages_per_chunk=4)
    assert engine.single_calls == [3]
    assert any("개선되지 않아" in w for w in job.warnings), job.warnings
    # 재처리 산출물을 병합하지 않았으므로 3쪽은 여전히 비어 있다(원래 상태).
    layout = json.loads((job.dir / "layout.json").read_text(encoding="utf-8"))
    page3 = [p for p in layout if p["page"] == 3][0]
    assert not any(page_truth(3) in (b.get("content") or "") for b in page3["blocks"])


def test_failed_retry_does_not_break_the_job(tmp_path):
    """재처리 자체가 터져도 잡은 완주하고 원래 결과를 지킨다."""
    engine = PageDroppingEngine(drop_pages={2}, single_raises={2})
    job, _events = run_job(tmp_path, engine, pages=4, pages_per_chunk=4)
    assert job.status == "done"
    assert any("재처리 실패" in w for w in job.warnings), job.warnings


def test_threshold_zero_disables_the_gate(tmp_path):
    engine = PageDroppingEngine(drop_pages={3})
    job, _events = run_job(
        tmp_path, engine, pages=4, pages_per_chunk=4, ocr_fidelity_threshold=0.0
    )
    assert engine.single_calls == []
    assert job.status == "done"


def test_retry_budget_caps_the_work(tmp_path):
    """손상 문서가 전 페이지 재처리로 런타임을 폭발시키지 않게 막는다."""
    engine = PageDroppingEngine(drop_pages={1, 2, 3, 4, 5, 6})
    job, _events = run_job(
        tmp_path, engine, pages=6, pages_per_chunk=6,
        ocr_fidelity_max_retry_ratio=0.0,   # 하한 2쪽만 허용
    )
    assert len(engine.single_calls) == 2, engine.single_calls
    assert any("예산" in w for w in job.warnings), job.warnings


def test_scanned_pdf_without_text_layer_is_skipped(tmp_path):
    """텍스트 레이어가 없으면 정답이 없다 — 게이트를 걸지 않는다."""
    import fitz

    store = JobStore(tmp_path / "jobs")
    broker = EventBroker()
    job = store.create("scan.pdf", "multi", dpi=72)
    doc = fitz.open()
    for _ in range(3):
        doc.new_page(width=595, height=842)
    (job.dir / "source.pdf").write_bytes(doc.tobytes())
    doc.close()
    engine = PageDroppingEngine(drop_pages={2})
    engine.load()
    settings = Settings(
        engine="fake", device="cpu", data_dir=tmp_path / "data",
        preload_model=False, fake_delay=0.0, pages_per_chunk=3,
    )
    execute_job(job, store, broker, engine, settings, threading.Event())
    assert engine.single_calls == []
    assert job.status == "done"


# ── 머저의 페이지 교체 API ──────────────────────────────────────────────


def test_replace_page_swaps_markdown_layout_and_images(tmp_path):
    from app.pipeline.merge import ChunkResult, IncrementalMerger

    job_dir = tmp_path / "job"
    (job_dir / "pages").mkdir(parents=True)
    (job_dir / "source.pdf").write_bytes(make_texty_pdf(2))

    merger = IncrementalMerger(job_dir, "\n\n---\n\n")
    chunk_dir = job_dir / "work" / "chunk_00"
    (chunk_dir / "images").mkdir(parents=True)
    (chunk_dir / "raw_pages.json").write_text(
        json.dumps({"pages": [
            "<|det|>text [60, 60, 930, 400]<|/det|>first",
            "<|det|>text [60, 60, 930, 400]<|/det|>second",
        ]}), encoding="utf-8",
    )
    merger.add_chunk(ChunkResult(chunk_dir, 1, 2, "first\n\n<PAGE>\n\nsecond"))
    assert len(merger.pages_md) == 2

    page_dir = job_dir / "work" / "fix"
    (page_dir / "images").mkdir(parents=True)
    (page_dir / "images" / "0.jpg").write_bytes(b"jpg")
    (page_dir / "raw_pages.json").write_text(
        json.dumps({"pages": ["<|det|>text [60, 60, 930, 400]<|/det|>second-fixed"]}),
        encoding="utf-8",
    )
    assert merger.replace_page(2, ChunkResult(page_dir, 2, 1, "second-fixed", single=True))

    assert merger.pages_md == ["first", "second-fixed"]
    assert len(merger.layout_pages) == 2
    replaced = [p for p in merger.layout_pages if p["page"] == 2][0]
    assert any("second-fixed" in (b.get("content") or "") for b in replaced["blocks"])
    assert (job_dir / "images" / "p0002_0.jpg").is_file()
    assert "second-fixed" in (job_dir / "result.md").read_text(encoding="utf-8")


def test_replace_page_rejects_non_single_chunks(tmp_path):
    from app.pipeline.merge import ChunkResult, IncrementalMerger

    merger = IncrementalMerger(tmp_path, "\n\n---\n\n")
    with pytest.raises(ValueError):
        merger.replace_page(1, ChunkResult(tmp_path, 1, 2, "x", single=False))


def test_replace_page_drops_stale_figures(tmp_path):
    """재처리가 그림을 더 적게 내면 옛 크롭이 유령으로 남으면 안 된다."""
    from app.pipeline.merge import ChunkResult, IncrementalMerger

    job_dir = tmp_path / "job"
    (job_dir / "pages").mkdir(parents=True)
    merger = IncrementalMerger(job_dir, "\n\n---\n\n")
    merger.pages_md = ["one"]
    merger.images_dir.mkdir(parents=True, exist_ok=True)
    for k in (0, 1):
        (merger.images_dir / f"p0001_{k}.jpg").write_bytes(b"old")
        merger.figure_boxes[f"p0001_{k}.jpg"] = {"bbox": [0, 0, 1, 1]}

    page_dir = job_dir / "work" / "fix"
    (page_dir / "images").mkdir(parents=True)
    (page_dir / "images" / "0.jpg").write_bytes(b"new")
    (page_dir / "raw_pages.json").write_text(
        json.dumps({"pages": ["<|det|>text [1, 1, 900, 900]<|/det|>fixed"]}),
        encoding="utf-8",
    )
    merger.replace_page(1, ChunkResult(page_dir, 1, 1, "fixed", single=True))

    assert (merger.images_dir / "p0001_0.jpg").read_bytes() == b"new"
    assert not (merger.images_dir / "p0001_1.jpg").exists()
    assert "p0001_1.jpg" not in merger.figure_boxes


def test_fake_full_page_figure_does_not_silence_the_gate(tmp_path):
    """놓친 페이지를 전면 `image`로 부르면 정답이 사라져 게이트가 침묵했다.

    OCR 모델이 판독 실패 영역을 그림으로 분류하는 것은 흔한 동작이라, 게이트가
    존재 이유인 바로 그 실패에서 조용해지는 구멍이었다. 원본 PDF가 거기에 아무것도
    그리지 않았다면 그 분류를 믿지 않는다.
    """
    import fitz
    import pymupdf

    from app.pipeline.fidelity import page_fidelity_blocks

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(fitz.Rect(50, 60, 545, 760), _PARAGRAPH * 2, fontsize=11)
    path = tmp_path / "lost.pdf"
    doc.save(path)
    doc.close()

    opened = pymupdf.open(path)
    try:
        lost = [{"type": "image", "bbox": [0, 0, 999, 999]}]
        result = page_fidelity_blocks(pymupdf, opened[0], lost, 1)
        assert result.measurable, "가짜 전면 그림이 게이트를 무력화한다"
        assert result.truth_chars > MIN_TRUTH_CHARS
        assert result.score is not None and result.score < 0.2
    finally:
        opened.close()


def test_display_equations_are_dropped_from_both_sides(tmp_path):
    """PDF 글리프와 모델 LaTeX는 같은 내용인데 길이가 크게 다르다.

    그대로 두면 수식이 많은 페이지가 과생성으로 오탐된다. 양쪽에서 함께 빼면 대칭이라
    수식이 없는 문서에는 no-op이다.
    """
    import fitz
    import pymupdf

    from app.pipeline.fidelity import ocr_text, page_fidelity_blocks

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(fitz.Rect(50, 60, 545, 600), _PARAGRAPH, fontsize=11)
    page.insert_textbox(fitz.Rect(50, 650, 545, 720), "E = mc2", fontsize=14)
    path = tmp_path / "eq.pdf"
    doc.save(path)
    doc.close()

    latex = r"\[ E = mc^{2} \quad \text{with} \quad \gamma = \frac{1}{\sqrt{1 - v^2/c^2}} \]"
    blocks = [
        {"type": "text", "content": _PARAGRAPH},
        {"type": "equation", "bbox": [80, 760, 920, 860], "content": latex},
    ]
    assert latex not in ocr_text(blocks)          # 후보에서 빠진다
    assert _PARAGRAPH in ocr_text(blocks)

    opened = pymupdf.open(path)
    try:
        result = page_fidelity_blocks(pymupdf, opened[0], blocks, 1)
        assert result.measurable and result.score is not None
        assert result.score > 0.90, result.score   # 수식이 점수를 끌어내리지 않는다
    finally:
        opened.close()


def test_equation_covering_most_of_the_page_is_not_trusted(tmp_path):
    """수식 블록도 페이지 절반을 넘게 덮으면 분류를 믿지 않는다 (그림과 같은 이유)."""
    import fitz
    import pymupdf

    from app.pipeline.fidelity import _equation_rects

    doc = fitz.open()
    doc.new_page(width=595, height=842)
    path = tmp_path / "big.pdf"
    doc.save(path)
    doc.close()

    opened = pymupdf.open(path)
    try:
        small = [{"type": "equation", "bbox": [100, 100, 900, 300]}]
        assert _equation_rects(pymupdf, opened[0], small)
        whole = [{"type": "equation", "bbox": [0, 0, 999, 999]}]
        assert _equation_rects(pymupdf, opened[0], whole) == []
    finally:
        opened.close()


def test_reemitted_pages_keep_grounding_so_live_boxes_survive(tmp_path):
    """되감긴 뒤 재발행하는 정상 페이지도 `<|det|>`를 실어야 한다.

    병합된 마크다운을 그대로 흘리면 그 페이지들의 레이아웃 박스가 라이브 뷰에서
    통째로 사라진다 — 열화 페이지 하나 때문에 뒤따르는 정상 페이지 전부가 영향을 받는다.
    """
    engine = PageDroppingEngine(drop_pages={2})
    _job, events = run_job(tmp_path, engine, pages=4, pages_per_chunk=4)
    view = client_view(events)
    segments = view.split(PAGE_MARKER)
    assert len(segments) == 5, [s[:40] for s in segments]
    for page in (2, 3, 4):          # 되감기(from_page=2) 이후 재발행된 구간
        assert "<|det|>" in segments[page], (page, segments[page][:120])


def test_gate_is_skipped_for_engines_without_text_bboxes(tmp_path):
    """텍스트 bbox를 안 주는 엔진(figure_only)에서는 전 페이지가 0.00으로 오탐된다."""
    from dataclasses import replace as dc_replace

    class FigureOnlyEngine(PageDroppingEngine):
        def capabilities(self):
            return dc_replace(super().capabilities(), layout_capability="figure_only")

    engine = FigureOnlyEngine(drop_pages={2, 3})
    job, _events = run_job(tmp_path, engine, pages=4, pages_per_chunk=4)
    assert engine.single_calls == [], engine.single_calls
    assert job.status == "done"


def test_gate_is_skipped_for_page_level_engines(tmp_path):
    """이미 페이지 단위로 도는 엔진은 재처리가 같은 호출이라 개선 여지가 없다."""
    from dataclasses import replace as dc_replace

    class PageLevelEngine(PageDroppingEngine):
        def capabilities(self):
            return dc_replace(
                super().capabilities(), supports_multi_page=False, preferred_chunk_size=1
            )

    engine = PageLevelEngine(drop_pages={1, 2})
    job, _events = run_job(tmp_path, engine, pages=3, pages_per_chunk=3)
    assert engine.single_calls == [], engine.single_calls
    assert job.status == "done"


def test_gate_failure_does_not_fail_the_job(tmp_path):
    """복구는 선택적 개선이다 — 게이트의 IO 오류가 완주한 잡을 죽이면 안 된다."""
    import app.pipeline.runner as runner_mod

    engine = PageDroppingEngine(drop_pages={2})
    original = runner_mod.evaluate_layout_pages

    def _boom(*_a, **_k):
        raise OSError("모의 IO 실패")

    runner_mod.evaluate_layout_pages = _boom
    try:
        job, _events = run_job(tmp_path, engine, pages=3, pages_per_chunk=3)
    finally:
        runner_mod.evaluate_layout_pages = original

    assert job.status == "done"
    assert engine.single_calls == []
    assert any("게이트가 실패" in w for w in job.warnings), job.warnings


def framing(events, pages) -> tuple[int, list[bool]]:
    """(마커 수, 페이지별 본문 귀속 여부) — reset을 적용한 최종 스트림 기준."""
    segments = client_view(events).split(PAGE_MARKER)
    return len(segments) - 1, [
        page_truth(p) in segments[p] if p < len(segments) else False
        for p in range(1, pages + 1)
    ]


def test_degraded_page_in_a_later_chunk_keeps_framing(tmp_path):
    """열화가 **두 번째 청크** 한가운데일 때. 되감기 지점이 앞 청크를 건드리면 안 된다."""
    engine = PageDroppingEngine(drop_pages={6})
    _job, events = run_job(tmp_path, engine, pages=8, pages_per_chunk=4)
    assert engine.single_calls == [6], engine.single_calls
    markers, ok = framing(events, 8)
    assert markers == 8, markers
    assert all(ok), ok


def test_consecutive_degraded_pages_keep_framing(tmp_path):
    """연속한 두 페이지가 모두 열화면 한 번의 되감기로 둘 다 처리한다."""
    engine = PageDroppingEngine(drop_pages={2, 3})
    _job, events = run_job(tmp_path, engine, pages=5, pages_per_chunk=5)
    assert engine.single_calls == [2, 3], engine.single_calls
    markers, ok = framing(events, 5)
    assert markers == 5, markers
    assert all(ok), ok


def test_budget_truncation_keeps_framing(tmp_path):
    """예산으로 잘려 재처리하지 못한 페이지도 되감긴 자리를 반드시 다시 채워야 한다."""
    engine = PageDroppingEngine(drop_pages={1, 2, 3, 4, 5, 6})
    _job, events = run_job(
        tmp_path, engine, pages=6, pages_per_chunk=6, ocr_fidelity_max_retry_ratio=0.0
    )
    assert len(engine.single_calls) == 2, engine.single_calls
    markers, _ok = framing(events, 6)
    assert markers == 6, markers


def test_rejected_retries_keep_framing(tmp_path):
    """전부 미채택이어도 세그먼트 수와 본문 귀속이 유지된다."""
    engine = PageDroppingEngine(drop_pages={2, 3}, single_also_bad={2, 3})
    _job, events = run_job(tmp_path, engine, pages=4, pages_per_chunk=4)
    markers, ok = framing(events, 4)
    assert markers == 4, markers
    # 2·3쪽은 원래 열화 상태(본문 없음)로 되돌아간다 — 1·4쪽은 온전해야 한다
    assert ok[0] and ok[3], ok


def test_retry_that_dies_mid_stream_leaves_no_partial_output(tmp_path):
    """재처리가 **일부를 흘린 뒤** 터지면 그 조각이 라이브에 남으면 안 된다.

    거부 경로의 rewind_to가 이 부분 출력을 물어야 한다 — 남으면 페이지 본문이
    두 번 보이고 프리뷰의 열린 태그가 뒤 내용을 삼킨다.
    """
    class LateRaiseEngine(PageDroppingEngine):
        def run_single(self, image_path, out_dir, sink, cancel):
            self.single_calls.append(self._page_of(image_path))
            sink.on_text("PARTIAL-RETRY-OUTPUT ")
            raise RuntimeError("재처리 도중 실패")

    engine = LateRaiseEngine(drop_pages={2})
    job, events = run_job(tmp_path, engine, pages=4, pages_per_chunk=4)
    view = client_view(events)
    assert "PARTIAL-RETRY-OUTPUT" not in view, "폐기한 부분 출력이 라이브에 남았다"
    markers, _ok = framing(events, 4)
    assert markers == 4, markers
    assert job.status == "done"
    assert any("재처리 실패" in w for w in job.warnings), job.warnings


class FiguredDroppingEngine(PageDroppingEngine):
    """열화 재현 + **실엔진의 이미지/오버레이 파일 규약**까지 지키는 엔진.

    multi는 `images/page_{모델인덱스}_{크롭}.jpg`·`result_with_boxes_{i}.jpg`,
    single은 `images/{크롭}.jpg`·`result_with_boxes.jpg`로 쓴다. 규약이 다르므로
    복구 경로가 이미지 귀속을 깨는지는 이 엔진으로만 드러난다.
    """

    def _page_payload(self, page: int, *, degraded: bool) -> tuple[str, str]:
        body = "" if degraded else page_truth(page)
        md = f"# page {page}\n\n{body}\n\n![](images/{{img}})\n"
        raw = (
            f"<|det|>text [60, 60, 930, 700]<|/det|>{body}\n"
            f"<|det|>image [100, 720, 900, 960]<|/det|>"
        )
        return md, raw

    def run_multi(self, image_paths, out_dir, sink, cancel):
        self.multi_calls += 1
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        parts, raws = [], []
        for i, image_path in enumerate(image_paths):
            page = self._page_of(image_path)
            md, raw = self._page_payload(page, degraded=page in self.drop_pages)
            (out_dir / "images" / f"page_{i}_0.jpg").write_bytes(b"crop")
            (out_dir / f"result_with_boxes_{i}.jpg").write_bytes(b"overlay")
            md = md.format(img=f"page_{i}_0.jpg")
            sink.on_text(PAGE_MARKER + "\n")
            sink.on_text(raw)
            parts.append(md)
            raws.append(raw)
        self._write_raw_pages(out_dir, raws)
        return PAGE_MARKER + "\n" + f"\n{PAGE_MARKER}\n".join(parts)

    def run_single(self, image_path, out_dir, sink, cancel):
        page = self._page_of(image_path)
        self.single_calls.append(page)
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        md, raw = self._page_payload(page, degraded=page in self.single_also_bad)
        (out_dir / "images" / "0.jpg").write_bytes(b"crop-single")
        (out_dir / "result_with_boxes.jpg").write_bytes(b"overlay-single")
        self._write_raw_pages(out_dir, [raw])
        sink.on_text(raw)
        return md.format(img="0.jpg")


def test_repair_keeps_image_references_resolvable(tmp_path):
    """복구가 그림 귀속을 깨면 안 된다 — multi와 single은 파일명 규약이 다르다.

    마크다운·레이아웃이 가리키는 크롭이 실제로 존재해야 하고, 아무도 참조하지
    않는 고아 파일이 남아서도 안 된다.
    """
    import re

    engine = FiguredDroppingEngine(drop_pages={3})
    job, _events = run_job(tmp_path, engine, pages=4, pages_per_chunk=4)
    assert engine.single_calls == [3], engine.single_calls

    on_disk = {p.name for p in (job.dir / "images").iterdir() if p.suffix == ".jpg"}
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    md_refs = set(re.findall(r"images/([^)\s]+)", md))
    layout = json.loads((job.dir / "layout.json").read_text(encoding="utf-8"))
    lay_refs = {b["image"] for p in layout for b in p["blocks"] if b.get("image")}

    assert md_refs <= on_disk, f"마크다운이 없는 파일을 가리킨다: {md_refs - on_disk}"
    assert lay_refs <= on_disk, f"레이아웃이 없는 파일을 가리킨다: {lay_refs - on_disk}"
    assert on_disk <= md_refs | lay_refs, f"고아 크롭: {on_disk - md_refs - lay_refs}"
    # 복구된 3쪽의 크롭은 single 규약으로 다시 놓였어야 한다
    assert "p0003_0.jpg" in on_disk, sorted(on_disk)
    # 오버레이도 그 페이지 것으로 교체된다
    assert (job.dir / "layout" / "page_0003.jpg").read_bytes() == b"overlay-single"


def test_cancel_during_repair_leaves_no_hole_in_the_live_stream(tmp_path):
    """재처리 도중 취소하면 되감은 자리를 반드시 다시 채워야 한다.

    채우지 않으면 라이브 뷰에서 그 뒤 페이지가 사라진 채 잡이 끝난다.
    """
    cancel = threading.Event()

    class CancelingEngine(PageDroppingEngine):
        def run_single(self, image_path, out_dir, sink, cancel_event):
            cancel.set()          # 재처리 **직전**에 취소가 들어온 상황
            return super().run_single(image_path, out_dir, sink, cancel_event)

    engine = CancelingEngine(drop_pages={2})
    store = JobStore(tmp_path / "jobs")
    broker = EventBroker()
    job = store.create("doc.pdf", "multi", dpi=72)
    (job.dir / "source.pdf").write_bytes(make_texty_pdf(4))
    settings = Settings(
        engine="fake", device="cpu", data_dir=tmp_path / "data",
        preload_model=False, fake_delay=0.0, pages_per_chunk=4,
    )
    q = broker.subscribe(job.id)
    engine.load()
    execute_job(job, store, broker, engine, settings, cancel)
    events = []
    while True:
        try:
            events.append(q.get_nowait())
        except queue.Empty:
            break

    assert job.status == "canceled", job.status
    markers = client_view(events).count(PAGE_MARKER)
    assert markers == 4, f"되감은 자리가 비었다 — 마커 {markers}개"


class _PartialOnCancelEngine(PageDroppingEngine):
    """torch·MLX처럼 취소되면 예외 대신 그때까지의 부분 출력을 **정상 반환**하는 엔진.

    단독 재처리가 시작되자마자 취소가 들어온다. partial_text가 있으면 그것을 낸다(정상 본문의
    앞부분 — 점수가 원래보다 오를 수 있다), 없으면 거의 빈 출력을 낸다."""

    def __init__(self, cancel, *, partial_text=None, **kwargs):
        super().__init__(**kwargs)
        self.cancel = cancel
        self.partial_text = partial_text

    def run_single(self, image_path, out_dir, sink, cancel):
        page = self._page_of(image_path)
        self.single_calls.append(page)
        self.cancel.set()
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        body = self.partial_text(page) if self.partial_text else ""
        raw = f"<|det|>text [60, 60, 930, 900]<|/det|>{body}"
        self._write_raw_pages(out_dir, [raw])
        sink.on_text(raw)
        return f"# page {page}\n\n{body}\nPARTIAL-SINGLE\n"


def _run_canceled_gate(tmp_path, engine, cancel, monkeypatch):
    import app.pipeline.runner as runner_mod

    judged = []
    real = runner_mod.evaluate_raw_page
    monkeypatch.setattr(
        runner_mod, "evaluate_raw_page",
        lambda *args, **kwargs: judged.append(args[2]) or real(*args, **kwargs),
    )
    store = JobStore(tmp_path / "jobs")
    broker = EventBroker()
    job = store.create("doc.pdf", "multi", dpi=72)
    (job.dir / "source.pdf").write_bytes(make_texty_pdf(4))
    settings = Settings(
        engine="fake", device="cpu", data_dir=tmp_path / "data",
        preload_model=False, fake_delay=0.0, pages_per_chunk=4,
    )
    q = broker.subscribe(job.id)
    engine.load()
    execute_job(job, store, broker, engine, settings, cancel)
    events = []
    while True:
        try:
            events.append(q.get_nowait())
        except queue.Empty:
            break
    return job, events, judged


@pytest.mark.parametrize("improves", [False, True], ids=["no-gain", "partial-scores-higher"])
def test_cancel_during_a_retry_leaves_no_verdict_and_adopts_nothing(
    tmp_path, monkeypatch, improves,
):
    """재처리 도중 취소 — 취소된 잡에 '개선되지 않아 원래 결과 유지' 품질 경고가 영구히 남고,
    부분 출력의 점수가 오르면 잘린 단독 결과가 채택되기까지 했다(감사 pipeline-5). 판정 없이
    원래 결과로 되돌리고 라이브 프레이밍도 지킨다."""
    cancel = threading.Event()
    engine = _PartialOnCancelEngine(
        cancel, drop_pages={2}, partial_text=page_truth if improves else None,
    )
    job, events, judged = _run_canceled_gate(tmp_path, engine, cancel, monkeypatch)

    assert job.status == "canceled"
    assert engine.single_calls == [2]
    assert judged == [], "취소된 재처리 결과를 판정했다"
    assert job.warnings == [] and job.notices == []
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert "PARTIAL-SINGLE" not in md, "취소로 잘린 단독 결과를 채택했다"
    assert client_view(events).count(PAGE_MARKER) == 4


def test_raw_page_evaluation_stops_when_canceled(tmp_path):
    from app.engine.base import JobCanceled
    from app.pipeline.fidelity import evaluate_raw_page

    path = tmp_path / "doc.pdf"
    path.write_bytes(make_texty_pdf(1))
    raw = f"<|det|>text [60, 60, 930, 900]<|/det|>{page_truth(1)}"
    with pytest.raises(JobCanceled):
        evaluate_raw_page(path, raw, 1, should_cancel=lambda: True)
    assert evaluate_raw_page(path, raw, 1, should_cancel=lambda: False).measurable


class _CountingPage:
    """MuPDF 페이지 프록시 — 무거운 분석 호출 횟수를 센다."""

    _COUNTED = ("get_image_info", "get_drawings", "get_cdrawings", "get_text")

    def __init__(self, page):
        self._page = page
        self.calls: dict[str, int] = {}

    def __getattr__(self, name):
        attr = getattr(self._page, name)
        if name not in self._COUNTED:
            return attr

        def counted(*args, **kwargs):
            self.calls[name] = self.calls.get(name, 0) + 1
            return attr(*args, **kwargs)

        return counted


def test_graphic_analysis_runs_once_per_page_not_per_figure_block(tmp_path):
    """그림 블록마다 페이지 전체의 이미지·벡터 목록을 다시 뽑으면 벡터 10^6개
    페이지 + 블록 3개에 24초·1.67GB였다 — 블록 수와 무관하게 페이지당 한 번."""
    import fitz
    import pymupdf

    from app.pipeline.fidelity import truth_text

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(fitz.Rect(50, 60, 545, 300), _PARAGRAPH, fontsize=11)
    for i in range(6):
        y = 320 + i * 80
        page.draw_rect(fitz.Rect(60, y, 540, y + 60), color=(0, 0, 0), fill=(0.9, 0.9, 0.9))
        page.insert_text((80, y + 30), f"FIGURE LABEL {i}", fontsize=9)
    path = tmp_path / "figs.pdf"
    doc.save(path)
    doc.close()

    blocks = [
        {"type": "image", "bbox": [90, int((320 + i * 80) / 842 * 999), 910,
                                    int((380 + i * 80) / 842 * 999)]}
        for i in range(6)
    ]
    opened = pymupdf.open(path)
    try:
        counting = _CountingPage(opened[0])
        masked = truth_text(pymupdf, counting, blocks)
        assert "FIGURE LABEL" not in masked and "CyberGym" in masked
        assert counting.calls.get("get_cdrawings") == 1, counting.calls
        assert counting.calls.get("get_image_info") == 1, counting.calls
        assert "get_drawings" not in counting.calls, counting.calls
    finally:
        opened.close()


def test_fidelity_analysis_stops_at_cancel_checkpoints(tmp_path):
    """청크 평가는 한 번의 호출이라 그 안에 취소 확인 지점이 없으면, 벡터가 많은
    문서에서 취소 클릭이 평가가 끝날 때까지(수 분) 무시된다."""
    import fitz

    from app.engine.base import JobCanceled

    doc = fitz.open()
    for _ in range(2):
        page = doc.new_page(width=595, height=842)
        page.insert_textbox(fitz.Rect(50, 60, 545, 300), _PARAGRAPH, fontsize=11)
        shape = page.new_shape()
        for i in range(9000):  # 벡터 과다 페이지(축소판) — 경로 9,000개
            x, y = 60 + (i % 90) * 5, 320 + (i // 90) * 4
            shape.draw_rect(fitz.Rect(x, y, x + 3, y + 2))
            shape.finish(color=(0, 0, 0), fill=(0.5, 0.5, 0.5))
        shape.commit()
    path = tmp_path / "vectors.pdf"
    doc.save(path)
    doc.close()
    figure = {"type": "image", "bbox": [90, 380, 910, 900]}

    with pytest.raises(JobCanceled):
        evaluate_layout_pages(
            path, [{"page": n, "blocks": [figure]} for n in (1, 2)],
            should_cancel=lambda: True,
        )

    # 한 페이지 안에서도 경로 순회 도중 멈춘다 — 페이지 경계 확인만 있었다면 이 페이지는
    # 확인 2번(페이지 시작·벡터 추출 전)으로 끝까지 돌았을 것이다.
    polls = []

    def cancel_on_fourth_poll() -> bool:
        polls.append(1)
        return len(polls) >= 4

    with pytest.raises(JobCanceled):
        evaluate_layout_pages(path, [{"page": 1, "blocks": [figure]}],
                              should_cancel=cancel_on_fourth_poll)
    assert len(polls) == 4

    # 취소하지 않으면 평가는 그대로 끝난다
    results = evaluate_layout_pages(
        path, [{"page": n, "blocks": [figure]} for n in (1, 2)], should_cancel=lambda: False
    )
    assert [r.page for r in results] == [1, 2]


# ── 정규화: 표기만 다른 정상 전사를 열화로 오판하지 않는다 ─────────────────


def test_dot_leaders_in_a_table_of_contents_are_not_a_loss():
    """목차의 점선 리더는 모델이 줄이거나 생략한다 — 실측 unlimited-ocr-paper.pdf
    2쪽은 빠진 bigram 596개 중 562개가 `..`이라 정상 전사가 0.465로 오탐됐다."""
    entries = [f"{i}. Section title number {i}" for i in range(1, 25)]
    truth = normalize(" ".join(f"{e} {'.' * 40} {i * 3}" for i, e in enumerate(entries, 1)))
    ocr = normalize(" ".join(f"{e} {i * 3}" for i, e in enumerate(entries, 1)))
    assert score(truth, ocr) > 0.95


def test_latex_transcription_of_glyph_math_scores_as_faithful():
    """PDF 글리프 수식과 모델 LaTeX는 같은 내용이다 — 실측 2504.19874v1.pdf 13쪽이
    0.656으로 오탐됐다(빠진 것은 `˜x`·`⟨y` 같은 글리프, LaTeX 명령이 후보를 부풀림)."""
    truth = normalize(
        "For any x ∈ Rd with ∥x∥2 = 1 the estimator satisfies E[⟨y, ˜x⟩] = ⟨y, x⟩ "
        "and Dprod ≤ √3π2 · ∥y∥2/d · 1/4b where Q−1 is the dequantizer and π, α are fixed."
    )
    ocr = normalize(
        r"For any \(x \in \mathbb{R}^{d}\) with \(\|x\|_{2} = 1\) the estimator satisfies "
        r"\(\mathbb{E}[\langle y, \tilde{x} \rangle] = \langle y, x \rangle\) and "
        r"\(D_{prod} \leq \sqrt{3}\pi^{2} \cdot \|y\|_{2}/d \cdot 1/4^{b}\) where "
        r"\(Q^{-1}\) is the dequantizer and \(\pi, \alpha\) are fixed."
    )
    assert score(truth, ocr) > 0.90, score(truth, ocr)


def test_ligatures_and_width_variants_match_after_nfkc():
    assert normalize("eﬃciently ﬁrst ＡＢＣ x²") == normalize("efficiently first ABC x2")


def test_real_losses_and_duplication_are_still_caught_after_normalization():
    truth = normalize(_PARAGRAPH * 3)
    assert score(truth, normalize(_PARAGRAPH)) < 0.70           # 3분의 2 유실
    assert score(truth, normalize(_PARAGRAPH * 6)) < 0.70       # 같은 내용 두 번 전사
    assert score(truth, "") == pytest.approx(0.0)


def test_distrusted_equation_blocks_count_on_both_sides(tmp_path):
    """수식 분류를 믿지 않으면(페이지 절반 초과) 정답에 그 줄이 남는다 — 후보에서만
    수식 내용을 빼면 같은 내용이 정답에만 있어 정상 페이지가 열화로 보인다."""
    import fitz
    import pymupdf

    from app.pipeline.fidelity import page_fidelity_blocks

    body = "The quantity alpha plus beta equals gamma for every index k " * 6
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(fitz.Rect(50, 60, 545, 760), body, fontsize=11)
    path = tmp_path / "eqpage.pdf"
    doc.save(path)
    doc.close()

    blocks = [{"type": "equation", "bbox": [0, 0, 999, 999], "content": body}]
    opened = pymupdf.open(path)
    try:
        result = page_fidelity_blocks(pymupdf, opened[0], blocks, 1)
    finally:
        opened.close()
    assert result.measurable and result.score > 0.95, result


class _TextLayerPage:
    """텍스트 레이어만 흉내 내는 페이지 — 깨진 글리프 같은 정답을 직접 주입한다."""

    def __init__(self, text: str):
        import pymupdf

        self.rect = pymupdf.Rect(0, 0, 595, 842)
        self.derotation_matrix = pymupdf.Matrix(1, 1)
        self._text = text

    def get_text(self, kind):
        assert kind == "dict"
        return {"blocks": [{"lines": [{"bbox": (50, 50, 545, 70),
                                       "spans": [{"text": self._text}]}]}]}


@pytest.mark.parametrize(
    "text",
    [
        "".join(chr(0xE000 + i % 300) for i in range(600)) + " real words " * 10,  # Type3 PUA
        "\ufffd" * 400 + " a few readable words " * 5,                         # 대체 문자
        "\x01\x02\x14\x0c" * 120 + " words " * 20,                                  # ToUnicode 없는 수식 글꼴
        "∑∫≤≥⟨⟩∥√±×÷→←" * 60 + " x y z ",                                           # 거의 기호
    ],
)
def test_untrustworthy_text_layers_are_not_judged(text):
    """정답 텍스트 레이어가 깨졌으면(PUA·U+FFFD·제어 문자·기호뿐) 판정하지 않는다 —
    정상 전사도 0점이 되어 단독 재처리를 헛되이 쓰고 거짓 경고를 남겼다."""
    import pymupdf

    from app.pipeline.fidelity import page_fidelity_blocks

    blocks = [{"type": "text", "content": "Transcribed paragraph " * 30}]
    result = page_fidelity_blocks(pymupdf, _TextLayerPage(text), blocks, 1)
    assert not result.measurable, result
    assert "신뢰 불가" in result.reason


def test_trustworthy_text_layer_is_still_judged():
    import pymupdf

    from app.pipeline.fidelity import page_fidelity_blocks

    blocks = [{"type": "text", "content": _PARAGRAPH}]
    result = page_fidelity_blocks(pymupdf, _TextLayerPage(_PARAGRAPH), blocks, 1)
    assert result.measurable and result.score > 0.95
    lost = page_fidelity_blocks(pymupdf, _TextLayerPage(_PARAGRAPH), [], 1)
    assert lost.measurable and lost.score == pytest.approx(0.0)


# ── 예산 우선순위·회로 차단·측정 한계 ─────────────────────────────────────


class PartialDroppingEngine(PageDroppingEngine):
    """multi에서 일부 페이지를 **부분** 유실(앞 keep 비율만 남김)하는 엔진.

    single_keeps_partial이면 단독 재처리도 같은 부분 전사를 낸다(지표 한계 상황)."""

    def __init__(self, partial=None, *, single_keeps_partial=False, **kw):
        super().__init__(**kw)
        self.partial = dict(partial or {})
        self.single_keeps_partial = single_keeps_partial
        self._in_single = False

    def _raw(self, page, *, degraded):
        md, raw = super()._raw(page, degraded=degraded)
        ratio = self.partial.get(page)
        if ratio is None or degraded or (self._in_single and not self.single_keeps_partial):
            return md, raw
        body = page_truth(page)[: int(len(page_truth(page)) * ratio)]
        return f"# page {page}\n\n{body}\n", f"<|det|>text [60, 60, 930, 900]<|/det|>{body}"

    def run_single(self, image_path, out_dir, sink, cancel):
        self._in_single = True
        try:
            return super().run_single(image_path, out_dir, sink, cancel)
        finally:
            self._in_single = False


def test_retry_budget_goes_to_lost_pages_then_lowest_scores(tmp_path):
    """예산이 모자랄 때 앞쪽 페이지의 경미한 열화가 뒤쪽의 통째 유실을 밀어내면 안 된다
    — 유실 페이지 먼저, 그다음 점수가 낮은 순."""
    engine = PartialDroppingEngine(partial={2: 0.6, 3: 0.4}, drop_pages={5})
    job, _events = run_job(tmp_path, engine, pages=6, pages_per_chunk=6)  # 예산 max(2, 1)=2

    assert engine.single_calls == [3, 5], engine.single_calls
    assert any("건너뛴 페이지: 2 " in w for w in job.warnings), job.warnings
    result = (job.dir / "result.md").read_text(encoding="utf-8")
    assert page_truth(5) in result and page_truth(3) in result


def test_gate_breaker_stops_partial_retries_but_keeps_recovering_lost_pages(tmp_path):
    """단독 재처리가 연달아 같은 결과를 내면(지표가 이 문서의 전사를 못 잰다) 그 문서의
    부분 열화 재처리를 멈춘다 — 통째로 유실된 페이지는 계속 복구한다."""
    engine = PartialDroppingEngine(
        partial={1: 0.5, 2: 0.5, 3: 0.5, 4: 0.5, 5: 0.5},
        single_keeps_partial=True,
        drop_pages={7},
    )
    job, _events = run_job(
        tmp_path, engine, pages=8, pages_per_chunk=2, ocr_fidelity_max_retry_ratio=1.0
    )

    assert engine.single_calls == [1, 2, 3, 7], engine.single_calls
    # 측정 한계·회로 차단은 지표의 한계라 참고다(품질 경고로 읽히지 않게)
    assert sum("측정 한계로 판단해 원래 결과 유지" in n for n in job.notices) == 3, job.notices
    assert any("재처리를 멈춥니다" in n for n in job.notices), job.notices
    assert not any("측정 한계" in w for w in job.warnings), job.warnings
    assert page_truth(7) in (job.dir / "result.md").read_text(encoding="utf-8")


def test_pages_skipped_after_the_breaker_are_named_with_their_scores(tmp_path):
    """재처리를 멈춘 뒤의 열화 페이지도 어느 쪽인지 남는다 — 측정 한계라 참고로."""
    engine = PartialDroppingEngine(
        partial=dict.fromkeys(range(1, 9), 0.5), single_keeps_partial=True,
    )
    job, _events = run_job(
        tmp_path, engine, pages=10, pages_per_chunk=4, ocr_fidelity_max_retry_ratio=1.0,
    )

    assert engine.single_calls == [1, 2, 3]
    named = [n for n in job.notices if "다시 읽지 않은 페이지" in n]
    assert len(named) == 1, job.notices
    # 번호만 이어 써야 화면이 각 번호에 그 쪽으로 가는 링크를 건다
    scores = named[0].split("페이지: 4, 5, 6, 7, 8 (차례로 ")[1].rstrip(")").split(", ")
    assert len(scores) == 5 and all(0.3 < float(value) < 0.7 for value in scores), named
    assert job.warnings == []


def test_crashed_retries_do_not_count_as_a_measurement_limit(tmp_path):
    """단독 재처리가 예외로 끝난 것은 지표를 재 본 것이 아니다 — 뒤쪽 페이지는 계속 복구한다."""
    engine = PartialDroppingEngine(
        partial=dict.fromkeys((1, 2, 3, 9, 10, 11, 12), 0.45), single_raises={1, 2, 3},
    )
    job, _events = run_job(tmp_path, engine, pages=40, pages_per_chunk=8)

    assert engine.single_calls == [1, 2, 3, 9, 10, 11, 12]
    assert job.warnings == [
        f"{n}페이지: 재처리 실패(RuntimeError) — 원래 결과 유지" for n in (1, 2, 3)
    ]
    assert not any("재처리를 멈춥니다" in n for n in job.notices), job.notices
    result = (job.dir / "result.md").read_text(encoding="utf-8")
    assert all(page_truth(n) in result for n in range(9, 13))


def test_pages_skipped_for_budget_after_crashes_are_a_warning_with_scores(tmp_path):
    engine = PartialDroppingEngine(
        partial=dict.fromkeys((1, 2, 5, 6), 0.45), single_raises={1, 2},
    )
    job, _events = run_job(tmp_path, engine, pages=8, pages_per_chunk=4)  # 예산 2쪽

    assert engine.single_calls == [1, 2]
    skipped = [w for w in job.warnings if "건너뛴 페이지" in w]
    assert len(skipped) == 1 and "건너뛴 페이지: 5, 6 (차례로 0.4" in skipped[0], job.warnings
    assert not any("다시 읽지 않은" in n for n in job.notices)


def test_pages_skipped_for_budget_at_the_measurement_limit_are_a_notice(tmp_path):
    engine = PartialDroppingEngine(
        partial={1: 0.4, 2: 0.45, 3: 0.55, 4: 0.6}, single_keeps_partial=True, drop_pages={7, 8, 9},
    )
    engine.single_also_bad = {7}
    job, _events = run_job(tmp_path, engine, pages=9, pages_per_chunk=6)  # 예산 2쪽

    assert engine.single_calls == [1, 2]
    named = [n for n in job.notices if "다시 읽지 않은 페이지: 3, 4 (차례로 0." in n]
    assert len(named) == 1, job.notices
    # 통째로 유실된 페이지는 지표의 한계가 아니다
    assert len(job.warnings) == 1, job.warnings
    assert "건너뛴 페이지: 7, 8, 9 (차례로 0.0" in job.warnings[0]


def test_skipped_pages_are_named_when_the_job_ends_early(tmp_path):
    class Fails(PartialDroppingEngine):
        def run_multi(self, image_paths, out_dir, sink, cancel):
            if self.multi_calls == 1:
                cancel.set()
                raise RuntimeError("취소 중의 실패")
            return super().run_multi(image_paths, out_dir, sink, cancel)

    engine = Fails(partial=dict.fromkeys((1, 2, 3), 0.45))
    job, _events = run_job(tmp_path, engine, pages=6, pages_per_chunk=3)

    assert job.status == "canceled"
    assert any("건너뛴 페이지: 3 (차례로 0.4" in w for w in job.warnings), job.warnings


# ── 마커 수는 맞지만 본문이 한 쪽씩 밀린 청크 ────────────────────────────────


def _distinct_text(page: int, words: int = 110) -> str:
    """쪽마다 다른 본문 — 어느 쪽의 글인지 원본과 대조할 수 있다."""
    return " ".join(f"p{page}w{i}x{(page * 37 + i * 11) % 97}" for i in range(words))


def _page_text(page: int, short=()) -> str:
    return _distinct_text(page, 18) if page in short else _distinct_text(page)


def _distinct_pdf(pages: int, short=(), scanned=()) -> bytes:
    doc = pymupdf.open()
    for number in range(1, pages + 1):
        page = doc.new_page(width=595, height=842)
        # 그림 자리의 색으로 어느 쪽의 이미지에서 잘랐는지 알 수 있다
        page.draw_rect(pymupdf.Rect(60, 650, 240, 780), fill=(min(number, 10) / 10, 0, 0), color=None)
        assert page.insert_textbox(
            pymupdf.Rect(50, 60, 545, 600), _page_text(number, short), fontsize=11
        ) >= 0
    for number in scanned:
        image = doc[number - 1].get_pixmap(dpi=100).tobytes("png")
        doc.delete_page(number - 1)
        page = doc.new_page(number - 1, width=595, height=842)
        page.insert_image(page.rect, stream=image)
    data = doc.tobytes()
    doc.close()
    return data


class ShiftingEngine(PageDroppingEngine):
    """첫 청크에서 2쪽을 건너뛰고 7쪽을 둘로 나눈다(order로 바꿀 수 있다: 쪽 또는 쪽의
    (시작, 끝) 비율 조각을 모델이 낸 순서대로). figure=True면 쪽마다 그림이 하나 있다.

    short의 쪽은 본문이 짧다(점수를 매기기에는 모자란 글자 수). keep의 쪽은 앞부분만 남고,
    shift를 따로 켜지 않으면 밀리지 않는다."""

    def __init__(self, *, figure=False, keep=None, short=(), shift=None, order=None, **kwargs):
        super().__init__(**kwargs)
        self.order = order or [1, 3, 4, 5, 6, (7, 0, 0.5), (7, 0.5, 1), 8]
        self.figure, self.keep, self.short = figure, keep, short
        self.shift = keep is None if shift is None else shift

    def _emit(self, out_dir, body, name, box=(100, 770, 403, 926)):
        raw = f"<|det|>text [60, 60, 930, 700]<|/det|>{body}"
        if not self.figure:
            return body, raw
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (40, 40), "blue").save(out_dir / "images" / name)
        return (
            f"{body}\n\n![](images/{name})", raw + f"\n<|det|>image {list(box)}<|/det|>",
        )

    def run_multi(self, image_paths, out_dir, sink, cancel):
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        texts = [_page_text(self._page_of(p), self.short) for p in image_paths]
        if self.keep is not None:
            texts = [t[: int(len(t) * self.keep.get(n, 1.0))] for n, t in enumerate(texts, 1)]
        if self.shift and self._page_of(image_paths[0]) == 1:
            whole, texts = texts, []
            for item in self.order:
                page, start, end = item if isinstance(item, tuple) else (item, 0, 1)
                text = whole[page - 1]
                texts.append(text[int(len(text) * start):int(len(text) * end)])
        parts = [
            self._emit(out_dir, text, f"page_{k}_0.jpg") for k, text in enumerate(texts)
        ]
        for _md, raw in parts:
            sink.on_text(PAGE_MARKER + "\n" + raw)
        self._write_raw_pages(out_dir, [raw for _md, raw in parts])
        return PAGE_MARKER + "\n" + f"\n{PAGE_MARKER}\n".join(md for md, _raw in parts)

    def run_single(self, image_path, out_dir, sink, cancel):
        page = self._page_of(image_path)
        self.single_calls.append(page)
        if page in self.single_raises:
            raise RuntimeError("모의 단독 재처리 실패")
        out_dir.mkdir(parents=True, exist_ok=True)
        md, raw = self._emit(out_dir, _page_text(page, self.short), "0.jpg")
        self._write_raw_pages(out_dir, [raw])
        sink.on_text(raw)
        return md


def _shifted(tmp_path, engine, pages, scanned=()):
    job, events = run_job(
        tmp_path, engine, pages=pages, pages_per_chunk=8,
        pdf=_distinct_pdf(pages, engine.short, scanned),
    )
    layout = json.loads((job.dir / "layout.json").read_text(encoding="utf-8"))
    held = [
        "".join(b["content"] for b in entry["blocks"] if b["type"] == "text").replace(" ", "")
        for entry in layout
    ]
    assert [entry["page"] for entry in layout] == list(range(1, pages + 1))
    return job, events, held


@pytest.mark.parametrize("pages", [8, 16])
def test_shifted_pages_go_back_to_their_place_without_rereading_them(tmp_path, pages):
    engine = ShiftingEngine()
    job, events, held = _shifted(tmp_path, engine, pages)

    assert held == [_distinct_text(n).replace(" ", "") for n in range(1, pages + 1)]
    assert engine.single_calls == [2]  # 모델이 건너뛴 쪽만 다시 읽는다
    assert job.warnings == []
    assert "2–7페이지: 본문이 이웃 쪽의 자리에" in job.notices[0], job.notices
    markdown = (job.dir / "result.md").read_text(encoding="utf-8").split("\n\n---\n\n")
    segments = client_view(events).split(PAGE_MARKER)[1:]
    assert len(markdown) == len(segments) == pages
    for number, (body, live) in enumerate(zip(markdown, segments), 1):
        words = _distinct_text(number).split()
        assert words[0] in body and words[-1] in body, number
        assert words[0] in live and words[-1] in live, number


def test_shifted_titles_keep_their_level(tmp_path):
    class Titles(ShiftingEngine):
        def _emit(self, *args, **kwargs):
            body, raw = super()._emit(*args, **kwargs)
            return body, raw + "\n<|det|>title [60, 720, 930, 740]<|/det|>Same title"

        def _write_raw_pages(self, out_dir, raw_pages):
            super()._write_raw_pages(out_dir, raw_pages)
            levels = [[k % 6 + 1] for k in range(len(raw_pages))]
            (out_dir / "title_levels.json").write_text(json.dumps(levels), encoding="utf-8")

    job, _events, _held = _shifted(tmp_path, Titles(), 8)

    layout = json.loads((job.dir / "layout.json").read_text(encoding="utf-8"))
    assert [
        [b["level"] for b in entry["blocks"] if b["type"] == "title"] for entry in layout
    ] == [[1], [1], [2], [3], [4], [5], [6, 1], [2]]


@pytest.mark.parametrize("short", [{2}, {4}, {2, 4, 6}])
def test_short_pages_inside_a_shift_move_along(tmp_path, short):
    """글자가 적어 점수가 없는 쪽도 함께 밀렸다 — 비게 된 짧은 쪽은 이미지로 보고 다시 읽는다."""
    engine = ShiftingEngine(short=short)
    job, events, held = _shifted(tmp_path, engine, 8)

    assert held == [_page_text(n, short).replace(" ", "") for n in range(1, 9)]
    assert engine.single_calls == [2]
    assert job.warnings == []
    assert len(client_view(events).split(PAGE_MARKER)) == 9


@pytest.mark.parametrize("short", [set(), {1}])
def test_a_scan_inside_a_shift_is_not_glued_to_a_neighbour(tmp_path, short):
    """글자 레이어가 없는 쪽의 본문은 어디 것인지 알 수 없다 — 옆 쪽에 덧붙이느니 옮기지 않는다."""
    engine = ShiftingEngine(short=short)
    job, _events, held = _shifted(tmp_path, engine, 8, scanned=[3])

    assert held[0] == _page_text(1, short).replace(" ", "")
    assert not any("제자리로 옮겼습니다" in n for n in job.notices), job.notices


@pytest.mark.parametrize("short, keep", [
    (set(), None),
    ({8}, None),
    # 앞쪽이 글자를 잃었으면 남의 글을 붙여도 점수가 우연히 조금 오른다
    ({8}, {7: 0.8}),
])
def test_a_scan_after_the_split_page_keeps_its_text(tmp_path, short, keep):
    """둘로 나뉜 쪽 바로 뒤의 스캔은 이미 제자리다 — 앞쪽에 덧붙이고 비우지 않는다."""
    engine = ShiftingEngine(short=short, keep=keep, shift=True)
    job, _events, held = _shifted(tmp_path, engine, 8, scanned=[8])

    seventh = _page_text(7)[: int(len(_page_text(7)) * (keep or {}).get(7, 1.0))]
    assert held[6] == seventh.replace(" ", "")
    assert held[7] == _page_text(8, short).replace(" ", "")
    assert engine.single_calls == [2]
    assert job.warnings == []
    assert "2–7페이지: 본문이 이웃 쪽의 자리에" in job.notices[0], job.notices


def test_a_part_on_the_place_of_a_scan_still_moves_to_its_page(tmp_path):
    """건너뛴 스캔의 자리에 앞쪽의 조각이 있으면, 다음 스캔의 본문이 함께 묶여도 제자리로 간다."""
    parts = [(5, 0, 0.4), (5, 0.4, 0.7), (5, 0.7, 1)]
    engine = ShiftingEngine(order=[1, 3, 4, *parts, 7, 8])
    job, _events, held = _shifted(tmp_path, engine, 8, scanned=[6, 7])

    assert held == [_page_text(n).replace(" ", "") for n in range(1, 9)]
    assert engine.single_calls == [2, 6]  # 모델이 건너뛴 쪽만 다시 읽는다
    assert job.warnings == []
    assert "2–6페이지: 본문이 이웃 쪽의 자리에" in job.notices[0], job.notices


def test_a_stray_part_does_not_push_a_short_page_out_of_its_place(tmp_path):
    """짧은 쪽의 본문이 제자리로 가는 길이면, 그 자리에 있던 남의 조각이 자리를 지키지 않는다."""
    engine = ShiftingEngine(short={6}, order=[1, 2, 3, 4, (5, 0, 0.65), (8, 0, 0.5), 6, 7])
    job, _events, held = _shifted(tmp_path, engine, 8)

    assert held[5:] == [_page_text(n, {6}).replace(" ", "") for n in (6, 7, 8)]
    assert engine.single_calls == [8]
    assert "5–8페이지: 본문이 이웃 쪽의 자리에" in job.notices[0], job.notices


def test_one_scored_page_does_not_move_a_chunk(tmp_path):
    """점수로 확인된 쪽이 하나뿐이면 점수가 없는 이웃 쪽들까지 따라 옮기지 않는다."""
    short = {2, 3, 4, 5, 6}
    engine = ShiftingEngine(short=short, keep={8: 0.4}, shift=True)
    job, _events, held = _shifted(tmp_path, engine, 8)

    assert engine.single_calls == [7, 8]  # 점수가 낮은 두 쪽 — 옮겨서 나아지는 쪽은 7쪽뿐이다
    assert held[1:5] == [_page_text(n, short).replace(" ", "") for n in range(3, 7)]
    assert not any("제자리로 옮겼습니다" in n for n in job.notices), job.notices


@pytest.mark.parametrize("short", [set(), {2, 4, 6}])
def test_a_failed_move_loses_no_text(tmp_path, monkeypatch, short):
    """한 쪽을 옮기다 실패해도 나머지는 마저 옮기고, 못 옮긴 쪽은 다시 읽는다."""
    import app.pipeline.runner as runner_mod

    real = runner_mod.IncrementalMerger.replace_page
    calls = []

    def flaky(self, page_number, chunk):
        calls.append(page_number)
        if len(calls) == 3:
            raise PermissionError(13, "Permission denied")
        return real(self, page_number, chunk)

    monkeypatch.setattr(runner_mod.IncrementalMerger, "replace_page", flaky)
    engine = ShiftingEngine(short=short)
    job, events, held = _shifted(tmp_path, engine, 8)

    assert held == [_page_text(n, short).replace(" ", "") for n in range(1, 9)]
    assert engine.single_calls == [2, 4]
    assert len(job.warnings) == 1 and job.warnings[0].startswith("4페이지: "), job.warnings
    assert "제자리로 옮기지 못했습니다" in job.warnings[0]
    assert "2–3페이지, 5–7페이지: 본문이 이웃 쪽의 자리에" in job.notices[0], job.notices
    assert len(client_view(events).split(PAGE_MARKER)) == 9


def test_figures_of_shifted_pages_are_cut_from_the_right_page(tmp_path):
    job, _events, _held = _shifted(tmp_path, ShiftingEngine(figure=True), 8)

    markdown = (job.dir / "result.md").read_text(encoding="utf-8").split("\n\n---\n\n")
    layout = json.loads((job.dir / "layout.json").read_text(encoding="utf-8"))
    boxes = json.loads((job.dir / "images" / "boxes.json").read_text(encoding="utf-8"))
    for number in range(3, 7):
        name = f"p{number:04d}_0.jpg"
        assert markdown[number - 1].count("![](") == 1 and f"images/{name}" in markdown[number - 1]
        assert [b["image"] for b in layout[number - 1]["blocks"] if "image" in b] == [name]
        with Image.open(job.dir / "images" / name) as crop:
            red, _green, blue = crop.convert("RGB").getpixel((crop.width // 2, crop.height // 2))
        assert abs(red - 25.5 * number) < 12 and blue < 20, (number, red, blue)
    # 둘로 나뉜 쪽은 양쪽 절반의 그림을 모두 갖는다
    assert "p0007_0.jpg" in markdown[6] and "p0007_1.jpg" in markdown[6]
    # 가짜 엔진은 상자 파일을 쓰지 않는다 — 다시 자른 그림의 상자만 있다
    assert set(boxes) == {f"p{n:04d}_0.jpg" for n in range(3, 8)} | {"p0007_1.jpg"}
    assert len(list((job.dir / "images").glob("*.jpg"))) == 9
    assert job.warnings == []


def test_a_skipped_page_that_cannot_be_reread_is_reported(tmp_path):
    engine = ShiftingEngine(single_raises={2})
    job, _events, held = _shifted(tmp_path, engine, 8)

    assert held[1] == "" and held[2] == _distinct_text(3).replace(" ", "")
    assert job.warnings[0] == "2페이지: 재처리 실패(RuntimeError) — 원래 결과 유지"
    assert any(w.startswith("2페이지에 내용이 있지만") for w in job.warnings[1:]), job.warnings


def test_pages_that_lost_text_in_place_are_not_moved(tmp_path):
    engine = ShiftingEngine(keep={2: 0.4, 3: 0.0, 5: 0.5, 6: 0.05})
    job, _events, _held = _shifted(tmp_path, engine, 8)

    assert engine.single_calls == [3, 6]  # 예산 2쪽은 통째로 잃은 쪽에 쓴다
    assert not any("제자리로 옮겼습니다" in n for n in job.notices), job.notices


def test_lost_pages_of_a_repeating_form_are_not_filled_from_their_neighbours(tmp_path):
    """쪽마다 거의 같은 글이면 어느 자리에도 맞는다 — 옮겨도 나아지지 않으면 옮기지 않는다."""
    engine = PageDroppingEngine(drop_pages={1, 2})
    job, _events = run_job(tmp_path, engine, pages=5, pages_per_chunk=5)

    assert engine.single_calls == [1, 2]
    assert not any("제자리로 옮겼습니다" in n for n in job.notices), job.notices
    result = (job.dir / "result.md").read_text(encoding="utf-8")
    assert all(page_truth(n) in result for n in range(1, 6))


def test_unreadable_coordinates_do_not_stop_the_rereads(tmp_path, monkeypatch):
    """한 쪽의 좌표를 해석하지 못해도 그 쪽을 포함해 다시 읽을 쪽은 모두 다시 읽는다."""
    import app.pipeline.runner as runner_mod

    real = runner_mod.parse_page_blocks

    def flaky(raw):
        if "p2w0x" in raw:
            raise ValueError("기형 grounding")
        return real(raw)

    monkeypatch.setattr(runner_mod, "parse_page_blocks", flaky)
    job, events, held = _shifted(tmp_path, ShiftingEngine(keep={2: 0.4, 5: 0.4}), 8)

    assert held == [_distinct_text(n).replace(" ", "") for n in range(1, 9)]
    assert job.warnings == []
    assert len(client_view(events).split(PAGE_MARKER)) == 9


# ── 페이지 표시가 어긋나 이웃 쪽에 붙은 본문 ──────────────────────────────


def _lines(page: int, count: int = 14) -> list[str]:
    words = _distinct_text(page, count * 8).split()
    return [f"Part {page} heading"] + [" ".join(words[i * 8:i * 8 + 8]) for i in range(count)]


class MisplacedMarkerEngine(PageDroppingEngine):
    """쪽의 줄마다 블록 하나를 내고, chunk[쪽]이 있으면 청크에서는 그 줄들을 그 쪽에 낸다.

    어긋나게 낸 줄의 좌표는 실제 모델처럼 그 줄이 인쇄된 쪽의 것이다. fixed는 어느 쪽에서나 같은
    자리에 인쇄되는 줄의 좌표."""

    def __init__(
        self, pages: dict[int, list[str]], chunk: dict[int, list[str]],
        fixed: dict[str, list[int]] | None = None,
    ):
        super().__init__()
        self.pages, self.chunk, self.fixed = pages, chunk, fixed or {}

    def _blocks(self, page: int, lines: list[str]) -> str:
        out = []
        for line in lines:
            home = self.pages[page] if line in self.pages[page] else next(
                (known for known in self.pages.values() if line in known), lines,
            )
            y = 40 + 40 * home.index(line)
            box = self.fixed.get(line, [60, y, 930, y + 30])
            label = "title<LEVEL1>" if line.startswith("Part ") else "text"
            out.append(f"<BLOCK>{label}{box}<FORK>{line}")
        return "\n".join(out)

    @staticmethod
    def _stream(sink, raw: str) -> None:
        stream = BlockStream(sink)
        stream.on_text(raw)
        stream.end()

    def run_multi(self, image_paths, out_dir, sink, cancel):
        raw = "".join(
            PAGE_MARKER + "\n" + self._blocks(page, self.chunk.get(page, self.pages[page]))
            for page in map(self._page_of, image_paths)
        )
        self._stream(sink, raw)
        images = [Image.open(path).convert("RGB") for path in image_paths]
        return save_results_multi(raw, images, str(out_dir))

    def run_single(self, image_path, out_dir, sink, cancel):
        page = self._page_of(image_path)
        self.single_calls.append(page)
        raw = self._blocks(page, self.pages[page])
        self._stream(sink, raw)
        return save_results_single(raw, Image.open(image_path).convert("RGB"), str(out_dir))


def _misplaced(tmp_path, chunk, *, pages=None, printed=None, scanned=(), fixed=None):
    """printed는 원본 PDF에 글자로 있는 줄(기본: 쪽의 줄 전부) → (잡, 엔진, 쪽마다의 줄)."""
    pages = {n: _lines(n) for n in range(1, 5)} | (pages or {})
    doc = pymupdf.open()
    for number, lines in pages.items():
        page = doc.new_page(width=595, height=842)
        for i, line in enumerate((printed or {}).get(number, lines)):
            page.insert_text((50, 60 + 34 * i), line, fontsize=10)
        if number in scanned:
            image = page.get_pixmap(dpi=100).tobytes("png")
            doc.delete_page(number - 1)
            doc.new_page(number - 1, width=595, height=842).insert_image(
                pymupdf.Rect(0, 0, 595, 842), stream=image,
            )
    data = doc.tobytes()
    doc.close()
    engine = MisplacedMarkerEngine(pages, chunk, fixed)
    job, events = run_job(tmp_path, engine, pdf=data)
    layout = json.loads((job.dir / "layout.json").read_text(encoding="utf-8"))
    held = [[b["content"] for b in entry["blocks"]] for entry in layout]
    markdown = (job.dir / "result.md").read_text(encoding="utf-8").split("\n\n---\n\n")
    live = client_view(events).split(PAGE_MARKER)[1:]
    marks = re.compile(r"^# |<\|ref\|>.*?<\|/det\|>|<\|det\|>.*?<\|/det\|>", re.MULTILINE)
    for shown in (markdown, live):  # 본문·라이브가 좌표와 같은 결과를 보인다
        assert [
            [line for line in marks.sub("", text).splitlines() if line.strip()] for text in shown
        ] == held
    return job, engine, held


def test_lines_left_on_the_page_before_are_removed(tmp_path):
    """3쪽의 표시가 일곱 줄 늦으면 그 줄들은 2쪽 끝에 붙는다 — 3쪽을 다시 읽으면 두 번 나왔다."""
    late = {2: _lines(2) + _lines(3)[:7], 3: _lines(3)[7:]}
    job, engine, held = _misplaced(tmp_path, late)

    assert engine.single_calls == [3]
    assert held == [_lines(n) for n in range(1, 5)]
    assert job.warnings == []
    assert any(n.startswith("2페이지: 끝에 붙어 있던 3페이지의 본문을") for n in job.notices)


def test_lines_left_on_the_page_after_are_removed(tmp_path):
    early = {2: _lines(2)[:-7], 3: _lines(2)[-7:] + _lines(3)}
    job, engine, held = _misplaced(tmp_path, early)

    assert engine.single_calls == [2]
    assert held == [_lines(n) for n in range(1, 5)]
    assert job.warnings == []
    assert any(n.startswith("3페이지: 처음에 붙어 있던 2페이지의 본문을") for n in job.notices)


def test_lines_read_differently_stay_and_are_reported(tmp_path):
    """이웃 쪽의 글로 보여도 다시 읽은 쪽과 글자가 다르면 지우지 않는다."""
    stray = _lines(3)[:7]
    stray[4] = stray[4].replace("p3w", "p8w", 1)
    late = {2: _lines(2) + stray, 3: _lines(3)[7:]}
    job, _engine, held = _misplaced(tmp_path, late)

    assert held == [_lines(1), late[2], _lines(3), _lines(4)]
    assert [w for w in job.warnings if "겹쳐" in w] == [
        "2페이지: 끝부분에 3페이지의 본문이 겹쳐 있는 것 같습니다 — 확실하지 않아 지우지 "
        "않았으니 원본을 확인하세요"
    ]


@pytest.mark.parametrize("words", [8, 1])
def test_lines_next_to_a_scan_stay_and_are_reported(tmp_path, words):
    """원본 글자가 없는 쪽에서는 그 쪽의 글이 아니라고 말할 수 없다."""
    third = _lines(3)
    third[1:7] = [" ".join(line.split()[:words]) for line in third[1:7]]
    third[0] = "Part 3"
    late = {2: _lines(2) + third[:7], 3: third[7:12]}
    job, _engine, held = _misplaced(tmp_path, late, pages={3: third}, scanned={2})

    assert held == [_lines(1), late[2], third, _lines(4)]
    assert any(w.startswith("2페이지: 끝부분에 3페이지의 본문이") for w in job.warnings)


@pytest.mark.parametrize("in_text_layer", [True, False])
def test_text_that_both_pages_have_stays(tmp_path, in_text_layer):
    """두 쪽에 모두 인쇄된 글은 겹친 것이 아니다 — 꼬리말이 글자가 아니라 그림으로 있어도."""
    footer = "Copyright of the evaluation consortium, all rights reserved"
    opening = "The following table repeats the settings of the evaluation run"
    pages = {
        2: _lines(2) + [opening, footer],
        3: [opening, *_lines(3), footer] if in_text_layer else [*_lines(3), footer],
    }
    printed = None if in_text_layer else {n: lines[:-1] for n, lines in pages.items()}
    if in_text_layer:
        pages[2] = _lines(2) + [opening]
    lost = {3: pages[3][:5]}
    job, engine, held = _misplaced(tmp_path, lost, pages=pages, printed=printed)

    assert engine.single_calls == [3]
    assert held == [_lines(1), pages[2], pages[3], _lines(4)]
    assert not any("겹쳐" in w for w in job.warnings), job.warnings
    assert not any("붙어 있던" in n for n in job.notices), job.notices


@pytest.mark.parametrize("reread", [2, 3])
def test_a_line_printed_as_an_image_is_not_taken_for_the_neighbours(tmp_path, reread):
    """2쪽의 끝과 3쪽의 처음에 같은 줄이 그림으로 인쇄돼 있다 — 원본 글자만으로는 남의 글로 보인다."""
    line = "Results of the evaluation run, continued on the next sheet"
    pages = {2: [*_lines(2), line], 3: [line, *_lines(3)]}
    lost = {2: pages[2][8:]} if reread == 2 else {3: pages[3][:6]}
    job, engine, held = _misplaced(
        tmp_path, lost, pages=pages, printed={2: _lines(2), 3: _lines(3)},
    )

    assert engine.single_calls == [reread]
    assert held == [_lines(1), pages[2], pages[3], _lines(4)]
    assert len([w for w in job.warnings if "겹쳐 있는 것 같습니다" in w]) == 1, job.warnings


_RUNNING = "Annual report of the evaluation consortium, internal use only"


@pytest.mark.parametrize("place, box, sheet", [
    ("footer", [60, 912, 900, 940], [_RUNNING]),
    ("footer", [60, 912, 900, 940], [_RUNNING, "Sheet 3"]),
    ("footer", [60, 622, 900, 650], [_RUNNING, *_lines(9)[1:4]]),  # 마지막 줄의 상자와 조금 겹친다
    ("header", [60, 10, 900, 36], [_RUNNING]),
    ("header", [60, 10, 900, 36], ["Sheet 3", _RUNNING]),
    ("footer", [60, 300, 900, 330], [_RUNNING]),  # 본문 위에 찍힌 줄
    ("footer", [60, 300, 900, 330], [_RUNNING, *_lines(9)[1:4]]),
])
def test_a_running_line_that_is_printed_as_an_image_stays(tmp_path, place, box, sheet):
    """같은 자리에 그림으로 인쇄돼 원본 글자에는 없는 머리말·꼬리말 — 사이의 스캔 쪽에는 그 줄 말고
    글이 거의 없어도, 이웃 쪽의 줄을 그 쪽에서 넘어온 것으로 보지 않는다."""
    pages = {3: sheet} | {
        n: [*_lines(n), _RUNNING] if place == "footer" else [_RUNNING, *_lines(n)] for n in (2, 4)
    }
    printed = {n: _lines(n) for n in (2, 4)}
    job, engine, held = _misplaced(
        tmp_path, {3: []}, pages=pages, printed=printed, scanned={3}, fixed={_RUNNING: box},
    )

    assert engine.single_calls == [3]
    assert held == [_lines(1), pages[2], pages[3], pages[4]]
    assert not any("지웠습니다" in n for n in job.notices), job.notices
    assert [w for w in job.warnings if "겹쳐 있는 것 같습니다" in w]


@pytest.mark.parametrize("reread", [2, 3])
def test_a_line_that_both_pages_print_at_one_place_stays(tmp_path, reread):
    box = [60, 900, 930, 930]
    pages = {2: [*_lines(2), _RUNNING], 3: [_RUNNING, *_lines(3)]}
    lost = {2: pages[2][8:]} if reread == 2 else {3: pages[3][:6]}
    job, engine, held = _misplaced(
        tmp_path, lost, pages=pages, printed={2: _lines(2), 3: _lines(3)}, fixed={_RUNNING: box},
    )

    assert engine.single_calls == [reread]
    assert held == [_lines(1), pages[2], pages[3], _lines(4)]
    assert not any("지웠습니다" in n for n in job.notices), job.notices
    assert len([w for w in job.warnings if "겹쳐 있는 것 같습니다" in w]) == 1, job.warnings
