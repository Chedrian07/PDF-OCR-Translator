"""글자 뒤에 깔린 벡터 도형(페이지 배경·콜아웃·상자·표 머리행)과 원문 글자색.

도형은 글자보다 **먼저** 그려졌고 그 블록의 원문을 담을 때만 그 블록의 배경이다. 번역문은
제 상자 안에 원문 색으로 놓이고, 상자 밖 블록에는 여전히 장애물이다.
"""
from __future__ import annotations

import json
import math

import pytest

import pymupdf as fitz

from app.pipeline.pdf_export import build_translated_pdf
from app.pipeline.pdf_export.fitting import _plan_rich_prefix
from app.pipeline.pdf_export.fonts import _resolve_font

EN = (
    "Machine learning systems require careful evaluation before deployment in production. "
    "We measure both accuracy and latency on several held out data sets."
)
KO = (
    "기계 학습 시스템은 운영 환경에 배포하기 전에 신중한 평가가 필요하다. "
    "우리는 여러 별도 데이터 집합에서 정확도와 지연 시간을 모두 측정한다."
)
NAVY = (0.05, 0.1, 0.3)
WHITE = 0xFFFFFF


@pytest.fixture(autouse=True)
def _korean_font():
    if _resolve_font("")[0] is None:
        pytest.skip("한글 폰트 파일 없음")


def _build(tmp_path, doc, blocks):
    """blocks: (type, 화면 사각형, 원문, 번역) → (결과, 내보낸 문서)."""
    page = doc[0]
    width, height = page.rect.width, page.rect.height

    def layout(index):
        return [{"page": 1, "width": width, "height": height, "blocks": [
            {
                "type": block[0],
                "bbox": [
                    block[1][0] / width * 999, block[1][1] / height * 999,
                    block[1][2] / width * 999, block[1][3] / height * 999,
                ],
                "content": block[index],
            }
            for block in blocks
        ]}]

    doc.save(tmp_path / "source.pdf")
    (tmp_path / "layout.json").write_text(json.dumps(layout(2)), encoding="utf-8")
    (tmp_path / "layout.ko.json").write_text(json.dumps(layout(3)), encoding="utf-8")
    result = build_translated_pdf(tmp_path, "ko")
    return result, fitz.open(result.path)


def _korean_spans(page) -> list[dict]:
    return [
        span
        for block in page.get_text("dict")["blocks"]
        for line in block.get("lines", ())
        for span in line["spans"]
        if any("가" <= char <= "힣" for char in span["text"])
    ]


def _ink(span) -> fitz.Rect:
    """글꼴 상자가 아니라 한글이 실제로 칠해지는 높이(약 0.88em/-0.12em)."""
    x0, _y0, x1, _y1 = span["bbox"]
    baseline, size = span["origin"][1], span["size"]
    return fitz.Rect(x0, baseline - size * 0.88, x1, baseline + size * 0.12)


def _assert_inside(box, spans) -> None:
    grown = fitz.Rect(box) + (-0.1, -0.1, 0.1, 0.1)
    assert spans
    assert all(_ink(span) in grown for span in spans), (box, [_ink(span) for span in spans])


def _slide(background, color):
    doc = fitz.open()
    page = doc.new_page(width=960, height=540)
    page.draw_rect(page.rect, fill=background, color=None)
    page.insert_text((60, 80), "Evaluation of learning systems", fontsize=32, color=color)
    page.insert_textbox((60, 140, 900, 260), EN, fontsize=20, color=color)
    page.insert_textbox((60, 300, 900, 420), EN, fontsize=20, color=color)
    return doc, [
        ("title", (60, 48, 520, 90), "Evaluation of learning systems", "학습 시스템의 평가"),
        ("text", (60, 142, 890, 196), EN, KO),
        ("text", (60, 302, 890, 356), EN, KO),
    ]


@pytest.mark.parametrize("background, color, expected", [
    (NAVY, (1, 1, 1), WHITE),
    ((1, 0.97, 0.85), (0, 0, 0), 0),
    ((0.9, 0.95, 1), (0, 0, 0.5), 0x000080),
])
def test_full_page_fill_is_background_and_text_keeps_its_colour(
    tmp_path, background, color, expected,
):
    doc, blocks = _slide(background, color)
    result, exported = _build(tmp_path, doc, blocks)

    assert (result.replaced, result.kept, result.warnings) == (3, 0, [])
    page = exported[0]
    assert "Machine" not in page.get_text()
    spans = _korean_spans(page)
    assert {span["color"] for span in spans} == {expected}
    # 문단은 제자리에 있다 — 배경이 밀어내지 않았다
    for top in (48, 142, 302):
        assert any(top - 5 <= span["bbox"][1] <= top + 12 for span in spans), top


@pytest.mark.parametrize("paint, color, expected", [
    ({"fill": (0.8, 0.9, 1), "color": None}, (0, 0, 0), 0),
    ({"fill": (0.05, 0.15, 0.4), "color": None}, (1, 1, 1), WHITE),
    ({"fill": (1, 1, 1), "color": None}, (0, 0, 0), 0),
    ({"fill": (0.95, 0.95, 0.95), "color": None}, (0, 0, 0), 0),
    ({"color": (0, 0, 0), "width": 1}, (0, 0, 0), 0),
    ({"color": (0, 0, 0), "width": 1, "radius": 0.15}, (0, 0, 0), 0),
])
def test_callout_text_stays_in_its_box(tmp_path, paint, color, expected):
    """485×55pt 상자 — 예전에는 번역문이 상자 아래(다음 문단 앞)로 밀려나 빈 상자만 남았다."""
    box = fitz.Rect(55, 100, 540, 155)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox((60, 50, 535, 90), EN, fontsize=11)
    page.draw_rect(box, **paint)
    page.insert_textbox((60, 110, 535, 150), EN, fontsize=11, color=color)
    page.insert_textbox((60, 170, 535, 210), EN, fontsize=11)
    result, exported = _build(tmp_path, doc, [
        ("text", (60, 50, 535, 80), EN, KO),
        ("text", (60, 110, 535, 140), EN, KO),
        ("text", (60, 170, 535, 200), EN, KO),
    ])

    assert (result.replaced, result.kept, result.warnings) == (3, 0, [])
    spans = _korean_spans(exported[0])
    inside = [span for span in spans if _ink(span).intersects(box)]
    _assert_inside(box, inside)
    assert min(span["bbox"][1] for span in inside) < 115
    assert {span["color"] for span in inside} == {expected}
    assert {span["color"] for span in spans if span not in inside} == {0}
    assert any(span["bbox"][3] < 100 for span in spans)
    assert any(span["bbox"][1] > 155 for span in spans)


def _rounded(page, box, radius, steps, **paint):
    """브라우저가 인쇄하는 둥근 상자 — 모서리마다 베지어 `steps`개."""
    def arc(center, start):
        points = [
            fitz.Point(
                center.x + radius * math.cos(math.radians(start + 90 * step / steps)),
                center.y + radius * math.sin(math.radians(start + 90 * step / steps)),
            )
            for step in range(steps + 1)
        ]
        handle = 4 / 3 * math.tan(math.radians(90 / steps) / 4)
        for first, last in zip(points, points[1:]):
            out, back = first - center, last - center
            yield (
                first, first + fitz.Point(-out.y, out.x) * handle,
                last - fitz.Point(-back.y, back.x) * handle, last,
            )

    box = fitz.Rect(box)
    inner = box + (radius, radius, -radius, -radius)
    shape = page.new_shape()
    at = fitz.Point(inner.x0, box.y0)
    for center, start in ((inner.tr, -90), (inner.br, 0), (inner.bl, 90), (inner.tl, 180)):
        for curve in arc(center, start):
            if abs(curve[0] - at) > 0.01:
                shape.draw_line(at, curve[0])
            shape.draw_bezier(*curve)
            at = curve[-1]
    shape.finish(closePath=False, **paint)
    shape.commit()


@pytest.mark.parametrize("radius, steps", [(6, 2), (12, 2), (27.5, 4)])
def test_stroked_box_with_rounded_corners_keeps_its_text(tmp_path, radius, steps):
    """모서리를 여러 베지어로 나눈 테두리(브라우저 인쇄본) — 알약 모양까지 상자다."""
    box = fitz.Rect(55, 100, 540, 155)
    doc = fitz.open()
    page = doc.new_page()
    _rounded(page, box, radius, steps, color=(0, 0, 0), width=0.75)
    page.insert_textbox((80, 110, 515, 153), EN, fontsize=11)
    result, exported = _build(tmp_path, doc, [("text", (80, 110, 515, 140), EN, KO)])

    assert (result.replaced, result.kept, result.warnings) == (1, 0, [])
    _assert_inside(box, _korean_spans(exported[0]))


def test_long_translation_shrinks_instead_of_leaving_its_box(tmp_path):
    """상자 아래가 비어 있어도 테두리를 넘어 자라지 않는다 — 글자를 줄여 안에 놓는다."""
    box = fitz.Rect(55, 100, 540, 150)
    doc = fitz.open()
    page = doc.new_page()
    page.draw_rect(box, fill=NAVY, color=None)
    page.insert_textbox((60, 108, 535, 148), EN, fontsize=11, color=(1, 1, 1))
    result, exported = _build(
        tmp_path, doc, [("text", (60, 108, 535, 140), EN, KO + " " + KO)],
    )

    assert (result.replaced, result.kept) == (1, 0)
    spans = _korean_spans(exported[0])
    _assert_inside(box, spans)
    assert {span["color"] for span in spans} == {WHITE}


@pytest.mark.parametrize("rotation", [90, 270])
def test_box_holds_its_text_on_rotated_pages(tmp_path, rotation):
    doc = fitz.open()
    page = doc.new_page(width=842, height=595)
    page.set_rotation(rotation)
    shown_box = fitz.Rect(55, 100, 540, 155)
    shown_text = fitz.Rect(60, 108, 535, 150)
    back = page.derotation_matrix
    page.draw_rect((shown_box * back).normalize(), fill=NAVY, color=None)
    page.insert_textbox(
        (shown_text * back).normalize(), EN, fontsize=11, color=(1, 1, 1), rotate=rotation,
    )
    result, exported = _build(
        tmp_path, doc, [("text", (60, 108, 535, 140), EN, KO)],
    )

    assert (result.replaced, result.kept, result.warnings) == (1, 0, [])
    page = exported[0]
    spans = _korean_spans(page)
    assert spans and {span["color"] for span in spans} == {WHITE}
    grown = shown_box + (-1, -1, 1, 1)
    for span in spans:
        shown = (fitz.Rect(span["bbox"]) * page.rotation_matrix).normalize()
        assert shown in grown, (shown, shown_box)


def test_box_is_still_an_obstacle_for_the_block_above_it(tmp_path):
    """상자 밖 문단의 긴 번역은 상자 위로 자라지 않는다."""
    box = fitz.Rect(55, 100, 540, 150)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox((60, 60, 535, 98), EN, fontsize=11)
    page.draw_rect(box, fill=(0.8, 0.9, 1), color=None)
    page.insert_textbox((60, 108, 535, 148), EN, fontsize=11)
    result, exported = _build(tmp_path, doc, [
        ("text", (60, 60, 535, 90), EN, KO + " " + KO),
        ("text", (60, 108, 535, 140), EN, "짧은 상자 문장이다."),
    ])

    assert result.replaced == 2
    for span in _korean_spans(exported[0]):
        if "상자" in span["text"]:
            assert _ink(span) in box
        else:
            assert not _ink(span).intersects(box), span


def _bar_over_text(tmp_path):
    bar = fitz.Rect(55, 104, 540, 145)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox((60, 108, 535, 148), EN, fontsize=11)
    page.draw_rect(bar, fill=(0, 0, 0), color=None)
    result, exported = _build(tmp_path, doc, [("text", (60, 108, 535, 140), EN, KO)])
    return bar, result, exported


def test_bar_painted_over_the_text_is_not_background(tmp_path):
    """글자보다 나중에 그린 막대(가림·형광펜) 위에는 번역문을 놓지 않는다."""
    bar, _result, exported = _bar_over_text(tmp_path)
    assert all(not _ink(span).intersects(bar) for span in _korean_spans(exported[0]))


@pytest.mark.parametrize("missing", ["trace", "seqno"])
def test_unknown_paint_order_keeps_the_drawing_an_obstacle(tmp_path, monkeypatch, missing):
    """그린 순서를 모르면 가림막일 수 있으므로 도형을 장애물로 둔다 — 빌드는 실패하지 않는다."""
    if missing == "trace":
        def broken(self):
            raise RuntimeError("trace unavailable")
        monkeypatch.setattr(fitz.Page, "get_texttrace", broken)
    else:
        original = fitz.Page.get_drawings

        def without_order(self, *args, **kwargs):
            drawings = original(self, *args, **kwargs)
            for drawing in drawings:
                drawing.pop("seqno", None)
            return drawings
        monkeypatch.setattr(fitz.Page, "get_drawings", without_order)
    box = fitz.Rect(55, 100, 540, 150)
    doc = fitz.open()
    page = doc.new_page()
    page.draw_rect(box, fill=(0.8, 0.9, 1), color=None)
    page.insert_textbox((60, 108, 535, 148), EN, fontsize=11)
    result, exported = _build(tmp_path, doc, [("text", (60, 108, 535, 140), EN, KO)])

    assert result.replaced + result.kept == 1
    assert all(not _ink(span).intersects(box) for span in _korean_spans(exported[0]))


def test_paragraph_is_not_pushed_out_by_its_inline_chip(tmp_path):
    """문장 속 낱말 뒤의 회색 바탕(인라인 코드)은 그 문단을 밀어내지 않는다."""
    doc = fitz.open()
    page = doc.new_page()
    page.draw_rect((58, 100, 168, 115), fill=(0.85, 0.85, 0.85), color=None)
    page.insert_text((60, 111), "Machine learning", fontsize=11, fontname="cour")
    page.insert_text((175, 111), "systems require careful evaluation", fontsize=11)
    page.insert_text((60, 125), "before deployment in production.", fontsize=11)
    source = (
        "Machine learning systems require careful evaluation before deployment in production."
    )
    result, exported = _build(tmp_path, doc, [
        ("text", (60, 100, 400, 129), source, "기계 학습 시스템은 배포 전에 신중한 평가가 필요하다."),
    ])

    assert (result.replaced, result.warnings) == (1, [])
    assert min(span["bbox"][1] for span in _korean_spans(exported[0])) < 104


def test_translucent_chip_on_a_dark_page_does_not_push_its_paragraph(tmp_path):
    """어두운 쪽 위의 반투명 흰 바탕은 희지 않다 — 그 위의 흰 글자는 읽히던 글자다."""
    doc = fitz.open()
    page = doc.new_page()
    page.draw_rect(page.rect, fill=NAVY, color=None)
    page.draw_rect((58, 100, 154, 115), fill=(1, 1, 1), color=None, fill_opacity=0.12)
    page.insert_text((60, 111), "Machine learning", fontsize=11, fontname="hebo", color=(1, 1, 1))
    page.insert_text((158, 111), "systems require careful evaluation", fontsize=11,
                     color=(1, 1, 1))
    page.insert_text((60, 125), "before deployment in production.", fontsize=11, color=(1, 1, 1))
    source = (
        "Machine learning systems require careful evaluation before deployment in production."
    )
    result, exported = _build(tmp_path, doc, [
        ("text", (60, 100, 400, 129), source, "기계 학습 시스템은 배포 전에 신중한 평가가 필요하다."),
    ])

    assert (result.replaced, result.warnings) == (1, [])
    spans = _korean_spans(exported[0])
    assert min(span["bbox"][1] for span in spans) < 104
    assert {span["color"] for span in spans} == {WHITE}


def test_shaded_lines_together_make_the_box(tmp_path):
    """줄마다 따로 칠한 문단 음영(워드프로세서) — 흰 글자가 음영 밖 흰 종이로 나가지 않는다."""
    doc = fitz.open()
    page = doc.new_page()
    for top in (100, 114, 128):
        page.draw_rect((55, top, 400, top + 14), fill=NAVY, color=None)
    lines = ("Machine learning systems require careful evaluation",
             "before deployment in production. We measure accuracy",
             "and latency on several held out data sets.")
    for number, line in enumerate(lines):
        page.insert_text((60, 111 + number * 14), line, fontsize=11, color=(1, 1, 1))
    result, exported = _build(
        tmp_path, doc, [("text", (60, 100, 395, 142), " ".join(lines), KO)],
    )

    assert (result.replaced, result.kept) == (1, 0)
    spans = _korean_spans(exported[0])
    _assert_inside((55, 100, 400, 142), spans)
    assert {span["color"] for span in spans} == {WHITE}


@pytest.mark.parametrize("ground, paint", [
    (None, {"fill": (0.8, 0.9, 1), "color": (0, 0, 0)}),
    (NAVY, {"fill": (1, 1, 1), "color": None}),
])
def test_prose_neither_crosses_nor_leaves_a_row_of_separate_boxes(tmp_path, ground, paint):
    """낱말마다 떨어진 상자에 든 한 줄 — 상자를 가로지르거나 비우지 않고 원문을 둔다."""
    doc = fitz.open()
    page = doc.new_page()
    if ground:
        page.draw_rect(page.rect, fill=ground, color=None)
    boxes = [fitz.Rect(60 + 90 * i, 100, 130 + 90 * i, 118) for i in range(4)]
    words = ("Collect", "Evaluate", "Deploy", "Observe")
    for box, word in zip(boxes, words):
        page.draw_rect(box, **paint)
        page.insert_text((box.x0 + 8, 113), word, fontsize=11)
    result, exported = _build(tmp_path, doc, [
        ("text", (60, 100, 400, 118), " ".join(words), "수집하고 평가하고 배포한 다음 계속 관찰한다"),
    ])

    assert (result.replaced, result.kept_reasons) == (0, {"no_fit": 1})
    assert all(word in exported[0].get_text() for word in words)


def test_white_backing_of_each_word_is_not_a_box(tmp_path):
    """글자 조각마다 깔린 흰 바탕(브라우저 인쇄본)은 보이지 않는다 — 번역문은 제자리에 흐른다."""
    doc = fitz.open()
    page = doc.new_page()
    x = 60
    for word in ("Collect", "Evaluate", "Deploy", "Observe"):
        width = fitz.get_text_length(word, fontsize=11)
        page.draw_rect((x - 0.5, 101, x + width + 0.5, 115), fill=(1, 1, 1), color=None)
        page.insert_text((x, 111), word, fontsize=11)
        x += width + 4
    result, exported = _build(tmp_path, doc, [
        ("text", (60, 101, x, 115), "Collect Evaluate Deploy Observe", "수집 평가 배포 관찰"),
    ])

    assert (result.replaced, result.warnings) == (1, [])
    assert min(span["bbox"][1] for span in _korean_spans(exported[0])) < 104


STRADDLE = (
    "Machine learning systems require careful evaluation before deployment in",
    "production. We measure both accuracy and latency on several held out data",
    "sets and we report every number that we obtained in these experiments so",
    "that other groups can repeat the work. The remaining details are given",
    "in the appendix of this report.",
)


def _build_straddle(tmp_path, doc, inside, outside):
    """첫 세 줄은 상자(y 100–141) 안, 나머지 두 줄은 그 아래인 한 블록 → 번역문 span들."""
    for number, line in enumerate(STRADDLE):
        doc[0].insert_text((60, 111 + 13 * number), line, fontsize=11,
                           color=inside if number < 3 else outside)
    result, exported = _build(tmp_path, doc, [(
        "text", (60, 100, 535, 168), " ".join(STRADDLE),
        KO + " 다른 연구진이 작업을 반복할 수 있도록 실험에서 얻은 모든 수치를 보고한다.",
    )])
    assert (result.replaced, result.kept) == (1, 0)
    spans = _korean_spans(exported[0])
    assert spans
    return spans


STRADDLE_BOX = fitz.Rect(55, 100, 540, 141)


@pytest.mark.parametrize("outlined", [False, True])
@pytest.mark.parametrize("outside", [
    (0, 0, 0), (0.6, 0.6, 0.6), (0.05, 0.65, 0.91), (1, 0.9, 0.3), (1, 1, 1),
])
def test_block_reaching_out_of_a_dark_box_stays_readable(tmp_path, outlined, outside):
    """남색 상자의 흰 세 줄과 그 아래 두 줄이 한 블록 — 아래 줄이 무슨 색이든 종이는 희다."""
    doc = fitz.open()
    page = doc.new_page()
    if outlined:
        page.draw_rect((55, 100, 540, 200), color=(0, 0, 0))
    page.draw_rect(STRADDLE_BOX, fill=NAVY, color=None)
    for span in _build_straddle(tmp_path, doc, (1, 1, 1), outside):
        if span["color"] == WHITE:
            assert _ink(span) in STRADDLE_BOX
        else:
            assert span["color"] == 0 and not _ink(span).intersects(STRADDLE_BOX)


def _dark_page(ground):
    doc = fitz.open()
    page = doc.new_page()
    if ground == "picture":
        page.insert_image(page.rect, stream=_dark_picture(), keep_proportion=False)
    else:
        page.draw_rect(page.rect, fill=NAVY, color=None)
    return doc, page


@pytest.mark.parametrize("ground", ["fill", "picture"])
@pytest.mark.parametrize("outside", [(1, 1, 1), (0.67, 0.67, 0.67), (0.05, 0.65, 0.91)])
def test_block_reaching_out_of_a_box_on_a_dark_page_stays_in_place(tmp_path, ground, outside):
    """상자 밖도 어두우면 흰 번역문은 어디서나 읽힌다 — 회색·하늘색 줄이 있어도 밀려나지 않는다."""
    doc, page = _dark_page(ground)
    page.draw_rect(STRADDLE_BOX, fill=(0.15, 0.25, 0.5), color=None)
    spans = _build_straddle(tmp_path, doc, (1, 1, 1), outside)
    assert {span["color"] for span in spans} == {WHITE}
    assert min(span["bbox"][1] for span in spans) < 104


@pytest.mark.parametrize("ground", ["fill", "picture"])
def test_block_reaching_out_of_a_white_card_stays_readable(tmp_path, ground):
    """어두운 쪽의 흰 카드에 검은 세 줄, 카드 밖에 흰 두 줄 — 검은 글자가 어두운 쪽으로 나가지 않는다."""
    doc, page = _dark_page(ground)
    page.draw_rect(STRADDLE_BOX, fill=(1, 1, 1), color=None)
    for span in _build_straddle(tmp_path, doc, (0, 0, 0), (1, 1, 1)):
        if span["color"] == 0:
            assert _ink(span) in STRADDLE_BOX
        else:
            assert span["color"] == WHITE and not _ink(span).intersects(STRADDLE_BOX)


@pytest.mark.parametrize("ground, fill, color", [
    (None, NAVY, (1, 1, 1)), (NAVY, (1, 1, 1), (0, 0, 0)),
])
def test_text_does_not_vanish_in_the_gap_between_stacked_boxes(tmp_path, ground, fill, color):
    """위아래로 떨어진 두 상자에 든 한 블록 — 상자의 글자색이 안 보이는 틈에 줄을 놓지 않는다."""
    doc = fitz.open()
    page = doc.new_page()
    if ground:
        page.draw_rect(page.rect, fill=ground, color=None)
    boxes = [fitz.Rect(55, 100, 540, 127), fitz.Rect(55, 140, 540, 167)]
    for box in boxes:
        page.draw_rect(box, fill=fill, color=None)
    for y, line in zip((111, 124, 151, 164), STRADDLE):
        page.insert_text((60, y), line, fontsize=11, color=color)
    result, exported = _build(
        tmp_path, doc, [("text", (60, 100, 535, 168), " ".join(STRADDLE[:4]), KO)],
    )

    assert (result.replaced, result.kept) == (1, 0)
    source = 0 if color == (0, 0, 0) else WHITE
    spans = _korean_spans(exported[0])
    assert spans
    for span in spans:
        if span["color"] == source:
            assert any(_ink(span) in box for box in boxes)
        else:
            assert not any(_ink(span).intersects(box) for box in boxes)


def test_dark_text_does_not_outgrow_white_shading_on_a_dark_page(tmp_path):
    """어두운 쪽에서 줄마다 흰 바탕을 칠한 문단 — 길어진 검은 번역문이 바탕 밖으로 나가지 않는다."""
    doc = fitz.open()
    page = doc.new_page()
    page.draw_rect(page.rect, fill=NAVY, color=None)
    for number, line in enumerate(STRADDLE[:3]):
        top = 100 + 14 * number
        page.draw_rect((55, top, 540, top + 14), fill=(1, 1, 1), color=None)
        page.insert_text((60, top + 11), line, fontsize=11)
    result, exported = _build(
        tmp_path, doc, [("text", (60, 100, 535, 142), " ".join(STRADDLE[:3]), KO + " " + KO)],
    )

    assert (result.replaced, result.kept) == (1, 0)
    _assert_inside((55, 100, 540, 142), _korean_spans(exported[0]))


def _wedge(page):
    shape = page.new_shape()
    shape.draw_polyline([(40, 520), (920, 520), (920, 140), (40, 520)])
    shape.finish(fill=NAVY, color=None, closePath=True)
    shape.commit()


def test_text_beside_a_dark_wedge_does_not_run_onto_it(tmp_path):
    """삼각형의 bbox 안이지만 삼각형 밖 흰 종이에 있는 검은 문단 — 길어져도 남색에 닿지 않는다."""
    doc = fitz.open()
    page = doc.new_page(width=960, height=540)
    _wedge(page)
    page.insert_textbox((60, 250, 430, 345), EN + " " + EN, fontsize=11)
    result, exported = _build(tmp_path, doc, [
        ("text", (60, 252, 425, 325), EN + " " + EN, " ".join([KO] * 5)),
    ])

    assert (result.replaced, result.kept) == (1, 0)
    spans = _korean_spans(exported[0])
    assert spans
    for span in spans:
        ink = _ink(span)
        assert ink.y1 <= 520 - (ink.x1 - 40) * 380 / 880, span


def test_frame_drawn_as_a_filled_ring_keeps_its_text(tmp_path):
    """검은 채움이지만 가운데가 빈 테두리(변마다 굵기가 다른 상자) — 검은 글자가 그 안에 남는다."""
    inner = fitz.Rect(59, 101, 539, 154)
    doc = fitz.open()
    page = doc.new_page()
    shape = page.new_shape()
    for left, top, right, bottom, cut in ((55, 100, 540, 155, 6), (*inner, 5)):
        shape.draw_polyline([
            (left + cut, top), (right - cut, top), (right, top + cut), (right, bottom - cut),
            (right - cut, bottom), (left + cut, bottom), (left, bottom - cut), (left, top + cut),
            (left + cut, top),
        ])
    shape.finish(fill=(0, 0, 0), color=None, even_odd=True, closePath=False)
    shape.commit()
    page.insert_textbox((70, 110, 530, 153), EN, fontsize=11)
    result, exported = _build(tmp_path, doc, [("text", (70, 110, 530, 140), EN, KO)])

    assert (result.replaced, result.warnings) == (1, [])
    _assert_inside(inner, _korean_spans(exported[0]))


@pytest.mark.parametrize("rotation", [0, 90, 270])
@pytest.mark.parametrize("ground, fill, color", [
    (None, NAVY, (1, 1, 1)), (NAVY, (0.9, 0.93, 1), (0, 0, 0)),
])
def test_text_does_not_leave_the_ellipse_it_is_readable_on(tmp_path, rotation, ground, fill, color):
    """남색 타원의 흰 문단과 남색 쪽 연한 타원의 검은 문단 — bbox 모서리까지 자라지 않는다."""
    doc = fitz.open()
    page = doc.new_page(width=540, height=960) if rotation else doc.new_page(width=960, height=540)
    page.set_rotation(rotation)
    back = page.derotation_matrix
    if ground:
        page.draw_rect(page.mediabox, fill=ground, color=None)
    page.draw_oval((fitz.Rect(100, 100, 700, 300) * back).normalize(), fill=fill, color=None)
    page.insert_textbox(
        (fitz.Rect(200, 150, 600, 260) * back).normalize(), EN, fontsize=14, color=color,
        rotate=rotation,
    )
    result, exported = _build(
        tmp_path, doc, [("text", (200, 150, 590, 208), EN, KO + " " + KO)],
    )

    assert (result.replaced, result.warnings) == (1, [])
    page = exported[0]
    spans = _korean_spans(page)
    assert spans and {span["color"] for span in spans} == {0 if ground else WHITE}
    for span in spans:
        shown = (fitz.Rect(span["bbox"]) * page.rotation_matrix).normalize()
        shown += (0, 0.1 * span["size"], 0, -0.1 * span["size"])  # 글꼴 상자의 빈 위아래
        assert all(
            ((point.x - 400) / 300) ** 2 + ((point.y - 200) / 100) ** 2 <= 1
            for point in (shown.tl, shown.tr, shown.bl, shown.br)
        ), shown


def test_card_on_a_dark_shape_offers_its_whole_width_and_height(tmp_path):
    """어두운 타원 위에 덮인 흰 카드의 검은 글자는 카드 안에서 자란다."""
    card = fitz.Rect(100, 100, 700, 300)
    doc = fitz.open()
    page = doc.new_page(width=960, height=540)
    page.draw_oval((-100, 60, 900, 340), fill=NAVY, color=None)
    page.draw_rect(card, fill=(1, 1, 1), color=None)
    page.insert_textbox((120, 120, 680, 290), EN, fontsize=14)
    result, exported = _build(
        tmp_path, doc, [("text", (120, 120, 680, 160), EN, " ".join([KO] * 3))],
    )

    assert (result.replaced, result.warnings) == (1, [])
    spans = _korean_spans(exported[0])
    _assert_inside(card, spans)
    assert min(span["size"] for span in spans) > 13


def test_words_in_separate_boxes_are_translated_in_place(tmp_path):
    """상자마다 한 낱말인 줄이 줄 단위로 대응하면 제 상자 안에 놓는다."""
    doc = fitz.open()
    page = doc.new_page()
    boxes = [fitz.Rect(60 + 120 * i, 100, 160 + 120 * i, 118) for i in range(3)]
    words = ("Dataset", "Long Evaluation", "Short Evaluation")
    for box, word in zip(boxes, words):
        page.draw_rect(box, fill=NAVY, color=None)
        page.insert_text((box.x0 + 6, 113), word, fontsize=10, color=(1, 1, 1))
    result, exported = _build(tmp_path, doc, [
        ("text", (60, 100, 400, 118), "\n".join(words), "자료\n긴 평가\n짧은 평가"),
    ])

    assert result.listing_lines_replaced == 3, result.report()
    spans = _korean_spans(exported[0])
    assert {span["color"] for span in spans} == {WHITE}
    for box, span in zip(boxes, sorted(spans, key=lambda span: span["bbox"][0])):
        assert _ink(span) in box


def _table(rows) -> str:
    return "<table>" + "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows
    ) + "</table>"


def test_table_cells_keep_the_colour_of_their_own_source(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    header = fitz.Rect(60, 100, 460, 120)
    page.draw_rect(header, fill=(0.2, 0.3, 0.6), color=None)
    rows = [["Name", "Description", "Status"], ["Alpha", "First stage", "Active"],
            ["Beta", "Second stage", "Closed"]]
    korean = [["이름", "설명", "상태"], ["Alpha", "첫 번째 단계", "활성"],
              ["Beta", "두 번째 단계", "종료"]]
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            color = (1, 1, 1) if r == 0 else (0.8, 0, 0) if c == 2 else (0, 0, 0)
            page.insert_text((70 + c * 140, 114 + r * 20), cell, fontsize=11, color=color)
    result, exported = _build(
        tmp_path, doc, [("table", (60, 100, 460, 160), _table(rows), _table(korean))],
    )

    assert (result.table_cells_replaced, result.warnings) == (7, [])
    colors = {span["text"].strip(): span["color"] for span in _korean_spans(exported[0])}
    assert {colors[text] for text in korean[0]} == {WHITE}
    assert colors["활성"] == colors["종료"] == 0xCC0000
    assert colors["첫 번째 단계"] == 0


def test_dominant_colour_wins_and_transparency_is_kept(tmp_path):
    """색은 글자 수로 정한다 — 인용 번호 하나의 색이 문단을 물들이지 않는다. 투명도도 옮긴다."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 111), "[12]", fontsize=11, color=(0, 0.6, 0))
    page.insert_text((85, 111), "systems require careful evaluation", fontsize=11,
                     color=(0.8, 0, 0))
    page.insert_text((60, 211), "Internal draft only, do not distribute", fontsize=11,
                     color=(0, 0, 0), fill_opacity=0.5)
    result, exported = _build(tmp_path, doc, [
        ("text", (60, 100, 300, 115), "[12] systems require careful evaluation",
         "[12] 시스템은 신중한 평가가 필요하다"),
        ("text", (60, 200, 300, 215), "Internal draft only, do not distribute",
         "내부 초안이며 배포 금지"),
    ])

    assert result.replaced == 2
    red, draft = _korean_spans(exported[0])
    assert (red["color"], red["alpha"]) == (0xCC0000, 255)
    assert draft["color"] == 0 and abs(draft["alpha"] - 128) <= 1


def test_bold_run_in_label_and_body_keep_the_source_colour(tmp_path):
    fontfile = _resolve_font("")[0]
    assert _plan_rich_prefix(
        fitz.open().new_page(), fitz.Rect(60, 100, 500, 160), "결과 흰 글자 문단이다",
        ("", "결과"), 11, fontfile,
    ) is not None
    doc = fitz.open()
    page = doc.new_page()
    page.draw_rect((50, 90, 545, 180), fill=NAVY, color=None)
    page.insert_text((60, 111), "Results.", fontsize=11, fontname="hebo", color=(1, 1, 1))
    page.insert_text((110, 111), "The evaluation covers all held out sets", fontsize=11,
                     color=(1, 1, 1))
    page.insert_text((60, 126), "and every reported latency number.", fontsize=11,
                     color=(1, 1, 1))
    result, exported = _build(tmp_path, doc, [(
        "text", (60, 100, 400, 130),
        "Results. The evaluation covers all held out sets and every reported latency number.",
        "결과. 평가는 모든 별도 집합과 보고된 지연 시간 수치를 포함한다.",
    )])

    assert (result.replaced, result.warnings) == (1, [])
    spans = _korean_spans(exported[0])
    assert {span["color"] for span in spans} == {WHITE}
    assert any(span["text"].strip().startswith("결과") for span in spans)


def test_flattened_header_lines_keep_their_own_colours(tmp_path):
    """줄 단위 조판(평탄화된 표)은 줄마다 제 색을 쓴다 — 흰 머리행, 검은 본문."""
    doc = fitz.open()
    page = doc.new_page()
    page.draw_rect((55, 100, 460, 116), fill=NAVY, color=None)
    for x, text in ((60, "Dataset"), (200, "Long Evaluation"), (340, "Short Evaluation")):
        page.insert_text((x, 111), text, fontsize=10, color=(1, 1, 1))
    for x, text in ((60, "Reading"), (200, "Slow result"), (340, "Fast result")):
        page.insert_text((x, 126), text, fontsize=10)
    source = "Dataset\nLong Evaluation\nShort Evaluation\nReading\nSlow result\nFast result"
    result, exported = _build(tmp_path, doc, [
        ("text", (60, 101, 460, 130), source, "자료\n긴 평가\n짧은 평가\n읽기\n느린 결과\n빠른 결과"),
    ])

    assert result.listing_lines_replaced == 6, result.report()
    colors = {span["text"].strip(): span["color"] for span in _korean_spans(exported[0])}
    assert {colors[text] for text in ("자료", "긴 평가", "짧은 평가")} == {WHITE}
    assert {colors[text] for text in ("읽기", "느린 결과", "빠른 결과")} == {0}


def test_white_header_is_translated_when_the_dark_body_is_longer(tmp_path):
    """평탄화된 표의 글자가 대부분 검은 본문이어도 어두운 머리행이 줄 단위 조판을 막지 않는다."""
    bar = fitz.Rect(55, 100, 460, 116)
    doc = fitz.open()
    page = doc.new_page()
    page.draw_rect(bar, fill=NAVY, color=None)
    rows = [("Dataset", "Long Evaluation", "Short Evaluation"),
            ("Reading", "Slow result", "Fast result"),
            ("Writing", "Slower result", "Faster result")]
    korean = [("자료", "긴 평가", "짧은 평가"), ("읽기", "느린 결과", "빠른 결과"),
              ("쓰기", "더 느린 결과", "더 빠른 결과")]
    for number, row in enumerate(rows):
        for x, text in zip((60, 200, 340), row):
            page.insert_text((x, 111 + 15 * number), text, fontsize=10,
                             color=(0, 0, 0) if number else (1, 1, 1))
    result, exported = _build(tmp_path, doc, [(
        "text", (60, 101, 460, 146),
        "\n".join("\n".join(row) for row in rows), "\n".join("\n".join(row) for row in korean),
    )])

    assert result.listing_lines_replaced == 9, result.report()
    for span in _korean_spans(exported[0]):
        in_bar = span["text"].strip() in korean[0]
        assert (span["color"], _ink(span) in bar) == ((WHITE, True) if in_bar else (0, False))


def _dark_picture(width=96, height=54) -> bytes:
    pixmap = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, width, height))
    pixmap.set_rect(pixmap.irect, (13, 26, 77))
    return pixmap.tobytes("png")


def test_live_white_text_on_a_dark_picture_stays_white(tmp_path):
    doc = fitz.open()
    page = doc.new_page(width=960, height=540)
    page.insert_image(page.rect, stream=_dark_picture())
    page.insert_textbox((60, 140, 900, 260), EN, fontsize=20, color=(1, 1, 1))
    result, exported = _build(tmp_path, doc, [("text", (60, 142, 890, 196), EN, KO)])

    assert (result.replaced, result.warnings) == (1, [])
    assert {span["color"] for span in _korean_spans(exported[0])} == {WHITE}


def test_colour_that_would_vanish_on_the_paper_becomes_black(tmp_path):
    """흰 종이 위 흰 글자(보이지 않던 글)의 번역을 흰색으로 찍지 않는다."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox((60, 108, 535, 148), EN, fontsize=11, color=(1, 1, 1))
    result, exported = _build(tmp_path, doc, [("text", (60, 108, 535, 140), EN, KO)])

    assert result.replaced == 1
    assert {span["color"] for span in _korean_spans(exported[0])} == {0}


def test_hidden_text_layer_does_not_colour_a_scan(tmp_path):
    """투명 OCR 레이어의 색은 원문 색이 아니다 — 스캔은 밝은 덮개 위 검은 글자다."""
    scan = fitz.open()
    paper = scan.new_page()
    paper.insert_textbox((60, 108, 535, 148), EN, fontsize=11)
    picture = paper.get_pixmap(dpi=100).tobytes("png")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(page.rect, stream=picture)
    page.insert_textbox((60, 108, 535, 148), EN, fontsize=11, color=(1, 1, 1), render_mode=3)
    result, exported = _build(tmp_path, doc, [("text", (60, 108, 535, 140), EN, KO)])

    assert (result.replaced, result.raster_blocks_erased) == (1, 1)
    # 투명 글자(렌더 모드 3)는 색이 무엇이든 0으로 읽힌다 — 보이는지는 알파가 말한다.
    assert {(span["color"], span["alpha"]) for span in _korean_spans(exported[0])} == {(0, 255)}


def test_hidden_duplicate_layer_does_not_hide_the_translation(tmp_path):
    """보이는 글자 위에 겹쳐 넣은 투명 레이어(접근성·검색용)는 색도 투명도도 정하지 않는다."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox((60, 108, 535, 148), EN, fontsize=11, color=(0, 0, 0.5))
    page.insert_textbox((60, 108, 535, 148), EN, fontsize=11, color=(0.8, 0, 0), render_mode=3)
    result, exported = _build(tmp_path, doc, [("text", (60, 108, 535, 140), EN, KO)])

    assert result.replaced == 1
    spans = _korean_spans(exported[0])
    assert {(span["color"], span["alpha"]) for span in spans} == {(0x000080, 255)}


def test_fraction_bar_goes_but_the_page_fill_stays(tmp_path):
    """배경 위 문단의 분수선만 지운다 — 페이지 배경 도형은 그대로다."""
    doc = fitz.open()
    page = doc.new_page(width=960, height=540)
    page.draw_rect(page.rect, fill=NAVY, color=None)
    page.insert_textbox((60, 140, 900, 260), EN, fontsize=20, color=(1, 1, 1))
    page.draw_line((200, 172), (240, 172), color=(1, 1, 1), width=0.5)
    result, exported = _build(tmp_path, doc, [("text", (60, 142, 890, 196), EN, KO)])

    assert (result.replaced, result.warnings) == (1, [])
    drawings = exported[0].get_drawings()
    assert [tuple(drawing["rect"]) for drawing in drawings] == [(0, 0, 960, 540)]


# ── 여러 조각으로 칠한 바탕 ───────────────────────────────────────────────────

DARK = (NAVY, (0.2, 0.3, 0.6))
LIGHT = ((0.8, 0.9, 1), (1, 1, 1))


def _step_fill(first, last, index, count):
    share = index / max(1, count - 1)
    return tuple(a + (b - a) * share for a, b in zip(first, last))


def _bands(page, count, colors, box=None, *, overlap=0.0, across=False, kind="strips", lined=False):
    """단계 그러데이션 — 맞닿은 띠, 끝을 맞춰 겹친 사각형, 네 변이나 마주 보는 두 변이 줄어드는 사각형."""
    box = fitz.Rect(box or page.rect)
    for index in range(count):
        start, end = index / count, (index + 1) / count
        if kind == "nested":
            inset = start * min(box.width, box.height) / 2
            rect = box + (inset, inset, -inset, -inset)
        elif kind == "mirrored":
            inset = start * (box.width if across else box.height) / 2
            rect = box + ((inset, 0, -inset, 0) if across else (0, inset, 0, -inset))
        elif kind == "stacked":
            rect = fitz.Rect(
                box.x0, box.y0 + start * box.height, box.x1, box.y1 - (overlap if index % 3 else 0),
            )
        elif across:
            rect = fitz.Rect(
                box.x0 + start * box.width, box.y0,
                min(box.x1, box.x0 + end * box.width + overlap), box.y1,
            )
        else:
            rect = fitz.Rect(
                box.x0, box.y0 + start * box.height,
                box.x1, min(box.y1, box.y0 + end * box.height + overlap),
            )
        fill = _step_fill(*colors, index, count)
        if lined:
            shape = page.new_shape()
            corners = [rect.tl, rect.tr, rect.br, rect.bl]
            for corner, following in zip(corners, [*corners[1:], corners[0]]):
                shape.draw_line(corner, following)
            shape.finish(fill=fill, color=None)
            shape.commit()
        else:
            page.draw_rect(rect, fill=fill, color=None)


def _add_stream(doc, source, ops) -> int:
    xref = doc.get_new_xref()
    doc.update_object(xref, source)
    doc.update_stream(xref, "\n".join(ops).encode())
    return xref


def _banded_slide(paint, color):
    doc = fitz.open()
    page = doc.new_page(width=960, height=540)
    paint(page)
    page.insert_text((60, 80), "Evaluation of learning systems", fontsize=36, color=color)
    page.insert_textbox((60, 140, 900, 260), EN, fontsize=22, color=color)
    page.insert_textbox((60, 330, 900, 420), EN, fontsize=14, color=color)
    return doc, [
        ("title", (60, 44, 560, 92), "Evaluation of learning systems", "학습 시스템의 평가"),
        ("text", (60, 142, 890, 202), EN, KO),
        ("text", (60, 331, 890, 369), EN, KO),
    ]


def _placed(exported) -> list[tuple]:
    return [
        (span["text"], [round(value, 1) for value in span["bbox"]], round(span["size"], 1), span["color"])
        for span in _korean_spans(exported[0])
    ]


def _placed_on(tmp_path, name, paint, color=(1, 1, 1)):
    (tmp_path / name).mkdir()
    result, exported = _build(tmp_path / name, *_banded_slide(paint, color))
    return (result.replaced, result.kept, result.warnings), _placed(exported)


@pytest.mark.parametrize("colors, color", [(DARK, (1, 1, 1)), (LIGHT, (0, 0, 0))])
@pytest.mark.parametrize("count, shape", [
    (54, {}),
    (54, {"overlap": 0.5}),
    (256, {}),
    (16, {}),
    (8, {}),
    (96, {"across": True}),
    (60, {"kind": "stacked"}),
    (60, {"kind": "stacked", "overlap": 0.05}),  # 맞춘 끝이 반올림만큼 어긋난다
    (60, {"kind": "nested"}),
    (60, {"kind": "mirrored"}),
    (60, {"kind": "mirrored", "across": True}),
    (54, {"lined": True}),                       # 사각형 대신 변 네 개로 그린 띠
])
def test_stepped_gradient_is_one_background(tmp_path, colors, color, count, shape):
    """띠 하나하나는 제목도 문단도 담지 못한다 — 예전에는 제목이 원문으로 남고 본문이 11.8pt로 줄었다."""
    outcome, placed = _placed_on(
        tmp_path, "bands", lambda page: _bands(page, count, colors, **shape), color,
    )
    plain = _placed_on(
        tmp_path, "fill", lambda page: page.draw_rect(page.rect, fill=colors[0], color=None), color,
    )
    assert outcome == (3, 0, [])
    assert (outcome, placed) == plain


def test_stepped_gradient_drawn_as_one_path_is_one_background(tmp_path):
    def paint(page):
        shape = page.new_shape()
        for index in range(54):
            shape.draw_rect((0, index * 10, 960, index * 10 + 10))
        shape.finish(fill=NAVY, color=None)
        shape.commit()

    assert _placed_on(tmp_path, "bands", paint) == _placed_on(
        tmp_path, "fill", lambda page: page.draw_rect(page.rect, fill=NAVY, color=None),
    )


@pytest.mark.parametrize("first", [-24, 0])       # 띠의 경계가 제목을 가르거나 바로 밑에 있다
@pytest.mark.parametrize("fill, color", [(NAVY, (1, 1, 1)), ((0.9, 0.95, 1), (0, 0, 0))])
def test_bands_of_one_colour_are_one_background(tmp_path, fill, color, first):
    def bands(page):
        for top in range(first, 540, 90):
            page.draw_rect((0, max(0, top), 960, min(540, top + 90)), fill=fill, color=None)

    assert _placed_on(tmp_path, "bands", bands, color) == _placed_on(
        tmp_path, "fill", lambda page: page.draw_rect(page.rect, fill=fill, color=None), color,
    )


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_stepped_gradient_on_rotated_pages(tmp_path, rotation):
    def build(name, paint):
        doc = fitz.open()
        sideways = rotation != 180
        page = doc.new_page(width=540 if sideways else 960, height=960 if sideways else 540)
        page.set_rotation(rotation)
        paint(page)
        blocks = []
        for box, size, english, korean, kind in (
            ((60, 40, 700, 100), 36, "Evaluation of learning systems", "학습 시스템의 평가", "title"),
            ((60, 140, 900, 210), 22, EN, KO, "text"),
        ):
            inner = (fitz.Rect(box) + (0, 0, 0, 40)) * page.derotation_matrix
            inner.normalize()
            page.insert_textbox(inner, english, fontsize=size, color=(1, 1, 1), rotate=rotation)
            blocks.append((kind, box, english, korean))
        (tmp_path / name).mkdir()
        result, exported = _build(tmp_path / name, doc, blocks)
        return (result.replaced, result.kept, result.warnings), _placed(exported)

    bands = build("bands", lambda page: _bands(page, 54, DARK, page.mediabox, across=rotation != 180))
    assert bands[0] == (2, 0, [])
    assert bands == build("fill", lambda page: page.draw_rect(page.mediabox, fill=NAVY, color=None))


def test_title_across_two_different_bands_stays_on_them(tmp_path):
    """색이 뚝 끊기는 띠는 이어진 바탕이 아니다 — 원문이 걸친 띠만 연다."""
    fills = [NAVY, (0.1, 0.35, 0.3), (0.35, 0.1, 0.3)]

    def bands(page):
        for index, fill in enumerate(fills):
            page.draw_rect((0, index * 66, 960, index * 66 + 66), fill=fill, color=None)
        page.draw_rect((0, 198, 960, 540), fill=NAVY, color=None)

    doc, blocks = _banded_slide(bands, (1, 1, 1))
    result, exported = _build(tmp_path, doc, blocks)

    assert (result.replaced, result.kept, result.warnings) == (3, 0, [])
    title = [span for span in _korean_spans(exported[0]) if "평가" in span["text"]][0]
    assert title["size"] > 36
    _assert_inside((0, 0, 960, 132), [title])


def test_text_stays_where_its_colour_reads_on_the_gradient(tmp_path):
    """남색에서 흰색으로 가는 바탕의 흰 글자는 흰 쪽으로 자라지 않는다."""
    doc = fitz.open()
    page = doc.new_page()
    _bands(page, 60, ((0, 0, 0), (1, 1, 1)), (0, 100, 595, 400))
    page.insert_textbox((60, 280, 535, 320), EN, fontsize=11, color=(1, 1, 1))
    result, exported = _build(tmp_path, doc, [("text", (60, 280, 535, 310), EN, " ".join([KO] * 4))])

    assert (result.replaced, result.kept) == (1, 0)
    spans = _korean_spans(exported[0])
    assert {span["color"] for span in spans} == {WHITE}
    assert max(_ink(span).y1 for span in spans) <= 350


def test_text_inside_one_band_does_not_grow_onto_the_pale_ones(tmp_path):
    """먼저 그린 이웃 띠는 이 글자를 담은 띠에 가려진 것이 아니다."""
    doc = fitz.open()
    page = doc.new_page()
    for index in range(12):                    # 아래에서 위로 갈수록 짙어진다
        top = 842 - 71 * (index + 1)
        page.draw_rect((0, max(0, top), 595, top + 71), fill=(0.93 - 0.04 * index,) * 3, color=None)
    page.insert_textbox((60, 568, 535, 608), EN, fontsize=11, color=(1, 1, 1))
    result, exported = _build(tmp_path, doc, [("text", (60, 568, 535, 598), EN, " ".join([KO] * 5))])

    assert (result.replaced, result.kept) == (1, 0)
    assert max(_ink(span).y1 for span in _korean_spans(exported[0])) <= 629


@pytest.mark.parametrize("count, colors, gap, border", [
    (7, LIGHT, 0.0, None),                                      # 그러데이션이라기에는 단이 적다
    (9, ((0.95, 0.95, 0.95), (0.31, 0.31, 0.31)), 0.0, None),   # 단마다 색이 뚝 끊긴다
    (12, (LIGHT[0], LIGHT[0]), 1.5, None),                      # 사이로 종이가 보인다
    (12, (LIGHT[0], LIGHT[0]), 0.0, (0, 0, 0)),                 # 저마다 테두리가 있다
])
def test_separate_bands_keep_their_own_text(tmp_path, count, colors, gap, border):
    doc = fitz.open()
    page = doc.new_page()
    height = page.rect.height / count
    for index in range(count):
        page.draw_rect(
            (0, index * height + (gap if index else 0), 595, (index + 1) * height),
            fill=_step_fill(*colors, index, count), color=border,
        )
    top = 2 * height
    page.insert_textbox((60, top + 10, 535, top + 50), EN, fontsize=11)
    result, exported = _build(tmp_path, doc, [
        ("text", (60, top + 10, 535, top + 40), EN, " ".join([KO] * int(height / 16))),
    ])

    assert (result.replaced, result.kept) == (1, 0)
    _assert_inside((0, top + gap, 595, top + height), _korean_spans(exported[0]))


@pytest.mark.parametrize("count, before", [
    (20, []), (60, []), (20, ["q 70 500 20 20 re W n 70 500 20 20 re f Q"]),   # 이미 끝난 클립
])
def test_gradient_card_holds_its_text_and_keeps_others_out(tmp_path, count, before):
    box = fitz.Rect(55, 100, 540, 155)
    doc = fitz.open()
    page = doc.new_page()
    if before:
        doc.xref_set_key(page.xref, "Contents", f"[{_add_stream(doc, '<<>>', before)} 0 R]")
    page.insert_textbox((60, 50, 535, 90), EN, fontsize=11)
    _bands(page, count, LIGHT, box)
    page.insert_textbox((60, 110, 535, 150), EN, fontsize=11)
    page.insert_textbox((60, 170, 535, 210), EN, fontsize=11)
    result, exported = _build(tmp_path, doc, [
        ("text", (60, 50, 535, 80), EN, f"{KO} {KO}"),
        ("text", (60, 110, 535, 140), EN, KO),
        ("text", (60, 170, 535, 200), EN, KO),
    ])

    assert (result.replaced, result.kept, result.warnings) == (3, 0, [])
    spans = _korean_spans(exported[0])
    inside = [span for span in spans if _ink(span).intersects(box)]
    _assert_inside(box, inside)
    assert len(inside) == 2 and min(span["size"] for span in inside) > 11


@pytest.mark.parametrize("card", [(0, 300, 595, 350), (55, 100, 540, 150)])
def test_first_band_belongs_to_the_gradient_on_a_page_fill(tmp_path, card):
    """쪽 바탕 다음에 그린 첫 띠는 그 바탕 안에 들어 있다 — 그래도 띠들의 첫 조각이다."""
    placed = []
    for name, ground in (("plain", None), ("fill", (0.98, 0.99, 1))):
        doc = fitz.open()
        page = doc.new_page()
        if ground:
            page.draw_rect(page.rect, fill=ground, color=None)
        _bands(page, 10, LIGHT, card)
        page.insert_textbox((60, card[1], 535, card[1] + 40), EN, fontsize=11)
        (tmp_path / name).mkdir()
        result, exported = _build(tmp_path / name, doc, [
            ("text", (60, card[1], 535, card[1] + 30), EN, KO),
        ])
        assert (result.replaced, result.kept, result.warnings) == (1, 0, [])
        placed.append(_placed(exported))
        _assert_inside(card, _korean_spans(exported[0]))
    assert placed[0] == placed[1]


def _soft_shadow(page, box) -> str:
    """소프트 마스크를 씌운 사각형 둘을 겹쳐 그리는 연산자 — 마스크는 도형마다 새로 씌워진다."""
    doc, area = page.parent, _box_path(page, box)
    mask = _add_stream(
        doc, "<</Type/XObject/Subtype/Form/Group<</S/Transparency/CS/DeviceGray>>"
        f"/BBox[0 0 {page.rect.width} {page.rect.height}]>>", [f"0.5 g {area} f"],
    )
    doc.xref_set_key(
        page.xref, "Resources", f"<</ExtGState<</Soft<</SMask<</S/Luminosity/G {mask} 0 R>>>>>>>>",
    )
    return f"q /Soft gs 1 1 1 rg {area} f {area} f Q"


def _clipped_bands(
    page, count, colors, box, outline, *, rule="W", inner="", group=False, shadow=None,
):
    """`box`를 채운 띠를 `outline`(PDF 좌표의 path) 안에서만 보이게 그린다.

    `rule`은 클립의 연산자, `inner`는 띠보다 먼저 그릴 연산자, `shadow`는 그 자리에 그릴 소프트 마스크의
    상자다. `group`이면 띠를 투명 그룹(Form XObject)에 담는다. 색이 하나면 모든 띠가 한 path다.
    """
    doc, box = page.parent, fitz.Rect(box)
    if shadow:
        inner = _soft_shadow(page, shadow)
    step = box.height / count
    fills, rects = [], []
    for index in range(count):
        fills.append(" ".join(f"{value:.4f}" for value in _step_fill(*colors, index, count)))
        bottom = page.rect.height - box.y0 - (index + 1) * step
        rects.append(f"{box.x0} {bottom:.3f} {box.width} {step:.3f} re")
    if colors[0] == colors[1]:
        ops = [inner, f"{fills[0]} rg", *rects, "f"]
    else:
        ops = [inner, *(f"{fill} rg {rect} f" for fill, rect in zip(fills, rects))]
    if group:
        form = _add_stream(
            doc, "<</Type/XObject/Subtype/Form/Group<</S/Transparency>>"
            f"/BBox[0 0 {page.rect.width} {page.rect.height}]>>", ops,
        )
        doc.xref_set_key(page.xref, "Resources", f"<</XObject<</Bands {form} 0 R>>>>")
        ops = ["/Bands Do"]
    contents = _add_stream(doc, "<<>>", [f"q {outline} {rule} n", *ops, "Q"])
    doc.xref_set_key(page.xref, "Contents", f"[{contents} 0 R]")


def _box_path(page, box) -> str:
    x0, y0, x1, y1 = box
    return f"{x0} {page.rect.height - y1} {x1 - x0} {y1 - y0} re"


def _returning_path(page, box) -> str:
    """처음 점까지 선을 긋고도 닫는 상자 — Ghostscript가 이렇게 쓴다."""
    x0, y0, x1, y1 = box
    low, high = page.rect.height - y1, page.rect.height - y0
    return f"{x0} {low} m {x1} {low} l {x1} {high} l {x0} {high} l {x0} {low} l h"


def _round_path(page, box, radius) -> str:
    """모서리가 둥근 상자. 반지름이 너비·높이의 절반씩이면 타원이다."""
    x0, y0, x1, y1 = box
    low, high = page.rect.height - y1, page.rect.height - y0
    (rx, ry), k = radius, 0.4477
    return (
        f"{x0 + rx} {low} m {x1 - rx} {low} l "
        f"{x1 - rx * k} {low} {x1} {low + ry * k} {x1} {low + ry} c {x1} {high - ry} l "
        f"{x1} {high - ry * k} {x1 - rx * k} {high} {x1 - rx} {high} c {x0 + rx} {high} l "
        f"{x0 + rx * k} {high} {x0} {high - ry * k} {x0} {high - ry} c {x0} {low + ry} l "
        f"{x0} {low + ry * k} {x0 + rx * k} {low} {x0 + rx} {low} c h"
    )


@pytest.mark.parametrize("colors, color", [(DARK, (1, 1, 1)), (LIGHT, (0, 0, 0))])
@pytest.mark.parametrize("box, count, corner", [
    ((55, 100, 540, 300), 40, 0),
    ((55, 100, 540, 300), 40, 6),
    ((0, 0, 595, 842), 40, 0),
    ((0, 0, 595, 842), 30, 0),       # 띠의 경계가 두 줄을 다 가르고, 카드의 아래 변이 마지막 띠를 자른다
])
def test_text_stays_in_the_visible_part_of_a_clipped_gradient(
    tmp_path, colors, color, box, count, corner,
):
    """띠를 카드보다 크게 그리고 클립으로 잘라 낸다 — 잘려 나간 띠는 종이에 없어 흰 글자가 사라졌다."""
    card = (55, 100, 540, 144)
    doc = fitz.open()
    page = doc.new_page()
    outline = _round_path(page, card, (corner, corner)) if corner else _box_path(page, card)
    _clipped_bands(page, count, colors, box, outline)
    page.insert_textbox((61, 108, 534, 144), EN, fontsize=11, color=color)
    result, exported = _build(tmp_path, doc, [
        ("text", (61, 108, 534, 140), EN, f"{KO} {KO[:45]}"),
    ])

    assert (result.replaced, result.kept) == (1, 0)
    spans = _korean_spans(exported[0])
    _assert_inside(card, spans)
    assert {span["color"] for span in spans} == {WHITE if color == (1, 1, 1) else 0}
    assert min(span["size"] for span in spans) > 8          # 띠를 비켜 가면 7.2pt다


def _bands_in_own_clips(
    page, box, step, spill, *, upward=False, card=None, badge=None,
) -> None:
    """띠마다 제자리만큼 클립을 걸고 그보다 `spill`만큼 크게 칠한다.

    `card`가 있으면 모두 그 클립 안에서, 소프트 마스크를 쓴 그림자 다음에 그린다. `badge`는 카드 안의
    띠와 밖의 띠 사이에 그리는 두 칸짜리 장식이다.
    """
    x0, y0, x1, y1 = box
    count = round((y1 - y0) / step)
    ops = []
    for index in reversed(range(count)) if upward else range(count):
        strip = fitz.Rect(x0, y0 + index * step, x1, y0 + (index + 1) * step)
        fill = " ".join(f"{value:.4f}" for value in _step_fill(*DARK, index, count))
        painted = strip + (-spill, -spill, spill, spill)
        if badge and strip.y0 == card[3]:
            left, right = +fitz.Rect(badge), +fitz.Rect(badge)
            left.x1 = right.x0 = (badge[0] + badge[2]) / 2
            ops.append(f"0.9 0.6 0.1 rg {_box_path(page, left)} {_box_path(page, right)} f")
        ops.append(f"q {_box_path(page, strip)} W n {fill} rg {_box_path(page, painted)} f Q")
    if card:
        ops = [f"q {_box_path(page, card)} W n", _soft_shadow(page, (500, 90, 530, 310)), *ops, "Q"]
    doc = page.parent
    doc.xref_set_key(page.xref, "Contents", f"[{_add_stream(doc, '<<>>', ops)} 0 R]")


@pytest.mark.parametrize("step, spill", [(5, 5), (5, 10), (10, 10)])
def test_bands_painted_past_their_own_clips_keep_others_out(tmp_path, step, spill):
    """다음 띠를 칠한 크기가 앞 띠를 덮어도 클립 밖에는 없다 — 다 보이는 띠에 문단이 겹쳐 찍혔다."""
    panel = (55, 100, 540, 200)
    doc = fitz.open()
    page = doc.new_page()
    _bands_in_own_clips(page, panel, step, spill)
    page.insert_textbox((60, 40, 535, 75), EN, fontsize=11)
    result, exported = _build(tmp_path, doc, [
        ("text", (60, 40, 535, 70), EN, " ".join([KO] * 3)),
    ])

    assert (result.replaced, result.kept) == (1, 0)
    for span in _korean_spans(exported[0]):
        assert not _ink(span).intersects(panel), _ink(span)


@pytest.mark.parametrize("upward", [False, True])
@pytest.mark.parametrize("step, spill", [(4, 4), (5, 10), (10, 10)])
def test_text_stays_on_bands_painted_past_their_own_clips(tmp_path, step, spill, upward):
    card = (55, 100, 540, 140)
    doc = fitz.open()
    page = doc.new_page()
    _bands_in_own_clips(page, card, step, spill, upward=upward)
    page.insert_textbox((61, 106, 534, 140), EN, fontsize=11, color=(1, 1, 1))
    result, exported = _build(tmp_path, doc, [
        ("text", (61, 106, 534, 138), EN, f"{KO} {KO[:45]}"),
    ])

    assert (result.replaced, result.kept) == (1, 0)
    spans = _korean_spans(exported[0])
    _assert_inside(card, spans)
    assert {span["color"] for span in spans} == {WHITE}


@pytest.mark.parametrize("step, spill, bottom, badge", [
    (4, 0, 200, None),
    (5, 0, 300, None),
    (5, 5, 300, None),
    (4, 0, 200, (510, 130, 530, 150)),       # 장식도 카드에 잘린다 — 그 앞뒤의 띠는 이어져 있다
])
def test_text_stays_in_a_card_whose_bands_have_own_clips_after_a_soft_mask(
    tmp_path, step, spill, bottom, badge,
):
    """카드보다 긴 그러데이션 — 카드 밖의 띠는 카드와 겹치지 않아도 카드의 클립에 가려져 있다."""
    card = (55, 100, 540, 144)
    doc = fitz.open()
    page = doc.new_page()
    _bands_in_own_clips(page, (55, 100, 540, bottom), step, spill, card=card, badge=badge)
    page.insert_textbox((61, 108, 500, 144), EN, fontsize=11, color=(1, 1, 1))
    result, exported = _build(tmp_path, doc, [
        ("text", (61, 108, 500, 140), EN, f"{KO} {KO[:45]}"),
    ])

    assert (result.replaced, result.kept) == (1, 0)
    spans = _korean_spans(exported[0])
    _assert_inside(card, spans)
    assert {span["color"] for span in spans} == {WHITE}


def test_cards_cut_out_of_touching_fills_keep_their_own_text(tmp_path):
    """칠한 좌표는 맞닿아도 저마다의 클립 사이로 종이가 보인다."""
    doc = fitz.open()
    page = doc.new_page()
    height = page.rect.height / 12
    ops = ["0.8 0.9 1 rg"]
    for index in range(12):
        top, bottom = index * height, (index + 1) * height
        card = (0, top + (1.5 if index else 0), 595, bottom)
        ops.append(f"q {_box_path(page, card)} W n {_box_path(page, (0, top, 595, bottom))} f Q")
    doc.xref_set_key(page.xref, "Contents", f"[{_add_stream(doc, '<<>>', ops)} 0 R]")
    top = 2 * height
    page.insert_textbox((60, top + 10, 535, top + 50), EN, fontsize=11)
    result, exported = _build(tmp_path, doc, [
        ("text", (60, top + 10, 535, top + 40), EN, " ".join([KO] * 4)),
    ])

    assert (result.replaced, result.kept) == (1, 0)
    _assert_inside((0, top + 1.5, 595, top + height), _korean_spans(exported[0]))


def test_label_does_not_leave_a_button_clipped_out_of_a_page_wide_gradient(tmp_path):
    button = (60, 100, 200, 122)
    doc = fitz.open()
    page = doc.new_page()
    _clipped_bands(page, 40, DARK, page.rect, _box_path(page, button))
    page.insert_text((66, 115), "Overview of the system", fontsize=11, color=(1, 1, 1))
    _result, exported = _build(tmp_path, doc, [
        ("title", (66, 105, 181, 118), "Overview of the system", "시스템의 개요와 전체 구성 요소의 설명"),
    ])

    spans = _korean_spans(exported[0])
    if spans:                                               # 자리가 없으면 원문을 남긴다
        _assert_inside(button, spans)
        assert {span["color"] for span in spans} == {WHITE}


@pytest.mark.parametrize("button, box, colors, below, korean, outline", [
    # 40단 가운데 여섯만 보인다. 잘려 나가 보이지 않는 띠는 아래 문단에도 장애물이 아니다.
    ((60, 100, 260, 126), (60, 13, 260, 213), DARK, 150, "연구의 주요 결과", _box_path),
    ((60, 100, 260, 126), (60, 13, 260, 213), DARK, 150, "연구의 주요 결과", _returning_path),
    ((60, 100, 260, 126), (60, 13, 260, 213), (NAVY, NAVY), 230, "연구의 주요 결과", _box_path),
    # 잘려 나간 띠가 단추 바로 옆에 있다.
    ((60, 100, 210, 126), (59, 99, 211, 127), DARK, 150, "이 연구의 주요 결과의 요약", _box_path),
])
def test_button_clipped_out_of_a_gradient_acts_as_a_plain_one(
    tmp_path, button, box, colors, below, korean, outline,
):
    placed = []
    for name in ("bands", "fill"):
        doc = fitz.open()
        page = doc.new_page()
        if name == "bands":
            _clipped_bands(page, 40, colors, box, outline(page, button))
        else:
            page.draw_rect(button, fill=NAVY, color=None)
        page.insert_text((70, 118), "Key results of this study", fontsize=12, color=(1, 1, 1))
        page.insert_textbox((60, below, 535, below + 40), EN, fontsize=11)
        (tmp_path / name).mkdir()
        result, exported = _build(tmp_path / name, doc, [
            ("title", (70, 107, 208, 121), "Key results of this study", korean),
            ("text", (60, below, 535, below + 30), EN, KO),
        ])
        assert (result.replaced, result.kept) == (2, 0)
        placed.append(_placed(exported))
        _assert_inside(button, [
            span for span in _korean_spans(exported[0]) if span["origin"][1] < 150
        ])
    assert placed[0] == placed[1]


@pytest.mark.parametrize("shadow", [None, (290, 150, 310, 170)])
def test_gradient_clipped_to_an_ellipse_does_not_offer_its_corners(tmp_path, shadow):
    """사각형이 아닌 클립은 상자의 모서리까지 보이는 것이 아니다."""
    oval = fitz.Rect(100, 100, 500, 220)
    doc = fitz.open()
    page = doc.new_page()
    _clipped_bands(page, 40, DARK, oval, _round_path(page, oval, (200, 60)), shadow=shadow)
    page.insert_textbox((180, 140, 420, 200), EN[:84], fontsize=11, color=(1, 1, 1))
    _result, exported = _build(tmp_path, doc, [
        ("text", (180, 140, 420, 170), EN[:84], " ".join([KO] * 4)),
    ])

    for span in _korean_spans(exported[0]):
        ink = _ink(span)
        for corner in (ink.tl, ink.tr, ink.bl, ink.br):
            assert math.hypot((corner.x - 300) / 200, (corner.y - 160) / 60) <= 1.02, ink


def test_gradient_clipped_to_a_trapezoid_does_not_offer_its_corners(tmp_path):
    """처음 점으로 돌아와 닫은 사변형도 상자일 때만 상자다."""
    doc = fitz.open()
    page = doc.new_page()
    high, low = page.rect.height - 100, page.rect.height - 220
    outline = f"60 {high} m 540 {high} l 360 {low} l 240 {low} l 60 {high} l h"
    _clipped_bands(page, 40, DARK, (60, 100, 540, 220), outline)
    page.insert_textbox((110, 106, 490, 150), EN[:84], fontsize=11, color=(1, 1, 1))
    _result, exported = _build(tmp_path, doc, [
        ("text", (110, 106, 490, 136), EN[:84], " ".join([KO] * 4)),
    ])

    for span in _korean_spans(exported[0]):
        ink = _ink(span)
        slant = (ink.y1 - 100) / 120 * 180
        assert 60 + slant - 1 <= ink.x0 and ink.x1 <= 540 - slant + 1, ink


def _square_frame(page, box, inner) -> str:
    return f"{_box_path(page, box)} {_box_path(page, inner)}"


def _round_frame(page, box, inner) -> str:
    return f"{_round_path(page, box, (6, 6))} {_round_path(page, inner, (5, 5))}"


def _open_frame(page, box, inner) -> str:
    """위가 트인 테두리 — 윤곽 하나가 바깥 변과 안쪽 변을 다 지난다."""
    points = [box.tl, box.bl, box.br, box.tr, inner.tr, inner.br, inner.bl, inner.tl]
    points[4].y = points[7].y = box.y0
    steps = [f"{point.x} {page.rect.height - point.y}" for point in points]
    return f"{steps[0]} m {' '.join(f'{step} l' for step in steps[1:])} h"


@pytest.mark.parametrize("width", [0.375, 0.75, 1])
@pytest.mark.parametrize("outline", [_square_frame, _round_frame, _open_frame])
def test_hairline_gradient_border_is_not_the_ground_of_its_box(tmp_path, outline, width):
    """테두리만 남긴 클립 — 상자 안은 흰 종이인데 어두운 바탕으로 알고 본문을 상자 밖에 썼다."""
    box = fitz.Rect(55, 100, 540, 144)
    doc = fitz.open()
    page = doc.new_page()
    frame = outline(page, box, box + (width, width, -width, -width))
    _clipped_bands(page, 60, DARK, page.rect, frame, rule="W*")
    page.insert_textbox((61, 108, 534, 144), EN, fontsize=11)
    result, exported = _build(tmp_path, doc, [("text", (61, 108, 534, 140), EN, KO)])

    assert result.replaced + result.kept == 1
    spans = _korean_spans(exported[0])
    if spans:                                               # 자리가 없으면 원문을 남긴다
        _assert_inside(box, spans)
        assert {span["color"] for span in spans} == {0}


@pytest.mark.parametrize("colors, color", [(DARK, (1, 1, 1)), (LIGHT, (0, 0, 0))])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("box, shadow", [
    ((55, 100, 540, 300), (500, 104, 530, 110)),
    ((0, 0, 595, 842), (30, 90, 560, 200)),
])
def test_text_stays_on_a_clipped_gradient_after_soft_masks(
    tmp_path, colors, color, box, shadow, nested,
):
    """PyMuPDF는 소프트 마스크를 하나 지날 때마다 아직 걸린 클립 하나를 끝난 것으로 알린다."""
    card = (55, 100, 540, 144)
    doc = fitz.open()
    page = doc.new_page()
    outline = _box_path(page, card)
    if nested:
        outline = f"{_box_path(page, page.rect)} W n {outline}"
    _clipped_bands(page, 40, colors, box, outline, shadow=shadow)
    page.insert_textbox((61, 108, 534, 144), EN, fontsize=11, color=color)
    result, exported = _build(tmp_path, doc, [
        ("text", (61, 108, 534, 140), EN, f"{KO} {KO[:45]}"),
    ])

    assert result.replaced + result.kept == 1
    spans = _korean_spans(exported[0])
    assert {span["color"] for span in spans} <= {WHITE if color == (1, 1, 1) else 0}
    if spans:                                               # 자리가 없으면 원문을 남긴다
        _assert_inside(card, spans)


@pytest.mark.parametrize("inside", [False, True])
def test_cards_cut_out_of_page_wide_gradients_after_soft_masks(tmp_path, inside):
    """마스크는 카드마다 그 클립 안에 있거나, 카드들보다 먼저 쪽의 클립 안에 있다."""
    cards = [(55, 100, 540, 144), (55, 180, 540, 224), (55, 260, 540, 304)]
    shadow = (500, 90, 530, 310) if inside else (400, 500, 500, 540)
    doc = fitz.open()
    page = doc.new_page()
    contents = [] if inside else [_add_stream(
        doc, "<<>>", [f"q {_box_path(page, page.rect)} W n", _soft_shadow(page, shadow)],
    )]
    for card in cards:
        _clipped_bands(
            page, 40, DARK, page.rect, _box_path(page, card), shadow=shadow if inside else None,
        )
        contents.extend(page.get_contents())
    if not inside:
        contents.append(_add_stream(doc, "<<>>", ["Q"]))
    doc.xref_set_key(page.xref, "Contents", f"[{' '.join(f'{xref} 0 R' for xref in contents)}]")
    for _x0, top, _x1, _y1 in cards:
        page.insert_textbox((61, top + 8, 534, top + 44), EN, fontsize=11, color=(1, 1, 1))
    result, exported = _build(tmp_path, doc, [
        ("text", (61, top + 8, 534, top + 40), EN, f"{KO} {KO[:45]}") for _x0, top, _x1, _y1 in cards
    ])

    assert result.replaced + result.kept == 3
    assert inside or result.kept == 0
    for span in _korean_spans(exported[0]):
        assert span["color"] == WHITE
        assert any(fitz.Rect(card).contains(_ink(span)) for card in cards), _ink(span)


def test_soft_mask_elsewhere_does_not_spoil_a_gradient_card(tmp_path):
    """앞에 놓인 로고의 클립은 카드와 떨어져 있어 카드를 자르지 않는다."""
    card = (55, 100, 540, 155)
    placed = []
    for name in ("mask", "plain"):
        doc = fitz.open()
        page = doc.new_page()
        if name == "mask":
            logo = (400, 30, 440, 70)
            ops = [f"q {_box_path(page, logo)} W n", _soft_shadow(page, logo), "Q"]
            doc.xref_set_key(page.xref, "Contents", f"[{_add_stream(doc, '<<>>', ops)} 0 R]")
        _bands(page, 20, DARK, card)
        page.insert_textbox((60, 110, 535, 150), EN, fontsize=11, color=(1, 1, 1))
        (tmp_path / name).mkdir()
        result, exported = _build(tmp_path / name, doc, [("text", (60, 110, 535, 140), EN, KO)])
        assert (result.replaced, result.kept, result.warnings) == (1, 0, [])
        placed.append(_placed(exported))
    assert placed[0] == placed[1]


def test_transparency_group_is_not_mistaken_for_a_soft_mask(tmp_path):
    """카드 모서리 밑의 장식을 투명 그룹에 담아도 클립을 놓치지 않는다."""
    card, glow = (55, 100, 540, 155), (300, 80, 560, 130)
    placed = []
    for group in (False, True):
        doc = fitz.open()
        page = doc.new_page()
        _clipped_bands(page, 1, LIGHT, glow, _box_path(page, glow), group=group)
        _bands(page, 20, DARK, card)
        page.insert_textbox((60, 110, 535, 150), EN, fontsize=11, color=(1, 1, 1))
        (tmp_path / str(group)).mkdir()
        result, exported = _build(tmp_path / str(group), doc, [
            ("text", (60, 110, 535, 140), EN, f"{KO} {KO[:45]}"),
        ])
        assert (result.replaced, result.kept) == (1, 0)
        placed.append(_placed(exported))
    assert placed[0] == placed[1]


def test_gradient_is_no_background_when_its_clip_cannot_be_read(tmp_path, monkeypatch):
    card = (55, 100, 540, 144)
    doc = fitz.open()
    page = doc.new_page()
    _clipped_bands(page, 40, DARK, page.rect, _box_path(page, card))
    page.insert_textbox((61, 108, 534, 144), EN, fontsize=11, color=(1, 1, 1))
    original = fitz.Page.get_cdrawings

    def without_clips(self, extended=None, **kwargs):
        if extended:
            raise RuntimeError("clips unavailable")
        return original(self, extended=extended, **kwargs)

    monkeypatch.setattr(fitz.Page, "get_cdrawings", without_clips)
    result, exported = _build(tmp_path, doc, [
        ("text", (61, 108, 534, 140), EN, f"{KO} {KO[:45]}"),
    ])

    assert result.replaced + result.kept == 1
    for span in _korean_spans(exported[0]):
        _assert_inside(card, [span])
        assert span["color"] == WHITE


@pytest.mark.parametrize("outline, extra", [
    (_box_path, {}),
    (_returning_path, {}),
    (lambda page, box: " ".join([_box_path(page, box)] * 2), {}),
    (_box_path, {"inner": "q 60 60 30 30 re W n 1 1 1 rg 0 0 960 540 re f Q"}),    # 이미 끝난 안쪽 클립
    (_box_path, {"group": True}),
    (_box_path, {"shadow": (800, 480, 900, 520)}),
    # 띠는 쪽 밖까지 칠하고, 클립은 쪽보다 조금 작다.
    (lambda page, box: _box_path(page, box + (0.5, 0.5, -0.5, -0.5)), {
        "shadow": (800, 480, 900, 520), "bleed": 6,
    }),
])
def test_gradient_under_a_page_wide_clip_is_one_background(tmp_path, outline, extra):
    def bands(page):
        bleed = extra.get("bleed", 0)
        _clipped_bands(
            page, 54, DARK, page.rect + (-bleed, -bleed, bleed, bleed), outline(page, page.rect),
            **{name: value for name, value in extra.items() if name != "bleed"},
        )

    assert _placed_on(tmp_path, "bands", bands) == _placed_on(
        tmp_path, "fill", lambda page: page.draw_rect(page.rect, fill=NAVY, color=None),
    )


@pytest.mark.parametrize("paint", [
    lambda page, box: _bands(page, 60, LIGHT, box),
    lambda page, box: _hatch(page, box, gap=4.0, kind="level"),
])
def test_narrow_pattern_is_not_erased_with_the_source(tmp_path, paint):
    """1pt 띠와 짧은 가로줄은 인라인 수식 선과 모양이 같다 — 문단이 소유하면 번역할 때 함께 지워졌다."""
    box = fitz.Rect(100, 100, 250, 160)
    english = "Latency of the held out data set in production"
    doc = fitz.open()
    page = doc.new_page()
    paint(page, box)
    drawn = len(page.get_drawings())
    page.insert_textbox((105, 110, 245, 158), english, fontsize=11)
    result, exported = _build(tmp_path, doc, [
        ("text", (100, 110, 250, 142), english, "운영 환경 데이터 집합의 지연 시간"),
    ])

    assert (result.replaced, result.kept, result.warnings) == (1, 0, [])
    assert len(exported[0].get_drawings()) == drawn


def test_rule_drawn_in_pieces_goes_with_its_formula(tmp_path):
    """분수선을 토막 내어 그려도 바탕이 아니다 — 문단을 번역하면 예전처럼 함께 지운다."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox((60, 100, 535, 140), EN, fontsize=11)
    for index in range(2):
        page.draw_rect((200, 114 + 0.3 * index, 240, 114.3 + 0.3 * index), fill=(0, 0, 0), color=None)
    result, exported = _build(tmp_path, doc, [("text", (60, 100, 535, 130), EN, KO)])

    assert (result.replaced, result.warnings) == (1, [])
    assert exported[0].get_drawings() == []


def _card_slide(paint):
    doc, blocks = _banded_slide(
        lambda page: (paint(page), page.draw_rect((40, 212, 920, 480), fill=(1, 1, 0.8), color=None)),
        (0, 0, 0),
    )
    blocks[1] = (*blocks[1][:3], f"{KO} {KO}")
    return doc, blocks


def test_card_on_a_gradient_is_still_an_obstacle(tmp_path):
    placed = []
    for name, paint in (
        ("bands", lambda page: _bands(page, 54, LIGHT)),
        ("fill", lambda page: page.draw_rect(page.rect, fill=LIGHT[0], color=None)),
    ):
        (tmp_path / name).mkdir()
        result, exported = _build(tmp_path / name, *_card_slide(paint))
        assert (result.replaced, result.kept, result.warnings) == (3, 0, [])
        placed.append(_placed(exported))
    assert placed[0] == placed[1]
    body = [span for span in _korean_spans(exported[0]) if 92 < span["origin"][1] < 320]
    assert body and all(_ink(span).y1 < 212 for span in body)


def test_dark_text_on_a_card_over_a_dark_gradient_stays_in_place(tmp_path):
    """카드에 가려진 띠는 글자색과 견줄 바탕이 아니다."""
    def on(ground):
        def paint(page):
            ground(page)
            page.draw_rect((40, 20, 920, 500), fill=(1, 1, 1), color=None)
        return paint

    bands = _placed_on(tmp_path, "bands", on(lambda page: _bands(page, 54, DARK)), (0, 0, 0))
    assert bands[0] == (3, 0, [])
    assert bands == _placed_on(
        tmp_path, "fill", on(lambda page: page.draw_rect(page.rect, fill=NAVY, color=None)), (0, 0, 0),
    )


def test_highlight_on_a_gradient_acts_as_on_a_plain_fill(tmp_path):
    placed = []
    for name, paint in (
        ("bands", lambda page: _bands(page, 84, LIGHT)),
        ("fill", lambda page: page.draw_rect(page.rect, fill=LIGHT[0], color=None)),
    ):
        doc = fitz.open()
        page = doc.new_page()
        paint(page)
        page.draw_rect((120, 102, 260, 115), fill=(1, 1, 0), color=None)
        page.insert_textbox((60, 100, 535, 140), EN, fontsize=11)
        (tmp_path / name).mkdir()
        _result, exported = _build(tmp_path / name, doc, [("text", (60, 100, 535, 130), EN, KO)])
        placed.append(_placed(exported))
    assert placed[0] == placed[1]


def test_bands_painted_over_the_text_are_not_background(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox((60, 100, 535, 140), EN, fontsize=11)
    for top in range(100, 132, 4):
        page.draw_rect((55, top, 540, top + 4), fill=(1, 1, 0.5), color=None, fill_opacity=0.4)
    result, exported = _build(tmp_path, doc, [("text", (60, 100, 535, 130), EN, KO)])

    assert result.replaced == 1
    assert not any(
        _ink(span).intersects(fitz.Rect(55, 100, 540, 132)) for span in _korean_spans(exported[0])
    )


@pytest.mark.parametrize("fills, sides", [
    ([(0.93, 0.95, 1), (1, 1, 1)] * 6, (55, 540)),
    ([(0.97, 0.97, 0.97), (1, 1, 1)] * 6, (55, 540)),
    ([(0.97, 0.97, 0.97), (1, 1, 1)] * 22, (0, 595)),       # 쪽 전체
    ([(0.93, 0.95, 1)] * 12, (55, 540)),
    ([(0.93, 0.95, 1)] * 12, (0, 595)),
    ([_step_fill((1, 1, 1), (0.7, 0.8, 1), index, 12) for index in range(12)], (55, 540)),
])
def test_shaded_rows_stay_separate(tmp_path, fills, sides):
    """행마다 칠한 바탕은 색이 이어져도 저마다 상자다 — 긴 번역은 제 행에서 줄어든다."""
    doc = fitz.open()
    page = doc.new_page()
    blocks = []
    first = 100 if len(fills) == 12 else 0
    for index, fill in enumerate(fills):
        top = first + 20 * index
        page.draw_rect((sides[0], top, sides[1], top + 20), fill=fill, color=None)
    for index in range(12):
        top = 100 + 20 * index
        page.insert_text((60, top + 14), f"Row {index} accuracy and latency", fontsize=11)
        blocks.append((
            "text", (60, top + 3, 200, top + 18), f"Row {index} accuracy and latency",
            f"{index}행의 정확도와 지연 시간을 측정한 결과",
        ))
    result, exported = _build(tmp_path, doc, blocks)

    assert result.kept == 0
    spans = _korean_spans(exported[0])
    assert spans
    for span in spans:
        ink = _ink(span)
        assert int((ink.y0 - 99.9) // 20) == int((ink.y1 - 100.1) // 20), ink


# ── 빗금·줄무늬 ───────────────────────────────────────────────────────────────


def _hatch(page, box=(50, 90, 545, 145), *, gap=8.0, kind="diagonal", one_path=False):
    box = fitz.Rect(box)
    lines = []
    if kind in ("diagonal", "crossed"):
        for step in range(int((box.width + box.height) / gap) + 1):
            x = box.x0 - box.height + step * gap
            low, high = max(0.0, box.x0 - x), min(box.height, box.x1 - x)
            lines.append(((x + low, box.y1 - low), (x + high, box.y1 - high)))
            if kind == "crossed":
                lines.append(((x + low, box.y0 + low), (x + high, box.y0 + high)))
    elif kind == "level":
        lines = [
            ((box.x0, box.y0 + step * gap), (box.x1, box.y0 + step * gap))
            for step in range(int(box.height / gap) + 1)
        ]
    else:
        lines = [
            ((box.x0 + step * gap, box.y0), (box.x0 + step * gap, box.y1))
            for step in range(int(box.width / gap) + 1)
        ]
    shape = page.new_shape()
    for start, end in lines:
        shape.draw_line(start, end)
        if not one_path:
            shape.finish(color=(0.8, 0.8, 0.8), width=0.5)
    if one_path:
        shape.finish(color=(0.8, 0.8, 0.8), width=0.5)
    shape.commit()


def _hatched_page(before, after=lambda page: None):
    doc = fitz.open()
    page = doc.new_page()
    before(page)
    page.insert_textbox((60, 100, 535, 140), EN, fontsize=11)
    after(page)
    page.insert_textbox((60, 300, 535, 340), EN, fontsize=11)
    return doc, [
        ("text", (60, 100, 535, 130), EN, KO),
        ("text", (60, 300, 535, 330), EN, KO),
    ]


@pytest.mark.parametrize("pattern", [
    {},
    {"gap": 20.0},
    {"one_path": True},
    {"kind": "crossed"},
    {"kind": "level", "gap": 5.0},
    {"kind": "upright", "gap": 6.0},
    {"box": (0, 0, 595, 842), "gap": 12.0},
])
@pytest.mark.parametrize("boxed", [False, True])
def test_hatch_under_the_text_does_not_push_it_away(tmp_path, pattern, boxed):
    """옅은 빗금 위 문단이 경고도 없이 빗금 아래(y 151)로 옮겨 갔다."""
    def paint(page):
        if boxed:
            page.draw_rect((50, 90, 545, 145), fill=(0.95, 0.97, 1), color=None)
        _hatch(page, **pattern)

    result, exported = _build(tmp_path, *_hatched_page(paint))

    assert (result.replaced, result.kept, result.warnings) == (2, 0, [])
    first = [span for span in _korean_spans(exported[0]) if span["bbox"][1] < 200]
    _assert_inside((60, 99, 535, 145), first)
    assert min(span["bbox"][1] for span in first) < 105
    assert min(span["size"] for span in first) > 11


def test_hatch_painted_over_the_text_is_not_background(tmp_path):
    _result, exported = _build(tmp_path, *_hatched_page(lambda page: None, _hatch))
    assert not any(
        _ink(span).intersects(fitz.Rect(50, 90, 545, 145)) for span in _korean_spans(exported[0])
    )


def test_hatch_is_an_obstacle_for_the_block_above_it(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox((60, 50, 535, 85), EN, fontsize=11)
    _hatch(page)
    page.insert_textbox((60, 100, 535, 140), EN, fontsize=11)
    result, exported = _build(tmp_path, doc, [
        ("text", (60, 50, 535, 80), EN, f"{KO} {KO}"),
        ("text", (60, 100, 535, 130), EN, "신중한 평가"),
    ])
    assert result.kept == 0
    above = [span for span in _korean_spans(exported[0]) if "신중한 평가" != span["text"].strip()]
    assert above and all(_ink(span).y1 <= 90 for span in above)


@pytest.mark.parametrize("levels", [
    [103 + 4 * i for i in range(7)],                            # 빗금이라기에는 적다
    [99 + 8 * i + 3 * j for i in range(8) for j in range(2)],   # 간격이 들쭉날쭉하다
    [91 + 7.5 * i for i in range(12)],                          # 글자를 지나는 선이 하나뿐이다
])
def test_translation_does_not_grow_over_level_lines_that_are_no_hatch(tmp_path, levels):
    english = "Machine learning systems require careful evaluation before deployment."
    doc = fitz.open()
    page = doc.new_page()
    for y in levels:
        page.draw_line((50, y), (545, y), color=(0.6, 0.6, 0.6), width=0.5)
    page.insert_text((60, 115), english, fontsize=11)
    result, exported = _build(tmp_path, doc, [
        ("text", (60, 104, 410, 118), english, f"{KO} {KO}"),
    ])

    assert result.replaced + result.kept == 1                   # 자리가 없으면 원문을 남긴다
    below = [y for y in levels if y > 120]
    for span in _korean_spans(exported[0]):
        ink = _ink(span)
        assert not any(ink.y0 < y < ink.y1 for y in below), ink


def test_paragraph_on_widely_spaced_rules_does_not_grow_over_the_next_ones(tmp_path):
    """글자 한 줄보다 넓게 놓인 가로줄은 여러 줄을 지나도 빗금이 아니라 괘선이다."""
    doc = fitz.open()
    page = doc.new_page()
    for y in range(85, 300, 18):
        page.draw_line((50, y), (545, y), color=(0.6, 0.6, 0.6), width=0.5)
    page.insert_textbox((60, 100, 535, 180), f"{EN} {EN}", fontsize=11)
    result, exported = _build(tmp_path, doc, [
        ("text", (60, 100, 535, 160), f"{EN} {EN}", " ".join([KO] * 4)),
    ])

    assert result.replaced + result.kept == 1
    assert all(_ink(span).y1 < 175 for span in _korean_spans(exported[0]))   # 원문 바로 아래의 괘선


@pytest.mark.parametrize("lines", [
    # 표의 가로 괘선, 눈금 격자
    [((50, 85 + 18 * i), (545, 85 + 18 * i)) for i in range(12)],
    [((50, 90 + 30 * i), (545, 90 + 30 * i)) for i in range(9)]
    + [((50 + 45 * i, 90), (50 + 45 * i, 330)) for i in range(12)],
    # 도해의 성긴 사선
    [((30 + 30 * i, 220), (130 + 30 * i, 60)) for i in range(10)],
])
def test_rules_under_the_text_are_still_obstacles(tmp_path, lines):
    doc = fitz.open()
    page = doc.new_page()
    for start, end in lines:
        page.draw_line(start, end, color=(0.6, 0.6, 0.6), width=0.5)
    page.insert_text((60, 116), "Latency of the held out data set", fontsize=11)
    result, exported = _build(tmp_path, doc, [
        ("text", (60, 105, 230, 119), "Latency of the held out data set", "지연 시간"),
    ])
    for span in _korean_spans(exported[0]):
        ink = _ink(span)
        for (x0, y0), (x1, y1) in lines:
            if x0 != x1:
                rise = (y1 - y0) / (x1 - x0)
                assert not any(
                    ink.y0 < y0 + rise * (x - x0) < ink.y1
                    for x in range(int(max(x0, ink.x0)), int(min(x1, ink.x1)) + 1)
                ), ink
    assert result.replaced + result.kept == 1
