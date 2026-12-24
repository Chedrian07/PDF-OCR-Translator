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
