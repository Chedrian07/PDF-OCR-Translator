"""영역 구조(region_rescue) 단위 테스트 — 합성 페이지 + 가짜 영역 OCR.

검은 막대가 텍스트 줄이다. 가짜 OCR은 크롭에 완전히 들어온 줄을 모델처럼 읽기 순서대로
`<BLOCK>text[크롭 대비 0~999]<FORK>줄 이름`으로 낸다. 함정 줄이 크롭에 있으면 그 앞 줄들과
함정 줄의 머리까지 내고 루프로 멈춘다 — 실측 SGLang 출력과 같은 모양이다.
"""

import pytest
from PIL import Image, ImageDraw

from app.engine.region_rescue import (
    PAD,
    UNREADABLE_FILLED,
    UNREADABLE_REGION_TEXT,
    UNREADABLE_TEXT,
    Block,
    InkMap,
    Rect,
    RegionOutput,
    RescueFailed,
    column_regions,
    parse_blocks,
    rescue_page,
    sane,
)


def _page(lines=20, columns=1, width=1000, line_h=20, gap=20, top=60, figure=None):
    height = top * 2 + lines * (line_h + gap)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    geometry = []  # (name, box px), in the model's reading order
    spans = (
        [(80, width - 80)] if columns == 1
        else [(60, width // 2 - 40), (width // 2 + 40, width - 60)]
    )
    for column, (x0, x1) in enumerate(spans):
        for i in range(lines):
            y0 = top + i * (line_h + gap)
            box = (x0, y0, x1, y0 + line_h)
            draw.rectangle(box, fill="black")
            geometry.append((f"{'LR'[column]}{i}", box))
    if figure is not None:
        draw.rectangle(figure, fill="black")
    return image, geometry


class FakeRegionOCR:
    def __init__(self, geometry, traps=(), readable_alone=(), whole_box_first=False):
        self.geometry = geometry
        self.traps = set(traps)
        self.readable_alone = set(readable_alone)
        self.whole_box_first = whole_box_first
        self.calls = []

    def __call__(self, crop, rect, pad):
        self.calls.append(rect)
        inside = [
            (name, box) for name, box in self.geometry
            if box[0] >= rect.x0 and box[2] <= rect.x1 and box[1] >= rect.y0 and box[3] <= rect.y1
        ]
        width, height = crop.size

        def header(box):
            x0 = (box[0] - rect.x0 + pad) / width * 999
            y0 = (box[1] - rect.y0 + pad) / height * 999
            x1 = (box[2] - rect.x0 + pad) / width * 999
            y1 = (box[3] - rect.y0 + pad) / height * 999
            return f"<BLOCK>text[{int(x0)}, {int(y0)}, {int(x1)}, {int(y1)}]<FORK>"

        names = [name for name, _ in inside]
        trap = next((name for name in names if name in self.traps), None)
        if trap is None or (names == [trap] and trap in self.readable_alone):
            return RegionOutput(True, "<PAGE>" + "\n".join(header(b) + n for n, b in inside))
        out = []
        if self.whole_box_first and len(inside) > 1:
            out.append(header((inside[0][1][0], inside[0][1][1], inside[-1][1][2], inside[-1][1][3]))
                       + "everything at once")
        for name, box in inside:
            if name == trap:
                out.append(header(box) + "x x x x x x")
                break
            out.append(header(box) + name)
        return RegionOutput(False, "<PAGE>" + "\n".join(out), "loop")


def _texts(result):
    return [b.split("<FORK>", 1)[1] for b in result.raw.split("\n") if "<FORK>" in b]


def test_a_page_that_reads_cleanly_is_returned_as_is():
    image, geometry = _page()
    ocr = FakeRegionOCR(geometry)
    result = rescue_page(image, ocr, max_calls=10)
    assert _texts(result) == [name for name, _ in geometry]
    assert result.calls == 1 and result.unreadable == 0


def test_a_small_looping_block_is_isolated_and_reading_resumes_below_it():
    image, geometry = _page()
    ocr = FakeRegionOCR(geometry, traps={"L7"}, readable_alone={"L7"})
    result = rescue_page(image, ocr, max_calls=10)
    assert _texts(result) == [name for name, _ in geometry]  # 순서 그대로, 빠짐 없음
    assert result.unreadable == 0
    # 전체 → 함정 줄 단독 → 그 아래 나머지: 이미 끝낸 L0~L6은 다시 읽지 않는다
    assert result.calls == 3
    # 함정 줄 단독 크롭은 그 줄의 잉크를 통째로 덮는다(위아래 흰 여백은 크롭에 두른다)
    assert ocr.calls[1].y0 <= geometry[7][1][1] and ocr.calls[1].y1 > geometry[7][1][3]


def _marker_lines(result):
    lines = result.raw.split("\n")
    i = next(i for i, b in enumerate(lines) if "<BLOCK>unreadable[" in b)
    return lines[i - 1], lines[i]


def _box(line):
    return [int(v) for v in line.split("[", 1)[1].split("]", 1)[0].split(",")]


def test_a_line_that_still_loops_alone_becomes_its_original_image_and_a_note():
    image, geometry = _page()
    ocr = FakeRegionOCR(geometry, traps={"L12"})
    result = rescue_page(image, ocr, max_calls=20)
    expected = []
    for name, _ in geometry:
        expected += ["", UNREADABLE_TEXT] if name == "L12" else [name]
    assert _texts(result) == expected
    assert result.unreadable == 1 and result.filled == 0
    assert 0 < result.unreadable_share < 0.05
    # 원본 줄 이미지(내용 없는 image — 벤더 크롭 경로가 잘라 낸다) + 전용 라벨 안내, 같은 상자.
    # 전용 라벨이라 번역 PDF가 원문 줄을 지우고 안내문을 조판하지 않는다(pdf_export 교체 대상 아님)
    crop, note = _marker_lines(result)
    assert crop.startswith("<BLOCK>image[") and _box(crop) == _box(note)
    # 상자는 그 줄의 잉크를 여백과 함께 덮되 이웃 줄(L11 아래 520, L13 위 580)에 닿지 않고,
    # 가로는 잉크 폭만 덮는다(전폭 0~999가 아니다)
    x0, y0, x1, y1 = _box(note)
    top, bottom = y0 / 999 * image.height, y1 / 999 * image.height
    assert 520 < top <= 537 and 563 <= bottom < 580
    assert 70 <= x0 < 80 and 920 < x1 / 999 * image.width < 935


def test_an_unreadable_line_crop_stops_halfway_to_a_tight_neighbour():
    # 줄 간격 8px, 위 줄의 드문 획 끝 두 점이 아래 줄 3px 위까지 내려온다(줄 판정의 잡티 허용치
    # 아래라 '빈 행'으로 보인다) — 크롭에 들면 안 된다
    image, geometry = _page(gap=8)
    l12, l13 = (box for name, box in geometry if name in ("L12", "L13"))
    stroke = l12[1] - 3
    ImageDraw.Draw(image).line([(300, l12[1] - 8), (300, stroke)], fill="black", width=1)
    ocr = FakeRegionOCR(geometry, traps={"L12"})
    result = rescue_page(image, ocr, max_calls=20)
    _, note = _marker_lines(result)
    _, y0, _, y1 = _box(note)
    top, bottom = y0 / 999 * image.height, y1 / 999 * image.height
    assert stroke < top + 0.5 <= l12[1] and l12[3] <= bottom - 0.5 <= l13[1] - 2


def test_markers_are_set_apart_from_their_neighbours_by_blank_lines():
    image, geometry = _page()
    ocr = FakeRegionOCR(geometry, traps={"L12"})
    raw = rescue_page(image, ocr, max_calls=20).raw
    # 앞 문단 뒤 빈 줄 → 이미지 → 안내 인용 → 빈 줄 → 다음 줄 (인용이 다음 줄을 삼키지 않게)
    assert "L11\n\n<BLOCK>image[" in raw
    assert f"{UNREADABLE_TEXT}\n\n<BLOCK>text[" in raw


def test_the_source_text_of_an_unreadable_line_rides_on_its_note():
    image, geometry = _page()
    ocr = FakeRegionOCR(geometry, traps={"L12"})
    asked = []

    def line_text(boxes):
        asked.append(boxes)
        return ["$a <FORK> b$\n  <PAGE>c"]

    result = rescue_page(image, ocr, max_calls=20, line_text=line_text)
    assert len(asked) == 1 and len(asked[0]) == 1  # 인식 불가 줄 상자만, 한 번에
    crop, note = _marker_lines(result)
    assert list(asked[0][0]) == pytest.approx(_box(note), abs=1)
    assert result.filled == 1
    # 한 줄로 접고 블록 문법을 무력화한다 — 채운 텍스트가 새 블록·페이지를 만들지 않는다
    assert note.split("<FORK>", 1)[1] == UNREADABLE_FILLED + "$a ⟨FORK> b$ ⟨PAGE>c"
    assert result.raw.count("<FORK>") == 21 and result.raw.count("<PAGE>") == 1


@pytest.mark.parametrize("answer", [[""], [], ["a", "b"]])
def test_a_line_without_usable_source_text_keeps_the_image_only_note(answer):
    image, geometry = _page()
    ocr = FakeRegionOCR(geometry, traps={"L12"})
    result = rescue_page(image, ocr, max_calls=20, line_text=lambda boxes: answer)
    assert result.filled == 0 and _marker_lines(result)[1].endswith(UNREADABLE_TEXT)


def test_the_source_text_hook_is_not_called_when_every_line_was_read():
    image, geometry = _page()
    ocr = FakeRegionOCR(geometry, traps={"L7"}, readable_alone={"L7"})

    def line_text(boxes):
        raise AssertionError("called")

    result = rescue_page(image, ocr, max_calls=10, line_text=line_text)
    assert result.unreadable == 0 and result.filled == 0


def test_a_whole_box_block_that_overlaps_its_own_lines_is_not_trusted():
    image, geometry = _page()
    ocr = FakeRegionOCR(geometry, traps={"L5"}, readable_alone={"L5"}, whole_box_first=True)
    result = rescue_page(image, ocr, max_calls=20)
    texts = _texts(result)
    assert "everything at once" not in texts            # 겹치는 통째 블록은 버리고 나눠 읽었다
    assert texts == [name for name, _ in geometry]


def test_a_large_region_that_cannot_be_cut_fails_the_rescue():
    # 줄 사이에 빈 행이 없는 큰 덩어리(그림·잡티 스캔) 안의 루프 — 절반을 비운 채 살리지 않는다
    figure = (80, 300, 920, 700)
    image, geometry = _page(lines=20, figure=figure)
    geometry = [g for g in geometry if g[1][3] < figure[1] or g[1][1] > figure[3]]
    geometry.insert(next(i for i, g in enumerate(geometry) if g[1][1] > figure[3]), ("FIG", figure))
    ocr = FakeRegionOCR(geometry, traps={"FIG"})
    with pytest.raises(RescueFailed):
        rescue_page(image, ocr, max_calls=30)


def test_the_call_budget_fails_the_rescue_instead_of_blanking_lines():
    image, geometry = _page()
    ocr = FakeRegionOCR(geometry, traps={"L3", "L9", "L15"})
    with pytest.raises(RescueFailed):
        rescue_page(image, ocr, max_calls=3)
    assert len(ocr.calls) == 3


def test_the_deadline_fails_the_rescue():
    image, geometry = _page()
    ocr = FakeRegionOCR(geometry, traps={"L3"})
    with pytest.raises(RescueFailed):
        rescue_page(image, ocr, max_calls=50, deadline=lambda: len(ocr.calls) >= 1)


def test_two_column_pages_are_solved_column_by_column_in_reading_order():
    # 왼쪽 단 중간의 루프 — 전폭 이어 읽기면 오른쪽 단 윗부분(R0~R6)을 건너뛰고,
    # 전폭 자르기면 L·R가 섞인다. 단마다 따로 풀어 왼쪽 전부 → 오른쪽 전부.
    image, geometry = _page(columns=2)
    ocr = FakeRegionOCR(geometry, traps={"L7"}, readable_alone={"L7"})
    result = rescue_page(image, ocr, max_calls=20)
    assert _texts(result) == [name for name, _ in geometry]


def test_column_regions_only_splits_pages_with_a_gutter():
    single, _ = _page()
    double, _ = _page(columns=2)
    assert len(column_regions(InkMap(single), Rect(0, 0, *single.size))) == 1
    regions = column_regions(InkMap(double), Rect(0, 0, *double.size))
    assert len(regions) == 2 and regions[0].x1 <= regions[1].x0


def test_middle_cut_lands_between_lines():
    image, geometry = _page(lines=6)
    ink = InkMap(image)
    cut = ink.middle_cut(Rect(0, 0, *image.size))
    assert all(not (box[1] <= cut < box[3]) for _, box in geometry)


def test_parse_blocks_maps_padded_crop_boxes_to_page_coordinates():
    rect = Rect(0, 500, 1000, 700)
    crop_size = (1000 + 2 * 48, 200 + 2 * 48)
    # 페이지 px (100, 550)-(900, 570)을 크롭(여백 48) 대비 0~999로 쓴 출력
    x0, y0 = (100 + 48) / crop_size[0] * 999, (50 + 48) / crop_size[1] * 999
    x1, y1 = (900 + 48) / crop_size[0] * 999, (70 + 48) / crop_size[1] * 999
    raw = f"<PAGE><BLOCK>text[{x0:.0f}, {y0:.0f}, {x1:.0f}, {y1:.0f}]<FORK>hello"
    (block,) = parse_blocks(raw, rect, crop_size, 48, (1000, 2000))
    assert block.text == "hello"
    assert block.box[0] == pytest.approx(100 / 1000 * 999, abs=2)
    assert block.box[1] == pytest.approx(550 / 2000 * 999, abs=2)
    assert block.box[3] == pytest.approx(570 / 2000 * 999, abs=2)


def test_sane_rejects_a_block_that_swallows_another():
    whole = Block("other", "", (0, 0, 999, 999), "all")
    line = Block("text", "", (10, 10, 900, 30), "line")
    assert sane([line, Block("text", "", (10, 40, 900, 60), "next")])
    assert not sane([whole, line])


def test_an_empty_result_is_a_failure():
    image = Image.new("RGB", (400, 400), "white")
    ImageDraw.Draw(image).rectangle((50, 50, 350, 70), fill="black")

    def nothing(crop, rect, pad):
        return RegionOutput(True, "<PAGE>")

    with pytest.raises(RescueFailed):
        rescue_page(image, nothing, max_calls=5)


def test_a_looping_last_line_is_kept_even_with_the_page_margin_below_it():
    image, geometry = _page()
    tall = Image.new("RGB", (image.width, image.height + 300), "white")
    tall.paste(image, (0, 0))
    result = rescue_page(tall, FakeRegionOCR(geometry, traps={"L0", "L19"}), max_calls=40)
    assert _texts(result).count(UNREADABLE_TEXT) == 2 and result.unreadable == 2
    assert _texts(result)[2:-2] == [f"L{i}" for i in range(1, 19)]


# ── 정상 종료했는데 내용이 없는 영역 ─────────────────────────────────────────────
def _glyph_page(lines=12, **kwargs):
    """줄마다 글자처럼 끊긴 획이 있는 페이지 — 위 _page의 채운 막대는 장식(띠)과 구별되지 않는다."""
    image, geometry = _page(lines=lines, **kwargs)
    draw = ImageDraw.Draw(image)
    for _, (x0, y0, x1, y1) in geometry:
        for x in range(x0 + 7, x1, 12):
            draw.rectangle((x, y0, x + 4, y1), fill="white")
    return image, geometry


class SilentRegionOCR(FakeRegionOCR):
    """전체 페이지는 루프, silent(영역, 여백)인 크롭은 정상 종료하되 raw만 낸다."""

    def __init__(self, geometry, silent, raw="<PAGE>"):
        super().__init__(geometry)
        self.silent, self.raw, self.pads = silent, raw, []

    def __call__(self, crop, rect, pad):
        self.pads.append(pad)
        output = super().__call__(crop, rect, pad)
        if len(self.calls) == 1:
            return RegionOutput(False, "<PAGE>", "loop")
        return RegionOutput(True, self.raw) if self.silent(rect, pad) else output


def test_an_inked_region_that_comes_back_empty_is_read_again_in_smaller_cuts():
    image, geometry = _glyph_page()
    ocr = SilentRegionOCR(geometry, lambda rect, pad: rect.y0 == 0 and rect.y1 > 250)
    result = rescue_page(image, ocr, max_calls=10)
    assert _texts(result) == [name for name, _ in geometry]
    assert result.unreadable == 0 and result.calls == 5  # 전체, 위(빈 결과), 위의 두 반쪽, 아래


@pytest.mark.parametrize("raw", ["<PAGE>", "<PAGE><BLOCK>text[10, 10, 900, 900]<FORK>\n"])
def test_an_inked_region_that_stays_empty_is_kept_as_its_original_image(raw):
    image, geometry = _glyph_page()
    middle = image.height // 2
    ocr = SilentRegionOCR(geometry, lambda rect, pad: rect.y1 <= middle + 20, raw)

    def line_text(boxes):
        raise AssertionError("문단은 원본 텍스트로 채우지 않는다")

    result = rescue_page(image, ocr, max_calls=10, line_text=line_text)
    texts = _texts(result)
    assert texts[-6:] == [f"L{i}" for i in range(6, 12)]     # 읽은 아래쪽은 그대로
    assert texts[:-6] == ["", UNREADABLE_REGION_TEXT]          # 다시 자른 두 조각은 이미지 하나로
    assert result.unreadable == 6 and result.filled == 0       # 6줄 — 호출자가 경고로 알린다
    assert result.unreadable_share == pytest.approx(6 * 21 / image.height, abs=0.01)


def test_a_single_empty_line_is_read_once_more_with_a_wider_margin():
    image, geometry = _glyph_page(lines=2, gap=300)
    ocr = SilentRegionOCR(geometry, lambda rect, pad: rect.y0 == 0 and pad == PAD)
    result = rescue_page(image, ocr, max_calls=10)
    assert _texts(result) == ["L0", "L1"] and result.unreadable == 0
    assert ocr.pads == [0, PAD, PAD, 3 * PAD]  # 다른 영역을 다 읽은 뒤에 다시 읽는다

    ocr = SilentRegionOCR(geometry, lambda rect, pad: rect.y0 == 0)
    result = rescue_page(image, ocr, max_calls=10)
    assert _texts(result) == ["", UNREADABLE_TEXT, "L1"] and result.unreadable == 1
    assert len(ocr.calls) == 4


def test_a_page_that_ends_normally_without_text_is_cut_and_read_again():
    image, geometry = _glyph_page()

    class EmptyPage(FakeRegionOCR):
        def __call__(self, crop, rect, pad):
            output = super().__call__(crop, rect, pad)
            return RegionOutput(True, "<PAGE>") if len(self.calls) == 1 else output

    result = rescue_page(image, EmptyPage(geometry), max_calls=10)
    assert _texts(result) == [name for name, _ in geometry]


def test_a_page_without_a_single_read_character_is_not_recovered():
    image, _ = _glyph_page()
    with pytest.raises(RescueFailed):
        rescue_page(image, lambda *_: RegionOutput(True, "<PAGE>"), max_calls=10)


def test_the_extra_read_of_an_empty_region_never_costs_the_rest_of_the_page():
    image, geometry = _glyph_page()
    middle = image.height // 2
    # 마지막 호출이 빈 위쪽을 다시 읽는 데 쓰인다 — 구조 전체를 버리지 않고 그 조각만 남긴다
    below = Rect(0, middle, image.width, image.height)
    ocr = SilentRegionOCR(geometry, lambda rect, pad: rect.y0 >= below.y0 - 20)
    result = rescue_page(image, ocr, max_calls=3)
    assert _texts(result)[:6] == [f"L{i}" for i in range(6)]
    assert result.unreadable == 6 and result.calls == 3


@pytest.mark.parametrize("limit", ["calls", "time"])
@pytest.mark.parametrize("budget, lost", [(3, 6), (4, 4), (5, 0)])
def test_an_empty_region_is_read_again_only_after_every_other_region(limit, budget, lost):
    # 빈 위쪽을 먼저 다시 읽으면 예산이 끝나 읽을 수 있는 아래쪽까지 페이지 전체를 잃는다
    image, geometry = _glyph_page()
    middle = image.height // 2
    ocr = SilentRegionOCR(geometry, lambda rect, pad: rect.y0 == 0 and rect.y1 > middle - 50)
    result = rescue_page(
        image, ocr, max_calls=budget if limit == "calls" else 40,
        deadline=lambda: limit == "time" and len(ocr.calls) >= budget,
    )
    texts = _texts(result)
    assert texts[-6:] == [f"L{i}" for i in range(6, 12)]
    assert [t for t in texts[:-6] if t.startswith("L")] == [f"L{i}" for i in range(6 - lost)]
    assert result.unreadable == lost and result.calls == budget


def test_a_part_that_comes_back_empty_during_the_extra_read_is_not_dropped():
    image, geometry = _glyph_page()

    class Nested(FakeRegionOCR):
        def __call__(self, crop, rect, pad):
            output = super().__call__(crop, rect, pad)
            inside = [n for n, box in geometry if box[1] >= rect.y0 and box[3] <= rect.y1]
            if len(inside) == 12 or inside == ["L2", "L3", "L4", "L5"]:
                return RegionOutput(False, "<PAGE>", "loop")
            empty = inside in ([f"L{i}" for i in range(6)], ["L2", "L3"])
            return RegionOutput(True, "<PAGE>") if empty else output

    result = rescue_page(image, Nested(geometry), max_calls=20)
    assert _texts(result) == [name for name, _ in geometry]
    assert result.unreadable == 0 and result.calls == 9


@pytest.mark.parametrize("later", [True, False], ids=["read-later", "never-read"])
def test_an_isolated_loop_block_that_comes_back_empty_is_not_dropped(later):
    image, geometry = _glyph_page()
    y0, y1 = geometry[5][1][1], geometry[5][1][3]

    class EmptyTrap(FakeRegionOCR):
        def __call__(self, crop, rect, pad):
            output = super().__call__(crop, rect, pad)
            alone = rect.y0 > y0 - 40 and rect.y1 < y1 + 40
            return RegionOutput(True, "<PAGE>") if alone and (pad == PAD or not later) else output

    ocr = EmptyTrap(geometry, traps={"L5"}, readable_alone={"L5"})
    result = rescue_page(image, ocr, max_calls=10)
    middle = ["L5"] if later else ["", UNREADABLE_TEXT]
    assert _texts(result) == (
        [f"L{i}" for i in range(5)] + middle + [f"L{i}" for i in range(6, 12)]
    )
    assert result.unreadable == (0 if later else 1) and result.calls == 4


def test_a_loop_in_the_extra_read_of_an_empty_region_does_not_fail_the_page():
    image, geometry = _glyph_page()
    middle = image.height // 2

    class LoopsLater(FakeRegionOCR):
        def __call__(self, crop, rect, pad):
            output = super().__call__(crop, rect, pad)
            if len(self.calls) == 1:
                return RegionOutput(False, "<PAGE>", "loop")
            if rect.y0 < middle - 20:
                return output
            return RegionOutput(len(self.calls) == 3, "<PAGE>", "loop")

    result = rescue_page(image, LoopsLater(geometry), max_calls=5)
    assert _texts(result) == [f"L{i}" for i in range(6)] + ["", UNREADABLE_REGION_TEXT]
    assert result.unreadable == 6


def test_a_boxed_paragraph_is_not_treated_as_one_line():
    # 테두리 때문에 모든 행에 잉크가 있어 줄이 하나로 보이는 상자
    image, geometry = _glyph_page()
    ImageDraw.Draw(image).rectangle((60, 50, 940, 290), outline="black", width=3)
    ocr = SilentRegionOCR(geometry, lambda rect, pad: rect.y0 < 280)
    result = rescue_page(image, ocr, max_calls=10, line_text=lambda boxes: ["folded"] * len(boxes))
    assert UNREADABLE_REGION_TEXT in result.raw and "folded" not in result.raw
    assert result.unreadable_share > 0.3


def test_text_without_a_block_header_is_kept():
    image, geometry = _glyph_page()
    middle = image.height // 2
    ocr = SilentRegionOCR(
        geometry, lambda rect, pad: rect.y1 <= middle + 20, "<PAGE>upper half without a header",
    )
    result = rescue_page(image, ocr, max_calls=10)
    assert _texts(result) == ["upper half without a header"] + [f"L{i}" for i in range(6, 12)]
    # 영역의 잉크만 덮는다 — 페이지 전체 상자면 레이아웃·번역 PDF가 아래쪽까지 덮는다
    x0, y0, x1, y1 = _box(result.raw.split("\n")[0])
    assert y0 == pytest.approx(60 / image.height * 999, abs=2)
    assert y1 == pytest.approx(geometry[5][1][3] / image.height * 999, abs=3)
    assert x0 == pytest.approx(80, abs=2) and x1 < 925


@pytest.mark.parametrize("raw, texts", [
    ("<PAGE>loose first\n<BLOCK>text[80, 500, 900, 600]<FORK>second", ["loose first", "second"]),
    ("<PAGE><BLOCK>text<FORK>no coordinates", ["no coordinates"]),
    ("<PAGE><BLOCK>text[1, 2]<FORK>two coordinates", ["two coordinates"]),
    ("<PAGE>the literal <BLOCK> token marks a block", ["the literal <BLOCK> token marks a block"]),
])
def test_loose_text_and_broken_headers_do_not_cover_the_page(raw, texts):
    image, _ = _glyph_page()
    result = rescue_page(image, lambda *_: RegionOutput(True, raw), max_calls=3)
    assert _texts(result) == texts
    boxes = [_box(line) for line in result.raw.split("\n")]
    assert all(box != [0, 0, 999, 999] for box in boxes)
    assert all(a[3] <= b[1] for a, b in zip(boxes, boxes[1:]))


def _ornaments(kind):
    """위쪽은 장식, 아래쪽은 글 여섯 줄인 페이지."""
    image, geometry = _glyph_page()
    middle = image.height // 2
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, middle - 1), fill="white")
    if kind == "rules":
        for y in (100, 180, 182):
            draw.line((80, y, 920, y), fill="black", width=2)
    elif kind == "frame":
        draw.rectangle((80, 40, 920, middle - 30), outline="black", width=3)
    elif kind == "band":
        draw.rectangle((80, 60, 920, 160), fill="black")
    elif kind == "dashes":
        for x in range(80, 920, 20):
            draw.line((x, 150, x + 10, 150), fill="black", width=1)
    return image, geometry[6:], middle


@pytest.mark.parametrize("kind", ["rules", "frame", "band", "dashes"])
def test_a_region_with_only_rules_or_frames_may_be_empty(kind):
    image, geometry, middle = _ornaments(kind)

    class Ornament(FakeRegionOCR):
        def __call__(self, crop, rect, pad):
            output = super().__call__(crop, rect, pad)
            return RegionOutput(False, "<PAGE>", "loop") if len(self.calls) == 1 else output

    result = rescue_page(image, Ornament(geometry), max_calls=20)
    assert _texts(result) == [name for name, _ in geometry]
    assert result.unreadable == 0


def test_white_text_on_a_dark_band_is_not_an_ornament():
    image, _ = _page(lines=1, line_h=60)
    draw = ImageDraw.Draw(image)
    for x in range(200, 700, 12):
        draw.rectangle((x, 80, x + 5, 100), fill="white")
    ink = InkMap(image)
    assert ink.has_text(Rect(0, 0, *image.size))


def test_a_region_read_as_a_picture_is_not_empty():
    image, geometry = _glyph_page()
    middle = image.height // 2
    raw = "<PAGE><BLOCK>figure[80, 80, 900, 900]<FORK>\n"
    ocr = SilentRegionOCR(geometry, lambda rect, pad: rect.y1 <= middle + 20, raw)
    result = rescue_page(image, ocr, max_calls=10)
    assert result.calls == 3 and result.unreadable == 0
    assert "<BLOCK>figure[" in result.raw


# ── 예산이 끝나도 읽은 내용을 두는 엔진(CPU) ────────────────────────────────────
def test_keep_partial_leaves_the_unread_rest_as_its_original_image():
    image, geometry = _glyph_page(lines=20)
    ocr = FakeRegionOCR(geometry, traps={"L9"}, readable_alone={"L9"})
    result = rescue_page(image, ocr, max_calls=2, keep_partial=True)
    texts = _texts(result)
    assert texts == [f"L{i}" for i in range(10)] + ["", UNREADABLE_REGION_TEXT]
    assert result.unreadable == 10 and result.calls == 2
    assert result.unreadable_share == pytest.approx(10 * 21 / image.height, abs=0.01)


def test_keep_partial_still_fails_a_page_that_was_not_read_at_all():
    image, _ = _glyph_page()
    with pytest.raises(RescueFailed):
        rescue_page(
            image, lambda *_: RegionOutput(False, "<PAGE>", "time"), max_calls=1, keep_partial=True,
        )
