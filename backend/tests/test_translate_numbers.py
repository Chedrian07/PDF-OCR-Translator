"""원문과 번역문의 숫자 대조 — 바뀐 값은 잡고, 표기만 달라진 값은 지나간다."""

import json
import pathlib

import pytest

from app.translate.masking import mask, numbers_changed, untranslated_reason
from app.translate.numbers import numbers_differ

_PAIRS = pathlib.Path(__file__).parent / "fixtures" / "real_translation_pairs.json"


@pytest.mark.parametrize(("source", "output"), [
    # 배수와 만 단위
    ("300K", "30만"), ("300K tokens", "300K 토큰"), ("2 million", "200만"), ("2 million", "2백만"),
    ("1.5 billion", "15억"), ("$2.3M", "230만 달러"), ("1,000 runs", "1천 회"), ("10,000", "1만"),
    ("25,000 users", "2만 5천 명"), ("25,000 users", "2만 5,000명"), ("350 million", "3억 5천만"),
    ("1.2 trillion", "1조 2,000억"), ("175B parameters", "1,750억 개"), ("7B", "70억"),
    ("1e6 steps", "100만 스텝"), ("300 K", "300켈빈"), ("1,00,000", "10만"),
    ("1 million tokens", "백만 토큰"), ("1M", "약 백만 개"), ("1,000 runs", "천 번"), ("100M", "1억"),
    ("45 million", "사천오백만"), ("1,000 users", "천명이"), ("100 or more", "백 이상"), ("10 samples", "열 개"),
    # 자릿수 구분·전각·소수 표기
    ("25000", "25,000"), ("12 300 rows", "12,300행"), ("10\u202f000", "10,000"), ("5.0", "5"), ("1.000.000", "1,000,000"),
    (".95", "0.95"), ("0,95", "0.95"), ("0.95", "０．９５"), ("128,256,512", "128, 256, 512"),
    ("Python 3.11.4", "Python 3.11.4"),
    # 지수 표기
    ("1e-4", "0.0001"), ("1e-4", "10^-4"), ("1e-4", "10^{-4}"), ("3e-4", "3 × 10⁻⁴"), ("3 × 10-4", "3×10^-4"),
    ("2.5e−3", "2.5e-3"), ("10^6", "100만"), ("1e6 steps", "1e6스텝"), ("1e-4 to 1e-3", "1e-4~1e-3"),
    # 범위
    ("pp. 123–45", "123–145쪽"), ("10-20 million", "1,000만~2,000만"), ("100K-200K", "10~20만"), ("10 to 20 ms", "10~20ms"),
    ("20 000 to 30 000", "2만~3만"),
    # 날짜·시각·연도·서수
    ("Oct 5", "10월 5일"), ("Oct 12, 2021", "2021년 10월 12일"), ("12.05.2021", "2021년 5월 12일"),
    ("5:30 PM", "17:30"), ("11 PM", "23시"), ("17:30", "오후 5시 30분"), ("the 1990s", "1990년대"),
    ("the 90s", "1990년대"), ("FY21", "2021 회계연도"), ("2019-20", "2019~2020년"),
    ("2019–2020", "2019~20년"), ("21st century", "21세기"), ("10th", "열 번째"),
    ("the 21st layer", "스물한 번째 층"), ("the 19th layer", "십구 번째 층"),
    ("12 pm", "정오"), ("12:00 a.m.", "자정"), ("12 noon", "정오"), ("noon to 12 pm", "정오부터 정오까지"),
    # 강조·따옴표로 감싼 낱말 수
    ("**1 million** rows", "**백만** 행"), ('"10,000"', '"만"'),
    # 낱말로 쓴 수와 한 자리 수는 보지 않는다
    ("twelve apples", "사과 12개"), ("3 stages", "세 단계"),
    # 순서
    ("from 12 to 34", "34까지, 12부터"),
])
def test_표기만_달라진_숫자는_같은_값이다(source, output):
    assert not numbers_differ(source, output)
    assert not numbers_differ(source, output, repeated=True)


@pytest.mark.parametrize(("source", "output"), [
    ("92.3", "93.2"), ("256", "512"), ("78.1% and 0.26", "71.8%와 0.62"), ("300K", "300만"),
    ("2 million", "20만"), ("12,000", "12,500"), ("12,000", "1만 5천"), ("1.5 billion", "15만"),
    ("95th", "99번째"), ("2021", "2012"), ("5.0", "5.5"), ("128,256,512", "128, 256, 513"),
    ("350 million", "3억 5백만"), ("16 heads", "헤드"),
    ("1 million", "천만"), ("2 million", "백만"),
    ("1,000", "7,000"), ("2,005", "2,006"), ("1,000 of 1 and 0", "1과 0 중 7,000"),
    # 지수
    ("1e-4", "1e-3"), ("1e-4", "3e-4"), ("5e-2", "2e-5"), ("3 × 10^-4", "3 × 10^-5"), ("10⁻⁴", "10⁻³"),
    # 수를 뜻하는 음절로 시작할 뿐인 낱말
    ("ResNet-50 backbone 100 epochs", "ResNet-50 백본 200 에폭"), ("100 percent", "백분율 90"),
    # 다른 낱말에 붙은 조사 `만`
    ("ImageNet only, 10,000", "ImageNet만, 70,000"), ("(BERT) only 10,000", "(BERT)만 쓴 70,000"),
    ("5% only of 10,000", "70,000 중 5%만"), ("**Ours** only 10,000", "**Ours**만 쓴 70,000"),
    ('"Ours" only 10,000', '"Ours"만 쓴 70,000'), ("ResNet only 10,000", "ResNet만을 쓴 70,000"),
    # `noon`을 옮긴 `정오`는 다른 12를 대신하지 않는다
    ("noon and 12 items", "정오에 17개"), ("at midnight, 12 pm", "자정, 오후 5시"),
    ("10,000 samples were made", "20,000개의 표본을 만들었다"), ("10,000 if any", "만약 있다면 70,000"),
    ("10,000 in 3 years", "3년 만에 70,000"), ("over 10,000 adults", "만 18세 이상 70,000명"),
    ("1,000 slowly", "천천히 7,000"), ("1 trillion conditions", "조건 2조 개"),
    ("the 10th column", "19번째 열"), ("the 10th", "열한 번째"), ("the 19th open layer", "10번째 열린 층"),
])
def test_바뀌거나_사라진_숫자를_잡는다(source, output):
    assert numbers_differ(source, output)


def test_표는_같은_값의_개수까지_본다():
    assert numbers_differ("12 12 13", "12 13 13", repeated=True)
    assert not numbers_differ("12 12 13", "12 13 13")
    # 낱말로 쓴 수 하나는 수 하나만 대신한다
    assert not numbers_differ("1,000 and 1,000", "천 개와 1,000개", repeated=True)
    assert numbers_differ("1,000 and 1,000 and 1,000", "천 개와 1,000개와 7,000개", repeated=True)


@pytest.mark.parametrize(("source", "output"), [
    ("2,000  3,000", "2천  3천"), ("1,000  1,000", "1천  1천"), ("2,000 3,000", "2천 3천"),
    ("3,000  500", "3천  5백"), ("20,000  5,000", "2만  5천"),
])
def test_나란한_칸의_수를_하나로_더하지_않는다(source, output):
    assert not numbers_differ(source, output, repeated=True)


def test_아주_긴_숫자열도_예외_없이_본다():
    assert not numbers_differ("1" * 6000, "1" * 6000)
    assert numbers_differ("1" * 6000, "2" * 6000)


def test_실번역_픽스처에_오탐이_없다():
    pairs = json.loads(_PAIRS.read_text(encoding="utf-8"))
    assert [
        p["src"][:60] for p in pairs if numbers_changed(p["src"], p["out"], mask(p["src"])[1])
    ] == []


@pytest.mark.parametrize("table", [
    "<table><tr><td>Accuracy of the model</td><td>92.3</td></tr></table>",
    "<tr><td>Accuracy of the model</td><td>92.3</td></tr></table>",
    "| Metric name | Value |\n| --- | --- |\n| Accuracy of the model | 92.3 |",
])
def test_표의_숫자가_바뀐_번역은_거부한다(table):
    def translated(value):
        return (
            table.replace("Accuracy of the model", "모델의 정확도").replace("Metric name", "지표 이름")
            .replace("Value", "값").replace("92.3", value)
        )

    mapping = mask(table)[1]
    assert untranslated_reason(table, translated("92.3"), mapping) == ""
    assert untranslated_reason(table, translated("93.2"), mapping) == "number-mismatch"


def _table_reason(cells, translated):
    def table(values, note):
        return f"<table><tr>{''.join(f'<td>{v}</td>' for v in values)}<td>{note}</td></tr></table>"

    source = table(cells, "The remaining rows")
    return untranslated_reason(source, table(translated, "나머지 행"), mask(source)[1])


@pytest.mark.parametrize(("cells", "translated"), [
    (["2,000", "3,000"], ["2천", "3천"]), (["3,000", "500"], ["3천", "5백"]),
    (["20,000", "5,000"], ["2만", "5천"]), (["20,000<br>5,000"], ["2만<br>5천"]),
    (["25,000", "35 million"], ["2만 5천", "3천 5백만"]),
    (["<b>2 million</b>", "<b>2</b> million"], ["<b>200</b>만", "<b>200만</b>"]),
    (["10,000 runs", "ImageNet only"], ["만 번", "ImageNet만"]), (["1 million", "10,000"], ["백만", "만"]),
])
def test_칸마다_한국어로_쓴_수가_맞으면_표를_받는다(cells, translated):
    assert _table_reason(cells, translated) == ""


@pytest.mark.parametrize(("cell", "translated"), [
    ("ImageNet only", "ImageNet만"), ("(BERT) only", "(BERT)만 사용"), ("`bert` only", "`bert`만"),
    ("$x$ only", "$x$만"), ("Table 2 only", "Table 2만"), ("[12] only", "[12]만"),
    ("<b>Ours</b> only", "<b>Ours</b>만"),
])
def test_조사_만은_바뀐_10000을_가리지_않는다(cell, translated):
    assert _table_reason([cell, "10,000"], [translated, "10,000"]) == ""
    assert _table_reason([cell, "10,000"], [translated, "70,000"]) == "number-mismatch"


def test_참조와_수식_안의_숫자는_본문_숫자가_아니다():
    source = "As Figure 2 and Figure 21 show, $x_{12}$ grows with 64 heads."
    mapping = mask(source)[1]
    good = "Figure 2와 Figure 21에서 보듯 $x_{12}$는 헤드 64개에서 커진다."
    assert not numbers_changed(source, good, mapping)
    assert numbers_changed(source, good.replace("64", "46"), mapping)
