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
    # 자릿수 구분·전각·소수 표기
    ("25000", "25,000"), ("12 300 rows", "12,300행"), ("10\u202f000", "10,000"), ("5.0", "5"),
    (".95", "0.95"), ("0,95", "0.95"), ("0.95", "０．９５"), ("128,256,512", "128, 256, 512"),
    ("Python 3.11.4", "Python 3.11.4"),
    # 범위
    ("10-20 million", "1,000만~2,000만"), ("100K-200K", "10~20만"), ("10 to 20 ms", "10~20ms"),
    ("20 000 to 30 000", "2만~3만"),
    # 날짜·시각·연도·서수
    ("Oct 5", "10월 5일"), ("Oct 12, 2021", "2021년 10월 12일"), ("12.05.2021", "2021년 5월 12일"),
    ("5:30 PM", "17:30"), ("11 PM", "23시"), ("17:30", "오후 5시 30분"), ("the 1990s", "1990년대"),
    ("the 90s", "1990년대"), ("FY21", "2021 회계연도"), ("2019-20", "2019~2020년"),
    ("2019–2020", "2019~20년"), ("21st century", "21세기"), ("10th", "열 번째"),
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
])
def test_바뀌거나_사라진_숫자를_잡는다(source, output):
    assert numbers_differ(source, output)


def test_표는_같은_값의_개수까지_본다():
    assert numbers_differ("12 12 13", "12 13 13", repeated=True)
    assert not numbers_differ("12 12 13", "12 13 13")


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


def test_참조와_수식_안의_숫자는_본문_숫자가_아니다():
    source = "As Figure 2 and Figure 21 show, $x_{12}$ grows with 64 heads."
    mapping = mask(source)[1]
    good = "Figure 2와 Figure 21에서 보듯 $x_{12}$는 헤드 64개에서 커진다."
    assert not numbers_changed(source, good, mapping)
    assert numbers_changed(source, good.replace("64", "46"), mapping)
