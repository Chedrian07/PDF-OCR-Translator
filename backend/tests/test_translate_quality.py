"""번역 실행 단위의 품질 방어 — 전량 거부 중단, 바뀐 숫자, 목록 재시도, 사용량 집계."""

import json
import re
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.pipeline import publication
from app.pipeline.page_index import write_index
from app.translate.client import OpenAICompatClient
from app.translate.engine import run_translation
from app.translate.types import TranslateConfig, TranslateContentRejected, TranslateError
from tests.test_translate_engine import EchoClient, _marker, _report, _run_md, _state, koreanize

PARAGRAPHS = [
    f"Paragraph number {n} explains the training procedure. It also reports the measured loss."
    for n in range(100, 300)
]


@pytest.fixture
def cfg() -> TranslateConfig:
    return TranslateConfig(
        base_url="https://host/v1", api_key="k", model="english-only-model",
        api_mode="chat", concurrency=2, temperature="0", context=False,
    )


class FunctionClient(EchoClient):
    """[번역할 원문]을 함수로 번역하는 가짜 client."""

    def __init__(self, translate):
        super().__init__()
        self._translate = translate
        self.sources = []

    def complete(self, system, user, *, max_tokens):
        src = _marker(user)
        self._count(src is not None)
        if src is None:
            return ""
        with self._count_lock:
            self.sources.append(src)
        return self._translate(src)


def _job(tmp_path, *blocks):
    (tmp_path / "result.md").write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return tmp_path


# ── 모든 번역이 거부될 때 ────────────────────────────────────────────────────

def test_한국어를_못_쓰는_모델이면_초반에_멈춘다(tmp_path, cfg):
    client = FunctionClient(lambda src: src)
    with pytest.raises(TranslateError, match="english-only-model.*한국어를 지원하지 않는"):
        run_translation(_job(tmp_path, *PARAGRAPHS), "ko", cfg, client=client)
    assert client.unit_calls < 60, "문서 전체를 보내기 전에 멈춰야 한다"
    state = _state(tmp_path)
    assert state["status"] == "error" and "english-only-model" in state["error"]
    assert not (tmp_path / "result.ko.md").exists()


@pytest.mark.parametrize("blocks", [
    PARAGRAPHS[:3],
    # 한 단어 제목은 원문 그대로여도 게이트를 통과한다 — 그것만으로 '번역됨'이 되지 않는다
    ["# Introduction", *PARAGRAPHS[:2], "# Conclusion"],
])
def test_짧은_문서도_번역이_하나도_없으면_완료가_아니다(tmp_path, cfg, blocks):
    with pytest.raises(TranslateError, match="english-only-model"):
        run_translation(_job(tmp_path, *blocks), "ko", cfg, client=FunctionClient(lambda src: src))
    assert _state(tmp_path)["status"] == "error"


def test_실패한_재번역은_이전_번역을_지우지_않는다(tmp_path, cfg):
    job = _job(tmp_path, *PARAGRAPHS[:40])
    run_translation(job, "ko", replace(cfg, model="good-model"), client=EchoClient())
    published = publication.last_success(job, "ko", _state(job))
    before = (job / "result.ko.md").read_bytes()

    with pytest.raises(TranslateError):
        run_translation(job, "ko", cfg, client=FunctionClient(lambda src: src), force=True)

    state = _state(job)
    assert state["status"] == "error"
    assert state["last_success"] == published
    assert (job / "result.ko.md").read_bytes() == before


def test_번역이_하나라도_되면_거부가_많아도_끝까지_간다(tmp_path, cfg):
    blocks = ["The first paragraph is translated correctly by the model.", *PARAGRAPHS[:30]]
    client = FunctionClient(lambda src: koreanize(src) if src.startswith("The first") else src)
    result = run_translation(
        _job(tmp_path, *blocks), "ko", replace(cfg, concurrency=1), client=client,
    )
    assert result.status == "done" and result.translated == 1
    assert _report(tmp_path)["kept_reasons"] == {"gate-rejected": 30}


def test_이전_캐시가_적중한_재실행은_새_거부로_멈추지_않는다(tmp_path, cfg):
    job = _job(tmp_path, *PARAGRAPHS[:5])
    run_translation(job, "ko", cfg, client=EchoClient())
    _job(tmp_path, *PARAGRAPHS[:30])
    result = run_translation(job, "ko", replace(cfg, concurrency=1), client=FunctionClient(lambda s: s))
    assert result.status == "done" and result.cached == 5 and len(result.kept_original) == 25


@pytest.mark.parametrize("concurrency", [1, 4])
def test_뒤쪽에_캐시된_번역이_있으면_앞쪽_거부로_멈추지_않는다(tmp_path, cfg, concurrency):
    """앞 문단들만 원문으로 남았던 작업의 재시도 — 캐시를 읽을 차례가 오기 전에 거부가 임계에 닿는다."""
    job = _job(tmp_path, *PARAGRAPHS[:35])
    first = run_translation(
        job, "ko", cfg, client=FunctionClient(lambda s: koreanize(s) if s in PARAGRAPHS[25:35] else ""),
    )
    assert len(first.kept_original) == 25 and first.translated == 10

    result = run_translation(
        job, "ko", replace(cfg, concurrency=concurrency), client=FunctionClient(lambda s: s),
    )
    assert result.status == "done" and result.cached == 10 and len(result.kept_original) == 25
    report = _report(tmp_path)
    assert report["cache_reused"] == 10 and report["cache_rejected"] == 0


def test_다른_모델이_남긴_캐시는_초반_중단을_막지_않는다(tmp_path, cfg):
    job = _job(tmp_path, *PARAGRAPHS)
    run_translation(job, "ko", replace(cfg, model="good-model"), client=EchoClient())
    client = FunctionClient(lambda src: src)
    with pytest.raises(TranslateError, match="english-only-model"):
        run_translation(job, "ko", cfg, client=client)
    assert client.unit_calls < 60


def test_전체_재번역은_이전_캐시가_있어도_초반에_멈춘다(tmp_path, cfg):
    """force는 캐시를 쓰지 않는다 — 읽지 않을 번역을 근거로 문서 전체를 보내지 않는다."""
    job = _job(tmp_path, *PARAGRAPHS)
    run_translation(job, "ko", cfg, client=EchoClient())
    client = FunctionClient(lambda src: src)
    with pytest.raises(TranslateError, match="english-only-model"):
        run_translation(job, "ko", cfg, client=client, force=True)
    assert client.unit_calls < 60


def test_원문_그대로인_제목은_한국어_번역으로_치지_않는다(tmp_path, cfg):
    client = FunctionClient(lambda src: src)
    with pytest.raises(TranslateError, match="english-only-model"):
        run_translation(_job(tmp_path, "# Introduction", *PARAGRAPHS), "ko", cfg, client=client)
    assert client.unit_calls < 60


@pytest.mark.parametrize("blocks", [
    # 번호 없는 서지 항목뿐인 문서
    [f"Smith, J., & Doe, A. ({year}). Deep learning for the analysis of images. Journal of Imaging, 12."
     for year in range(1990, 2020)],
    # 이름·소속뿐인 문서 — 모델이 원문 그대로 돌려주는 것이 맞다
    [f"Jordan Smith{chr(97 + n)}, Example University" for n in range(25)],
    ["result = train(model, data)\nprint(result.loss, result.accuracy)"],
    ["이 문서는 이미 한국어로 쓰여 있다."],
])
def test_원문_그대로가_정상인_문서는_실패가_아니다(tmp_path, cfg, blocks):
    result = run_translation(_job(tmp_path, *blocks), "ko", cfg, client=FunctionClient(lambda s: s))
    assert result.status == "done" and result.translated == 0


def test_모두_콘텐츠_정책으로_거부되면_그_사유를_말한다(tmp_path, cfg):
    def reject(_src):
        raise TranslateContentRejected("번역 API가 이 원문을 콘텐츠 정책 위반 가능성으로 거부했습니다")

    class GlossaryWorks(FunctionClient):
        """용어집 호출은 성공한다 — 엔드포인트는 정상이고 본문만 거부된다."""

        def complete(self, system, user, *, max_tokens):
            return "[]" if _marker(user) is None else super().complete(system, user, max_tokens=max_tokens)

    blocks = ["Gradient Flow Networks help. Gradient Flow Networks work. Gradient Flow Networks win."]
    with pytest.raises(TranslateError, match="콘텐츠 정책 거부") as caught:
        run_translation(_job(tmp_path, *blocks), "ko", cfg, client=GlossaryWorks(reject))
    assert "한국어를 지원하지 않는" not in str(caught.value)


# ── 숫자 ─────────────────────────────────────────────────────────────────────

TABLE = (
    "<table><tr><td>Method name</td><td>Accuracy value</td></tr>"
    "<tr><td>Baseline method</td><td>92.3</td></tr>"
    "<tr><td>Proposed method</td><td>95.1</td></tr></table>"
)
PROSE = "We use a batch size of 256 and reach an accuracy of 78.1% with an F1 score of 0.26."


def test_표의_숫자가_바뀌면_행을_나눠_다시_번역한다(tmp_path, cfg):
    """표 전체를 옮길 때만 숫자를 틀리는 모델 — 나눈 조각의 바른 번역을 쓴다."""
    client = FunctionClient(
        lambda src: koreanize(src).replace("92.3", "93.2") if "95.1" in src else koreanize(src),
    )
    result, report, out = _run_md(tmp_path, cfg, TABLE + "\n", client)
    assert result.kept_original == [] and report["split"] == 1
    assert report["gate_reasons"]["number-mismatch"] >= 1
    assert "92.3" in out and "95.1" in out and "Baseline" not in out


def test_끝내_숫자가_틀린_표는_원문을_두고_캐시하지_않는다(tmp_path, cfg):
    md = f"{TABLE}\n\nThe closing paragraph is translated correctly.\n"
    client = FunctionClient(lambda src: koreanize(src).replace("92.3", "93.2"))
    result, report, out = _run_md(tmp_path, cfg, md, client)
    assert result.kept_original == ["md:0:0"] and TABLE in out
    assert report["kept_reasons"] == {"gate-rejected": 1}
    assert "93.2" not in (tmp_path / "translations/ko/units.json").read_text(encoding="utf-8")


def test_표의_같은_값_가운데_하나만_바뀌어도_받지_않는다(tmp_path, cfg):
    table = TABLE.replace("95.1", "92.3")
    wrong = lambda src: koreanize(src)[::-1].replace("3.29", "2.39", 1)[::-1]  # noqa: E731
    result, report, out = _run_md(tmp_path, cfg, f"{table}\n\nThe closing paragraph is fine.\n", FunctionClient(wrong))
    assert result.kept_original == ["md:0:0"] and table in out
    assert report["gate_reasons"]["number-mismatch"] >= 1


@pytest.mark.parametrize(("source", "wrong"), [("100", "900"), ("10,000", "70,000"), ("1e-4", "1e-3")])
def test_표에_수를_닮은_낱말이_있어도_바뀐_숫자를_잡는다(tmp_path, cfg, source, wrong):
    table = (
        "<table><tr><td>Model backbone</td><td>Samples made</td></tr>"
        f"<tr><td>Proposed method</td><td>{source}</td></tr></table>"
    )

    def translate(src):
        for english, text in (
            ("Model backbone", "모델 백본"), ("Samples made", "만든 표본 수"), ("Proposed method", "제안 방법"),
            (source, wrong),
        ):
            src = src.replace(english, text)
        return koreanize(src) if "<t" not in src else src

    result, _, out = _run_md(
        tmp_path, cfg, f"{table}\n\nThe closing paragraph is fine.\n", FunctionClient(translate),
    )
    assert result.kept_original == ["md:0:0"] and table in out


def test_표기만_달라진_숫자가_있는_표는_번역을_잃지_않는다(tmp_path, cfg):
    table = (
        "<table><tr><td>Released on Oct 5</td><td>300K samples</td></tr>"
        "<tr><td>From 2019-20 onwards</td><td>2 million tokens</td></tr></table>"
    )
    korean = (
        ("Released on Oct 5", "10월 5일 공개"), ("300K samples", "표본 30만 개"),
        ("From 2019-20 onwards", "2019~2020년 이후"), ("2 million tokens", "토큰 200만 개"),
    )

    def translate(src):
        for english, text in korean:
            src = src.replace(english, text)
        return src

    result, _, out = _run_md(tmp_path, cfg, table + "\n", FunctionClient(translate))
    assert result.kept_original == [] and "토큰 200만 개" in out


def test_산문의_바뀐_숫자는_번역을_쓰되_경고한다(tmp_path, cfg):
    wrong = lambda src: koreanize(src).replace("256", "512").replace("78.1", "71.8")  # noqa: E731
    md = f"The first page has no digits at all.\n\n---\n\n{PROSE}\n"
    result, report, out = _run_md(tmp_path, cfg, md, FunctionClient(wrong))
    assert result.status == "done" and result.kept_original == [] and "512" in out
    assert report["number_mismatch"] == {"count": 1, "units": [{"unit": "md:1:0", "page": 2}]}
    [warning] = [w for w in report["warnings"] if "숫자" in w]
    assert "1개" in warning and "2쪽" in warning

    # 캐시에서 다시 쓴 번역에도 경고가 남는다
    result, report, _ = _run_md(tmp_path, cfg, md, EchoClient())
    assert result.cached == 2 and report["number_mismatch"]["count"] == 1


def test_숫자가_같으면_경고가_없다(tmp_path, cfg):
    _, report, _ = _run_md(tmp_path, cfg, PROSE + "\n", EchoClient())
    assert report["number_mismatch"] == {"count": 0, "units": []}
    assert not [w for w in report["warnings"] if "숫자" in w]


# ── 목록 ─────────────────────────────────────────────────────────────────────

WRAPPED = (
    "- The first item of the list wraps\n  onto a second line here.\n"
    "- The second item of the list is short.\n"
)


def _joined(src: str) -> str:
    return re.sub(r"\n[ \t]+(?!-)", " ", koreanize(src))


def test_이어지는_줄을_합친_목록_번역을_쓰고_다시_요청하지_않는다(tmp_path, cfg):
    client = FunctionClient(_joined)
    result, report, out = _run_md(tmp_path, cfg, WRAPPED, client)
    assert result.kept_original == [] and client.unit_calls == 1
    assert out == _joined(WRAPPED)
    again = FunctionClient(_joined)
    result, _, out = _run_md(tmp_path, cfg, WRAPPED, again)
    assert again.unit_calls == 0 and out == _joined(WRAPPED)


def test_항목을_합친_목록은_항목_경계에서_나눠_다시_번역한다(tmp_path, cfg):
    md = "".join(f"{n}. Item number {n} describes one step.\n" for n in range(1, 9))

    def merges_long_lists(src):
        text = koreanize(src)
        return text.replace("\n", " ") if src.count("\n") >= 2 else text

    client = FunctionClient(merges_long_lists)
    result, report, out = _run_md(tmp_path, cfg, md, client)
    assert result.kept_original == [] and report["split"] == 1
    assert client.unit_calls == 7  # 전체 1 + 반 2 + 반의 반 4
    assert out == koreanize(md)


def test_표시까지_잃은_목록도_항목별로_나누면_번역된다(tmp_path, cfg):
    client = FunctionClient(lambda src: re.sub(r"\s*\n\s*", " ", koreanize(src)).replace("- ", ""))
    result, _, out = _run_md(tmp_path, cfg, WRAPPED, client)
    assert result.kept_original == [] and out == _joined(WRAPPED)


QUOTE = (
    "> The first paragraph of the quote explains the method.\n>\n"
    "> The second paragraph of the quote explains the data.\n"
)


@pytest.mark.parametrize("separator", ["\n>\n", "\n\n"])
def test_문단을_빈_줄로_나눈_인용문_번역을_쓰고_다시_요청하지_않는다(tmp_path, cfg, separator):
    client = FunctionClient(lambda src: koreanize(src).replace("\n>\n", separator))
    result, _, out = _run_md(tmp_path, cfg, QUOTE, client)
    assert result.kept_original == [] and out == koreanize(QUOTE) and client.unit_calls == 1
    result, _, out = _run_md(tmp_path, cfg, QUOTE, client)
    assert result.cached == 1 and out == koreanize(QUOTE) and client.unit_calls == 1


def test_문단을_합친_인용문은_문단_경계에서_나눠_다시_번역한다(tmp_path, cfg):
    client = FunctionClient(lambda src: koreanize(src).replace("\n>\n", " "))
    result, report, out = _run_md(tmp_path, cfg, QUOTE, client)
    assert result.kept_original == [] and report["split"] == 1 and out == koreanize(QUOTE)


def test_하위_항목을_합친_목록은_하위_항목에서_나눠_다시_번역한다(tmp_path, cfg):
    md = "- The outer item has two parts.\n  - The first part is here.\n  - The second part is there.\n"
    client = FunctionClient(lambda src: re.sub(r"\n +- ", " ", koreanize(src)))
    result, report, out = _run_md(tmp_path, cfg, md, client)
    assert result.kept_original == [] and report["split"] == 1 and out == koreanize(md)


def test_끝내_구조가_다른_인용문은_원문을_두고_사유를_남긴다(tmp_path, cfg):
    client = FunctionClient(lambda src: koreanize(src) + ("\n>\n> 덧붙인 문단" if ">" in src else ""))
    result, report, out = _run_md(tmp_path, cfg, f"{QUOTE}\n{PROSE}\n", client)
    assert result.kept_original == ["md:0:0"] and out.startswith(QUOTE)
    assert report["kept_reasons"] == {"markdown-structure": 1}
    assert "Markdown 구조가 달라진 블록 1개는 원문을 유지했습니다." in report["warnings"]


def test_줄을_합친_인용문에_인용_기호가_문장_가운데_남지_않는다(tmp_path, cfg):
    quote = (
        "> The quoted sentence explains the method and the data that\n"
        "> it uses, which is more than the other papers do.\n"
    )
    client = FunctionClient(lambda src: koreanize(src).replace("\n", " "))
    result, _, out = _run_md(tmp_path, cfg, quote, client)
    assert result.kept_original == [] and out.count(">") == 1
    assert out == koreanize(quote).replace("\n> ", " ")


SIGNED = (
    "> We found that p>0.05 in all the experiments that we ran for this study.\n",
    "> We found that p>0.05 in all the experiments that we ran for this study.\n"
    "> The second line of the quote continues the same sentence here as well.\n",
)


def _spaced(src: str) -> str:
    """번역하면서 비교 기호 둘레에 공백을 넣는 모델."""
    return re.sub(r"(?<=[가-힣])>(?=\d)", " > ", koreanize(src))


@pytest.mark.parametrize("quote", SIGNED)
def test_띄어_쓴_부등호를_인용_기호로_보고_지우지_않는다(tmp_path, cfg, quote):
    result, _, out = _run_md(tmp_path, cfg, quote, FunctionClient(_spaced))
    assert result.kept_original == [] and out == _spaced(quote) and " > 0.05" in out
    again = FunctionClient(_spaced)
    result, report, out = _run_md(tmp_path, cfg, quote, again)
    assert again.unit_calls == 0 and report["cache_rejected"] == 0 and out == _spaced(quote)


def test_줄을_합친_인용문에서_부등호는_두고_인용_기호만_뺀다(tmp_path, cfg):
    client = FunctionClient(lambda src: _spaced(src).replace("\n", " "))
    result, _, out = _run_md(tmp_path, cfg, SIGNED[1], client)
    assert result.kept_original == [] and client.unit_calls == 1
    assert out == _spaced(SIGNED[1]).replace("\n> ", " ") and out.count(">") == 2


def test_목록_안_인용문의_줄을_합쳐도_인용_기호가_남지_않는다(tmp_path, cfg):
    md = "- The item introduces the following quote.\n" + "".join(f"  {ln}\n" for ln in SIGNED[1].splitlines())
    client = FunctionClient(lambda src: re.sub(r"\n(?=<k2)", " ", _spaced(src)))
    result, _, out = _run_md(tmp_path, cfg, md, client)
    first, second, third = _spaced(md).splitlines()
    assert result.kept_original == []
    assert out == f"{first}\n{second} {third.removeprefix('  > ')}\n"


def test_문장_첫머리로_온_부등호는_본문에_남는다(tmp_path, cfg):
    quote = "> We only include the documents with >100 pages in the evaluation set.\n"
    client = FunctionClient(lambda src: src[:src.index(" We")] + " >100쪽인 문서만 평가 집합에 넣는다.")
    result, _, out = _run_md(tmp_path, cfg, quote, client)
    assert result.kept_original == [] and out == "> \\>100쪽인 문서만 평가 집합에 넣는다.\n"


DATED = "Published on May 5, 2021 by the authors of the paper."


def _date_first(src: str) -> str:
    """날짜를 문장 첫머리에 쓰는 모델."""
    return koreanize(src.replace(DATED, "2021. 5. 5. 논문의 저자들이 발표하였다."))


@pytest.mark.parametrize("mark", ["- ", "3. ", "> ", "> - "])
def test_문장_첫머리로_온_날짜는_본문에_남는다(tmp_path, cfg, mark):
    source = f"{mark}{DATED}\n"
    expected = f"{mark}2021\\. 5. 5. 논문의 저자들이 발표하였다.\n"
    result, _, out = _run_md(tmp_path, cfg, source, FunctionClient(_date_first))
    assert result.kept_original == [] and out == expected
    again = FunctionClient(_date_first)
    _, report, out = _run_md(tmp_path, cfg, source, again)
    assert again.unit_calls == 0 and report["cache_rejected"] == 0 and out == expected


def test_나눠_번역한_목록에도_첫머리로_온_날짜가_남는다(tmp_path, cfg):
    md = f"- {DATED}\n- The second item describes the method.\n"
    client = FunctionClient(lambda src: _date_first(src).replace("\n", " "))
    result, _, out = _run_md(tmp_path, cfg, md, client)
    assert result.kept_original == [] and client.unit_calls > 1
    first, second = out.splitlines()
    assert first == "- 2021\\. 5. 5. 논문의 저자들이 발표하였다."
    assert second == koreanize(md).splitlines()[1]


def test_이전_실행이_남긴_줄_합친_인용문은_다시_번역한다(tmp_path, cfg):
    _run_md(tmp_path, cfg, SIGNED[1], FunctionClient(koreanize))
    units = tmp_path / "translations/ko/units.json"
    [(key, text)] = json.loads(units.read_text(encoding="utf-8")).items()
    units.write_text(json.dumps({key: text.replace("\n", " ")}), encoding="utf-8")
    client = FunctionClient(koreanize)
    result, report, out = _run_md(tmp_path, cfg, SIGNED[1], client)
    assert client.unit_calls == 1 and report["cache_rejected"] == 1 and out == koreanize(SIGNED[1])


@pytest.mark.parametrize("sign", ["", " x -> y"])
def test_반만_번역된_인용문은_쓰지_않는다(tmp_path, cfg, sign):
    """둘째 줄이 통째로 코드 토큰이 된 인용문 — 합친 번역에는 영어 줄이 문장 뒤에 붙는다.
    본문의 `>`가 하나 줄어 `>`의 수가 맞아도 마찬가지다."""
    quote = (
        f"> The quoted sentence explains the method{sign} and\n"
        "> continues on a second line here as well.\n"
    )
    client = FunctionClient(lambda src: koreanize(src).replace("\n", " ").replace("->", "→"))
    result, _, out = _run_md(tmp_path, cfg, f"{quote}\n{PROSE}\n", client)
    assert result.kept_original == ["md:0:0"] and out.startswith(quote)


def test_구조가_깨진_캐시된_목록은_다시_번역한다(tmp_path, cfg):
    _run_md(tmp_path, cfg, WRAPPED, FunctionClient(_joined))
    units = tmp_path / "translations/ko/units.json"
    [key] = json.loads(units.read_text(encoding="utf-8"))
    units.write_text(json.dumps({key: _joined(WRAPPED).replace("\n- ", " ")}), encoding="utf-8")
    client = FunctionClient(_joined)
    result, report, out = _run_md(tmp_path, cfg, WRAPPED, client)
    assert client.unit_calls == 1 and report["cache_rejected"] == 1
    assert result.kept_original == [] and out == _joined(WRAPPED)


def test_layout_번역이_목록_구조를_깨면_md_유닛을_따로_번역한다(tmp_path, cfg):
    """layout 블록에는 Markdown 구조가 없다 — PDF용 번역이 항목을 합쳐도 Markdown은 영어로 남지 않는다."""
    source = "- The first item of the list.\n- The second item of the list."
    (tmp_path / "layout.json").write_text(json.dumps([
        {"page": 1, "width": 10, "height": 10, "blocks": [
            {"type": "text", "bbox": [0, 0, 9, 9], "content": source},
        ]},
    ]), encoding="utf-8")
    calls = []

    def translate(src):
        calls.append(src)
        return koreanize(src).replace("\n- ", " ") if len(calls) == 1 else koreanize(src)

    _, report, out = _run_md(tmp_path, replace(cfg, concurrency=1), source + "\n", FunctionClient(translate))
    assert out == koreanize(source) + "\n"
    assert report["kept_original"] == []


# ── 홀로 있는 CR이 든 기존 작업 ──────────────────────────────────────────────

@pytest.mark.parametrize("source", [
    "First paragraph.\n\nleft words\rright words\n\nLast paragraph.",
    "left words\rright words\n\nline one\nline two",
])
@pytest.mark.parametrize("indexed", [True, False])
def test_CR이_든_기존_작업도_끝까지_번역된다(tmp_path, cfg, source, indexed):
    (tmp_path / "result.md").write_bytes(source.encode())
    if indexed:  # 쪽 색인이 있으면 본문을 CR까지 그대로 읽는다
        write_index(tmp_path / "result.md", [source], "\n\n---\n\n")
    result = run_translation(tmp_path, "ko", cfg, client=EchoClient())
    assert result.status == "done" and result.kept_original == []
    assert (tmp_path / "result.ko.md").read_text(encoding="utf-8") == koreanize(
        source.replace("\r", "\n")
    )


# ── 사용량 ───────────────────────────────────────────────────────────────────

@pytest.fixture
def server():
    """로컬 chat completions 서버 — failures번 503을 준 뒤 번역한다."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if httpd.failures:
                httpd.failures -= 1
                status, reply = 503, {"error": {"message": "busy"}}
            else:
                src = _marker(body["messages"][-1]["content"]) or "[]"  # 용어집에는 빈 목록
                status, reply = 200, {
                    "choices": [{"message": {"content": koreanize(src)}, "finish_reason": "stop"}],
                    **httpd.usage,
                }
            data = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.failures, httpd.usage = 0, {}
    thread = threading.Thread(target=httpd.serve_forever)
    thread.start()
    yield httpd
    httpd.shutdown()
    thread.join()
    httpd.server_close()


@pytest.mark.parametrize(("usage", "tokens"), [
    ({"usage": {"prompt_tokens": 10, "completion_tokens": 4}}, (40, 16)),
    ({}, (None, None)),
    ({"usage": {"prompt_tokens": "many"}}, (None, None)),
    ({"usage": None}, (None, None)),
])
def test_사용량_합계가_리포트에_남는다(tmp_path, cfg, server, usage, tokens):
    server.failures, server.usage = 2, usage
    client = OpenAICompatClient(replace(
        cfg, base_url=f"http://127.0.0.1:{server.server_port}/v1", stream="off", concurrency=1,
    ))
    client._wait_or_cancel = lambda seconds: None
    _, report, _ = _run_md(tmp_path, cfg, "\n\n".join(PARAGRAPHS[:3]) + "\n", client)
    assert report["usage"] == {  # 용어집 1 + 유닛 3 + 재시도 2
        "requests": 6, "retries": 2, "input_tokens": tokens[0], "output_tokens": tokens[1],
    }
    assert client._post == OpenAICompatClient._post.__get__(client)  # 감싼 전송 메서드를 되돌려 둔다
    # 전부 캐시에서 온 재실행은 요청이 없다 — 같은 client를 다시 써도 섞이지 않는다
    _, report, _ = _run_md(tmp_path, cfg, "\n\n".join(PARAGRAPHS[:3]) + "\n", client)
    assert report["usage"] == {
        "requests": 0, "retries": 0, "input_tokens": None, "output_tokens": None,
    }
