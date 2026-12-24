"""유닛 캐시(units.json) — 무엇을 언제 디스크에 남기는가."""

import json
import time
from dataclasses import replace

import pytest

from app.translate import engine
from app.translate.engine import run_translation
from app.translate.types import TranslateError
from test_translate_engine import EchoClient, SEP, _marker, cfg, koreanize  # noqa: F401 — cfg는 픽스처

HEADINGS = ["1 Introduction", "2 Methods", "3 Results"]
BODY = [
    "The controller moves containers between the ship and the yard.",
    "Each option changes how the controller reads the harbor map.",
    "The service reads these variables once when it starts.",
]


def _write(job) -> str:
    text = "\n\n".join(f"## {h}\n\n{b}" for h, b in zip(HEADINGS, BODY)) + "\n"
    (job / "result.md").write_text(text, encoding="utf-8")
    return text


def _cache(job) -> dict:
    path = job / "translations/ko/units.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


class SourceEcho(EchoClient):
    """받은 원문을 그대로 돌려준다 — 짧은 제목은 출력 게이트를 통과한다. heal은 바르게 옮길 원문."""

    def __init__(self, *heal):
        super().__init__()
        self.heal = heal

    def complete(self, system, user, *, max_tokens):
        src = _marker(user)
        self._count(src is not None)
        if src is None:
            return ""
        return koreanize(src) if any(part in src for part in self.heal) else src


def test_a_run_without_any_korean_leaves_no_echo_in_the_cache(tmp_path, cfg):  # noqa: F811
    """실패한 실행의 되풀이가 캐시에 남아, 서버를 고친 뒤에도 제목이 영어로 굳었다."""
    text = _write(tmp_path)
    broken = SourceEcho()
    with pytest.raises(TranslateError, match="한국어"):
        run_translation(tmp_path, "ko", cfg, client=broken)
    assert broken.unit_calls >= 6 and _cache(tmp_path) == {}

    healthy = EchoClient()
    res = run_translation(tmp_path, "ko", cfg, client=healthy)
    assert healthy.unit_calls == res.translated == 6 and res.cached == 0
    assert (tmp_path / "result.ko.md").read_text(encoding="utf-8") == "\n\n".join(
        f"## {koreanize(h)}\n\n{koreanize(b)}" for h, b in zip(HEADINGS, BODY)) + "\n"
    assert text.count("\n") == 11


def test_a_failed_full_run_keeps_the_earlier_translations(tmp_path, cfg):  # noqa: F811
    _write(tmp_path)
    run_translation(tmp_path, "ko", cfg, client=EchoClient())
    before = _cache(tmp_path)
    with pytest.raises(TranslateError, match="한국어"):
        run_translation(tmp_path, "ko", cfg, client=SourceEcho(), force=True)
    assert _cache(tmp_path) == before
    again = EchoClient()
    run_translation(tmp_path, "ko", cfg, client=again)
    assert again.unit_calls == 0


def test_names_stay_cached_when_the_model_translates(tmp_path, cfg):  # noqa: F811
    """이름처럼 원문 그대로가 바른 유닛은 번역이 되는 실행에서 캐시된다 — 다시 과금하지 않는다."""
    _write(tmp_path)
    run_translation(tmp_path, "ko", cfg, client=SourceEcho(*BODY))
    assert sorted(_cache(tmp_path).values()) == sorted(
        [*(koreanize(b) for b in BODY), *(f"## {h}" for h in HEADINGS)])
    again = EchoClient()
    run_translation(tmp_path, "ko", cfg, client=again)
    assert again.unit_calls == 0


def test_a_document_of_names_is_cached(tmp_path, cfg):  # noqa: F811
    (tmp_path / "result.md").write_text("## Adam\n\n## Hopper\n", encoding="utf-8")
    assert run_translation(tmp_path, "ko", cfg, client=SourceEcho()).status == "done"
    assert sorted(_cache(tmp_path).values()) == ["## Adam", "## Hopper"]


def test_an_early_stop_leaves_no_echo_in_the_cache(tmp_path, cfg):  # noqa: F811
    text = "\n\n".join(f"## {n} Part\n\nParagraph {n} explains one more part of the harbor." for n in range(40))
    (tmp_path / "result.md").write_text(text, encoding="utf-8")
    client = SourceEcho()
    with pytest.raises(TranslateError, match="한국어"):
        run_translation(tmp_path, "ko", replace(cfg, concurrency=1), client=client)
    assert client.unit_calls < 80  # 끝까지 보내지 않고 멈췄다
    assert _cache(tmp_path) == {}


# ── 저장 시점 — 프로세스가 죽어도 응답을 받은 유닛은 다시 과금하지 않는다 ───────


class Watching(EchoClient):
    """n번째 유닛 요청에 답하기 전에, 앞서 끝난 유닛이 디스크에 있는지 본다(그때 죽었다면 남는 것)."""

    def __init__(self, job, at):
        super().__init__()
        self.job, self.at, self.seen = job, at, None

    def complete(self, system, user, *, max_tokens):
        reply = super().complete(system, user, max_tokens=max_tokens)
        if _marker(user) is not None and self.unit_calls == self.at:
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and self.seen != (self.at - 1, self.at - 1):
                state = json.loads((self.job / "translations/ko/state.json").read_text(encoding="utf-8"))
                self.seen = (len(_cache(self.job)), state["current"])
                time.sleep(0.01)
        return reply


@pytest.mark.parametrize("small", [True, False], ids=["small", "large"])
def test_every_answered_unit_is_on_disk_while_the_next_one_runs(
    tmp_path, cfg, monkeypatch, small,  # noqa: F811
):
    """10개마다 저장해, 그 사이에 죽으면 번역한 유닛을 최대 9개 다시 보냈다."""
    if not small:  # 큰 캐시는 간격을 두고 저장한다 — 다음 유닛이 끝나지 않아도 저장돼야 한다
        monkeypatch.setattr(engine, "_SAVE_EACH_MAX", 0)
        monkeypatch.setattr(engine, "_SAVE_INTERVAL_S", 0.2)
    (tmp_path / "result.md").write_text(
        "\n\n".join(f"Paragraph {n} explains one more part of the harbor." for n in range(8)),
        encoding="utf-8")
    client = Watching(tmp_path, at=8)
    run_translation(tmp_path, "ko", replace(cfg, concurrency=1), client=client)
    assert client.seen == (7, 7)


def test_reused_units_do_not_write_the_cache_one_by_one(tmp_path, cfg, monkeypatch):  # noqa: F811
    (tmp_path / "result.md").write_text(
        "\n\n".join(f"Paragraph {n} explains one more part of the harbor." for n in range(60)),
        encoding="utf-8")
    run_translation(tmp_path, "ko", cfg, client=EchoClient())
    monkeypatch.setattr(engine, "_SAVE_INTERVAL_S", 60)
    writes = []
    save = engine._atomic_write_json
    monkeypatch.setattr(engine, "_atomic_write_json", lambda path, obj: (writes.append(path.name), save(path, obj)))
    run_translation(tmp_path, "ko", cfg, client=EchoClient())
    assert writes.count("units.json") <= 3


def test_a_save_that_fails_stops_the_remaining_requests(tmp_path, cfg, monkeypatch):  # noqa: F811
    (tmp_path / "result.md").write_text(
        "\n\n".join(f"Paragraph {n} explains one more part of the harbor." for n in range(60)),
        encoding="utf-8")

    def full(path, obj):
        raise OSError(28, "No space left on device")

    class Slow(EchoClient):
        def complete(self, system, user, *, max_tokens):
            time.sleep(0.01)
            return super().complete(system, user, max_tokens=max_tokens)

    monkeypatch.setattr(engine, "_atomic_write_json", full)
    client = Slow()
    with pytest.raises(TranslateError):
        run_translation(tmp_path, "ko", cfg, client=client)
    assert client.unit_calls < 60
