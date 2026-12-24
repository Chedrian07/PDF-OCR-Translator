"""요청 한도(429)·일시 서버 오류 — 번역 잡이 한도 창이 풀릴 때까지 함께 기다리는가."""

import logging
import re
import threading
import time as real_time

import pytest

from app.translate import client as client_mod
from app.translate.client import OpenAICompatClient
from app.translate.engine import run_translation
from app.translate.types import (
    TranslateAPIError,
    TranslateCancelled,
    TranslateConfig,
    TranslateUnitRejected,
)


class _Clock:
    """대기가 곧 시간의 흐름인 가상 시계 — 실제 몇 분을 기다리지 않는다."""

    def __init__(self) -> None:
        self.now = 1_000.0
        self._lock = threading.Lock()

    def monotonic(self) -> float:
        with self._lock:
            return self.now

    def time(self) -> float:
        return 1_800_000_000.0 + self.monotonic()

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self.now += max(0.0, seconds)
        real_time.sleep(0)  # 다른 worker에게 차례를 넘긴다


@pytest.fixture
def clock(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(client_mod, "time", clock)
    return clock


def _cfg(**kw) -> TranslateConfig:
    base = dict(
        base_url="https://provider.example/v1", api_key="sk-test-key", model="m",
        api_mode="chat", max_retries=3, context=False,
    )
    return TranslateConfig(**{**base, **kw})


def _ok(text: str = "번역") -> tuple[int, dict, dict]:
    return 200, {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}, {}


def _translate(payload: dict) -> str:
    numbers = re.findall(r"Paragraph (\d+) explains", payload["messages"][-1]["content"])
    return f"문단 {numbers[-1]}은 모델의 학습 절차를 자세히 설명합니다." if numbers else "[]"


class _WindowServer:
    """60초 창마다 60건만 받고, 넘으면 Retry-After 없이 429를 주는 공급자."""

    def __init__(self, clock, *, limit: int = 60, window: float = 60.0) -> None:
        self.clock, self.limit, self.window = clock, limit, window
        self.lock = threading.Lock()
        self.start, self.used = clock.monotonic(), 0
        self.rejected = 0

    def __call__(self, path, payload):
        with self.lock:
            now = self.clock.monotonic()
            if now - self.start >= self.window:
                self.start, self.used = now, 0
            if self.used >= self.limit:
                self.rejected += 1
                return 429, {"error": {"message": "Rate limit reached"}}, {}
            self.used += 1
        return _ok(_translate(payload))


@pytest.mark.parametrize("concurrency", [2, 8])
def test_분당_한도에_걸린_긴_문서도_끝까지_번역한다(tmp_path, clock, concurrency):
    md = "\n\n".join(
        f"Paragraph {i} explains the training procedure of the model in detail." for i in range(100)
    )
    (tmp_path / "result.md").write_text(md, encoding="utf-8")
    cfg = _cfg(concurrency=concurrency)
    client = OpenAICompatClient(cfg)
    client._post = server = _WindowServer(clock)
    result = run_translation(tmp_path, "ko", cfg, client=client)
    assert result.status == "done" and result.translated == 100
    # 같은 창에서 worker마다 따로 두드리지 않는다 — 한 파도와 창을 확인하는 몇 건뿐이다
    assert 0 < server.rejected <= concurrency + 12


@pytest.mark.parametrize("status", [500, 502, 503, 504, 520, 522, 524, 529])
def test_일시적인_5xx는_모두_재시도한다(clock, status):
    replies = iter([(status, "busy", {}), _ok()])
    client = OpenAICompatClient(_cfg())
    client._post = lambda path, payload: next(replies)
    assert client.complete("s", "u", max_tokens=10) == "번역"


@pytest.mark.parametrize("status", [501, 505])
def test_지원하지_않는다는_5xx는_재시도하지_않는다(clock, status):
    calls = []
    client = OpenAICompatClient(_cfg())
    client._post = lambda path, payload: calls.append(1) or (status, "no", {})
    with pytest.raises(TranslateAPIError, match=f"HTTP {status}"):
        client.complete("s", "u", max_tokens=10)
    assert len(calls) == 1


def test_5xx_재시도_횟수는_설정값을_따른다(clock):
    calls = []
    client = OpenAICompatClient(_cfg(max_retries=2))
    client._post = lambda path, payload: calls.append(1) or (529, "overloaded", {})
    with pytest.raises(TranslateAPIError, match="HTTP 529"):
        client.complete("s", "u", max_tokens=10)
    assert len(calls) == 3


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.parametrize("header", ["45", "date", "date-without-server-clock"])
def test_30초를_넘는_Retry_After도_그대로_기다린다(clock, status, header):
    from email.utils import formatdate

    if header == "45":
        headers = {"Retry-After": "45"}
    elif header == "date":  # 서버 시계가 한 시간 앞서도 서버의 Date 기준으로 센다
        server_now = clock.time() + 3600
        headers = {"retry-after": formatdate(server_now + 45, usegmt=True),
                   "date": formatdate(server_now, usegmt=True)}
    else:
        headers = {"Retry-After": formatdate(clock.time() + 45, usegmt=True)}
    sent = []

    def post(path, payload):
        sent.append(clock.monotonic())
        return (status, "slow down", headers) if len(sent) == 1 else _ok()

    client = OpenAICompatClient(_cfg())
    client._post = post
    assert client.complete("s", "u", max_tokens=10) == "번역"
    assert 44 <= sent[1] - sent[0] <= 50


@pytest.mark.parametrize("status", [429, 503])
def test_자동_대기_한도보다_긴_Retry_After는_요청받은_시간을_알리고_바로_끝낸다(clock, status):
    calls = []
    client = OpenAICompatClient(_cfg())
    client._post = lambda path, payload: calls.append(1) or (status, "x", {"Retry-After": "3600"})
    started = clock.monotonic()
    with pytest.raises(TranslateAPIError, match="1시간") as exc:
        client.complete("s", "u", max_tokens=10)
    assert not isinstance(exc.value, TranslateUnitRejected)
    assert f"HTTP {status}" in str(exc.value)
    assert len(calls) == 1 and clock.monotonic() == started


@pytest.mark.parametrize("headers", [{}, {"Retry-After": "0"}, {"Retry-After": "nan"},
                                     {"Retry-After": "-5"}, {"Retry-After": "soon"}])
def test_풀리지_않는_한도는_약_3분_뒤에_포기한다(clock, headers):
    calls = []
    client = OpenAICompatClient(_cfg())
    client._post = lambda path, payload: calls.append(1) or (429, "limit", headers)
    started = clock.monotonic()
    with pytest.raises(TranslateAPIError, match="HTTP 429") as exc:
        client.complete("s", "u", max_tokens=10)
    assert "3분" in str(exc.value)
    assert 170 <= clock.monotonic() - started <= 400
    assert len(calls) <= 200


def test_성공하면_다음_한도의_대기_예산을_새로_센다(clock):
    """한도 창이 문서 내내 되풀이돼도 창마다 풀리면 잡은 계속된다."""
    client = OpenAICompatClient(_cfg())
    client._post = server = _WindowServer(clock, limit=5)
    for i in range(40):  # 창 8개 — 총 대기는 3분을 넘는다
        client.complete("s", f"Paragraph {i} explains", max_tokens=10)
    assert server.rejected >= 7


def test_동시에_받은_429는_대기_예산을_한_번만_쓴다(clock):
    """같은 창에서 함께 거부된 worker들이 저마다 지수 대기를 키우면 예산이 순식간에 바닥난다."""
    import concurrent.futures as cf

    workers = 8
    barrier = threading.Barrier(workers, timeout=10)
    lock = threading.Lock()
    seen: dict[str, int] = {}

    def post(path, payload):
        user = payload["messages"][-1]["content"]
        with lock:
            seen[user] = seen.get(user, 0) + 1
            first = seen[user] == 1
        if first:
            barrier.wait()  # 여덟 요청이 모두 떠난 뒤에 함께 거부한다
            return 429, "limit", {"Retry-After": "100"}
        return _ok(user)

    client = OpenAICompatClient(_cfg(concurrency=workers))
    client._post = post
    client._wait_or_cancel = lambda seconds: None  # 시계를 멈춰 두고 예산만 본다
    with cf.ThreadPoolExecutor(workers) as pool:
        got = list(pool.map(lambda i: client.complete("s", f"u{i}", max_tokens=10), range(workers)))
    assert got == [f"u{i}" for i in range(workers)]


def test_대기가_끝나면_요청을_나눠서_재개한다(clock):
    import concurrent.futures as cf

    workers = 8
    barrier = threading.Barrier(workers, timeout=10)
    lock = threading.Lock()
    seen: set[str] = set()
    waits: list[float] = []

    def post(path, payload):
        user = payload["messages"][-1]["content"]
        with lock:
            first = user not in seen
            seen.add(user)
        if first:
            barrier.wait()
            return 429, "limit", {"Retry-After": "10"}
        return _ok(user)

    client = OpenAICompatClient(_cfg(concurrency=workers))
    client._post = post
    client._wait_or_cancel = waits.append  # 시계를 멈춰 두고 예약된 대기 시간만 본다
    with cf.ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda i: client.complete("s", f"u{i}", max_tokens=10), range(workers)))
    waits.sort()
    assert len(waits) == workers and waits[0] >= 10
    assert all(later - earlier >= 0.4 for earlier, later in zip(waits, waits[1:]))


def test_한도에_걸린_뒤에는_다른_worker의_새_요청도_기다린다(clock):
    sent = []

    def post(path, payload):
        sent.append((payload["messages"][-1]["content"], clock.monotonic()))
        return (429, "limit", {"Retry-After": "20"}) if len(sent) == 1 else _ok()

    client = OpenAICompatClient(_cfg())
    client._post = post
    stop = threading.Event()
    client.set_cancel_check(stop.is_set)
    entered = threading.Event()
    wait = client._wait_or_cancel

    def hold(seconds):
        entered.set()
        if threading.current_thread() is not threading.main_thread():
            while not stop.is_set():  # 첫 요청은 계속 기다리는 중이다
                real_time.sleep(0.01)
        return wait(seconds)

    client._wait_or_cancel = hold

    def first():
        with pytest.raises(TranslateCancelled):
            client.complete("s", "a", max_tokens=10)

    thread = threading.Thread(target=first)
    thread.start()
    assert entered.wait(5)
    try:
        assert client.complete("s", "b", max_tokens=10) == "번역"
    finally:
        stop.set()
        thread.join(5)
    assert [name for name, _ in sent] == ["a", "b"]
    assert sent[1][1] - sent[0][1] >= 20


@pytest.mark.parametrize(("status", "error"), [
    (429, {"code": "insufficient_quota", "type": "insufficient_quota",
           "message": "You exceeded your current quota"}),
    (429, {"code": "billing_not_active", "message": "Your account is not active"}),
    (400, {"type": "billing_limit_user_error", "code": "billing_hard_limit_reached",
           "message": "Billing hard limit has been reached"}),
])
def test_소진된_사용_한도는_기다리지_않고_결제_확인을_안내한다(clock, status, error):
    calls = []
    client = OpenAICompatClient(_cfg())
    client._post = lambda path, payload: calls.append(1) or (status, {"error": error}, {})
    started = clock.monotonic()
    with pytest.raises(TranslateAPIError, match="결제") as exc:
        client.complete("s", "u", max_tokens=10)
    assert not isinstance(exc.value, TranslateUnitRejected)
    assert len(calls) == 1 and clock.monotonic() == started


def test_분당_한도를_quota라고_부르는_429는_기다린다(clock):
    """Gemini 호환 API는 분당 한도에도 'exceeded your current quota' 문구를 쓴다."""
    body = [{"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                       "message": "You exceeded your current quota, please check your plan"}}]
    replies = iter([(429, body, {}), _ok()])
    client = OpenAICompatClient(_cfg())
    client._post = lambda path, payload: next(replies)
    assert client.complete("s", "u", max_tokens=10) == "번역"


def test_한도_대기는_취소하면_바로_끝난다():
    canceled = threading.Event()
    rejected = threading.Event()
    client = OpenAICompatClient(_cfg(), cancel_check=canceled.is_set)

    def post(path, payload):
        rejected.set()
        return 429, "limit", {"Retry-After": "120"}

    client._post = post
    errors = []

    def run():
        try:
            client.complete("s", "u", max_tokens=10)
        except TranslateAPIError as exc:
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert rejected.wait(5)
    canceled.set()
    thread.join(5)
    assert not thread.is_alive() and isinstance(errors[0], TranslateCancelled)


def test_한도_대기는_한_번만_로그에_남긴다(clock, caplog):
    replies = iter([(429, "본문", {"Retry-After": "45"}), _ok()])
    client = OpenAICompatClient(_cfg())
    client._post = lambda path, payload: next(replies)
    with caplog.at_level(logging.WARNING, logger="app.translate.client"):
        client.complete("s", "u", max_tokens=10)
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 1 and "HTTP 429" in lines[0] and "Retry-After: 45" in lines[0]
    assert "본문" not in lines[0]


def test_스트림_중간의_429도_같은_대기를_쓴다(clock):
    calls = []

    def post(path, payload):
        calls.append(1)
        if len(calls) <= 5:  # 일반 재시도(3회)로는 넘지 못한다
            raise client_mod._stream_error({"code": 429, "message": "rate limited"})
        return _ok()

    client = OpenAICompatClient(_cfg())
    client._post = post
    assert client.complete("s", "u", max_tokens=10) == "번역"
