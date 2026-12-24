"""요청 한도(429)·일시 서버 오류 — 번역 잡이 한도 창이 풀릴 때까지 함께 기다리는가."""

import heapq
import itertools
import logging
import random
import re
import threading
import time as real_time

import pytest
import requests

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


class _EventClock:
    """worker가 모두 잠들면 가장 먼저 깰 하나만 깨우는 가상 시계.

    응답에 걸리는 시간도 sleep으로 흉내 낼 수 있고, 한 번에 하나만 달려 실제 속도와 무관하다.
    """

    def __init__(self) -> None:
        self.now = 1_000.0
        self.failed_at: float | None = None  # translate()가 잡 전체 오류로 멈춘 시각
        self._cond = threading.Condition()
        self._running = 0
        self._order = 0
        self._sleeping: list[tuple[float, int]] = []
        self._awake: set[int] = set()

    def monotonic(self) -> float:
        with self._cond:
            return self.now

    def time(self) -> float:
        return 1_800_000_000.0 + self.monotonic()

    def sleep(self, seconds: float) -> None:
        with self._cond:
            self._order += 1
            me = self._order
            heapq.heappush(self._sleeping, (self.now + max(0.0, seconds), me))
            self._pause_one()
            assert self._cond.wait_for(lambda: me in self._awake, timeout=30)
            self._awake.remove(me)
        if self.failed_at is not None:
            raise TranslateCancelled("다른 worker가 실패했다")

    def _pause_one(self) -> None:
        self._running -= 1
        if self._running == 0 and self._sleeping:
            wake, order = heapq.heappop(self._sleeping)
            self.now = max(self.now, wake)
            self._awake.add(order)
            self._running = 1
            self._cond.notify_all()

    def translate(self, client, units: int, workers: int) -> dict[int, str | Exception]:
        """units개를 worker들이 나눠 요청한다. 유닛 거부가 아닌 오류는 엔진처럼 모두 취소한다."""
        results: dict[int, str | Exception] = {}
        todo = iter(range(units))
        self._running = workers

        def work() -> None:
            try:
                self.sleep(0)
                while self.failed_at is None and (i := next(todo, None)) is not None:
                    try:
                        results[i] = client.complete("s", f"u{i}", max_tokens=10)
                    except TranslateUnitRejected as exc:
                        results[i] = exc
                    except TranslateCancelled:
                        raise
                    except TranslateAPIError as exc:
                        results[i] = exc
                        self.failed_at = self.now
            except TranslateCancelled:
                pass
            finally:
                with self._cond:
                    self._pause_one()

        threads = [threading.Thread(target=work, daemon=True) for _ in range(workers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
        assert not any(thread.is_alive() for thread in threads)
        return results


@pytest.fixture
def event_clock(monkeypatch):
    clock = _EventClock()
    monkeypatch.setattr(client_mod, "time", clock)
    monkeypatch.setattr(client_mod, "random", random.Random(7))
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


def test_동시에_받은_429는_대기를_한_번만_시작한다(clock, caplog):
    """같은 창에서 함께 거부된 worker들이 저마다 지수 대기를 키우면 예산이 순식간에 바닥난다."""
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
            barrier.wait()  # 여덟 요청이 모두 떠난 뒤에 함께 거부한다
            return 429, "limit", {}
        return _ok(user)

    client = OpenAICompatClient(_cfg(concurrency=workers))
    client._post = post
    client._wait_or_cancel = waits.append  # 시계를 멈춰 두고 예약된 대기 시간만 본다
    with (
        caplog.at_level(logging.WARNING, logger="app.translate.client"),
        cf.ThreadPoolExecutor(workers) as pool,
    ):
        got = list(pool.map(lambda i: client.complete("s", f"u{i}", max_tokens=10), range(workers)))
    assert got == [f"u{i}" for i in range(workers)]
    assert len(caplog.records) == 1  # 저마다 세면 1·3·9·27초로 여덟 번 시작한다
    assert 1.0 <= min(waits) < 1.1


class _SlowServer:
    """응답 생성에 latency초가 걸리고, 429는 refusals초를 차례로 되풀이하며 늦게 주는 공급자."""

    def __init__(self, clock, latency: float, admit, refusals=(0,)) -> None:
        self.clock, self.latency, self.admit = clock, latency, admit
        self.refusals = itertools.cycle(refusals)
        self.active = 0
        self.sent: dict[str, int] = {}

    def __call__(self, path, payload):
        user = payload["messages"][-1]["content"]
        self.sent[user] = self.sent.get(user, 0) + 1
        ok, headers = self.admit(self, user)
        if not ok:
            if delay := next(self.refusals):
                self.clock.sleep(delay)
            return 429, {"error": {"message": f"Limit reached for {user}"}}, headers
        self.active += 1
        self.clock.sleep(self.latency)
        self.active -= 1
        return _ok(user)


def _in_flight(limit: int):
    return lambda server, user: (server.active < limit, {})


def _bucket(rate: float, burst: int, *, header: bool = False):
    state = {"tokens": float(burst), "at": None}

    def admit(server, user):
        now = server.clock.monotonic()
        if state["at"] is not None:
            state["tokens"] = min(burst, state["tokens"] + (now - state["at"]) * rate)
        state["at"] = now
        if state["tokens"] >= 1:
            state["tokens"] -= 1
            return True, {}
        wait = (1 - state["tokens"]) / rate
        return False, {"Retry-After": f"{wait:.3f}"} if header else {}

    return admit


def _window(limit: int, seconds: float):
    state = {"start": float("-inf"), "used": 0}

    def admit(server, user):
        now = server.clock.monotonic()
        if now - state["start"] >= seconds:
            state["start"], state["used"] = now, 0
        state["used"] += 1
        return state["used"] <= limit, {}

    return admit


@pytest.mark.parametrize("refusals", [(0,), (2,)], ids=["instant-429", "slow-429"])
@pytest.mark.parametrize(("workers", "latency", "admit", "units"), [
    pytest.param(8, 4, lambda: _in_flight(2), 90, id="two-in-flight"),
    pytest.param(8, 100, lambda: _in_flight(1), 60, id="one-long-request-in-flight"),
    pytest.param(4, 184, lambda: _in_flight(1), 40, id="one-request-as-long-as-the-budget"),
    pytest.param(8, 300, lambda: _in_flight(1), 12, id="one-request-longer-than-the-budget"),
    pytest.param(8, 10, lambda: _bucket(1 / 6, 10, header=True), 60, id="10-per-minute-with-header"),
    pytest.param(8, 10, lambda: _bucket(1 / 6, 1), 60, id="10-per-minute"),
    pytest.param(8, 3, lambda: _window(10, 60), 100, id="10-per-minute-window"),
    pytest.param(4, 3, lambda: _window(3, 60), 30, id="3-per-minute-window"),
    pytest.param(8, 3, lambda: _window(3, 120), 60, id="3-per-two-minutes-window"),
    pytest.param(2, 4, lambda: _bucket(0.5, 1), 60, id="30-per-minute-two-workers"),
])
def test_응답이_느려도_요청을_계속_받아_주는_한_끝까지_번역한다(
    event_clock, workers, latency, admit, units, refusals,
):
    """429보다 늦게 도착한 성공도 한도가 풀렸다는 증거다."""
    client = OpenAICompatClient(_cfg(concurrency=workers))
    client._post = _SlowServer(event_clock, latency, admit(), refusals)
    results = event_clock.translate(client, units, workers)
    assert results == {i: f"u{i}" for i in range(units)}
    assert event_clock.now - 1_000 > 180  # 대기 예산 하나로는 끝나지 않는 길이다


@pytest.mark.parametrize("accepted", [0, 10])
@pytest.mark.parametrize(("workers", "refusals", "headers"), [
    (2, (2,), {}), (8, (2,), {}), (8, (1,), {}), (8, (20,), {}), (8, (2,), {"Retry-After": "20"}),
    (1, (10,), {"Retry-After": "1"}), (8, (10,), {"Retry-After": "1"}),
    (8, (30, 30, 30, 0), {"Retry-After": "1"}), (2, (20, 0, 0), {"Retry-After": "3"}),
])
def test_429가_늦게_와도_풀리지_않는_한도는_약_3분_뒤에_포기한다(
    event_clock, workers, refusals, headers, accepted,
):
    """상류에 재시도하는 게이트웨이는 429를 몇 초 뒤에 준다 — 답이 없는 요청이 받아들여진 것은 아니다."""
    sent = []

    def admit(server, user):
        sent.append(user)
        # 포기하지 않는 잡은 한참 뒤에야 끝까지 번역한다
        return len(sent) <= accepted or event_clock.now > 1_000 + 1_500, headers

    client = OpenAICompatClient(_cfg(concurrency=workers))
    client._post = _SlowServer(event_clock, 2, admit, refusals)
    results = event_clock.translate(client, 60, workers)
    failed = [r for r in results.values() if isinstance(r, Exception)]
    assert failed and not any(isinstance(r, TranslateUnitRejected) for r in failed)
    assert "3분" in str(failed[0]) and "HTTP 429" in str(failed[0])
    assert 150 <= event_clock.failed_at - 1_000 <= 270


def test_오래_걸린_성공_뒤에도_대기_예산을_새로_센다(event_clock):
    """성공한 요청이 예산보다 오래 걸렸어도, 도착한 성공은 예산을 되돌린다."""
    def admit(server, user):  # 첫 응답(250초) 뒤 100초 동안은 다른 이용자가 한도를 채운다
        return server.active < 1 and not 1_240 < event_clock.now < 1_350, {}

    client = OpenAICompatClient(_cfg(concurrency=2))
    client._post = _SlowServer(event_clock, 250, admit)
    assert event_clock.translate(client, 6, 2) == {i: f"u{i}" for i in range(6)}


class _StallsFirst:
    """첫 요청만 250초 동안 답하지 않다가 시간 초과로 끝나는 공급자."""

    def __init__(self, server) -> None:
        self.server, self.stalled = server, False

    def __call__(self, path, payload):
        if self.stalled:
            return self.server(path, payload)
        self.stalled = True
        self.server.active += 1
        self.server.clock.sleep(250)
        self.server.active -= 1
        raise requests.exceptions.ReadTimeout("stalled")


def test_예산이_다할_때_기다리던_요청이_시간_초과로_끝나도_받아들여진_요청을_기다린다(event_clock):
    """시간 초과는 429가 아니다 — 비워진 자리에 들어간 요청의 결과를 본다."""
    client = OpenAICompatClient(_cfg(concurrency=4))
    client._post = _StallsFirst(_SlowServer(event_clock, 100, _in_flight(1)))
    assert event_clock.translate(client, 8, 4) == {i: f"u{i}" for i in range(8)}


def test_예산이_다할_때_기다리던_요청이_시간_초과로_끝나고_한도도_풀리지_않으면_포기한다(event_clock):
    client = OpenAICompatClient(_cfg(concurrency=4))
    client._post = _StallsFirst(
        _SlowServer(event_clock, 2, lambda server, user: (event_clock.now > 2_500, {}), (2,)),
    )
    event_clock.translate(client, 8, 4)
    assert 250 <= event_clock.failed_at - 1_000 <= 330


@pytest.mark.parametrize("script", [
    pytest.param([(200, 429), (2, 200)], id="cut-off-by-429"),
    pytest.param([(0, 429), (250, "stalled"), (0, 429), (2, 200)], id="stalled-between-two-429"),
])
def test_한도가_아닌_일로_흐른_시간은_대기_예산에서_빼지_않는다(event_clock, script):
    steps = iter(script)

    def post(path, payload):
        seconds, outcome = next(steps)
        event_clock.sleep(seconds)
        if outcome == "stalled":
            raise requests.exceptions.ReadTimeout("stalled")
        if outcome == 429:
            raise client_mod._stream_error({"code": 429, "message": "limit"})
        return _ok("u0")

    client = OpenAICompatClient(_cfg())
    client._post = post
    assert event_clock.translate(client, 1, 1) == {0: "u0"}


def test_다른_잡에_밀려_전송_차례를_기다린_시간은_대기_예산에서_빼지_않는다(event_clock):
    class Slots:
        def acquire(self, timeout=None):
            event_clock.sleep(100)
            return True

        def release(self):
            pass

    replies = iter([(429, "limit", {})] * 6 + [_ok("u0")])
    client = OpenAICompatClient(_cfg(), request_semaphore=Slots())
    client._transfer = lambda url, payload, headers, abort, box: next(replies)
    assert event_clock.translate(client, 1, 1) == {0: "u0"}


@pytest.mark.parametrize("units", [200, 15])
def test_한_원문만_계속_429를_받으면_그_유닛만_거부하고_나머지는_나아간다(event_clock, units):
    """분당 토큰 한도보다 큰 요청은 기다려도 통과하지 못한다."""
    client = OpenAICompatClient(_cfg(concurrency=8))
    client._post = server = _SlowServer(event_clock, 2, lambda server, user: (user != "u7", {}))
    results = event_clock.translate(client, units, 8)
    rejected = results.pop(7)
    assert isinstance(rejected, TranslateUnitRejected)
    assert "HTTP 429" in str(rejected) and "Limit reached for u7" in str(rejected)
    assert results == {i: f"u{i}" for i in range(units) if i != 7}
    assert server.sent["u7"] <= 30
    assert event_clock.now - 1_000 < 300


def test_번역_도중_한도가_풀리지_않게_되면_원문으로_채우지_않고_실패한다(event_clock):
    """일부가 성공한 뒤의 전면 거절은 원문의 문제가 아니다."""
    client = OpenAICompatClient(_cfg(concurrency=8))
    done = []

    def admit(server, user):
        done.append(user)
        return len(done) <= 100, {}

    client._post = _SlowServer(event_clock, 2, admit)
    results = event_clock.translate(client, 200, 8)
    failed = [r for r in results.values() if isinstance(r, Exception)]
    assert failed and not any(isinstance(r, TranslateUnitRejected) for r in failed)
    assert "3분" in str(failed[0]) and "Limit reached" in str(failed[0])
    assert 170 <= event_clock.now - 1_000 <= 400


@pytest.mark.parametrize(("status", "asked", "shown"), [(429, "45", "45초"), (503, "120", "2분")])
def test_짧은_Retry_After가_되풀이돼_포기할_때는_한도가_풀리지_않았다고_알린다(
    clock, status, asked, shown,
):
    """요청받은 한 번의 대기는 자동 대기 시간보다 짧다 — 그보다 길다고 말하면 틀린다."""
    client = OpenAICompatClient(_cfg())
    client._post = lambda path, payload: (status, "still busy", {"Retry-After": asked})
    with pytest.raises(TranslateAPIError, match="풀리지 않았습니다") as exc:
        client.complete("s", "u", max_tokens=10)
    message = str(exc.value)
    assert f"HTTP {status}" in message and "3분" in message and "still busy" in message
    assert f"마지막으로 요청한 대기: {shown}" in message and "넘으므로" not in message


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


def test_스트림_중간에_늦게_온_429도_풀리지_않으면_약_3분_뒤에_포기한다(event_clock):
    def post(path, payload):
        event_clock.sleep(20)
        if event_clock.now > 2_500:
            return _ok()
        raise client_mod._stream_error({"code": 429, "message": "rate limited"})

    client = OpenAICompatClient(_cfg(concurrency=2))
    client._post = post
    event_clock.translate(client, 4, 2)
    assert 150 <= event_clock.failed_at - 1_000 <= 270
