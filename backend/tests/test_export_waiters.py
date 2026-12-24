"""번역 PDF를 기다리는 요청이 공용 스레드풀을 다 써 서버 전체를 멈추지 않는다.

/pdf·/page·/layout·document.html은 동기 라우트라 빌드를 기다리는 동안 AnyIO 공용 풀(기본 40)의
스레드를 쥔다. 대기 시간에만 상한이 있고 대기하는 요청 수에는 없어서, 40건이 기다리면 첫 화면·
/api/health·/api/jobs까지 빌드가 끝날 때까지 응답하지 못했다. 클라이언트가 끊어도 스레드는 남는다.
"""

import http.client
import json
import shutil
import threading
import time
from types import SimpleNamespace

import pytest
import uvicorn

from conftest import wait_done

_ROUTES = ("pdf?lang=ko", "pdf?lang=ko&view=dual", "page/1?lang=ko", "layout?lang=ko",
           "document.html?lang=ko")
_REQUESTS = 60


@pytest.fixture(autouse=True)
def _skip_font_subsetting(monkeypatch):
    monkeypatch.setattr(
        "app.pipeline.pdf_export.build.subset_font_files", lambda *args, **kwargs: {},
    )


@pytest.fixture
def translated(client, sample_pdf):
    """번역 산출물은 있고 내보내기 PDF는 아직 없는 잡."""
    jid = client.post(
        "/api/jobs", files={"file": ("a.pdf", sample_pdf, "application/pdf")},
    ).json()["job_id"]
    assert wait_done(client, jid)["status"] == "done"
    job_dir = client.app.state.store.get(jid).dir
    shutil.copyfile(job_dir / "result.md", job_dir / "result.ko.md")
    shutil.copyfile(job_dir / "layout.json", job_dir / "layout.ko.json")
    return SimpleNamespace(id=jid, dir=job_dir)


@pytest.fixture
def server(client, translated):
    """같은 앱을 실제 uvicorn 소켓 뒤에 둔다 — 요청이 풀을 나눠 쓰는 것은 서버의 성질이다."""
    config = uvicorn.Config(client.app, host="127.0.0.1", port=0, lifespan="off", log_config=None)
    running = uvicorn.Server(config)
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    while not running.started:
        assert thread.is_alive()
        time.sleep(0.01)
    port = running.servers[0].sockets[0].getsockname()[1]

    def get(path: str, timeout: float = 60.0) -> tuple[int, dict, bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            connection.request("GET", path)
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    try:
        yield get
    finally:
        running.should_exit = running.force_exit = True
        thread.join(10)


def _crowd(get, jid: str, routes=_ROUTES) -> tuple[list[threading.Thread], list[tuple[int, dict]]]:
    answers: list[tuple[int, dict]] = []

    def _one(index: int) -> None:
        status, headers, _body = get(f"/api/jobs/{jid}/{routes[index % len(routes)]}")
        answers.append((status, headers))

    threads = [threading.Thread(target=_one, args=(i,), daemon=True) for i in range(_REQUESTS)]
    for thread in threads:
        thread.start()
    return threads, answers


def _assert_site_answers(get, answers: list) -> None:
    deadline = time.monotonic() + 3
    while len(answers) < _REQUESTS // 2 and time.monotonic() < deadline:
        time.sleep(0.02)
    for path in ("/api/health", "/api/jobs"):
        assert get(path, timeout=15)[0] == 200


def test_the_site_answers_while_a_crowd_waits_for_one_build(server, translated, monkeypatch):
    import app.api as api_mod

    monkeypatch.setenv("PDF_EXPORT_QUEUE_TIMEOUT_S", "60")
    release, builds = threading.Event(), []
    real_build = api_mod.build_translated_pdf

    def _held(*args, **kwargs):
        builds.append(1)
        assert release.wait(60)
        return real_build(*args, **kwargs)

    monkeypatch.setattr(api_mod, "build_translated_pdf", _held)
    threads, answers = _crowd(server, translated.id)
    try:
        _assert_site_answers(server, answers)
        assert not release.is_set()
    finally:
        release.set()
    for thread in threads:
        thread.join(60)
    refused = [headers for status, headers in answers if status == 503]
    assert len(answers) == _REQUESTS
    assert {status for status, _headers in answers} == {200, 503}
    assert all(int({k.lower(): v for k, v in h.items()}["retry-after"]) >= 1 for h in refused)
    assert len(builds) == 1
    # 자리가 모두 돌아왔다 — 다음 요청은 캐시로 바로 받는다
    for route in _ROUTES:
        assert server(f"/api/jobs/{translated.id}/{route}")[0] == 200


@pytest.fixture
def held_backfill(translated, monkeypatch):
    """폰트 메타가 구버전인 옛 잡 — 백필은 돌려주는 이벤트를 켤 때까지 끝나지 않는다."""
    from app.pipeline import pdf_fonts

    for name in ("layout.json", "layout.ko.json"):
        pages = json.loads((translated.dir / name).read_text(encoding="utf-8"))
        for page in pages:
            page["fonts_v"] = 0
        (translated.dir / name).write_text(json.dumps(pages), encoding="utf-8")
    release = threading.Event()

    def _held(*args, **kwargs):
        release.wait(60)
        return False

    monkeypatch.setattr(pdf_fonts, "enrich_layout_fonts", _held)
    yield release
    release.set()


def test_the_site_answers_while_a_crowd_waits_for_font_metadata(
    server, translated, held_backfill, monkeypatch,
):
    """옛 잡의 첫 내보내기는 빌드 전에 레이아웃 폰트 백필을 기다린다 — 같은 풀을 쓴다."""
    monkeypatch.setenv("PDF_EXPORT_QUEUE_TIMEOUT_S", "60")
    release = held_backfill
    threads, answers = _crowd(server, translated.id)
    try:
        _assert_site_answers(server, answers)
        assert not release.is_set()
    finally:
        release.set()
    for thread in threads:
        thread.join(60)
    assert {status for status, _headers in answers} == {200, 503}


@pytest.mark.parametrize("route, expected", [
    ("outline", {200}),
    ("layout", {200, 503}),
    ("layout?lang=ko", {200, 503}),
    ("document.html?lang=ko", {200, 503}),
])
def test_the_site_answers_during_the_grace_wait_for_font_metadata(
    server, translated, held_backfill, monkeypatch, route, expected,
):
    """레이아웃을 읽는 라우트도 백필을 잠깐 기다린다 — 한 라우트에 몰리면 그 유예가 풀을 다 쓴다.
    유예를 길게 늘려 풀이 막히면 확실히 드러나게 한다."""
    import app.api as api_mod

    monkeypatch.setattr(api_mod, "_FONT_BACKFILL_GRACE_S", 40.0)
    threads, answers = _crowd(server, translated.id, (route,))
    try:
        _assert_site_answers(server, answers)
        assert not held_backfill.is_set()
    finally:
        held_backfill.set()
    for thread in threads:
        thread.join(60)
    assert len(answers) == _REQUESTS
    assert {status for status, _headers in answers} <= expected
    # 유예의 자리가 모두 돌아왔다
    slots = [api_mod._FONT_GRACE_SLOTS.acquire(blocking=False) for _ in range(api_mod._FONT_GRACE_WAITERS)]
    for _ in filter(None, slots):
        api_mod._FONT_GRACE_SLOTS.release()
    assert all(slots)


@pytest.mark.parametrize("route", _ROUTES)
def test_one_request_takes_one_place(client, translated, monkeypatch, route):
    """페이지 이미지는 잡 락 안에서 PDF를 만들고, 대조 PDF는 두 빌드를 잇는다 — 그래도 한 자리다."""
    from app.pipeline import derived

    monkeypatch.setattr(derived, "_export_request_limit", lambda: 1)
    assert client.get(f"/api/jobs/{translated.id}/{route}").status_code == 200
    assert derived._EXPORT_REQUESTS == 0


def test_prewarm_works_and_cached_files_are_served_while_every_place_is_taken(
    client, translated, monkeypatch,
):
    import app.api as api_mod
    from app.pipeline import derived

    monkeypatch.setattr(derived, "_export_request_limit", lambda: 0)
    url = f"/api/jobs/{translated.id}/pdf?lang=ko"
    assert client.get(url).status_code == 503
    st = client.app.state
    assert api_mod.derived.warm_translated_pdf(st.store.get(translated.id), "ko", st.settings)
    assert client.get(url).status_code == 200


def test_request_places_leave_room_for_configured_builds(monkeypatch):
    """동시 빌드 수를 올린 서버에서 자리 상한이 그 설정을 되돌리면 안 된다 — 공용 풀은 남긴다."""
    from app.pipeline import derived

    monkeypatch.setenv("PDF_EXPORT_MAX_CONCURRENT", "2")
    assert derived._export_request_limit() == 10
    for value in ("8", "64", "0"):              # 0 = 빌드 상한 없음(export 풀이 8에서 막는다)
        monkeypatch.setenv("PDF_EXPORT_MAX_CONCURRENT", value)
        assert derived._export_request_limit() == 16
