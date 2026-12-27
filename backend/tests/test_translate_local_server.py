"""로컬 주소(mlx_lm.server·oMLX·LM Studio, 그리고 로컬에 띄운 게이트웨이)로 번역할 때의 규칙.

auto는 chat을 먼저 쓰고, thinking은 기본으로 끄되 서버가 받지 않으면 스스로 물러난다.
상태코드와 본문 모양이 판정을 가르므로 되도록 실제 루프백 HTTP로 본다.
"""

import concurrent.futures as cf
import contextlib
import json
import logging
import socket
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from requests.adapters import HTTPAdapter

from app.translate import client as client_mod
from app.translate.client import OpenAICompatClient, _exhausted_message
from app.translate.types import (
    TranslateAPIError,
    TranslateCancelled,
    TranslateConfig,
    TranslateContentRejected,
    TranslateEmptyOutput,
    TranslateOutputTruncated,
    TranslateTimeout,
    TranslateUnitRejected,
)

OFF = {"enable_thinking": False}
CHAT = "chat/completions"
NOT_FOUND = (404, {"detail": "Not Found"})
CONTEXT_400 = (400, {"error": {"message": "context length exceeded"}})
UNLOADED = {"message": "Request aborted because model 'm' is being unloaded",
            "type": "invalid_request_error", "param": None, "code": None}


def chat_ok(text="번역", finish="stop"):
    return 200, {"choices": [{"message": {"content": text}, "finish_reason": finish}]}


def responses_ok(text="응답 번역"):
    return 200, {"status": "completed", "output_text": text}


class Drop(Exception):
    """핸들러가 응답 없이 연결을 끊는다."""


@contextlib.contextmanager
def serve(reply):
    """reply(path, body) → (status, dict|str) 또는 SSE 바이트. 받은 요청을 (path, body)로 모은다."""
    sent = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            path = self.path.split("?")[0].removeprefix("/v1/")
            sent.append((path, body))
            try:
                answer = reply(path, body)
            except Drop:
                self.close_connection = True
                return
            if isinstance(answer, bytes):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                with contextlib.suppress(OSError):
                    self.wfile.write(answer)
                return
            status, obj = answer
            raw = json.dumps(obj).encode() if isinstance(obj, dict) else obj.encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            with contextlib.suppress(OSError):
                self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", sent
    finally:
        server.shutdown()
        server.server_close()


def env_cfg(base_url, **env):
    """운영과 같은 경로 — 기본 thinking 끄기는 from_env만 정한다."""
    return TranslateConfig.from_env({
        "OPENAI_BASE_URL": base_url, "OPENAI_MODEL": "m", "TRANSLATE_MAX_RETRIES": "0", **env,
    })


def client(base_url, **env):
    engine = OpenAICompatClient(env_cfg(base_url, **env))
    engine._backoff = lambda headers, attempt: 0.0
    return engine


def ask(engine, text="source"):
    return engine.complete("system", text, max_tokens=100)


def paths(sent):
    return [path for path, _ in sent]


def thinking(sent):
    return [body.get("chat_template_kwargs") for _, body in sent]


def event(**delta):
    chunk = {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
    return f"data: {json.dumps(chunk)}\n\n".encode()


def end(reason="stop"):
    chunk = {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}
    return f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()


# ── auto 협상 ────────────────────────────────────────────────────────────────


def test_local_auto_uses_chat_even_when_the_server_answers_responses():
    """oMLX·LM Studio — responses로 래치하면 SSE와 폭주 차단이 빠진다."""
    with serve(lambda path, body: event(content="번역") + end() if path == CHAT
               else responses_ok()) as (url, sent):
        engine = client(url)
        assert ask(engine) == "번역" and ask(engine) == "번역"
    assert paths(sent) == [CHAT, CHAT]
    assert sent[0][1]["stream"] is True
    assert engine.api_mode_used == "chat"


def test_public_auto_still_starts_with_responses():
    engine = client("https://gateway.example.com/v1")
    sent = []
    engine._post = lambda path, body: (sent.append((path, body)) or (*responses_ok(), {}))
    assert ask(engine) == "응답 번역"
    assert paths(sent) == ["responses"] and engine.api_mode_used == "responses"
    assert thinking(sent) == [None]


@pytest.mark.parametrize("refusal", [
    NOT_FOUND, (405, "Method Not Allowed"), (501, "Not Implemented"), CONTEXT_400,
    (500, "Internal Server Error"), (200, "<html>gateway</html>"), chat_ok(""), Drop,
], ids=["404", "405", "501", "400", "500", "html", "empty", "dropped"])
def test_gateway_that_only_works_on_responses_is_latched_there(refusal):
    def reply(path, body):
        if path != CHAT:
            return responses_ok()
        if refusal is Drop:
            raise Drop
        return refusal

    with serve(reply) as (url, sent):
        engine = client(url)
        assert ask(engine) == "응답 번역"
        first = len(sent)
        assert ask(engine) == "응답 번역"
    assert paths(sent)[0] == CHAT and paths(sent)[first:] == ["responses"]
    assert engine.api_mode_used == "responses"


def test_wrong_model_id_keeps_the_model_hint():
    """mlx_lm은 틀린 모델 ID에도, 없는 경로에도 404를 낸다."""
    with serve(lambda path, body: (404, {"error": "no cached snapshot"}) if path == CHAT
               else (404, "Not Found")) as (url, sent):
        with pytest.raises(TranslateAPIError, match="모델 ID.*no cached snapshot"):
            ask(client(url))
    assert paths(sent) == [CHAT, "responses"]


@pytest.mark.parametrize("missing", [404, 405, 501])
def test_responses_error_is_shown_when_chat_does_not_exist(missing):
    with serve(lambda path, body: (missing, "no route") if path == CHAT
               else CONTEXT_400) as (url, _sent):
        with pytest.raises(TranslateUnitRejected, match="context length exceeded"):
            ask(client(url))


def test_chat_error_is_shown_when_both_fail():
    with serve(lambda path, body: CONTEXT_400 if path == CHAT
               else (500, "responses exploded")) as (url, _sent):
        with pytest.raises(TranslateUnitRejected, match="context length exceeded") as caught:
            ask(client(url))
    assert caught.value.__context__ is None     # 다른 쪽 오류의 원문이 로그 traceback에 붙지 않게


@pytest.mark.parametrize("reply", [(401, "denied"), (200, {"error": {"message": "denied", "code": 401}})],
                         ids=["http", "200-body"])
def test_auth_failure_is_not_repeated_on_responses(reply):
    with serve(lambda path, body: reply) as (url, sent):
        with pytest.raises(TranslateAPIError, match="인증 실패"):
            ask(client(url))
    assert paths(sent) == [CHAT]


@pytest.mark.parametrize("reply", [(403, "denied"), (200, {"error": {"message": "denied", "code": 403}})],
                         ids=["http", "200-body"])
def test_forbidden_chat_route_still_tries_responses(reply):
    """키가 일부 경로만 쓸 수 있는 게이트웨이 — 둘 다 막혔으면 인증 오류를 보여 준다."""
    with serve(lambda path, body: reply if path == CHAT else responses_ok()) as (url, sent):
        engine = client(url)
        assert ask(engine) == "응답 번역" and ask(engine) == "응답 번역"
    assert paths(sent) == [CHAT, "responses", "responses"]
    with serve(lambda path, body: reply) as (url, sent):
        with pytest.raises(TranslateAPIError, match="인증 실패"):
            ask(client(url))
    assert paths(sent) == [CHAT, "responses"]


def test_policy_rejection_is_not_repeated_on_responses():
    body = {"error": {"message": "flagged", "code": "content_policy_violation"}}
    with serve(lambda path, _body: (400, body)) as (url, sent):
        with pytest.raises(TranslateContentRejected):
            ask(client(url))
    assert paths(sent) == [CHAT]


def _spy_paths(engine):
    seen, real = [], engine._post
    engine._post = lambda path, body: (seen.append(path), real(path, body))[1]
    return seen


def test_refused_connection_is_not_repeated_on_responses():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    engine = client(f"http://127.0.0.1:{port}/v1")
    seen = _spy_paths(engine)
    with pytest.raises(TranslateAPIError, match="연결 거부"):
        ask(engine)
    assert seen == [CHAT]


def test_timeout_is_not_repeated_on_responses():
    release = threading.Event()
    with serve(lambda path, body: (release.wait(5), chat_ok())[1]) as (url, _sent):
        engine = OpenAICompatClient(replace(env_cfg(url), timeout_s=0.3))
        seen = _spy_paths(engine)
        with pytest.raises(TranslateTimeout):
            ask(engine)
        release.set()
    assert seen == [CHAT]


def test_truncation_is_not_repeated_on_responses():
    loop = b"".join(event(content="같은 말을 다시 한다, ") for _ in range(5000)) + end("length")
    with serve(lambda path, body: loop) as (url, sent):
        with pytest.raises(TranslateOutputTruncated, match="생성을 끊었습니다"):
            ask(client(url))
    assert paths(sent) == [CHAT]


def test_cancel_during_negotiation_stays_a_cancellation():
    canceled = threading.Event()

    def reply(path, body):
        if path == CHAT:
            return CONTEXT_400
        canceled.set()
        time.sleep(0.5)
        return responses_ok()

    with serve(reply) as (url, _sent):
        engine = client(url)
        engine.set_cancel_check(canceled.is_set)
        with pytest.raises(TranslateCancelled):
            ask(engine)


def _run_together(engine, workers=4):
    start = threading.Barrier(workers)

    def call(index):
        start.wait()
        try:
            return ask(engine, f"u{index}")
        except TranslateAPIError as exc:
            return exc

    with cf.ThreadPoolExecutor(workers) as pool:
        return list(pool.map(call, range(workers)))


def test_concurrent_callers_share_one_local_negotiation():
    def reply(path, body):
        time.sleep(0.1)
        return NOT_FOUND if path == CHAT else responses_ok()

    with serve(reply) as (url, sent):
        assert _run_together(client(url)) == ["응답 번역"] * 4
    assert paths(sent).count(CHAT) == 1 and paths(sent).count("responses") == 4


def test_waiters_get_the_owners_auth_error_without_a_request():
    def reply(path, body):
        time.sleep(0.2)
        return 401, "denied"

    with serve(reply) as (url, sent):
        errors = _run_together(client(url))
    assert all("인증 실패" in str(error) for error in errors) and len(sent) == 1


def test_unit_rejection_is_not_published_to_waiters():
    def reply(path, body):
        if path != CHAT:
            return NOT_FOUND
        if body["messages"][-1]["content"] == "HUGE":
            time.sleep(0.2)
            return CONTEXT_400
        return chat_ok()

    with serve(reply) as (url, _sent), cf.ThreadPoolExecutor(3) as pool:
        engine = client(url)
        owner = pool.submit(ask, engine, "HUGE")
        time.sleep(0.05)
        waiters = [pool.submit(ask, engine, name) for name in "ab"]
        assert [waiter.result(5) for waiter in waiters] == ["번역", "번역"]
        with pytest.raises(TranslateUnitRejected):
            owner.result(5)


def test_slower_responses_success_does_not_replace_a_chat_latch():
    """함께 협상하던 유닛이 chat으로 성공한 뒤 다른 유닛이 responses로 답을 받는다."""
    def reply(path, body):
        if path == CHAT:
            return chat_ok("" if body["messages"][-1]["content"] == "slow" else "번역")
        assert engine._negotiate("s", "fast", 100) == ("번역", False)
        return responses_ok()

    with serve(reply) as (url, sent):
        engine = client(url)
        assert engine._negotiate("s", "slow", 100) == ("응답 번역", False)
        assert engine.api_mode_used == "chat"
        assert ask(engine) == "번역" and paths(sent)[-1] == CHAT


def _tight_context(path, body):
    """vLLM(0.16까지) — chat은 입력 + max_tokens가 컨텍스트를 넘으면 400, responses는 줄여서 받는다."""
    if path != CHAT:
        return responses_ok()
    return chat_ok() if body["messages"][-1]["content"] != "BIG" else (
        400, {"error": {"message": "'max_tokens' or 'max_completion_tokens' is too large"}})


def test_unit_refused_by_latched_chat_is_tried_on_responses():
    with serve(_tight_context) as (url, sent):
        engine = client(url)
        assert [ask(engine, text) for text in ("a", "BIG", "b")] == ["번역", "응답 번역", "번역"]
    assert paths(sent) == [CHAT, CHAT, "responses", CHAT]
    assert engine.api_mode_used == "chat"


@pytest.mark.parametrize(("other", "probes"), [(NOT_FOUND, 1), ((500, "down"), 1), (CONTEXT_400, 2)],
                         ids=["missing", "broken", "refused"])
def test_responses_is_not_asked_again_once_it_proved_unusable(other, probes):
    with serve(lambda path, body: _tight_context(path, body) if path == CHAT else other) as (url, sent):
        engine = client(url)
        ask(engine)
        for _ in range(2):
            with pytest.raises(TranslateUnitRejected, match="is too large") as caught:
                ask(engine, "BIG")
            assert caught.value.__context__ is None
    assert paths(sent).count("responses") == probes


@pytest.mark.parametrize(("base_url", "mode"), [("https://gateway.example.com/v1", "auto"), ("", "chat")],
                         ids=["public", "fixed-chat"])
def test_only_local_auto_tries_responses_after_chat_is_latched(base_url, mode):
    replies = {"responses": NOT_FOUND, CHAT: chat_ok()}
    engine = client(base_url or "http://127.0.0.1:8080/v1", TRANSLATE_API_MODE=mode)
    seen = []
    engine._post = lambda path, body: (seen.append(path), (*replies[path], {}))[1]
    ask(engine)
    seen.clear()
    replies.update({"responses": responses_ok(), CHAT: CONTEXT_400})
    with pytest.raises(TranslateUnitRejected):
        ask(engine)
    assert set(seen) == {CHAT}


# ── 기본 thinking 끄기 ────────────────────────────────────────────────────────


@pytest.mark.parametrize(("url", "env", "expected"), [
    ("http://127.0.0.1:8080/v1", {}, "off"),
    ("http://127.0.0.1:8080/v1", {"TRANSLATE_REASONING": ""}, "off"),      # docker-compose
    ("http://host.docker.internal:8080/v1", {}, "off"),
    ("http://127.0.0.1:8080/v1", {"TRANSLATE_REASONING": "low"}, ""),
    ("http://127.0.0.1:8080/v1", {"TRANSLATE_REASONING_STYLE": "none"}, ""),
    ("http://127.0.0.1:8080/v1", {"TRANSLATE_REASONING_STYLE": "openrouter"}, ""),
    ("http://127.0.0.1:8080/v1",
     {"TRANSLATE_EXTRA_BODY": '{"chat_template_kwargs":{"enable_thinking":true}}'}, ""),
    ("http://127.0.0.1:8080/v1", {"TRANSLATE_EXTRA_BODY": '{"reasoning_effort":"high"}'}, ""),
    ("http://127.0.0.1:8080/v1", {"TRANSLATE_EXTRA_BODY": '{"top_k":20}'}, "off"),
    ("https://gateway.example.com/v1", {}, ""),
    ("https://gateway.example.com/v1", {"TRANSLATE_REASONING_STYLE": "chat_template_kwargs"}, ""),
    ("http://[::1/v1", {}, ""),             # 형식 오류는 종전처럼 클라이언트 생성이 알린다
])
def test_default_is_decided_only_for_local_hosts_without_a_user_choice(url, env, expected):
    assert env_cfg(url, **env).default_reasoning == expected


def test_default_turns_thinking_off_in_both_modes():
    engine = client("http://127.0.0.1:8080/v1")
    for mode in ("chat", "responses"):
        assert engine._build_payload(mode, "s", "u", 10)["chat_template_kwargs"] == OFF


def test_user_choice_replaces_the_default():
    for env, expected in (
        ({"TRANSLATE_REASONING": "high"}, {"enable_thinking": True}),
        ({"TRANSLATE_REASONING_STYLE": "none"}, None),
        ({"TRANSLATE_EXTRA_BODY": '{"chat_template_kwargs":{"thinking_budget":9}}'},
         {"thinking_budget": 9}),
    ):
        payload = client("http://127.0.0.1:8080/v1", **env)._build_payload("chat", "s", "u", 10)
        assert payload.get("chat_template_kwargs") == expected


def test_default_changes_neither_cache_identity_nor_budget():
    cfg = env_cfg("http://127.0.0.1:8080/v1")
    bare = replace(cfg, default_reasoning="")
    assert cfg.default_reasoning == "off"
    assert cfg.reasoning == "" and cfg.request_variant == ""
    assert cfg.max_output_tokens == bare.max_output_tokens


def test_existing_unit_cache_and_state_survive_the_default(tmp_path):
    from app.translate.engine import run_translation

    (tmp_path / "result.md").write_text("This document explains the model in detail.\n", encoding="utf-8")
    # 용어집 요청은 JSON 배열을 기대한다
    with serve(lambda path, body: chat_ok(
        "[]" if "용어집 편집자" in body["messages"][0]["content"]
        else "이 문서는 모델을 자세히 설명합니다."
    )) as (url, sent):
        cfg = env_cfg(url)
        before = replace(cfg, default_reasoning="")      # 기본값이 없던 때의 설정
        assert run_translation(tmp_path, "ko", before).translated == 1
        assert thinking(sent) == [None] * len(sent)
        old = json.loads((tmp_path / "translations/ko/state.json").read_text())
        count = len(sent)
        again = run_translation(tmp_path, "ko", cfg)
        assert again.cached == 1 and again.translated == 0 and len(sent) == count
        new = json.loads((tmp_path / "translations/ko/state.json").read_text())
    assert new.keys() == old.keys()
    for key in ("reasoning", "request_variant", "warnings"):
        assert new[key] == old[key]


MISTRAL = {"error": {"message": "chat_template is not supported for Mistral tokenizers."}}
WRAPPED = {"error": {"message": "litellm.APIError: unexpected keyword 'chat_template_kwargs'", "code": "500"}}


@pytest.mark.parametrize("refusal", [
    (400, MISTRAL), (400, {"error": {"message": "bad request"}}), (415, "no"), (422, "no"),
    (500, WRAPPED), (404, {"error": "got an unexpected keyword argument 'enable_thinking'"}),
    (200, MISTRAL), (200, {"error": {"message": "bad", "type": "invalid_request_error"}}),
    (500, "Internal Server Error"), Drop,
], ids=["400-named", "400", "415", "422", "500-named", "404-named", "200-named", "200-unit",
        "500-plain", "dropped"])
def test_refused_default_gives_way_and_stays_away(refusal, caplog):
    def reply(path, body):
        if "chat_template_kwargs" not in body:
            return chat_ok()
        if refusal is Drop:
            raise Drop
        return refusal

    with serve(reply) as (url, sent), caplog.at_level(logging.WARNING, "app.translate.client"):
        engine = client(url)
        assert ask(engine) == "번역" and ask(engine) == "번역"
    assert thinking(sent) == [OFF, None, None] and set(paths(sent)) == {CHAT}
    assert all(body["stream"] for _, body in sent)       # 스트리밍까지 의심하지 않는다
    assert sum("thinking 끄기 요청" in record.message for record in caplog.records) == 1
    assert engine.compatibility_warnings == ()           # state·report에는 남기지 않는다


def test_named_refusal_inside_a_stream_gives_way():
    failure = b"data: " + json.dumps(MISTRAL).encode() + b"\n\n"
    with serve(lambda path, body: failure if "chat_template_kwargs" in body
               else event(content="번역") + end()) as (url, sent):
        assert ask(client(url)) == "번역"
    assert thinking(sent) == [OFF, None]


def test_refusal_on_responses_gives_way_too():
    def reply(path, body):
        if path == CHAT:
            return NOT_FOUND
        return (400, "Bad Request") if "chat_template_kwargs" in body else responses_ok()

    with serve(reply) as (url, sent):
        assert ask(client(url)) == "응답 번역"
    assert paths(sent) == [CHAT, "responses", "responses"]


def test_unrelated_rejection_keeps_the_default_for_later_units():
    def reply(path, body):
        if path != CHAT:
            return NOT_FOUND
        return CONTEXT_400 if body["messages"][-1]["content"] == "HUGE" else chat_ok()

    with serve(reply) as (url, sent):
        engine = client(url)
        with pytest.raises(TranslateUnitRejected, match="context length"):
            ask(engine, "HUGE")
        assert thinking(sent)[:2] == [OFF, None]
        sent.clear()
        assert ask(engine) == "번역" and thinking(sent) == [OFF]
        sent.clear()                             # 한 번 통한 뒤에는 무관한 400을 필드 탓으로 보지 않는다
        with pytest.raises(TranslateUnitRejected):
            ask(engine, "HUGE")
        assert thinking(sent) == [OFF, OFF] and paths(sent) == [CHAT, "responses"]


def test_a_named_error_removes_the_default_even_after_it_worked():
    with serve(lambda path, body: (400, MISTRAL) if "chat_template_kwargs" in body
               and body["messages"][-1]["content"] == "later" else chat_ok()) as (url, sent):
        engine = client(url)
        assert ask(engine) == "번역" and ask(engine, "later") == "번역" and ask(engine) == "번역"
    assert thinking(sent) == [OFF, OFF, None, None]


def test_streaming_refusal_is_not_blamed_on_the_default():
    with serve(lambda path, body: (400, "unknown field") if body.get("stream")
               else chat_ok()) as (url, sent):
        engine = client(url)
        assert ask(engine) == "번역" and ask(engine) == "번역"
    assert [(bool(body.get("stream")), "chat_template_kwargs" in body) for _, body in sent] == [
        (True, True), (True, False), (False, False), (False, True),
    ]


def test_server_refusing_both_streaming_and_the_default_still_translates():
    with serve(lambda path, body: (400, "unknown field")
               if body.get("stream") or "chat_template_kwargs" in body else chat_ok()) as (url, sent):
        engine = client(url)
        assert [ask(engine) for _ in range(3)] == ["번역"] * 3
    assert "stream" not in sent[-1][1] and thinking(sent)[-2:] == [None, None]


def test_answer_put_in_the_reasoning_field_makes_the_default_give_way():
    """vLLM의 Qwen3 + deepseek_r1 파서 — 끄기를 받으면 답 전체를 reasoning_content로 보낸다."""
    def reply(path, body):
        if path != CHAT:
            return NOT_FOUND
        if "chat_template_kwargs" in body:
            return event(reasoning_content="번역") + end()
        return event(reasoning_content="생각") + event(content="번역") + end()

    with serve(reply) as (url, sent):
        engine = client(url)
        assert ask(engine) == "번역" and ask(engine) == "번역"
    assert paths(sent) == [CHAT] * 3 and thinking(sent) == [OFF, None, None]


def test_empty_answer_is_not_blamed_on_a_default_that_worked():
    with serve(lambda path, body: chat_ok("" if body["messages"][-1]["content"] == "EMPTY" else "번역")
               ) as (url, sent):
        engine = client(url)
        ask(engine)
        with pytest.raises(TranslateEmptyOutput):
            ask(engine, "EMPTY")
    assert thinking(sent) == [OFF, OFF]


def test_truncated_empty_answer_does_not_prove_the_default_works():
    """본문 없는 잘림 뒤에도 빈 답이면 기본값을 의심할 수 있어야 한다."""
    def reply(path, body):
        if "chat_template_kwargs" not in body:
            return chat_ok()
        return chat_ok("", "length" if body["max_tokens"] == 100 else "stop")

    with serve(reply) as (url, sent):
        assert ask(client(url)) == "번역"
    assert thinking(sent) == [OFF, OFF, None]


def test_late_success_without_the_default_does_not_remove_one_that_worked():
    """기본값을 뺀 재시도가 오가는 사이 다른 요청이 기본값으로 성공했다."""
    def reply(path, body):
        if body["messages"][-1]["content"] != "slow":
            return chat_ok()
        if "chat_template_kwargs" in body:
            return 400, "Bad Request"
        assert ask(engine, "fast") == "번역"
        return chat_ok()

    with serve(reply) as (url, sent):
        engine = client(url, TRANSLATE_API_MODE="chat")
        assert ask(engine, "slow") == "번역" and ask(engine) == "번역"
    assert thinking(sent) == [OFF, None, OFF, OFF]


def test_store_refusal_is_not_blamed_on_the_default():
    with serve(lambda path, body: (400, "unknown field: store") if "store" in body
               else responses_ok()) as (url, sent):
        engine = client(url, TRANSLATE_API_MODE="responses")
        assert ask(engine) == "응답 번역" and ask(engine) == "응답 번역"
    assert thinking(sent)[-1] == OFF and "store" not in sent[-1][1]


@pytest.mark.parametrize("busy", [UNLOADED, {"message": "busy", "code": 503}], ids=["unloaded", "503"])
@pytest.mark.parametrize("streamed", [False, True])
def test_overload_in_a_200_answer_is_not_blamed_on_the_default(busy, streamed):
    failure = {"error": busy}
    reply = b"data: " + json.dumps(failure).encode() + b"\n\n" if streamed else (200, failure)
    with serve(lambda path, body: reply) as (url, sent):
        with pytest.raises(TranslateAPIError):
            ask(client(url, TRANSLATE_API_MODE="chat", TRANSLATE_MAX_RETRIES="2"))
    assert thinking(sent) == [OFF] * 3


def test_overload_is_not_blamed_on_the_default():
    """429는 횟수가 아니라 시간으로 기다린다 — 아래 '요청 한도' 절."""
    with serve(lambda path, body: (503, "busy") if path == CHAT else NOT_FOUND) as (url, sent):
        with pytest.raises(TranslateAPIError, match="HTTP 503"):
            ask(client(url))
    assert thinking(sent)[0] == OFF and paths(sent) == [CHAT, "responses"]


def test_exhausted_message_does_not_suggest_what_is_already_sent():
    cfg = env_cfg("http://127.0.0.1:8080/v1")
    assert "TRANSLATE_REASONING=off" not in _exhausted_message(cfg)
    assert "TRANSLATE_REASONING=off" in _exhausted_message(replace(cfg, default_reasoning=""))


# ── 서버가 무시한 off ─────────────────────────────────────────────────────────


IGNORED = "TRANSLATE_REASONING=off를 따르지"


def _thinks(chars, then=b"", keys=("reasoning_content",)):
    """reasoning을 정확히 chars자 보낸다."""
    return b"".join(
        event(**dict.fromkeys(keys, "t" * min(100, chars - at))) for at in range(0, chars, 100)
    ) + then


@pytest.mark.parametrize("env", [{}, {"TRANSLATE_REASONING": "off"}, {"TRANSLATE_REASONING": "low"},
                                 {"TRANSLATE_REASONING_STYLE": "none"}])
def test_long_thinking_is_never_cut(env):
    """off를 무시해도 결국 답하는 서버가 있다 — 첫 답 앞에서도 뒤에서도 끊지 않는다."""
    answer = _thinks(60_000, event(content="늦은 번역") + end())
    with serve(lambda path, body: answer) as (url, sent):
        engine = client(url, **env)
        assert [ask(engine), ask(engine)] == ["늦은 번역"] * 2
    assert len(sent) == 2


@pytest.mark.parametrize("reasoning", ["", "off", "low"])
def test_empty_truncation_is_doubled_for_every_setting(reasoning):
    with serve(lambda path, body: chat_ok("", "length") if body["max_tokens"] == 100
               else chat_ok()) as (url, sent):
        engine = client(url, TRANSLATE_REASONING=reasoning)
        assert [ask(engine), ask(engine)] == ["번역"] * 2
    assert [body["max_tokens"] for _, body in sent] == [100, 200] * 2


def test_ignored_off_is_reported_once(caplog):
    answer = _thinks(2_001, event(content="번역") + end())
    with serve(lambda path, body: answer) as (url, _sent), caplog.at_level(logging.WARNING, "app.translate.client"):
        engine = client(url, TRANSLATE_REASONING="off")
        assert engine.compatibility_warnings == ()
        ask(engine), ask(engine)
    assert sum(IGNORED in record.message for record in caplog.records) == 1
    assert len(engine.compatibility_warnings) == 1 and IGNORED in engine.compatibility_warnings[0]


@pytest.mark.parametrize(("env", "answer"), [
    ({"TRANSLATE_REASONING": "off"}, _thinks(2_000, event(content="번역") + end())),
    ({"TRANSLATE_REASONING": "off"},
     _thinks(2_000, event(content="번역") + end(), keys=("reasoning", "reasoning_content"))),
    ({"TRANSLATE_REASONING": "off"}, event(content="번역") + _thinks(9_000, end())),
    ({}, _thinks(9_000, event(content="번역") + end())),
    ({"TRANSLATE_REASONING": "low"}, _thinks(9_000, event(content="번역") + end())),
], ids=["short", "both-fields", "after-content", "default", "low"])
def test_thinking_is_reported_only_when_an_explicit_off_is_ignored(env, answer):
    """both-fields는 vLLM 0.11–0.15 — 같은 사고를 두 필드에 함께 싣는다."""
    with serve(lambda path, body: answer) as (url, _sent):
        engine = client(url, **env)
        assert ask(engine) == "번역" and engine.compatibility_warnings == ()


def test_job_with_long_thinking_translates_every_unit_and_reports_the_ignored_off(tmp_path):
    from app.translate.engine import run_translation

    korean = {
        "This document explains the model in detail.": "이 문서는 모델을 자세히 설명합니다.",
        "The training data comes from public benchmarks.": "학습 데이터는 공개 벤치마크에서 가져왔습니다.",
        "All results are listed in the next section.": "모든 결과는 다음 절에 정리했습니다.",
    }

    def reply(path, body):
        source = body["messages"][-1]["content"].rsplit("[번역할 원문]\n", 1)[-1].strip()
        return _thinks(60_000, event(content=korean.get(source, "[]")) + end())

    (tmp_path / "result.md").write_text("\n\n".join(korean) + "\n", encoding="utf-8")
    with serve(reply) as (url, _sent):
        result = run_translation(tmp_path, "ko", env_cfg(url, TRANSLATE_REASONING="off"))
    assert result.status == "done" and result.translated == 3 and not result.kept_original
    for name in ("state.json", "report.json"):
        saved = json.loads((tmp_path / "translations/ko" / name).read_text())
        assert sum(IGNORED in warning for warning in saved["warnings"]) == 1


# ── HTTP 200 오류 본문 ────────────────────────────────────────────────────────


@pytest.mark.parametrize("error", [
    UNLOADED, {"message": "engine busy", "code": 503}, {"message": "hiccup"}, "plain text",
], ids=["unloaded", "503", "no-code", "string"])
@pytest.mark.parametrize("mode", ["chat", "responses"])
def test_transient_error_in_a_200_body_is_retried(mode, error):
    replies = iter([(200, {"error": error}), chat_ok() if mode == "chat" else responses_ok("번역")])
    with serve(lambda path, body: next(replies)) as (url, sent):
        engine = client(url, TRANSLATE_API_MODE=mode, TRANSLATE_MAX_RETRIES="1")
        assert ask(engine) == "번역"
    assert len(sent) == 2 and thinking(sent) == [OFF, OFF]


@pytest.mark.parametrize("error", [
    {"message": "Prompt too long", "type": "invalid_request_error", "code": "context_length_exceeded"},
    {"message": "Request aborted: prefill needs too much memory", "type": "invalid_request_error",
     "param": None, "code": "prefill_memory_aborted"},
    {"message": "Prefill would exceed memory", "type": "server_error", "code": "prefill_memory_exceeded"},
], ids=["context", "prefill-aborted", "prefill-exceeded"])
def test_unit_level_error_in_a_200_body_rejects_the_unit(error):
    with serve(lambda path, body: (200, {"error": error})) as (url, sent):
        with pytest.raises(TranslateUnitRejected, match="HTTP 200"):
            ask(client(url, TRANSLATE_API_MODE="chat", TRANSLATE_REASONING="off",
                       TRANSLATE_MAX_RETRIES="3"))
    assert len(sent) == 1


def test_policy_error_in_a_200_body_is_a_content_rejection():
    body = {"error": {"message": "flagged", "code": "content_policy_violation"}}
    with serve(lambda path, _body: (200, body)) as (url, _sent):
        with pytest.raises(TranslateContentRejected):
            ask(client(url, TRANSLATE_API_MODE="chat"))


def test_finished_answer_next_to_an_error_field_is_still_an_answer():
    """error 자리를 늘 채워 보내는 게이트웨이 — 종전에도 번역문으로 썼다."""
    status, body = chat_ok()
    with serve(lambda path, _body: (status, {**body, "error": {"code": 0, "message": "ok"}})) as (url, _sent):
        assert ask(client(url)) == "번역"


def test_truncated_answer_next_to_an_error_field_is_still_a_truncation():
    filler = {"error": {"code": 0, "message": "ok"}}
    with serve(lambda path, body: (200, {**chat_ok(*(("앞", "length") if body["max_tokens"] == 100
                                                     else ("전체 번역",)))[1], **filler})) as (url, _sent):
        assert ask(client(url)) == "전체 번역"


def test_filtered_answer_next_to_an_error_field_is_a_content_rejection():
    body = {**chat_ok("", "content_filter")[1], "error": {"message": "no output"}}
    with serve(lambda path, _body: (200, body)) as (url, sent):
        with pytest.raises(TranslateContentRejected):
            ask(client(url))
    assert paths(sent) == [CHAT]


# ── 요청 한도(429)와 로컬 재시도 ─────────────────────────────────────────────


@pytest.fixture
def clock(monkeypatch):
    """대기가 곧 시간의 흐름인 가상 시계 — 한도 대기 3분을 실제로 기다리지 않는다."""
    class Clock:
        now = 1_000.0

        def monotonic(self):
            return self.now

        time = monotonic

        def sleep(self, seconds):
            self.now += max(0.0, seconds)

    clock = Clock()
    monkeypatch.setattr(client_mod, "time", clock)
    return clock


def _limited(error):
    return b"data: " + json.dumps({"error": error}).encode() + b"\n\n"


LIMITS = pytest.mark.parametrize("limit", [
    (429, "slow down"),
    (429, {"error": {"message": "rejected {'chat_template_kwargs': ...}: slow down"}}),
    (200, {"error": {"message": "slow down", "code": "429"}}),
    (200, {"error": {"message": "enable_thinking request: slow down", "code": 429}}),
    (200, {"error": {"message": "slow down", "type": "invalid_request_error", "code": 429}}),
    _limited({"message": "slow down", "code": 429}),
    _limited({"message": "slow down", "type": "rate_limit_error"}),
], ids=["http", "http-echo", "200-body", "200-echo", "200-typed", "stream", "stream-type"])


@LIMITS
def test_rate_limit_is_waited_for_without_blaming_the_default(clock, limit):
    """재시도 횟수(0)와 무관하게 기다린다. 본문이 필드를 되울려도 바로 다시 보내지 않는다."""
    replies = iter([limit] * 3)
    with serve(lambda path, body: next(replies, chat_ok())) as (url, sent):
        engine = client(url)
        assert ask(engine) == "번역"
    assert paths(sent) == [CHAT] * 4 and thinking(sent) == [OFF] * 4
    assert clock.now - 1_000 >= 1 + 3 + 9 and engine.api_mode_used == "chat"


@LIMITS
def test_endless_rate_limit_fails_the_job_without_asking_responses(clock, limit):
    """같은 계정의 같은 한도다 — responses로 답을 받으면 그 잡은 스트리밍까지 잃는다."""
    with serve(lambda path, body: limit if path == CHAT else responses_ok()) as (url, sent):
        with pytest.raises(TranslateAPIError, match="HTTP 429.*3분") as caught:
            ask(client(url))
    assert not isinstance(caught.value, TranslateUnitRejected)
    assert set(paths(sent)) == {CHAT} and thinking(sent) == [OFF] * len(sent)
    assert 170 <= clock.now - 1_000 <= 270


@pytest.mark.parametrize("status", [429, 200])
def test_exhausted_quota_is_not_repeated_on_responses(clock, status):
    body = {"error": {"message": "You exceeded your current quota", "code": "insufficient_quota"}}
    with serve(lambda path, _body: (status, body)) as (url, sent):
        with pytest.raises(TranslateAPIError, match="결제"):
            ask(client(url))
    assert paths(sent) == [CHAT] and clock.now == 1_000


def test_rate_limit_while_giving_up_the_default(clock):
    """필드를 뺀 재시도가 429를 받아도, 기다린 뒤의 성공으로 필드 탓임을 확정한다."""
    replies = iter([(400, "Bad Request"), (429, "slow down"), chat_ok(), chat_ok()])
    with serve(lambda path, body: next(replies)) as (url, sent):
        engine = client(url)
        assert ask(engine) == "번역" and ask(engine) == "번역"
    assert thinking(sent) == [OFF, None, None, None] and clock.now > 1_000


def test_rate_limit_on_the_responses_rescue_is_waited_for(clock):
    others = iter([(429, "slow down"), responses_ok(), responses_ok()])
    with serve(lambda path, body: _tight_context(path, body) if path == CHAT else next(others)
               ) as (url, sent):
        engine = client(url)
        assert [ask(engine, text) for text in ("a", "BIG", "BIG")] == ["번역", "응답 번역", "응답 번역"]
    assert paths(sent) == [CHAT, CHAT, "responses", "responses", CHAT, "responses"]
    assert clock.now > 1_000


@pytest.mark.parametrize("latched", [True, False], ids=["rescue", "negotiation"])
def test_endless_rate_limit_on_responses_is_not_a_unit_rejection(clock, latched):
    """chat이 거부한 유닛이라도, 풀리지 않는 한도 앞에서는 원문으로 채우지 않고 잡을 끝낸다."""
    with serve(lambda path, body: _tight_context(path, body) if path == CHAT else (429, "slow down")
               ) as (url, _sent):
        engine = client(url)
        if latched:
            ask(engine)
        with pytest.raises(TranslateAPIError, match="HTTP 429") as caught:
            ask(engine, "BIG")
    assert not isinstance(caught.value, TranslateUnitRejected)


@pytest.mark.parametrize("latched", [True, False], ids=["latched", "negotiation"])
def test_text_that_alone_is_rate_limited_is_not_sent_to_responses(monkeypatch, latched):
    """responses로 보내면 같은 한도에 다시 걸려 모든 요청을 또 멈춘다."""
    with serve(lambda path, body: (429, "too many tokens") if body["messages"][-1]["content"] == "BIG"
               else chat_ok()) as (url, sent):
        engine = client(url)
        if latched:
            ask(engine)

        def limited(*_args):
            raise client_mod._only_this_limited("too many tokens")

        monkeypatch.setattr(engine._gate, "limited", limited)
        with pytest.raises(TranslateUnitRejected, match="이 원문만"):
            ask(engine, "BIG")
    assert set(paths(sent)) == {CHAT}


# ── 프록시 ───────────────────────────────────────────────────────────────────


@pytest.fixture
def proxied(monkeypatch):
    for name in ("NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy", "CURL_CA_BUNDLE"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")     # 닿으면 연결이 거부된다
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/certs/corp.pem")
    return monkeypatch


def test_loopback_request_bypasses_the_proxy(proxied):
    with serve(lambda path, body: chat_ok()) as (url, sent):
        assert ask(client(url)) == "번역"
    assert len(sent) == 1


@pytest.mark.parametrize(("host", "direct"), [
    ("localhost", True), ("mlx.localhost", True), ("127.0.0.5", True), ("[::1]", True),
    ("host.docker.internal", True), ("192.168.0.9", False), ("vllm", False),
    ("studio.local", False), ("gateway.example.com", False),
])
def test_only_loopback_sessions_ignore_the_whole_environment(proxied, host, direct):
    """세션 설정(.netrc 포함)만 본다 — 사설망의 프록시는 전송 계층이 뺀다(아래)."""
    session = client(f"http://{host}:8080/v1").session
    settings = session.merge_environment_settings(f"http://{host}:8080/v1", {}, True, None, None)
    assert session.trust_env is not direct
    assert bool(settings["proxies"]) is not direct
    assert settings["verify"] == "/certs/corp.pem"         # 사설 CA 설정은 어느 쪽이든 유지된다


@pytest.mark.parametrize(("host", "direct"), [
    ("127.0.0.1", True), ("host.docker.internal", True), ("192.168.0.9", True), ("vllm", True),
    ("studio.local", True), ("gateway.example.com", False),
])
def test_text_and_key_for_any_local_host_never_reach_the_proxy(proxied, monkeypatch, host, direct):
    used = []

    def send(self, request, **kwargs):
        used.append(kwargs["proxies"])
        raise ConnectionError("전송하지 않는다")

    monkeypatch.setattr(HTTPAdapter, "send", send)
    with pytest.raises(ConnectionError):
        client(f"http://{host}:8080/v1").session.post(f"http://{host}:8080/v1/{CHAT}", json={})
    assert len(used) == 1 and bool(used[0]) is not direct
