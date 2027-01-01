"""Unlimited-OCR-2's pinned SGLang OpenAI streaming API adapter."""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import json
import logging
import re
import threading
import time
import uuid
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image

from .base import (
    EngineCapabilities,
    EngineError,
    EngineUnavailable,
    JobCanceled,
    NullSink,
    OCREngine,
    OutputLimitError,
    RepetitiveOutputError,
)
from .page_budget import PageOutputLimit, StreamTokens, first_capped_page, through_page
from .postprocess import (
    BlockStream,
    _split_multi_pages,
    save_results_multi,
    save_results_single,
)
from .region_rescue import RegionOutput, rescue_files
from .repetition import SemanticRepetitionDetector
from .image_input import normalize_model_image

logger = logging.getLogger(__name__)

# dill.loads accepts the standard pickle GLOBAL representation. This references
# the installed wheel's official class, without importing CUDA into the web app.
NGRAM_PROCESSOR = json.dumps(
    {
        "callable": (
            b"csglang.srt.sampling.custom_logit_processor\nDeepseekOCRNoRepeatNGramLogitProcessor\n."
        ).hex()
    }
)


# wait_until_ready의 준비 확인 간격(초)
MODEL_WAIT_POLL_S = 1.0
# 서버 오류 본문에서 읽는 바이트와 메시지로 남기는 글자 수
ERROR_BODY_MAX_BYTES = 64 * 1024
ERROR_DETAIL_MAX_CHARS = 300
# /api/health가 sidecar 확인을 기다리는 상한(초) — 넘기면 직전 결과를 낸다 (provider_health)
HEALTH_PROBE_WAIT_S = 1.0
# 영역 재처리(run_single_rescue) 예산 — 페이지 한 장당 영역 호출 수·시간 상한. 실측 116쪽 논문의
# 최악 페이지가 29회·114초였다(24회 상한에서는 줄 6개를 비운 채 0.387로 게이트에 걸렸다).
RESCUE_MAX_CALLS = 40
RESCUE_MAX_SECONDS = 240.0


class SGLangUnavailable(EngineUnavailable):
    """SGLang에 연결할 수 없거나 아직 준비되지 않음."""


class SGLangTimeout(EngineError):
    """읽기 시간 초과. 서비스는 살아 있고 같은 요청은 다시 시간을 넘기기 쉽다."""

    retry_same_page = False


class SGLangRequestRejected(EngineError):
    """서버가 요청 자체를 거부함(4xx). 같은 요청은 다시 보내도 거부된다."""

    retry_same_page = False


# 오류 문구에 요청·문서 내용이 되돌아온 부분: 검증 오류의 input 값, 모델 출력 마커
_ECHOED_INPUT = re.compile(r"""['"]input['"]\s*:|<PAGE>|<BLOCK>|<\|""")
_LONG_RUN = re.compile(r"\S{80,}")


def _server_message(payload) -> str:
    """서버 오류 응답에서 로그·예외에 남길 문구만 꺼낸다 — 한 줄, 길이 제한, 요청 내용 제외."""
    if isinstance(payload, bytes):
        text = payload.decode("utf-8", "replace")
        try:
            payload = json.loads(text)
        except ValueError:
            payload = text
    if isinstance(payload, dict):
        inner = payload.get("error", payload)
        payload = (
            next((inner[key] for key in ("message", "detail") if inner.get(key)), "")
            if isinstance(inner, dict) else inner
        )
    text = _ECHOED_INPUT.split(payload if isinstance(payload, str) else str(payload or ""), 1)[0]
    text = "".join(char if char.isprintable() else " " for char in text)
    text = _LONG_RUN.sub("…", " ".join(text.split()))
    return text[:ERROR_DETAIL_MAX_CHARS]


def _server_failure(code, payload, *, streaming: bool = False) -> EngineError:
    """서버가 알린 오류(HTTP 상태나 스트림 안의 error 이벤트)를 예외로 바꾸고 로그에 남긴다."""
    code = code if type(code) is int else None
    label = f"HTTP {code}" if code is not None else "코드 없음"
    detail = _server_message(payload) or "사유 없음"
    logger.warning("SGLang 오류 응답 (%s): %s", label, detail)
    if code == 503:
        return SGLangUnavailable(
            f"SGLang is unavailable ({label}): {detail}", during_request=streaming
        )
    if code is not None and 400 <= code < 500:
        return SGLangRequestRejected(f"SGLang rejected the request ({label}): {detail}")
    return EngineError(f"SGLang generation failed ({label}): {detail}")


def _may_be_capped(segment: str, cap: int) -> bool:
    """이 페이지가 페이지 토큰 상한에서 잘렸을 수 있는가 — 토큰 수를 넉넉히 올려 잡아 판정한다.

    상한 여부는 스트림 끝의 토큰 목록으로만 알 수 있는데, 반복으로 끊은 스트림에는 그것이
    없다. 영문자·공백은 2자, 나머지는 UTF-8 1바이트를 토큰 하나로 센다."""
    loose = sum(1 for char in segment if char.isascii() and (char.isalpha() or char == " "))
    return loose // 2 + len(segment.encode("utf-8", "replace")) - loose >= cap


async def _raise_for_status(response) -> None:
    if response.is_success:
        return
    body = b""
    async for block in response.aiter_bytes():
        body += block
        if len(body) >= ERROR_BODY_MAX_BYTES:
            break
    raise _server_failure(response.status_code, body[:ERROR_BODY_MAX_BYTES])


class SGLangPageLimit(PageOutputLimit):
    """Page limit reported by the SGLang token guard."""


def page_budget_reached(ids, limit):
    return first_capped_page(ids, limit) is not None


class SGLangEngine(OCREngine):
    name = "unlimited2"
    device = "cuda"
    dtype_name = "bfloat16"

    def __init__(self, settings):
        self._settings = settings
        self.url = settings.sidecar_url or "http://127.0.0.1:10000"
        # OCR starts before a document can be granted external consent.
        endpoint = httpx.URL(self.url)
        if (endpoint.scheme not in {"http", "https"} or endpoint.userinfo
                or endpoint.host not in {"localhost", "127.0.0.1", "::1", "host.docker.internal", "unlimited-ocr2"}
                or endpoint.query or endpoint.fragment):
            raise ValueError("OCR_SIDECAR_URL must point to the local OCR service")
        self._loaded = False
        self._health = None
        # 한 번이라도 준비 확인에 성공했는지 — 그 전의 미준비는 정상 기동 과정(starting),
        # 그 뒤의 미준비는 sidecar 중단·재시작(unavailable)이다 (provider_health)
        self.ever_ready = False
        # 지금 장애의 대기 데드라인(time.monotonic). 첫 대기가 정하고 준비 확인 성공이 지운다 —
        # 대기열의 잡과 한 잡의 여러 페이지가 상한을 각자 다시 쓰지 않게 한다.
        self._wait_deadline: float | None = None
        # /api/health용 sidecar 확인 — 한 번에 하나만 돌고(single-flight) 마지막 결과를 남긴다
        self._probe_lock = threading.Lock()
        self._probe: concurrent.futures.Future | None = None
        self._last_probe: dict | None = None

    @property
    def loaded(self):
        return self._loaded

    def capabilities(self):
        return EngineCapabilities(
            model_id=self._settings.model_id,
            model_revision=self._settings.model_revision,
            provider="sglang",
            runtime="sglang-0.5.20.dev13+g75b9b06b02",
        )

    def _mark_unavailable(self):
        self._loaded = False
        self._health = {"status": "unavailable"}

    def load(self):
        s = self._settings
        try:
            with httpx.Client(
                base_url=self.url, trust_env=False, timeout=s.sidecar_health_timeout_s
            ) as client:
                # In the pinned wheel both /health variants run an inference and
                # wait at least one second. /ready checks startup, pause, shutdown
                # and unhealthy state without scheduling a synthetic generation.
                # Keep the live scheduler query and identity checks on every call.
                ready = client.get("/ready")
                ready.raise_for_status()
                response = client.get("/model_info")
                response.raise_for_status()
                info = response.json()
                runtime = client.get("/server_info")
                runtime.raise_for_status()
                runtime_info = runtime.json()
                if not isinstance(info, dict) or not isinstance(runtime_info, dict):
                    raise ValueError("SGLang identity metadata must be objects")
                if runtime_info.get("version") != "0.5.20.dev13+g75b9b06b02":
                    raise EngineError(
                        "SGLang runtime version mismatch. Rebuild and restart the pinned "
                        "OCR service as described in docs/UNLIMITED_OCR_2.md."
                    )
            # The launcher passes the resolved immutable snapshot directory. Never
            # advertise the configured revision for an unrelated running server.
            path = info.get("model_path", "")
            if not isinstance(path, str):
                raise ValueError("SGLang model path must be a string")
            path = path.rstrip("/")
            if (
                not path.endswith("/snapshots/" + s.model_revision)
                or "models--baidu--Unlimited-OCR-2/" not in path
            ):
                raise EngineError(
                    "SGLang model identity mismatch; start services/unlimited_ocr2/launch.py"
                )
            if (
                runtime_info.get("grammar_backend") != "none"
                or runtime_info.get("disable_outlines_disk_cache") is not True
            ):
                raise EngineError(
                    "SGLang optional grammar/cache must be disabled; "
                    "start services/unlimited_ocr2/launch.py"
                )
            self._loaded = True
            self.ever_ready = True
            self._wait_deadline = None
            self._health = {"status": "ready", "model_revision": s.model_revision}
        except (httpx.HTTPError, ValueError) as exc:
            self._mark_unavailable()
            raise SGLangUnavailable("Unlimited-OCR-2 SGLang is not ready") from exc
        except EngineError:
            self._mark_unavailable()
            raise

    def provider_health(self):
        # /api/health는 sidecar 확인을 HEALTH_PROBE_WAIT_S까지만 기다린다. 정지된 sidecar
        # 컨테이너는 이름 조회(getaddrinfo)가 10초 걸려 실패하는데 이 시간은 httpx 타임아웃
        # 밖이라, 예전에는 health 응답이 매번 10초 걸렸다(컨테이너 HEALTHCHECK 타임아웃 5초도
        # 넘는다). 확인은 데몬 스레드 하나에서만 돌고 — 동시 요청·다음 폴링은 진행 중인 확인을
        # 함께 기다려 멈춘 확인 위에 스레드를 쌓지 않는다 — 늦으면 실패로 단정하지 않고 직전
        # 결과를 낸다(바쁜 sidecar의 느린 응답이 '연결 안 됨' 오경보가 되지 않게). 그 대가로
        # 상태는 최대 확인 한 번만큼 늦게 바뀐다.
        with self._probe_lock:
            probe = self._probe
            if probe is None or probe.done():
                probe = self._probe = concurrent.futures.Future()
                threading.Thread(
                    target=self._run_probe, args=(probe,), name="sglang-health-probe",
                    daemon=True,  # 이름 조회에 멈춘 확인이 프로세스 종료를 붙잡지 않게
                ).start()
        try:
            return probe.result(timeout=HEALTH_PROBE_WAIT_S)
        except concurrent.futures.TimeoutError:
            return self._previous_health()

    def _previous_health(self):
        """확인이 늦을 때 낼 직전 상태 — 끝난 확인이 아직 없으면 마지막 load() 결과로 만든다."""
        if self._last_probe is not None:
            return self._last_probe
        if self._loaded:
            return {"status": "ready", "model_revision": self._settings.model_revision}
        return {
            "status": "unavailable" if self.ever_ready else "starting",
            "error": "Unlimited-OCR-2 SGLang readiness check is still running",
        }

    def _run_probe(self, probe):
        try:
            result = self._probe_now()
        except Exception as exc:  # noqa: BLE001 — api.health가 받아 error 상태로 낸다
            probe.set_exception(exc)
        else:
            self._last_probe = result
            probe.set_result(result)

    def _probe_now(self):
        try:
            self.load()
        except EngineError as exc:
            self._loaded = False
            # 한 번도 준비된 적 없는 일시적 미준비는 모델 다운로드·CUDA 그래프 캡처 중인
            # 정상 기동이다 — 웹은 '로딩 중'으로 두고(대기 상한을 넘기면 프리로드가
            # model_load_error로 올린다), 준비된 뒤 끊긴 sidecar만 '연결 안 됨'으로 띄운다.
            # 둘을 구분하지 않으면 웹은 기동 중을 장애로 띄우거나, 장애를 '로딩 중'으로 숨긴다.
            starting = exc.transient and not self.ever_ready
            self._health = {
                "status": "starting" if starting else "unavailable",
                "error": str(exc),
            }
        return self._health

    def wait_until_ready(self, cancel, on_wait=None):
        deadline = self._wait_deadline
        if deadline is None:
            deadline = time.monotonic() + self._settings.sidecar_model_wait_s
            self._wait_deadline = deadline
        while not cancel.is_set():
            try:
                self._load_or_cancel(cancel)
                return
            except EngineUnavailable:
                if time.monotonic() >= deadline:
                    raise
                if on_wait:
                    on_wait(
                        "모델 서비스가 돌아오기를 기다리는 중…" if self.ever_ready else
                        "모델 준비를 기다리는 중… (첫 실행은 모델 다운로드로 오래 걸릴 수 있습니다)"
                    )
                cancel.wait(MODEL_WAIT_POLL_S)
        raise JobCanceled()

    def renew_wait_budget(self):
        self._wait_deadline = None

    def _load_or_cancel(self, cancel):
        """load()를 데몬 스레드에서 돌려 취소에 바로 응답한다.

        정지된 컨테이너의 이름 조회는 10초쯤 멈추고 httpx 타임아웃도 듣지 않는다."""
        probe = concurrent.futures.Future()

        def run():
            try:
                probe.set_result(self.load())
            except Exception as exc:  # noqa: BLE001 — 기다리는 쪽에서 다시 던진다
                probe.set_exception(exc)

        threading.Thread(target=run, name="sglang-ready-wait", daemon=True).start()
        while not cancel.is_set():
            if concurrent.futures.wait([probe], timeout=0.1).done:
                return probe.result()
        raise JobCanceled()

    def payload(self, paths, *, single, rid, max_page_tokens=None):
        content = []
        for path in paths:
            mime = (
                "image/jpeg"
                if path.suffix.lower() in (".jpg", ".jpeg")
                else "image/png"
            )
            with Image.open(path) as source:
                prepared = normalize_model_image(source)
                try:
                    if prepared is source:
                        encoded = path.read_bytes()
                    else:
                        buffer = BytesIO()
                        prepared.save(buffer, format="PNG", compress_level=1)
                        encoded = buffer.getvalue()
                        mime = "image/png"
                finally:
                    if prepared is not source:
                        prepared.close()
            data = base64.b64encode(encoded).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{data}"},
                }
            )
        content.append(
            {
                "type": "text",
                "text": "<PAGE><image>" * len(paths) + "Multi page parsing.",
            }
        )
        return {
            "model": "Unlimited-OCR-2",
            "rid": rid,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": self._settings.max_length,
            "skip_special_tokens": False,
            "return_output_ids_in_sglext": True,
            "images_config": {"crop_mode": single},
            "custom_logit_processor": NGRAM_PROCESSOR,
            "custom_params": {
                "ngram_size": 35,
                "window_size": 128 if single else 1024,
                "page_token_id": 128827,
                "eos_token_id": 1,
                "max_page_tokens": max_page_tokens
                or self._settings.max_page_output_tokens
                or 20000,
            },
            "stream": True,
        }

    async def _stream(self, payload, sink, cancel, repetition, page_cap=None):
        s = self._settings
        # 서버 page guard(custom_params.max_page_tokens)와 같은 상한으로 잘림을 판정한다 —
        # 영역 재처리가 상한을 줄였는데 여기서 전역 상한을 보면, 서버가 끊은 영역이 정상
        # 종료(stop)로 보여 잘린 출력이 조용히 채택된다.
        cap = page_cap or s.max_page_output_tokens or 20000
        timeout = httpx.Timeout(
            s.sidecar_read_timeout_s, connect=s.sidecar_connect_timeout_s
        )
        async with httpx.AsyncClient(
            base_url=self.url, trust_env=False, timeout=timeout
        ) as client:

            async def consume():
                chunks, finish, size = [], None, 0
                tokens = StreamTokens()

                def check_repetition(text, *, end=False):
                    if repetition.feed(text, stream_end=end):
                        error = RepetitiveOutputError(repetition.message)
                        error.partial_text = "".join(chunks)
                        raise error

                async with client.stream(
                    "POST", "/v1/chat/completions", json=payload
                ) as response:
                    await _raise_for_status(response)
                    # Bound raw bytes and individual SSE frames before JSON parsing.
                    buffer = b""
                    async for block in response.aiter_bytes():
                        size += len(block)
                        if size > s.sidecar_max_response_mb * 1024 * 1024:
                            raise EngineError(
                                "SGLang response exceeds OCR_SIDECAR_MAX_RESPONSE_MB"
                            )
                        buffer += block
                        while b"\n" in buffer:
                            line, buffer = buffer.split(b"\n", 1)
                            if not line.startswith(b"data:"):
                                continue
                            data = line[5:].strip()
                            if data == b"[DONE]":
                                if finish not in ("stop", "length"):
                                    raise EngineError("SGLang stream ended without a valid finish reason")
                                if payload.get("return_output_ids_in_sglext") and not tokens.ids:
                                    raise EngineError("SGLang stream ended without token metadata")
                                raw = "".join(chunks)
                                capped = first_capped_page(tokens.ids, cap)
                                if capped is not None:
                                    return through_page(raw, capped), "page_limit"
                                check_repetition("", end=True)
                                return raw, finish
                            try:
                                event = json.loads(data)
                            except ValueError as exc:
                                raise EngineError("Invalid SGLang stream JSON") from exc
                            if not isinstance(event, dict):
                                raise EngineError("Malformed SGLang event")
                            if "error" in event:
                                error = event["error"]
                                raise _server_failure(
                                    error.get("code") if isinstance(error, dict) else None, event,
                                    streaming=True,
                                )
                            ext = event.get("sglext")
                            if ext is not None:
                                if not isinstance(ext, dict):
                                    raise EngineError("Malformed SGLang extension")
                                if "output_ids" in ext:
                                    tokens.append(ext["output_ids"])
                            choices = event.get("choices", [])
                            if not isinstance(choices, list) or len(choices) > 1:
                                raise EngineError("Unexpected SGLang choices")
                            for choice in choices:
                                if (not isinstance(choice, dict) or choice.get("index", 0) != 0
                                        or not isinstance(choice.get("delta", {}), dict)):
                                    raise EngineError("Malformed SGLang choice")
                                delta = choice.get("delta", {}).get("content")
                                if delta is not None and not isinstance(delta, str):
                                    raise EngineError("Malformed SGLang text")
                                reason = choice.get("finish_reason")
                                if finish is not None and (delta or reason is not None):
                                    raise EngineError("SGLang content after finish")
                                if delta:
                                    chunks.append(delta)
                                    check_repetition(delta)
                                    sink.on_text(delta)
                                if reason is not None:
                                    if reason not in ("stop", "length"):
                                        raise EngineError("Invalid SGLang finish reason")
                                    finish = reason
                raise EngineError("SGLang stream ended without [DONE]")

            task = asyncio.create_task(consume())
            deadline = time.monotonic() + s.sidecar_read_timeout_s
            completed = False
            try:
                while not task.done():
                    if cancel.is_set():
                        raise JobCanceled()
                    if time.monotonic() >= deadline:
                        raise SGLangTimeout("SGLang OCR timeout")
                    await asyncio.wait({task}, timeout=0.1)
                result = await task
                completed = True
                return result
            finally:
                # Cancel closes the streaming socket; the wheel's document-window
                # finally releases its internal reuse session and prefetched windows.
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                if not completed:
                    try:
                        await client.post(
                            "/abort_request", json={"rid": payload["rid"]}, timeout=5
                        )
                    except httpx.HTTPError:
                        pass  # Socket-disconnect cleanup is still owned by SGLang.

    def _before_loop(self, error, repetition) -> str | None:
        """반복으로 멈춘 multi 출력에서 멈춘 페이지까지의 원문. 남길 앞 페이지가 없으면 None."""
        partial = getattr(error, "partial_text", "")
        if not partial.lstrip().startswith("<PAGE>"):
            return None  # 첫 마커가 없으면 감지기의 페이지 번호가 한 칸 밀린다
        # 마지막 델타에 다음 페이지가 섞였어도 멈춘 페이지가 마지막 세그먼트가 되게 자른다
        segments = partial.split("<PAGE>")[1:][: repetition.page_index + 1]
        cap = self._settings.max_page_output_tokens or 20000
        for index, segment in enumerate(segments[:-1]):
            if _may_be_capped(segment, cap):
                segments = segments[: index + 1]
                break
        return "<PAGE>" + "<PAGE>".join(segments) if len(segments) > 1 else None

    def _stream_failure(self, exc) -> EngineError:
        """생성 요청 중의 전송 예외를 '서비스 중단'과 '살아 있는 서비스의 실패'로 나눈다."""
        if isinstance(exc, (httpx.ReadTimeout, httpx.WriteTimeout)):
            return SGLangTimeout(f"SGLang OCR timeout ({type(exc).__name__})")
        if isinstance(exc, httpx.TransportError):
            self._mark_unavailable()
            return SGLangUnavailable(
                f"SGLang OCR connection failed ({type(exc).__name__})",
                during_request=not isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)),
            )
        return EngineError("SGLang OCR returned an unreadable response")

    def _run(self, paths, out_dir, sink, cancel, *, single):
        if cancel.is_set():
            raise JobCanceled()
        self.load()
        sink = BlockStream(sink)
        repetition = SemanticRepetitionDetector(
            max_page_chars=self._settings.max_page_output_chars,
            max_page_tokens=None,
            expected_pages=len(paths),
        )
        payload = self.payload(paths, single=single, rid=uuid.uuid4().hex)
        looped = None
        try:
            raw, finish = asyncio.run(self._stream(payload, sink, cancel, repetition))
        except RepetitiveOutputError as exc:
            raw = None if single else self._before_loop(exc, repetition)
            if raw is None:
                raise
            looped, finish = exc, "loop"  # 앞 페이지의 산출물을 남긴 뒤 다시 올린다
        except SGLangUnavailable:
            self._mark_unavailable()
            raise
        except (httpx.HTTPError, ValueError) as exc:
            raise self._stream_failure(exc) from exc
        if cancel.is_set():
            raise JobCanceled()
        sink.end()
        images = []
        try:
            for path in paths:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            output = (
                save_results_single(
                    "\n".join(_split_multi_pages(raw)), images[0], str(out_dir)
                )
                if single
                else save_results_multi(raw, images, str(out_dir))
            )
        except Exception as exc:
            if looped is None:
                raise
            logger.warning("반복 앞 페이지의 산출물 저장 실패 (%s)", type(exc).__name__)
            raise looped from exc
        finally:
            for image in images:
                image.close()
        if looped is not None:
            looped.partial_output = output
            raise looped
        if finish == "page_limit":
            raise SGLangPageLimit(
                max(1, len(_split_multi_pages(raw))), output=None if single else output
            )
        if finish == "length":
            raise OutputLimitError(
                "SGLang output token limit reached",
                partial_output=None if single else output,
            )
        return output

    def run_multi(
        self, image_paths: list[Path], out_dir: Path, sink, cancel: threading.Event
    ):
        return self._run(image_paths, out_dir, sink, cancel, single=False)

    def run_single(
        self, image_path: Path, out_dir: Path, sink, cancel: threading.Event
    ):
        return self._run([image_path], out_dir, sink, cancel, single=True)

    supports_region_rescue = True

    def run_single_rescue(
        self, model_image, page_image, out_dir, sink, cancel, on_region=None, line_text=None
    ):
        """반복 생성으로 실패한 페이지를 영역 단위로 다시 읽는다 — 알고리즘은 region_rescue 참조."""
        if cancel.is_set():
            raise JobCanceled()
        self.load()
        s = self._settings
        started = time.monotonic()

        def read_crop(path, cap, chars):
            payload = self.payload(
                [path], single=True, rid=uuid.uuid4().hex, max_page_tokens=cap
            )
            repetition = SemanticRepetitionDetector(
                max_page_chars=chars, max_page_tokens=None, expected_pages=1
            )
            try:
                raw, finish = asyncio.run(
                    self._stream(payload, NullSink(), cancel, repetition, page_cap=cap)
                )
                output = RegionOutput(
                    finish not in ("page_limit", "length"), raw,
                    {"page_limit": "cap", "length": "length"}.get(finish, "ok"),
                )
            except RepetitiveOutputError as exc:
                output = RegionOutput(False, getattr(exc, "partial_text", ""), "loop")
            except SGLangUnavailable:
                self._mark_unavailable()
                raise
            except (httpx.HTTPError, ValueError) as exc:
                raise self._stream_failure(exc) from exc
            finally:
                path.unlink(missing_ok=True)
            return output

        return rescue_files(
            model_image, page_image, out_dir, sink, cancel, read_crop,
            page_tokens=s.max_page_output_tokens or 20000, page_chars=s.max_page_output_chars,
            max_calls=RESCUE_MAX_CALLS,
            deadline=lambda: time.monotonic() - started > RESCUE_MAX_SECONDS,
            on_region=on_region, line_text=line_text,
        )
