"""Server-controlled destinations and per-request transport guards."""

import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from urllib.parse import urlsplit

from fastapi import HTTPException

from .db import document

_guard = ContextVar("research_guard", default=None)
_image = ContextVar("research_image", default=None)


def capabilities(provider, model):
    """Only the operator can attest a model's limits and image support."""
    try:
        catalog = json.loads(os.environ.get("RESEARCH_MODELS") or "{}")
        raw = catalog.get(f"{provider}/{model}", {})
        if not isinstance(raw, dict):
            raise ValueError
    except (ValueError, AttributeError) as exc:
        raise HTTPException(503, "RESEARCH_MODELS 설정을 확인하세요") from exc
    fields = (
        "max_input_tokens",
        "context_tokens",
        "max_output_tokens",
        "max_images",
        "max_image_bytes",
    )
    result = {name: raw.get(name) for name in fields}
    if any(v is not None and (type(v) is not int or v <= 0) for v in result.values()):
        raise HTTPException(503, "RESEARCH_MODELS 입력 한도를 확인하세요")
    return {
        **result,
        "vision": raw.get("vision") if type(raw.get("vision")) is bool else None,
        "source": "operator" if raw else None,
    }


def local(url):
    parsed = urlsplit(url.strip())
    return (
        parsed.scheme in ("http", "https")
        and parsed.hostname
        in ("127.0.0.1", "::1", "localhost", "host.docker.internal", "ollama")
        and "@" not in parsed.netloc
        and "\\" not in url
    )


def remote_provider(provider):
    return provider not in ("ollama", "local-openai")


def pinned(library, doc, remote):
    return guard(
        library,
        doc["document_id"],
        remote,
        doc["policy_version"],
        doc["epoch"],
        doc["revision_id"],
    )


def guard(library, did, remote, policy_version=None, epoch=None, revision=None):
    def check(url=None):
        with library.connect() as db:
            row = document(db, did)
        if epoch is not None and row["epoch"] != epoch:
            raise HTTPException(409, "문서 상태가 변경되었습니다")
        if revision is not None and row["revision_id"] != revision:
            raise HTTPException(409, "원문 버전이 변경되었습니다")
        if not remote and url and not local(url):
            raise HTTPException(403, "등록된 로컬 목적지가 아닙니다")
        if remote:
            if not row["external_allowed"] or (
                policy_version is not None and row["policy_version"] != policy_version
            ):
                raise HTTPException(
                    403, "이 논문의 외부 전송이 차단되었습니다. 공용 설정을 확인하세요."
                )
        return row

    return check


@contextmanager
def sending(check, image=None):
    check()
    token = _guard.set(check)
    picture = _image.set(image)
    try:
        yield
        check()
    finally:
        _guard.reset(token)
        _image.reset(picture)


def before_send(url, payload, mode):
    check = _guard.get()
    if check is None:
        return
    data = _image.get()
    if data:
        uri = "data:image/png;base64," + data
        if mode == "ollama":
            payload["messages"][-1]["images"] = [data]
        elif mode == "responses":
            payload["input"] = [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": payload["input"]},
                        {"type": "input_image", "image_url": uri},
                    ],
                }
            ]
        else:
            user = payload["messages"][-1]
            user["content"] = [
                {"type": "text", "text": user["content"]},
                {"type": "image_url", "image_url": {"url": uri}},
            ]
    check(url)
