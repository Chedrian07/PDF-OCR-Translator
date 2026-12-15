"""JSON handling for the pinned OCR server, installed as sglang._ocr_json."""

from json import JSONDecodeError

import msgspec
from starlette.responses import JSONResponse


def loads(data):
    try:
        return msgspec.json.decode(data)
    except UnicodeError as exc:
        raise JSONDecodeError("Invalid UTF-8 in JSON", "", 0) from exc
    except (msgspec.DecodeError, RecursionError) as exc:
        # SGLang maps JSONDecodeError.msg and .pos to a request validation error.
        # Only malformed requests need a text copy to translate the byte offset.
        text = data if isinstance(data, str) else bytes(data).decode("utf-8", "replace")
        message, _, offset = str(exc).partition(" (byte ")
        offset = offset.removesuffix(")")
        pos = len(text)
        if offset.isdecimal():
            pos = len(text.encode("utf-8")[:int(offset)].decode("utf-8", "ignore"))
        raise JSONDecodeError(message, text, pos) from exc


def _numpy_value(value):
    import numpy as np

    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def dumps(value, *, order=None):
    return msgspec.json.encode(value, order=order, enc_hook=_numpy_value)


class OCRJSONResponse(JSONResponse):
    def render(self, content):
        return dumps(content)
