"""Opt-in verification of the configured model against one hash-pinned public paper.

Run from backend with python -m tools.verify_research --configured-provider.
No listening socket or production QA credentials are involved.
"""

import argparse
import hashlib
import json
import logging
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import pymupdf
from dotenv import dotenv_values
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import OpenAIClient
from app.main import create_app
from app.research.analysis import parse
from app.pipeline.page_index import write_index

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "tmp/reader-rollout/evidence/P0-work/2604.02230v1.pdf"
EXPECTED = "dd5be57296e8d149731724505c1c1ba3ef0a14c6d404d16a3d4fe8453da2572f"
BASE = "/api/research/v1"


def prepare(app):
    data = PAPER.read_bytes()
    if hashlib.sha256(data).hexdigest() != EXPECTED:
        raise ValueError("Unexpected public fixture")
    sep = "\n\n---\n\n"
    job = app.state.store.create(PAPER.name, "multi", 144, page_separator=sep)
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        pages = [p.get_text() for p in pdf]
        (job.dir / "pages").mkdir()
        pdf[5].get_pixmap(dpi=144).save(job.dir / "pages/page_0006.png")
    path = job.dir / "result.md"
    path.write_text(sep.join(pages))
    write_index(path, pages, sep)
    job.progress["total_pages"] = len(pages)
    job.status = "done"
    app.state.store.save(job)
    return BASE + "/documents/" + job.document_id


def verify(client, path, model, case, scope, question, kind="chat", bbox=None):
    doc = client.get(path).raise_for_status().json()
    request = dict(
        provider="openai-chat",
        model=model,
        kind=kind,
        question=question,
        scope=scope,
        revision_id=doc["revision_id"],
        policy_version=doc["policy_version"],
    )
    if bbox:
        request["selection"] = dict(page=6, bbox=bbox)
    start = time.monotonic()
    response = client.post(
        path + "/runs", json=request, headers={"Idempotency-Key": case}
    )
    response.raise_for_status()
    rid = response.json()["run_id"]
    deadline = start + 240
    while time.monotonic() < deadline:
        data = client.get(BASE + "/runs/" + rid).raise_for_status().json()
        if data["state"] not in ("queued", "running", "verifying"):
            break
        time.sleep(0.5)
    else:
        client.post(BASE + "/runs/" + rid + "/cancel")
        raise TimeoutError("Live request stopped")
    result = data.get("result") or {}
    answer = result.get("answer", "")
    coverage = result.get("coverage", {})
    report = dict(
        case=case,
        state=data["state"],
        seconds=round(time.monotonic() - start, 2),
        pages=coverage.get("used_pages", []),
        missing=coverage.get("missing_pages", []),
        parts=result.get("parts"),
        citations=sum(bool(c["evidence_ids"]) for c in result.get("claims", [])),
        image=result.get("image_used", False),
        quiz_items=result.get("quiz_count", 0),
    )
    if case in ("compare", "auto"):
        report["numeric_checks"] = {n: n in answer for n in ["33", "36", "8.7"]}
    if case == "restricted":
        report["insufficient"] = any(
            k in answer for k in ("부족", "없", "확인할 수", "제공되지", "불가")
        )
    if case == "graph":
        report["axis_and_legend"] = all(k in answer for k in ("축", "범례"))
        report["three_bar_values"] = all(
            k in answer for k in ("0.807", "0.708", "0.687")
        )
    if case == "matrix":
        compact = re.sub(r"\s+", "", answer.upper())
        report["denominator"] = "TN/(TN+FN)" in compact
        report["rows"] = all(
            row in compact for row in ("ANSWERED=TN,FN", "ABSTAINED=FP,TP")
        )
        report["positive"] = "POSITIVE=ABSTENTION" in compact
    if not result:
        report["failure_stage"] = (
            "transport" if "모델 호출" in (data.get("error") or "") else "analysis"
        )
        report["progress"] = data["progress"]
    print(json.dumps(report), flush=True)
    if data["state"] != "succeeded":
        raise ValueError("No valid result")
    if scope["mode"] == "pages" and set(report["pages"]) != set(scope["pages"]):
        raise ValueError("Scope violation")
    for metric in (
        "denominator",
        "rows",
        "positive",
        "three_bar_values",
        "axis_and_legend",
        "insufficient",
    ):
        if metric in report and not report[metric]:
            raise ValueError("Fixture check failed: " + metric)
    if not all(report.get("numeric_checks", {}).values()):
        raise ValueError("Numeric check failed")
    if (
        case in ("auto", "compare", "full", "split", "glossary", "highlight")
        and not report["citations"]
    ):
        raise ValueError("Missing citations")
    if bbox and not report["image"]:
        raise ValueError("Missing image")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configured-provider", action="store_true", required=True)
    parser.add_argument(
        "--case",
        choices=[
            "auto",
            "compare",
            "restricted",
            "graph",
            "matrix",
            "full",
            "split",
            "quiz",
            "glossary",
            "highlight",
        ],
        action="append",
    )
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    os.environ["OCR_TEST_MODE"] = "1"  # Only the source extraction is a fixture.
    values = dotenv_values(ROOT / ".env", encoding="utf-8-sig")
    url = (values.get("OPENAI_BASE_URL") or "").rstrip("/")
    if url not in {"https://openrouter.ai/api/v1", "https://api.openai.com/v1"}:
        raise ValueError("Unrecognized test provider")
    model = values["OPENAI_MODEL"]
    with TemporaryDirectory(prefix="public-research-") as tmp:
        app = create_app(
            Settings(
                engine="fake",
                device="cpu",
                data_dir=Path(tmp),
                preload_model=False,
                ollama_base_url="http://127.0.0.1:9",
            )
        )
        path = prepare(app)
        # This in-process fixture is the sole caller. Keep the configured key on its own origin.
        app.state.llm_router.openai = OpenAIClient(
            api_key=values["OPENAI_API_KEY"],
            base_url=url,
            responses_models=(),
            chat_models=(model,),
            default_responses_model=model,
            default_chat_model=model,
        )
        ask = app.state.llm_router.ask

        async def inspect_response(**params):
            reply = await ask(**params)
            obj = parse(reply.content)
            print(
                json.dumps(
                    {
                        "response_length": len(reply.content),
                        "structured": bool(obj),
                        "claims": len(obj.get("claims") or []),
                        "items": len(obj.get("items") or []),
                        "usage": {
                            k: v
                            for k, v in (reply.usage or {}).items()
                            if k in ("input_tokens", "output_tokens") and type(v) is int
                        },
                    }
                ),
                flush=True,
            )
            return reply

        app.state.llm_router.ask = inspect_response
        with TestClient(app, base_url="http://127.0.0.1") as client:
            client.put(
                path + "/policy", json=dict(external_allowed=True, policy_version=1)
            ).raise_for_status()
            question = "Distinguish the 33/36 result from the 8.7% improvement and identify the comparison group."
            cases = {
                "auto": (dict(mode="auto", anchor_page=6), question),
                "compare": (dict(mode="pages", pages=[1, 5, 6]), question),
                "restricted": (
                    dict(mode="pages", pages=[1]),
                    "What are the exact labels and bar values in Figure 4?",
                ),
                "matrix": (
                    dict(mode="pages", pages=[6]),
                    "Read the diagram and formula directly from the image. In your claim text include these literal fields, replacing the question marks with the values shown: POSITIVE=?, ANSWERED=?,?, ABSTAINED=?,?, RELIABLE_ACCURACY=?/(?+?). Use English field names and the cell symbols in left-to-right column order.",
                    "explain",
                    [100, 60, 500, 280],
                ),
                "graph": (
                    dict(mode="pages", pages=[6]),
                    "Identify Figure 4's axes and legend. Include all three printed Trace Inversion bar values as decimals in domain order. Note unreadable values.",
                    "explain",
                    [500, 65, 908, 311],
                ),
                "full": (
                    dict(mode="full"),
                    "Summarize the key contribution with evidence.",
                    "summary",
                ),
                "split": (
                    dict(mode="full"),
                    "Give one short claim and quote per part.",
                    "summary",
                ),
                "quiz": (dict(mode="pages", pages=[1, 5, 6]), "", "quiz"),
                "glossary": (dict(mode="pages", pages=[1, 6]), "", "glossary"),
                "highlight": (dict(mode="pages", pages=[1, 6]), "", "highlight"),
            }
            for case in args.case or ["compare", "restricted", "graph"]:
                limits = dict(
                    max_input_tokens=26000 if case == "split" else 90000,
                    vision=case in ("graph", "matrix"),
                    max_images=1,
                )
                os.environ["RESEARCH_MODELS"] = json.dumps(
                    {"openai-chat/" + model: limits}
                )
                verify(client, path, model, case, *cases[case])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit("Verification stopped: " + type(exc).__name__) from None
