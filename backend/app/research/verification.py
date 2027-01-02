"""Conservative local claim checks and immutable input for an explicit second opinion."""

import json
import re
from collections import Counter

from fastapi import HTTPException

from .db import check_version, one
from .sources import evidence, normalize

_NUMBER = re.compile(r"(?<![\w.])[−+-]?\d+(?:[.,]\d+)*(?:[eE][+-]?\d+)?")
_UNIT = re.compile(
    r"(?<![\w.])([−+-]?\d+(?:[.,]\d+)*)\s*(%p|%|kg|mg|mm|cm|ms|GHz|MHz|GB|MB|GiB|MiB|°C|seconds?|percent(?:age points?)?)"
)
_CELL = re.compile(r"\b(?:TN|FN|FP|TP)\b")
_MATH = re.compile(
    r"\\(?:[dt]?frac|sum|prod|sqrt|times|div)\b|[=/^_]|[A-Z]{1,4}\s*[+−-]\s*[A-Z]{1,4}\b"
)


def _formula(text):
    return re.sub(r"\s+", "", text.replace(r"\left", "").replace(r"\right", ""))


def _incomplete(source, quote):
    start = source.find(quote)
    if start < 0 or source.count(quote) != 1:
        return True
    end = start + len(quote)
    before, after = source[:start], source[end:]
    if re.match(r"^[/=+^_%*}]", after.lstrip()) or before.rstrip().endswith(
        ("/", "=", "+", "^", "_", "*", "{")
    ):
        return True
    if quote[0].isdigit() and before and before[-1] in "0123456789.−-+":
        return True
    if quote[-1].isdigit() and re.match(r"^(?:\d|[.,]\d)", after):
        return True
    if (_CELL.search(quote) or _NUMBER.search(quote)) and (
        "|" in before[-2:]
        or "|" in after[:2]
        or before.endswith(">")
        or after.startswith("<")
    ):
        # A single table cell says nothing about the applicable row or column.
        return True
    return False


def compare(text, quote, source=None):
    """Report contradictions separately from evidence that still needs interpretation."""
    a, b = normalize(text), normalize(quote)
    if not b:
        return "needs_review", ["no_evidence"]
    issues = []
    if Counter(_NUMBER.findall(a)) - Counter(_NUMBER.findall(b)):
        issues.append("number")
    if Counter(_UNIT.findall(a)) - Counter(_UNIT.findall(b)):
        issues.append("unit")
    if _CELL.search(a) and _CELL.search(b) and _CELL.findall(a) != _CELL.findall(b):
        issues.append("cells")
    math = _MATH.search(b)
    if math and _MATH.search(a) and _formula(a) not in _formula(b):
        issues.append("formula")
    if issues:
        return "mismatch", issues
    if source is not None and _incomplete(normalize(source), b):
        return "needs_review", ["fragment"]
    if a == b or math and _formula(a) == _formula(b):
        return "matched", []
    return "needs_review", ["interpretation"]


def prior_answer(db, doc, body):
    """Take the original evidence from storage. The client cannot substitute another crop."""
    if body.excerpts:
        raise HTTPException(422, "검증 요청은 원답에 저장된 근거만 사용합니다")
    row = db.execute(
        """SELECT params,result,revision_id FROM runs WHERE document_id=? AND run_id=?
        AND kind NOT IN ('quiz','verify') AND result IS NOT NULL""",
        (doc["document_id"], body.result_id),
    ).fetchone()
    if not row or row["revision_id"] != doc["revision_id"]:
        raise HTTPException(409, "같은 원문 버전의 답변을 선택하세요")
    params = json.loads(row["params"])
    result = json.loads(row["result"])
    if params["model"] == body.model:
        raise HTTPException(422, "원답과 다른 모델을 선택하세요")
    used = result["coverage"]["used_pages"]
    if body.scope.mode == "pages" and not set(used) <= set(body.scope.pages):
        raise HTTPException(422, "원답이 사용한 쪽을 모두 포함하세요")
    citations = []
    image_id = None
    for eid in result["evidence_ids"]:
        ev = evidence(db, doc, eid)
        if ev["location"] == "previous_revision" or ev["page"] not in used:
            raise HTTPException(409, "근거 버전과 범위를 다시 확인하세요")
        if ev.get("has_image"):
            image_id = eid
        if ev.get("quote"):
            citations.append(
                {
                    "page": ev["page"],
                    "quote": ev["quote"],
                    "lang": ev.get("lang", "orig"),
                }
            )
    if result["image_used"] and not image_id:
        raise HTTPException(409, "검증할 이미지 근거가 없습니다")
    return used, dict(
        run_id=body.result_id,
        model=params["model"],
        answer=result["answer"],
        claim_texts=[claim["text"] for claim in result["claims"]],
        citations=citations,
        image_id=image_id,
        chart=result.get("chart") if image_id else None,
        translation_run_id=doc["translation_run_id"]
        if any(c["lang"] == "ko" for c in citations)
        else None,
    )


def original_crop(db, doc, prior):
    if prior.get("translation_run_id"):
        check_version(doc["translation_run_id"], prior["translation_run_id"])
    if not prior.get("image_id"):
        return None
    return one(
        db,
        """SELECT image FROM evidence WHERE document_id=? AND revision_id=?
            AND evidence_id=? AND image IS NOT NULL""",
        (doc["document_id"], doc["revision_id"], prior["image_id"]),
    )["image"]


def comparison(prior, rows):
    """Retain every original claim even if the reviewer omits a verdict."""
    output = []
    for i, original in enumerate(prior["claim_texts"], 1):
        reviews = [r for r in rows if r.get("claim_number") == i]
        verdicts = {r.get("verdict") for r in reviews}
        decision = verdicts.pop() if len(verdicts) == 1 else "uncertain"
        if decision not in ("agree", "disagree") or not any(
            r.get("evidence_ids") for r in reviews
        ):
            decision = "uncertain"
        output.append(
            dict(
                claim_number=i,
                original=original,
                verdict=decision,
                reasons=[r["text"] for r in reviews],
            )
        )
    return dict(run_id=prior["run_id"], model=prior["model"], claims=output)
