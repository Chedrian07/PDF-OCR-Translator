"""Versioned notes, source evidence, exports and private answer keys."""

import csv
import io
import json
import re
import time
from typing import Literal

from fastapi import HTTPException, Header, Query, Request, Response
from pydantic import BaseModel, Field

from .db import check_version, digest, document, encode, key, one
from .expressions import literal
from .router import D, listing, router
from .sources import (
    SelectionInput,
    check_source,
    evidence,
    normalize,
    prepare,
    refresh,
    save_evidence,
)


@router.get(D + "/pages/{page}/regions")
def regions(request: Request, did: str, page: int, revision_id: str):
    doc = refresh(request.app.state, did)
    check_version(doc["revision_id"], revision_id)
    with request.app.state.library.connect() as db:
        document(db, did)
        row = one(
            db,
            "SELECT regions FROM pages WHERE document_id=? AND page=? AND lang='orig'",
            (did, page),
        )
        return {"page": page, "bbox_space": 1000, "items": json.loads(row["regions"])}


@router.get(D + "/evidence/{eid}")
def source(request: Request, did: str, eid: str, image: bool = False):
    with request.app.state.library.connect() as db:
        doc = document(db, did)
        if image:
            row = one(
                db,
                "SELECT image FROM evidence WHERE document_id=? AND evidence_id=? AND image IS NOT NULL",
                (did, eid),
            )
            return Response(
                row["image"],
                media_type="image/png",
                headers={"Cache-Control": "no-store"},
            )
        return evidence(db, doc, eid)


class Note(BaseModel):
    body_md: str = Field(min_length=1, max_length=50000)


class Record(Note, SelectionInput):
    kind: Literal[
        "note", "citation", "annotation", "highlight", "answer", "automatic"
    ] = "note"
    category: str = Field(default="", max_length=80)
    evidence_ids: list[str] = Field(default_factory=list, max_length=100)
    revision_id: str | None = None


def unpack(db, doc, row):
    item = dict(row)
    item.pop("import_key")
    item["evidence_ids"] = json.loads(item["evidence_ids"])
    item["evidence"] = [evidence(db, doc, e) for e in item["evidence_ids"]]
    return item


def insert(db, doc, body, ids, import_key=None):
    rid = key("record")
    db.execute(
        "INSERT INTO records VALUES(?,?,?,?,?,?,1,?,?)",
        (
            rid,
            doc["document_id"],
            body.kind,
            body.body_md,
            encode(ids),
            body.category,
            time.time(),
            import_key,
        ),
    )
    return unpack(db, doc, one(db, "SELECT * FROM records WHERE record_id=?", (rid,)))


@router.post(D + "/records", status_code=201)
def create(request: Request, did: str, body: Record):
    st = request.app.state
    selections = []
    if body.excerpts:
        doc = refresh(st, did)
        check_version(doc["revision_id"], body.revision_id)
        selections = [prepare(st, doc, excerpt) for excerpt in body.excerpts]
    with st.library.connect(True) as db:
        current = document(db, did)
        ids = list(dict.fromkeys(body.evidence_ids))
        for eid in ids:
            evidence(db, current, eid)
        if selections:
            check_source(current, doc)
            body.check_translation(current)
            ids.extend(save_evidence(db, did, *entry) for entry in selections)
        return insert(db, current, body, ids)


def filtered(db, did, q, kind, category, record_id, *, oldest=False):
    query = normalize(q)
    pattern = literal(query) if query else None
    order = "updated,record_id" if oldest else "updated DESC,record_id"
    for row in db.execute(
        """SELECT * FROM records WHERE document_id=?
        AND (?='' OR kind=? OR (?='manual' AND kind<>'automatic'))
        AND (?='' OR category=?) AND (?='' OR record_id=?) ORDER BY """
        + order,
        (did, kind, kind, kind, category, category, record_id, record_id),
    ):
        if not pattern or pattern.search(normalize(row["body_md"])):
            yield row


@router.get(D + "/records")
def records(
    request: Request,
    did: str,
    q: str = Query("", max_length=2000),
    record_id: str = "",
    kind: str = "",
    category: str = "",
    cursor: int = Query(0, ge=0),
    limit: int = Query(30, ge=1, le=100),
):
    with request.app.state.library.connect() as db:
        doc = document(db, did)
        rows = list(filtered(db, did, q, kind, category, record_id))
        result = listing(rows, cursor, limit)
        result["items"] = [unpack(db, doc, r) for r in result["items"]]
        return result


@router.patch(D + "/records/{rid}")
@router.delete(D + "/records/{rid}")
def edit(
    request: Request,
    did: str,
    rid: str,
    body: Note | None = None,
    if_match: str = Header(),
):
    with request.app.state.library.connect(True) as db:
        doc = document(db, did)
        row = one(
            db, "SELECT * FROM records WHERE record_id=? AND document_id=?", (rid, did)
        )
        if str(row["version"]) != if_match.strip('"'):
            raise HTTPException(409, unpack(db, doc, row))
        if request.method == "DELETE":
            db.execute("DELETE FROM records WHERE record_id=?", (rid,))
            return {"removed": rid}
        if not body:
            raise HTTPException(422)
        db.execute(
            "UPDATE records SET version=version+1,body_md=?,updated=? WHERE record_id=?",
            (body.body_md, time.time(), rid),
        )
        return unpack(
            db, doc, one(db, "SELECT * FROM records WHERE record_id=?", (rid,))
        )


class Legacy(Note):
    local_id: str = Field(min_length=1, max_length=256)
    kind: Literal["note", "answer", "citation", "highlight"] = "note"
    page: int | None = Field(default=None, ge=1)
    lang: Literal["orig", "ko"] = "orig"
    revision_id: str | None = None
    history: bool = False


def legacy_source(db, doc, item):
    if item.page is None:
        return []
    if not doc["revision_id"] or item.page > doc["page_count"]:
        raise ValueError("현재 문서의 쪽 범위를 벗어납니다")
    if item.revision_id and item.revision_id != doc["revision_id"]:
        raise ValueError("원문이 변경되어 다시 확인해야 합니다")
    row = db.execute(
        "SELECT body FROM pages WHERE document_id=? AND page=? AND lang=?",
        (doc["document_id"], item.page, item.lang),
    ).fetchone()
    # Old notes have no source version. A page number alone cannot prove a quote.
    quote = normalize(item.body_md) if item.kind in ("highlight", "citation") else ""
    matches = normalize(row[0]).count(quote) if row and quote else 0
    ev = dict(
        evidence_id=key("ev"),
        page=item.page,
        lang=item.lang,
        revision_id=doc["revision_id"],
        quote=quote if matches else "",
        location="exact" if matches == 1 else "page_only",
        imported=True,
    )
    if item.lang == "ko":
        ev["translation_run_id"] = doc["translation_run_id"]
    return [save_evidence(db, doc["document_id"], ev)]


def legacy_keys(item):
    original = item.model_dump(include={"local_id", "body_md", "kind"})
    # Preserve IDs from the first importer, which saved all reader notes as notes.
    keys = [digest(original), digest(original | {"kind": "note"})]
    if item.page is not None:
        if item.history:
            original["local_id"] = "session-history"
        keys.insert(0, digest(original | {"page": item.page, "lang": item.lang}))
    return keys


@router.post(D + "/imports")
def imports(request: Request, did: str, items: list[Legacy]):
    results = []
    if any(item.page is not None for item in items):
        refresh(request.app.state, did)
    with request.app.state.library.connect(True) as db:
        doc = document(db, did)
        for item in items:
            keys = legacy_keys(item)
            prior = db.execute(
                "SELECT record_id FROM records WHERE document_id=? AND import_key IN (?,?,?) LIMIT 1",
                (did, keys[0], keys[-2], keys[-1]),
            ).fetchone()
            if prior:
                results.append({"record_id": prior[0], "duplicate": True})
                continue
            try:
                ids = legacy_source(db, doc, item)
            except ValueError as exc:
                results.append({"error": str(exc), "duplicate": False})
                continue
            record = insert(
                db, doc, Record(kind=item.kind, body_md=item.body_md), ids, keys[0]
            )
            results.append({"record_id": record["record_id"], "duplicate": False})
    duplicates = sum(r["duplicate"] for r in results)
    failed = sum("error" in r for r in results)
    return {
        "items": results,
        "imported": len(results) - duplicates - failed,
        "duplicates": duplicates,
        "failed": failed,
    }


def csv_cell(text):
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def markdown_text(text):
    return re.sub(r"([\\\[\]<>*_])", r"\\\1", normalize(text))


@router.get(D + "/export")
def export(
    request: Request,
    did: str,
    format: Literal["md", "csv"] = "md",
    kind: str = "",
    category: str = "",
    record_id: str = "",
    q: str = Query("", max_length=2000),
):
    out = io.StringIO()
    writer = csv.writer(out)
    if format == "csv":
        writer.writerow(
            ["kind", "body_md", "sources", "document_id", "title", "category"]
        )
    with request.app.state.library.connect() as db:
        doc = document(db, did)
        if format == "md":
            out.write(f"# {markdown_text(doc['title'])}\n\n")
        for row in filtered(db, did, q, kind, category, record_id, oldest=True):
            item = unpack(db, doc, row)
            refs = []
            for ev in item["evidence"]:
                lang = "번역" if ev.get("lang") == "ko" else "원문"
                state = {"exact": "위치 일치", "previous_revision": "이전 버전"}.get(
                    ev["location"], "쪽만 확인"
                )
                quote = markdown_text(ev["quote"]) if format == "md" else ev["quote"]
                label = (
                    f"{ev['page']}쪽 · {lang} · {state} · {ev['revision_id']} · {quote}"
                )
                if ev.get("has_image"):
                    label += f" ![영역](/api/research/v1/documents/{did}/evidence/{ev['evidence_id']}?image=true)"
                refs.append(label)
            body = item["body_md"]
            if format == "csv":
                writer.writerow(
                    [
                        item["kind"],
                        csv_cell(body),
                        "\n".join(refs),
                        did,
                        csv_cell(doc["title"]),
                        csv_cell(item["category"]),
                    ]
                )
            else:
                category = (
                    " · " + markdown_text(item["category"]) if item["category"] else ""
                )
                out.write(
                    f"## {item['kind']}{category}\n\n{body}\n\n"
                    + "\n".join(refs)
                    + "\n\n"
                )
    return Response(
        out.getvalue(),
        media_type="text/csv" if format == "csv" else "text/markdown",
        headers={"Content-Disposition": f'attachment; filename="notes.{format}"'},
    )


_ATTEMPTS = """SELECT a.attempt_id,a.run_id,a.answers,q.items,r.created,r.revision_id,
    json_extract(r.params, '$.difficulty') difficulty FROM attempts a
    JOIN quizzes q USING(run_id) JOIN runs r USING(run_id) WHERE r.document_id=?"""


def _score(doc, row, questions, answers):
    return {
        "attempt_id": row["attempt_id"],
        "run_id": row["run_id"],
        "quiz_created": row["created"],
        "difficulty": row["difficulty"],
        "revision_id": row["revision_id"],
        "previous_revision": row["revision_id"] != doc["revision_id"],
        "score": sum(answers.get(q["id"]) == q["answer"] for q in questions),
        "answered": len(answers),
        "total": len(questions),
    }


@router.get(D + "/attempts")
def attempts(
    request: Request,
    did: str,
    cursor: int = Query(0, ge=0),
    limit: int = Query(15, ge=1, le=50),
):
    """List progress without returning questions, choices, hints or answer keys."""
    with request.app.state.library.connect() as db:
        doc = document(db, did)
        rows = db.execute(
            _ATTEMPTS + " ORDER BY a.rowid DESC LIMIT ? OFFSET ?",
            (did, limit + 1, cursor),
        ).fetchall()
        return {
            "items": [
                _score(doc, row, json.loads(row["items"]), json.loads(row["answers"]))
                for row in rows[:limit]
            ],
            "next_cursor": cursor + limit if len(rows) > limit else None,
        }


def attempt(db, did, aid):
    doc = document(db, did)
    row = one(db, _ATTEMPTS + " AND a.attempt_id=?", (did, aid))
    questions = json.loads(row["items"])
    answers = json.loads(row["answers"])
    public = []
    for q in questions:
        item = {k: q[k] for k in ("id", "prompt", "options", "hint")}
        if q["id"] in answers:
            item.update(
                choice=answers[q["id"]],
                correct=answers[q["id"]] == q["answer"],
                answer=q["answer"],
                explanation=q["explanation"],
                page=q["page"],
                quote=q["quote"],
            )
        public.append(item)
    return {**_score(doc, row, questions, answers), "items": public}


@router.post(D + "/quizzes/{qid}/attempts", status_code=201)
def start(request: Request, did: str, qid: str):
    with request.app.state.library.connect(True) as db:
        document(db, did)
        one(
            db,
            "SELECT run_id FROM quizzes JOIN runs USING(run_id) WHERE run_id=? AND document_id=?",
            (qid, did),
        )
        aid = key("attempt")
        db.execute("INSERT INTO attempts(attempt_id,run_id) VALUES(?,?)", (aid, qid))
        return attempt(db, did, aid)


@router.get(D + "/attempts/{aid}")
def review(request: Request, did: str, aid: str):
    with request.app.state.library.connect() as db:
        return attempt(db, did, aid)


class Answer(BaseModel):
    item_id: str
    choice: int = Field(ge=0, strict=True)


@router.post(D + "/attempts/{aid}/answers")
def grade(request: Request, did: str, aid: str, body: Answer):
    with request.app.state.library.connect(True) as db:
        items = attempt(db, did, aid)["items"]
        q = next((q for q in items if q["id"] == body.item_id), None)
        if not q or body.choice >= len(q["options"]):
            raise HTTPException(422, "유효한 보기를 고르세요")
        answers = {i["id"]: i["choice"] for i in items if "choice" in i}
        if answers.setdefault(q["id"], body.choice) != body.choice:
            raise HTTPException(409, "이미 제출했습니다")
        db.execute(
            "UPDATE attempts SET answers=? WHERE attempt_id=?", (encode(answers), aid)
        )
        return attempt(db, did, aid)
