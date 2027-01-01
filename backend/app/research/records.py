"""Versioned notes, source evidence, exports and private answer keys."""

import csv
import io
import json
import time
from typing import Literal

from fastapi import HTTPException, Header, Query, Request, Response
from pydantic import BaseModel, Field

from .db import check_version, digest, document, encode, key, one
from .router import D, listing, router
from .sources import Selection, evidence, normalize, prepare, refresh, save_evidence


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


class Record(Note):
    kind: Literal[
        "note", "citation", "annotation", "highlight", "answer", "automatic"
    ] = "note"
    category: str = Field(default="", max_length=80)
    evidence_ids: list[str] = Field(default_factory=list, max_length=100)
    revision_id: str | None = None
    selection: Selection | None = None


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
    selection = None
    if body.selection:
        doc = refresh(st, did)
        check_version(doc["revision_id"], body.revision_id)
        selection = prepare(st, doc, body.selection)
    with st.library.connect(True) as db:
        current = document(db, did)
        ids = list(dict.fromkeys(body.evidence_ids))
        for eid in ids:
            evidence(db, current, eid)
        if selection:
            check_version(current["revision_id"], body.revision_id)
            if body.selection.lang == "ko":
                check_version(
                    current["translation_run_id"], body.selection.translation_run_id
                )
            ids.append(save_evidence(db, did, *selection))
        return insert(db, current, body, ids)


@router.get(D + "/records")
def records(
    request: Request,
    did: str,
    q: str = "",
    kind: str = "",
    category: str = "",
    cursor: int = Query(0, ge=0),
    limit: int = Query(30, ge=1, le=100),
):
    with request.app.state.library.connect() as db:
        doc = document(db, did)
        rows = [
            r
            for r in db.execute(
                """SELECT * FROM records WHERE document_id=? AND (?='' OR kind=?)
                AND (?='' OR category=?) ORDER BY updated DESC,record_id""",
                (did, kind, kind, category, category),
            )
            if normalize(q).casefold() in normalize(r["body_md"]).casefold()
        ]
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


@router.post(D + "/imports")
def imports(request: Request, did: str, items: list[Legacy]):
    results = []
    with request.app.state.library.connect(True) as db:
        doc = document(db, did)
        for item in items:
            fingerprint = digest(item.model_dump())
            prior = db.execute(
                "SELECT record_id FROM records WHERE document_id=? AND import_key=?",
                (did, fingerprint),
            ).fetchone()
            rid = (
                prior[0]
                if prior
                else insert(db, doc, Record(**item.model_dump()), [], fingerprint)[
                    "record_id"
                ]
            )
            results.append({"record_id": rid, "duplicate": bool(prior)})
    return {"items": results}


@router.get(D + "/export")
def export(request: Request, did: str, format: Literal["md", "csv"] = "md"):
    out = io.StringIO()
    writer = csv.writer(out)
    if format == "csv":
        writer.writerow(["kind", "body_md", "sources"])
    with request.app.state.library.connect() as db:
        doc = document(db, did)
        for row in db.execute(
            "SELECT * FROM records WHERE document_id=? ORDER BY updated,record_id",
            (did,),
        ):
            item = unpack(db, doc, row)
            refs = []
            for ev in item["evidence"]:
                label = f"{ev['page']}쪽 · {ev['revision_id']} · {ev['quote']}"
                if ev.get("has_image"):
                    label += f" ![영역](/api/research/v1/documents/{did}/evidence/{ev['evidence_id']}?image=true)"
                refs.append(label)
            body = item["body_md"]
            if format == "csv":
                if body.lstrip().startswith(("=", "+", "-", "@")):
                    body = "'" + body
                writer.writerow([item["kind"], body, "\n".join(refs)])
            else:
                out.write(f"## {item['kind']}\n\n{body}\n\n" + "\n".join(refs) + "\n\n")
    return Response(
        out.getvalue(),
        media_type="text/csv" if format == "csv" else "text/markdown",
        headers={"Content-Disposition": f'attachment; filename="notes.{format}"'},
    )


def attempt(db, did, aid):
    document(db, did)
    row = one(
        db,
        """SELECT a.*,q.items FROM attempts a JOIN quizzes q USING(run_id)
           JOIN runs r USING(run_id) WHERE a.attempt_id=? AND r.document_id=?""",
        (aid, did),
    )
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
    return {
        "attempt_id": aid,
        "run_id": row["run_id"],
        "items": public,
        "score": sum(bool(q.get("correct")) for q in public),
        "answered": len(answers),
        "total": len(public),
    }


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
    choice: int = Field(ge=0)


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
