"""Shared library, policy and optimistic edits."""

import json
import sqlite3
import time
import unicodedata
from typing import Literal

from fastapi import APIRouter, Header, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from ..api import trash_job
from .db import check_version, document, encode, interrupt, key, one
from .sources import refresh, normalize

router = APIRouter(prefix="/api/research/v1")
D = "/documents/{did}"


def public(db, row):
    doc = dict(row)
    for name in ("stamp", "epoch", "relations"):
        doc.pop(name)
    for name in ("metadata", "position"):
        doc[name] = json.loads(doc[name])
    doc["external_allowed"] = bool(doc["external_allowed"])
    doc["favorite"] = bool(doc["favorite"])
    doc["labels"] = [
        dict(r)
        for r in db.execute(
            "SELECT * FROM membership m JOIN labels l ON m.label=l.id WHERE document_id=?",
            (doc["document_id"],),
        )
    ]
    return doc


def listing(rows, cursor=0, limit=30):
    return {
        "items": rows[cursor : cursor + limit],
        "next_cursor": cursor + limit if len(rows) > cursor + limit else None,
    }


@router.get("/documents")
def documents(
    request: Request,
    state: Literal["active", "trashed"] = "active",
    q: str = "",
    favorite: bool = False,
    folder: str = "",
    tag: str = "",
    cursor: int = Query(0, ge=0),
    limit: int = Query(30, ge=1, le=100),
):
    st = request.app.state
    with st.library.connect() as db:
        rows = [
            public(db, r)
            for r in db.execute(
                """SELECT * FROM documents WHERE state=? AND favorite>=?
                AND (purge_after IS NULL OR purge_after>?) ORDER BY updated DESC, document_id""",
                (state, favorite, time.time()),
            )
        ]
    rows = [
        r
        for r in rows
        if normalize(q).casefold() in normalize(r["title"]).casefold()
        and all(
            not label or any(x["id"] == label for x in r["labels"])
            for label in (folder, tag)
        )
    ]
    return listing(rows, cursor, limit)


@router.get(D)
def detail(request: Request, did: str):
    st = request.app.state
    refresh(st, did)
    with st.library.connect() as db:
        return public(db, document(db, did))


class Edit(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str | None = Field(None, min_length=1, max_length=512)
    favorite: StrictBool | None = None
    folder_ids: list[str] | None = None
    tag_ids: list[str] | None = None


@router.patch(D)
def update(request: Request, did: str, body: Edit, if_match: str = Header()):
    with request.app.state.library.connect(True) as db:
        row = document(db, did)
        check_version(row["version"], if_match)
        for kind, ids in (("folders", body.folder_ids), ("tags", body.tag_ids)):
            if ids is None:
                continue
            db.execute(
                "DELETE FROM membership WHERE document_id=? AND label IN (SELECT id FROM labels WHERE kind=?)",
                (did, kind),
            )
            for label in set(ids):
                one(db, "SELECT id FROM labels WHERE kind=? AND id=?", (kind, label))
                db.execute("INSERT INTO membership VALUES(?,?)", (did, label))
        db.execute(
            """UPDATE documents SET title=coalesce(?,title),favorite=coalesce(?,favorite),
                   updated=?, version=version+1 WHERE document_id=?""",
            (body.title, body.favorite, time.time(), did),
        )
        return public(db, document(db, did))


class Policy(BaseModel):
    external_allowed: StrictBool
    policy_version: int


@router.get(D + "/policy")
def policy(request: Request, did: str):
    with request.app.state.library.connect() as db:
        row = document(db, did)
        return Policy(**row | {"external_allowed": bool(row["external_allowed"])})


@router.put(D + "/policy")
def consent(request: Request, did: str, body: Policy):
    st = request.app.state
    with st.library.connect(True) as db:
        row = document(db, did)
        check_version(row["policy_version"], body.policy_version)
        db.execute(
            """UPDATE documents SET external_allowed=?,policy_version=policy_version+1,
                    epoch=epoch+1 WHERE document_id=?""",
            (body.external_allowed, did),
        )
        interrupt(db, did)
    if not body.external_allowed:
        with st.translate_lock:
            for (jid, _), task in st.translate_tasks.items():
                if jid == row["job_id"] and task.get("remote"):
                    task["cancel"].set()
    return policy(request, did)


class Position(BaseModel):
    revision_id: str
    page: int = Field(ge=1)
    fraction: float = Field(ge=0, le=1)
    block_id: str | None = None
    version: int


@router.get(D + "/position")
def position(request: Request, did: str):
    with request.app.state.library.connect() as db:
        return json.loads(document(db, did)["position"])


@router.put(D + "/position")
def progress(request: Request, did: str, body: Position):
    with request.app.state.library.connect(True) as db:
        row = document(db, did)
        previous = json.loads(row["position"])
        if (
            previous["version"] != body.version
            or row["revision_id"] != body.revision_id
        ):
            raise HTTPException(409, previous)
        if body.page > row["page_count"]:
            raise HTTPException(422, "마지막 쪽을 넘었습니다")
        body.version += 1
        db.execute(
            "UPDATE documents SET position=?,updated=? WHERE document_id=?",
            (body.model_dump_json(), time.time(), did),
        )
        return body


@router.post(D + "/trash")
@router.post(D + "/restore")
def transition(request: Request, did: str, if_match: str = Header()):
    st = request.app.state
    restore = request.url.path.endswith("/restore")
    with st.library.connect() as db:
        row = one(db, "SELECT * FROM documents WHERE document_id=?", (did,))
        if row["state"] in ("purging", "recovery_required") or (
            row["purge_after"] is not None and row["purge_after"] <= time.time()
        ):
            raise HTTPException(410, "복원 기한이 지났거나 복구가 필요한 자료입니다")
        if row["state"] == ("active" if restore else "trashed"):
            return public(db, row)
    if restore:
        if row["state"] != "trashed" or row["purge_after"] <= time.time():
            raise HTTPException(410, "복원 기한이 지났습니다")
        st.store.move_document(row["job_id"], True, if_match)
    else:
        trash_job(st, row["job_id"], if_match)
    with st.library.connect() as db:
        return public(
            db, one(db, "SELECT * FROM documents WHERE document_id=?", (did,))
        )


class Label(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=80)
    parent: str | None = None


def label_routes(kind):
    @router.get("/" + kind, name="list_" + kind)
    def labels(request: Request):
        with request.app.state.library.connect() as db:
            return {
                "items": [
                    dict(r)
                    for r in db.execute(
                        "SELECT * FROM labels WHERE kind=? ORDER BY normalized", (kind,)
                    )
                ],
                "next_cursor": None,
            }

    def save(request, body, lid=None, version=None):
        normalized = unicodedata.normalize("NFC", body.name).casefold()
        with request.app.state.library.connect(True) as db:
            parent = body.parent
            while parent:
                if parent == lid or kind == "tags":
                    raise HTTPException(409, "상위 폴더를 확인하세요")
                parent = one(
                    db,
                    "SELECT parent FROM labels WHERE kind=? AND id=?",
                    (kind, parent),
                )["parent"]
            try:
                if lid:
                    check_version(
                        one(
                            db,
                            "SELECT version FROM labels WHERE kind=? AND id=?",
                            (kind, lid),
                        )["version"],
                        version,
                    )
                    db.execute(
                        "UPDATE labels SET name=?,normalized=?,parent=?,version=version+1 WHERE id=?",
                        (body.name, normalized, body.parent, lid),
                    )
                else:
                    lid = key(kind)
                    db.execute(
                        "INSERT INTO labels VALUES(?,?,?,?,?,1)",
                        (lid, kind, body.name, normalized, body.parent),
                    )
            except sqlite3.IntegrityError as exc:
                raise HTTPException(409, "같은 이름이 있습니다") from exc
            return one(db, "SELECT * FROM labels WHERE id=?", (lid,))

    @router.post("/" + kind, name="add_" + kind)
    def create(request: Request, body: Label):
        return save(request, body)

    @router.patch("/" + kind + "/{lid}", name="rename_" + kind)
    def rename(request: Request, lid: str, body: Label, if_match: str = Header()):
        return save(request, body, lid, if_match)

    @router.delete("/" + kind + "/{lid}", name="delete_" + kind)
    def remove(request: Request, lid: str, if_match: str = Header()):
        with request.app.state.library.connect(True) as db:
            check_version(
                one(
                    db, "SELECT version FROM labels WHERE id=? AND kind=?", (lid, kind)
                )["version"],
                if_match,
            )
            if db.execute("SELECT 1 FROM labels WHERE parent=?", (lid,)).fetchone():
                raise HTTPException(409, "하위 폴더를 먼저 이동하세요")
            db.execute("DELETE FROM labels WHERE id=?", (lid,))
            return {"removed": lid}


label_routes("folders")
label_routes("tags")


@router.get("/search")
def search(
    request: Request,
    q: str = Query(min_length=1, max_length=200),
    document_id: str | None = None,
    fields: str = "",
    lang: str = "",
    tag: str = "",
    folder: str = "",
    cursor: int = Query(0, ge=0),
    limit: int = Query(30, ge=1, le=100),
):
    st = request.app.state
    query = normalize(q).casefold()
    if not query:
        raise HTTPException(422, "검색어가 필요합니다")
    with st.library.connect() as db:
        ids = [
            r[0]
            for r in db.execute(
                """SELECT document_id FROM documents d WHERE state='active'
                    AND (? IS NULL OR document_id=?)
                    AND (?='' OR EXISTS (SELECT 1 FROM membership m WHERE m.document_id=d.document_id AND m.label=?))
                    AND (?='' OR EXISTS (SELECT 1 FROM membership m WHERE m.document_id=d.document_id AND m.label=?))
                    ORDER BY updated DESC,document_id""",
                (document_id, document_id, tag, tag, folder, folder),
            )
        ]
    results = []
    for did in ids:
        try:
            doc = refresh(st, did)
        except HTTPException as exc:
            if exc.status_code == 404:
                continue
            # Metadata and notes remain searchable even with a damaged page index.
            doc = None
        with st.library.connect() as db:
            indexed = doc is not None
            doc = public(db, document(db, did))

            def add(field, body, page=None):
                if fields and field not in fields.split(","):
                    return
                text = normalize(body)
                at = text.casefold().find(query)
                if at >= 0:
                    results.append(
                        dict(
                            document_id=did,
                            job_id=doc["job_id"],
                            title=doc["title"],
                            field=field,
                            page=page,
                            revision_id=doc["revision_id"],
                            snippet=text[max(0, at - 38) : at + len(query) + 66],
                        )
                    )

            add("title", doc["title"])
            add("metadata", encode(doc["metadata"]))
            for label in doc["labels"]:
                add(label["kind"], label["name"])
            for r in db.execute(
                """SELECT page,lang,body FROM pages WHERE document_id=? AND ?
                   AND (?='' OR lang=?) ORDER BY page,lang""",
                (did, indexed, lang, lang),
            ):
                add(r["lang"], r["body"], r["page"])
            for r in db.execute(
                "SELECT body_md FROM records WHERE document_id=? ORDER BY updated DESC",
                (did,),
            ):
                add("notes", r[0])
            for r in db.execute(
                "SELECT result FROM runs WHERE document_id=? AND kind='summary' AND result IS NOT NULL",
                (did,),
            ):
                add("summary", json.loads(r[0])["answer"])
        if len(results) > cursor + limit:
            break
    return listing(results, cursor, limit)
