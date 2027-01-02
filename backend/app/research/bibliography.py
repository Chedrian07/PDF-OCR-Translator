"""Local citation candidates and consent-bound Semantic Scholar lookups."""

import json
import re
import time
from typing import Literal

from fastapi import HTTPException, Request, Header
from pydantic import BaseModel, ConfigDict, Field

from ..api import _abuse_guard, _client_key
from .citation import citation
from .db import check_version, document, encode
from .policy import guard
from .router import D, router
from .sources import refresh
from .discovery import REFERENCES, discover
from .metadata import Metadata, extract as extract, metadata
from .scholar import identifier


@router.get(D + "/metadata")
def info(request: Request, did: str):
    st = request.app.state
    refresh(st, did)
    with st.library.connect() as db:
        return metadata(db, document(db, did))


@router.patch(D + "/metadata")
def change(request: Request, did: str, body: Metadata, if_match: str = Header()):
    with request.app.state.library.connect(True) as db:
        doc = document(db, did)
        check_version(doc["version"], if_match)
        old = metadata(db, doc)
        merged = Metadata.model_validate(
            {k: old[k] for k in Metadata.model_fields}
            | body.model_dump(exclude_unset=True)
        )
        query_changed = (old["doi"], old["arxiv"], old["title"]) != (
            merged.doi,
            merged.arxiv,
            merged.title,
        )
        db.execute(
            "UPDATE documents SET metadata=?,version=version+1,relations=? WHERE document_id=?",
            (
                merged.model_dump_json(),
                encode({"status": "unqueried"}) if query_changed else doc["relations"],
                did,
            ),
        )
        return metadata(db, document(db, did))


def reference_list(pages):
    """Resolve numeric groups and unambiguous surname/year references locally."""
    numeric, names, references = {}, {}, []
    reading = False
    for page, body in pages:
        parts = REFERENCES.split(body, maxsplit=1)
        if not reading:
            for group in re.findall(r"\[([\d, \-–]+)\]", parts[0]):
                for pair in re.finditer(r"(\d{1,5})(?:\s*[-–]\s*(\d{1,5}))?", group):
                    first, last = int(pair[1]), int(pair[2] or pair[1])
                    for n in range(first, min(first + 100, last) + 1):
                        numeric.setdefault(str(n), set()).add(page)
            for name, year in re.findall(
                r"\b([A-Z][A-Za-z'-]+)(?: et al\.)?[, (]+((?:19|20)\d\d[a-z]?)\b",
                parts[0],
            ):
                names.setdefault((name, year), set()).add(page)
        if len(parts) > 1:
            reading = True
        if not reading:
            continue
        for line in parts[-1].splitlines():
            text = line.strip()
            numbered = re.match(r"^(?:\[(\d+)\]|(\d+)\.)\s*(.+)$", text)
            named = re.match(
                r"^([A-Z][A-Za-z'-]+)(?:,| et al\.).{0,120}?\b((?:19|20)\d\d[a-z]?)\b",
                text,
            )
            if numbered:
                number = numbered[1] or numbered[2]
                references.append(
                    dict(
                        number=number,
                        text=numbered[3],
                        page=page,
                        mentions=sorted(numeric.get(number, ())),
                    )
                )
            elif named:
                key = (named[1], named[2])
                references.append(
                    dict(
                        number=" ".join(key),
                        text=text,
                        page=page,
                        mentions=sorted(names.get(key, ())),
                    )
                )
            elif references and text and not text.isdigit():
                references[-1]["text"] += " " + text
    counts = {}
    for ref in references:
        counts[ref["number"]] = counts.get(ref["number"], 0) + 1
    for ref in references:
        if counts[ref["number"]] > 1:
            ref.update(ambiguous=True, mentions=[])
    return references


@router.get(D + "/citations")
def citations(
    request: Request, did: str, format: Literal["bibtex", "apa", "ieee"] = "bibtex"
):
    refresh(request.app.state, did)
    with request.app.state.library.connect() as db:
        meta = metadata(db, document(db, did))
        pages = list(
            db.execute(
                "SELECT page,body FROM pages WHERE document_id=? AND lang='orig' ORDER BY page",
                (did,),
            )
        )
    references = reference_list(pages)
    return {
        "citation": citation(meta, format, did),
        "source": meta["source"],
        "references": references,
        "missing": [k for k in ("authors", "year", "venue") if not meta[k]],
    }


def current_relations(doc, meta):
    saved = json.loads(doc["relations"])
    # Manual changes clear the cache in change(). A new OCR publication can also
    # change an extracted identifier without changing the document title.
    if saved.get("revision_id", doc["revision_id"]) != doc["revision_id"]:
        return {"status": "unqueried"}
    if identifier(meta) and saved.get("query_key", identifier(meta)) != identifier(
        meta
    ):
        return {"status": "unqueried"}
    return saved


@router.get(D + "/relations")
def relations(request: Request, did: str):
    st = request.app.state
    refresh(st, did)
    with st.library.connect() as db:
        ids = [
            r[0]
            for r in db.execute(
                """SELECT document_id FROM documents
            WHERE state='active' AND workflow='reader' AND document_id!=?""",
                (did,),
            )
        ]
    ready = set()
    for oid in ids:
        try:
            if refresh(st, oid)["revision_id"]:
                ready.add(oid)
        except (OSError, HTTPException):
            continue
    with st.library.connect() as db:
        doc = document(db, did)
        meta = metadata(db, doc)
        saved = current_relations(doc, meta)
        candidates = [
            (row, metadata(db, row))
            for row in db.execute(
                """SELECT document_id,job_id,title,metadata,version FROM documents
               WHERE state='active' AND workflow='reader' ORDER BY updated DESC,document_id"""
            )
            if row["document_id"] in ready
        ]
        local = discover(db, did, meta, candidates)
        return {**saved, "blocked": not doc["external_allowed"], **local}


class Lookup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirmed_title: str | None = Field(default=None, max_length=512)
    candidate: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{40}$")
    force: bool = False
    cursor: int | None = Field(default=None, gt=0)


@router.post(D + "/lookups")
def lookup(request: Request, did: str, body: Lookup):
    st = request.app.state
    doc = refresh(st, did)
    authorized = guard(st.library, did, True, doc["policy_version"], doc["epoch"])

    def check():
        now = authorized()
        check_version(now["version"], doc["version"])
        check_version(now["revision_id"], doc["revision_id"])
        return now

    check()
    with st.library.connect() as db:
        meta = metadata(db, doc)
    cached = current_relations(doc, meta)
    if body.cursor is not None:
        if (
            body.candidate
            or body.confirmed_title
            or body.cursor != cached.get("next_cursor")
        ):
            raise HTTPException(409, "다음 인용 목록을 다시 확인하세요")
    elif body.candidate:
        if body.candidate not in [x["paperId"] for x in cached.get("candidates", [])]:
            raise HTTPException(422, "목록에 있는 논문을 선택하세요")
    elif not identifier(meta) and body.confirmed_title != meta["title"]:
        raise HTTPException(422, "전송할 제목을 확인하세요")

    def load():
        fresh = check()
        current = current_relations(fresh, meta)
        if current.get("retry_at", 0) > time.time():
            return current
        if (
            not body.force
            and not body.candidate
            and body.cursor is None
            and current.get("query_key") == (identifier(meta) or meta["title"])
            and current.get("expires", 0) > time.time()
        ):
            return current
        _abuse_guard(st, "qa").check_rate(
            (f"lookup:{did}", f"lookup:{_client_key(request)}")
        )
        data = st.scholar.fetch(
            meta, current, check, candidate=body.candidate, offset=body.cursor
        )
        data["revision_id"] = doc["revision_id"]
        with st.library.connect(True) as db:
            latest = document(db, did)
            for field in ("epoch", "version", "revision_id", "relations"):
                check_version(latest[field], fresh[field])
            db.execute(
                "UPDATE documents SET relations=? WHERE document_id=?",
                (encode(data), did),
            )
        return data

    flight = (
        did,
        doc["revision_id"],
        doc["version"],
        doc["epoch"],
        body.candidate,
        body.cursor,
    )
    result = st.scholar.run(flight, load)
    check()
    return result
