"""Local citation candidates and consent-bound Semantic Scholar lookups."""

import json
import re
import time
from typing import Literal
from urllib.parse import quote

import httpx
from fastapi import HTTPException, Request, Header
from pydantic import BaseModel, ConfigDict, Field

from ..api import _abuse_guard, _client_key
from .db import check_version, document, encode
from .policy import guard
from .router import D, router
from .sources import refresh, normalize

DOI = r"10\.\d{4,9}/[-._;()/:A-Z0-9]+"
ARXIV = r"\d{4}\.\d{4,5}(?:v\d+)?"
REFERENCES = re.compile(
    r"(?im)^\s*#*\s*(?:\d+[.]?\s*)?(?:references|bibliography|참고\s*문헌)\s*$"
)
GRAPH = "https://api.semanticscholar.org/graph/v1/paper/"
RECOMMEND = "https://api.semanticscholar.org/recommendations/v1/papers/forpaper/"


class Metadata(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=512)
    authors: str = Field(default="", max_length=1000)
    venue: str = Field(default="", max_length=200)
    year: str = Field(default="", pattern=r"^(?:\d{4})?$")
    doi: str = Field(default="", pattern="(?i)^(?:" + DOI + ")?$", max_length=200)
    arxiv: str = Field(default="", pattern="^(?:" + ARXIV + ")?$")


def extract(first, title):
    front = REFERENCES.split(first)[0][:1800]
    candidates = {}
    for name, pattern in [
        ("doi", r"(?:doi:\s*|https?://doi.org/)(" + DOI + ")"),
        ("arxiv", r"arxiv:\s*(" + ARXIV + ")"),
    ]:
        values = {
            v.rstrip(".,;") for v in re.findall(r"(?im)^\s*#*\s*" + pattern, front)
        }
        if len(values) == 1:
            candidates[name] = values.pop()
    heading = re.search(r"(?m)^#\s+(.+)$", front)
    year = re.search(
        r"(?im)^(?:copyright|©|published|year|발행일)\s*:?\s*((?:19|20)\d\d)\b", front
    )
    if year:
        candidates["year"] = year[1]
    for name, labels in (
        ("authors", "authors?|저자"),
        ("venue", "journal|conference|학술지"),
    ):
        field = re.search(rf"(?im)^(?:{labels})[ \t]*:[ \t]*([^\n]+)", front)
        if field:
            candidates[name] = field[1].strip()[:200]
    return Metadata(
        title=heading[1][:512] if heading else title[:512], **candidates
    ).model_dump()


def metadata(db, doc):
    first = db.execute(
        "SELECT body FROM pages WHERE document_id=? AND lang='orig' AND page=1",
        (doc["document_id"],),
    ).fetchone()
    saved = json.loads(doc["metadata"])
    data = saved or extract(first[0] if first else "", doc["title"])
    return dict(**data, source="user" if saved else "candidate", version=doc["version"])


@router.get(D + "/metadata")
def info(request: Request, did: str):
    st = request.app.state
    refresh(st, did)
    with st.library.connect() as db:
        return metadata(db, document(db, did))


@router.patch(D + "/metadata")
def change(request: Request, did: str, body: Metadata, if_match: str = Header()):
    with request.app.state.library.connect(True) as db:
        check_version(document(db, did)["version"], if_match)
        db.execute(
            "UPDATE documents SET metadata=?,version=version+1,relations=? WHERE document_id=?",
            (body.model_dump_json(), encode({"status": "unqueried"}), did),
        )
        return metadata(db, document(db, did))


def citation(m, fmt):
    author = m["authors"] or "?"
    title = m["title"]
    year = m["year"] or "n.d."
    venue = m["venue"] or "?"
    link = (
        "https://doi.org/" + m["doi"]
        if m["doi"]
        else "https://arxiv.org/abs/" + m["arxiv"]
        if m["arxiv"]
        else ""
    )
    if fmt == "apa":
        return f"{author} ({year}). {title}. {venue}. {link}"
    if fmt == "ieee":
        return f"{author}, “{title},” {venue}, {year}. {link}"
    fields = {
        "author": author,
        "title": title,
        "year": year,
        "journal": venue,
        "doi": m["doi"],
        "url": link,
    }
    return (
        "@article{paper"
        + year
        + ",\n"
        + ",\n".join(f"  {k} = {{{clean(v)}}}" for k, v in fields.items() if v)
        + "\n}"
    )


def clean(value):
    return re.sub(r"[{}\\]", "", value)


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
    meta = info(request, did)
    with request.app.state.library.connect() as db:
        document(db, did)
        pages = list(
            db.execute(
                "SELECT page,body FROM pages WHERE document_id=? AND lang='orig' ORDER BY page",
                (did,),
            )
        )
    references = reference_list(pages)
    return {
        "citation": citation(meta, format),
        "references": references,
        "missing": [k for k in ("authors", "year", "venue") if not meta[k]],
    }


@router.get(D + "/relations")
def relations(request: Request, did: str):
    with request.app.state.library.connect() as db:
        doc = document(db, did)
        saved = json.loads(doc["relations"])
        meta = metadata(db, doc)
        internal = []
        for r in db.execute(
            "SELECT * FROM documents WHERE state='active' AND document_id!=?", (did,)
        ):
            other = metadata(db, r)
            if any(
                meta[k]
                and normalize(meta[k]).casefold() == normalize(other[k]).casefold()
                for k in ("doi", "arxiv", "title")
            ):
                internal.append(
                    dict(
                        document_id=r["document_id"],
                        job_id=r["job_id"],
                        title=other["title"],
                    )
                )
        return {**saved, "blocked": not doc["external_allowed"], "internal": internal}


class Lookup(BaseModel):
    confirmed_title: str | None = None
    candidate: str | None = None
    force: bool = False


@router.post(D + "/lookups")
def lookup(request: Request, did: str, body: Lookup):
    st = request.app.state
    doc = refresh(st, did)
    check = guard(st.library, did, True, doc["policy_version"], doc["epoch"])
    check()
    with st.library.connect() as db:
        meta = metadata(db, doc)
    cached = json.loads(doc["relations"])
    if body.candidate:
        if body.candidate not in [x["paperId"] for x in cached.get("candidates", [])]:
            raise HTTPException(422, "목록에 있는 논문을 선택하세요")
        identifier = body.candidate
    elif meta["doi"]:
        identifier = "DOI:" + meta["doi"]
    elif meta["arxiv"]:
        identifier = "ARXIV:" + re.sub(r"v\d+$", "", meta["arxiv"])
    else:
        if body.confirmed_title != meta["title"]:
            raise HTTPException(422, "전송할 제목을 확인하세요")
        identifier = None
    query_key = identifier or meta["title"]
    if (
        not body.force
        and not body.candidate
        and cached.get("query_key") == query_key
        and cached.get("expires", 0) > time.time()
    ):
        return cached
    _abuse_guard(st, "qa").check_rate(
        (f"lookup:{did}", f"lookup:{_client_key(request)}")
    )
    result = dict(
        provider="Semantic Scholar",
        query_key=query_key,
        status="success",
        fetched=time.time(),
        expires=time.time() + 86400,
    )

    def get(url, **params):
        now = check()
        check_version(now["version"], doc["version"])
        check_version(now["revision_id"], doc["revision_id"])
        response = httpx.get(
            url, params=params, timeout=8, follow_redirects=False, trust_env=False
        )
        response.raise_for_status()
        return response.json()

    def sanitize(items):
        return [
            dict(title=str(x["title"])[:500], year=x.get("year"), paperId=x["paperId"])
            for x in items
            if x
            and x.get("title")
            and re.fullmatch(r"[a-fA-F0-9]{40}", x.get("paperId") or "")
        ]

    try:
        if identifier:
            path = quote(identifier, safe=":")
            if not body.candidate:
                resolved = get(GRAPH + path, fields="title,year,externalIds")
                matches = sanitize([resolved])
                if len(matches) != 1:
                    raise ValueError("Unresolved identifier")
                result["paper"] = matches[0]
                path = matches[0]["paperId"]
            result["related"] = sanitize(
                get(RECOMMEND + path, fields="title,year", limit=10)[
                    "recommendedPapers"
                ]
            )
            rows = get(GRAPH + path + "/citations", fields="title,year", limit=20)[
                "data"
            ]
            result["citations"] = sanitize([r["citingPaper"] for r in rows])
        else:
            result["candidates"] = sanitize(
                get(
                    GRAPH + "search", query=meta["title"], fields="title,year", limit=5
                )["data"]
            )
    except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError) as exc:
        status = (
            exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
        )
        result.update(
            status="limited"
            if status == 429
            else "partial"
            if "related" in result
            else "failed",
            expires=time.time() + 60,
        )
    check()
    with st.library.connect(True) as db:
        latest = document(db, did)
        check_version(latest["epoch"], doc["epoch"])
        check_version(latest["version"], doc["version"])
        check_version(latest["revision_id"], doc["revision_id"])
        db.execute(
            "UPDATE documents SET relations=? WHERE document_id=?",
            (encode(result), did),
        )
    return result
