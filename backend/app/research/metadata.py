"""Local bibliographic fields shared by the citation and search views."""

import json
import re

from pydantic import BaseModel, ConfigDict, Field

from .discovery import DOI, ARXIV, REFERENCES


class Metadata(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=512)
    authors: str = Field(default="", max_length=1000)
    venue: str = Field(default="", max_length=200)
    volume: str = Field(default="", max_length=32)
    issue: str = Field(default="", max_length=32)
    pages: str = Field(default="", max_length=80)
    year: str = Field(default="", pattern=r"^(?:\d{4})?$")
    doi: str = Field(default="", pattern="(?i)^(?:" + DOI + ")?$", max_length=200)
    arxiv: str = Field(default="", pattern="^(?:" + ARXIV + ")?$")


def extract(first, title):
    front = REFERENCES.split(first, maxsplit=1)[0][:2400]
    # Only the header can identify this paper. Body citations and reference IDs are not consent.
    header = re.split(r"(?im)^\s*#*\s*(?:abstract|초록|introduction|서론)\b", front, 1)[
        0
    ]
    candidates = {}
    for name, pattern in [
        ("doi", r"(?:doi:\s*|https?://doi.org/)(" + DOI + ")"),
        ("arxiv", r"arxiv:\s*(" + ARXIV + ")"),
    ]:
        values = {
            v.rstrip(".,;")
            for v in re.findall(
                r"(?im)^[ \t]*#*[ \t]*" + pattern + r"(?=$|[\s,;])", header
            )
            if len(v) <= 200
        }
        if len(values) == 1:
            candidates[name] = values.pop()
    heading = re.search(r"(?m)^#[ \t]+(.+)$", header)
    if not heading:
        heading = re.search(r"(?im)^(?:title|제목)[ \t]*:[ \t]*(.+)$", header)
    year = re.search(
        r"(?im)^(?:copyright|©|published|year|발행일)\s*:?\s*((?:19|20)\d\d)\b", front
    )
    if year:
        candidates["year"] = year[1]
    for name, labels in (
        ("authors", "authors?|저자"),
        ("venue", "journal|conference|학술지"),
        ("volume", r"volume|vol\.?|권"),
        ("issue", "issue|호"),
        ("pages", r"pages|pp\.?|쪽"),
    ):
        field = re.search(rf"(?im)^(?:{labels})[ \t]*:[ \t]*([^\n]+)", header)
        if field:
            limits = {
                "authors": 1000,
                "venue": 200,
                "volume": 32,
                "issue": 32,
                "pages": 80,
            }
            candidates[name] = field[1].strip()[: limits[name]]
    return Metadata(
        title=(heading[1].strip() if heading else "")[:512]
        or title[:512]
        or "제목 미확인",
        **candidates,
    ).model_dump()


def metadata(db, doc):
    first = db.execute(
        "SELECT body FROM pages WHERE document_id=? AND lang='orig' AND page=1",
        (doc["document_id"],),
    ).fetchone()
    saved = json.loads(doc["metadata"])
    data = (
        Metadata.model_validate(saved).model_dump()
        if saved
        else extract(first[0] if first else "", doc["title"])
    )
    return dict(**data, source="user" if saved else "candidate", version=doc["version"])
