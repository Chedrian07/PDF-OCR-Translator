"""Pin published artifacts, index physical pages and validate persistent citations."""

import hashlib
import io
import json
import math
import re
import unicodedata
from typing import Literal

from fastapi import HTTPException
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..api import _alignment_bbox, _job_page_separator, _read_steady
from ..pipeline import artifacts, publication
from ..pipeline.page_index import (
    PageIndexError,
    index_path,
    read_markdown_text,
    read_pages,
)
from .db import check_version, digest, document, encode, key, one


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    page: int = Field(ge=1)
    lang: Literal["orig", "ko"] = "orig"
    translation_run_id: str | None = None
    block_id: str | None = None
    quote: str = Field(default="", max_length=12000)
    bbox: tuple[float, float, float, float] | None = None
    bbox_space: Literal[1000] = 1000


class SelectionInput(BaseModel):
    selection: Selection | None = None
    selections: list[Selection] = Field(default_factory=list, max_length=100)

    @model_validator(mode="after")
    def consistent_selection(self):
        if self.selections and self.selection:
            raise ValueError("selection and selections are mutually exclusive")
        if any(s.bbox or not s.quote.strip() for s in self.selections):
            raise ValueError("Use a single selection for an image")
        return self

    @property
    def excerpts(self):
        return [self.selection] if self.selection else self.selections

    def check_translation(self, doc):
        for excerpt in self.excerpts:
            if excerpt.lang == "ko":
                check_version(doc["translation_run_id"], excerpt.translation_run_id)


def normalize(text):
    text = re.sub(r"(?<=[a-zA-Z])-\s*\n\s*(?=[a-zA-Z])", "", text)
    return " ".join(unicodedata.normalize("NFC", text).split())


def regions(path):
    if not path.is_file():
        return {}
    try:
        pages = json.loads(path.read_bytes())
    except ValueError:
        return {}
    result = {}
    for page in pages if isinstance(pages, list) else []:
        if not isinstance(page, dict) or type(page.get("page")) is not int:
            continue
        n = page["page"]
        blocks = result[n] = []
        for i, b in enumerate(page.get("blocks") or []):
            box = _alignment_bbox(b.get("bbox")) if isinstance(b, dict) else None
            if box:
                blocks.append(
                    dict(
                        block_id=f"p{n}-b{i}",
                        type=b.get("type", "text"),
                        bbox=box,
                        text=str(b.get("content") or ""),
                    )
                )
    return result


def signature(paths):
    values = []
    for path in paths:
        try:
            stat = path.stat()
            values.append((path.name, stat.st_ino, stat.st_size, stat.st_mtime_ns))
        except FileNotFoundError:
            values.append(None)
    return digest(values)


def refresh(st, did):
    with st.library.connect() as db:
        doc = document(db, did)
    job = st.store.get(doc["job_id"])
    if not job:
        raise HTTPException(404, "작업이 없습니다")
    if job.workflow != "reader" or not job.has_result:
        return doc
    job = publication.Served(job)

    def load():
        sep = _job_page_separator(job, st.settings)
        src = artifacts.markdown(job.dir)
        if not src.exists():
            raise HTTPException(409, "게시 원문을 찾을 수 없습니다")
        ko = publication.pin(job, "ko")
        target = artifacts.markdown(ko.published, "ko")
        layout = artifacts.layout(job.dir)
        translated_layout = artifacts.layout(ko.published, "ko")
        images = sorted(artifacts.pages_dir(job.dir).glob("*.png"))
        paths = [
            src,
            index_path(src),
            layout,
            target,
            index_path(target),
            translated_layout,
            *images,
        ]
        stamp = signature(paths)
        if stamp == doc["stamp"]:
            return None

        def pages(path):
            return read_pages(path, read_markdown_text(path), sep)

        original = pages(src)
        if not original or job.progress.get("total_pages") not in (
            None,
            0,
            len(original),
        ):
            raise HTTPException(409, "원문 쪽 경계를 확인할 수 없습니다")
        source_regions = regions(layout)
        manifest = []
        for image in images:
            with image.open("rb") as stream:
                manifest.append(
                    (image.name, hashlib.file_digest(stream, "sha256").hexdigest())
                )
        revision = "rev_" + digest(
            [did, original, source_regions, manifest, job.failed_pages]
        )
        rows = [
            (did, i, "orig", text, encode(source_regions.get(i, [])))
            for i, text in enumerate(original, 1)
        ]
        translation = None
        if target.exists():
            try:
                korean = pages(target)
            except PageIndexError:
                korean = []
            if len(korean) == len(original):
                translation = ko.run_id or "tr_" + digest(korean)
                translated = regions(translated_layout)
                rows.extend(
                    (did, i, "ko", text, encode(translated.get(i, [])))
                    for i, text in enumerate(korean, 1)
                )
        if (
            signature(paths) != stamp
            or publication.pin(job, "ko").published != ko.published
        ):
            raise HTTPException(409, "게시본이 변경되었습니다. 다시 열어 주세요.")
        return revision, translation, len(original), stamp, rows, paths, ko.published

    try:
        snapshot = _read_steady(job, load)
    except (ValueError, PageIndexError) as exc:
        raise HTTPException(409, "쪽 색인을 확인하세요") from exc
    if snapshot:
        revision, tr, count, stamp, rows, paths, published = snapshot
        with job.result_switch.steady(), st.library.connect(True) as db:
            if (
                signature(paths) != stamp
                or publication.pin(job, "ko").published != published
            ):
                raise HTTPException(409, "게시본이 변경되었습니다")
            current = document(db, did)
            if current["stamp"] not in (doc["stamp"], stamp):
                raise HTTPException(409, "원문이 갱신되었습니다")
            if current["stamp"] != stamp:
                db.execute(
                    "INSERT OR IGNORE INTO revisions VALUES(?,?,?)",
                    (did, revision, count),
                )
                db.execute("DELETE FROM pages WHERE document_id=?", (did,))
                db.executemany("INSERT INTO pages VALUES(?,?,?,?,?)", rows)
                db.execute(
                    """UPDATE documents SET revision_id=?,translation_run_id=?,page_count=?,stamp=?
                              WHERE document_id=?""",
                    (revision, tr, count, stamp, did),
                )
            return document(db, did)
    return doc


def crop(path, box):
    x, y, right, bottom = box
    if not (0 <= x < right <= 1000 and 0 <= y < bottom <= 1000):
        raise HTTPException(422, "영역 좌표를 확인하세요")
    try:
        with Image.open(path) as image:
            w, h = image.size
            part = image.crop(
                (
                    int(x * w / 1000),
                    int(y * h / 1000),
                    math.ceil(right * w / 1000),
                    math.ceil(bottom * h / 1000),
                )
            )
            data = io.BytesIO()
            part.save(data, format="PNG")
            return data.getvalue()
    except OSError as exc:
        raise HTTPException(409, "원본 쪽 이미지가 없습니다") from exc


def check_source(current, expected, translated=False):
    for field in ("epoch", "revision_id"):
        check_version(current[field], expected[field])
    if translated:
        check_version(current["translation_run_id"], expected["translation_run_id"])


def prepare(st, doc, selection):
    did = doc["document_id"]
    with st.library.connect() as db:
        check_source(document(db, did), doc, selection.lang == "ko")
        row = one(
            db,
            "SELECT body,regions FROM pages WHERE document_id=? AND page=? AND lang=?",
            (did, selection.page, selection.lang),
        )
    if selection.lang == "ko":
        if not selection.translation_run_id:
            raise HTTPException(409, "번역 성공본을 선택하세요")
        check_version(doc["translation_run_id"], selection.translation_run_id)
    blocks = json.loads(row["regions"])
    block = next((b for b in blocks if b["block_id"] == selection.block_id), None)
    quote = normalize(selection.quote)
    text = normalize(row["body"])
    if quote and quote not in text:
        text = normalize(" ".join(b["text"] for b in blocks))
    if (quote and quote not in text) or (
        selection.block_id and (not block or quote not in normalize(block["text"]))
    ):
        raise HTTPException(
            409, "게시본에서 발췌를 확인하지 못했습니다. 다시 선택하세요."
        )
    data = selection.model_dump()
    data.update(
        evidence_id=key("ev"),
        revision_id=doc["revision_id"],
        location="exact" if quote and text.count(quote) == 1 else "page_only",
    )
    if quote and quote in text and text.count(quote) == 1:
        start = text.index(quote)
        data["context"] = text[max(0, start - 80) : start + len(quote) + 80]
        candidates = [b for b in blocks if quote in normalize(b["text"])]
        if not block and len(candidates) == 1:
            block = candidates[0]
    if block:
        data.update(block_id=block["block_id"], bbox=block["bbox"])
        if selection.lang == "ko":
            with st.library.connect() as db:
                source = one(
                    db,
                    "SELECT regions FROM pages WHERE document_id=? AND page=? AND lang='orig'",
                    (did, selection.page),
                )
                original = next(
                    (
                        b
                        for b in json.loads(source["regions"])
                        if b["block_id"] == block["block_id"]
                        and b["type"] == block["type"]
                        and b["bbox"] == block["bbox"]
                    ),
                    None,
                )
            if original:
                data["source_quote"] = original["text"]
            else:
                data.update(block_id=None, bbox=None, location="page_only")
    image = None
    if selection.bbox:
        job = st.store.get(doc["job_id"])
        if not job:
            raise HTTPException(404)
        path = artifacts.page_image(artifacts.pages_dir(job.dir), selection.page)
        image = _read_steady(job, lambda: crop(path, selection.bbox))
        check_source(refresh(st, did), doc, selection.lang == "ko")
        data.update(has_image=True, location="exact", bbox=selection.bbox)
    elif not quote:
        raise HTTPException(422, "발췌 또는 영역이 필요합니다")
    return data, image


def save_evidence(db, did, data, image=None):
    db.execute(
        "INSERT INTO evidence VALUES(?,?,?,?,?)",
        (data["evidence_id"], did, data["revision_id"], encode(data), image),
    )
    return data["evidence_id"]


def evidence(db, doc, eid):
    row = one(
        db,
        "SELECT data FROM evidence WHERE document_id=? AND evidence_id=?",
        (doc["document_id"], eid),
    )
    data = json.loads(row["data"])
    if data["revision_id"] != doc["revision_id"] or (
        data.get("lang") == "ko"
        and data.get("translation_run_id") != doc["translation_run_id"]
    ):
        data["location"] = "previous_revision"
    return data


def rank(db, did, query, anchor):
    terms = list(
        dict.fromkeys(re.findall(r"[\w]+(?:\.\d+)?%?", normalize(query).casefold()))
    )[:24]
    scores = {}
    if terms:
        match = " OR ".join('"' + t + '"' for t in terms)
        for n, row in enumerate(
            db.execute(
                """SELECT page FROM page_fts JOIN pages p ON p.rowid=page_fts.rowid
                WHERE page_fts MATCH ? AND document_id=? ORDER BY bm25(page_fts) LIMIT 60""",
                (match, did),
            )
        ):
            scores[row[0]] = scores.get(row[0], 0) + 1 / (60 + n)
        symbols = re.findall(r"\b[A-Za-z0-9_.]+(?:\s*[-+*/=]\s*[A-Za-z0-9_.]+)+", query)
        for page, body in db.execute(
            "SELECT page,body FROM pages WHERE document_id=?", (did,)
        ):
            body = normalize(body).casefold()
            hits = sum(
                3 if any(c.isdigit() for c in t) else 1 for t in terms if t in body
            )
            compact = re.sub(r"\s+", "", body)
            hits += sum(
                5
                for symbol in symbols
                if re.sub(r"\s+", "", symbol.casefold()) in compact
            )
            if hits:
                scores[page] = scores.get(page, 0) + hits / 60
    if anchor:
        scores[anchor] = scores.get(anchor, 0) + 1 / 60
    return sorted(scores, key=scores.get, reverse=True)[:6]
