"""Search published library fields without accessing quiz keys or private settings."""

import json

from .expressions import normalize
from .metadata import extract


def _position(db, doc, ids):
    for eid in ids:
        row = db.execute(
            "SELECT data FROM evidence WHERE document_id=? AND evidence_id=?",
            (doc["document_id"], eid),
        ).fetchone()
        if not row:
            continue
        ev = json.loads(row[0])
        if ev["revision_id"] != doc["revision_id"]:
            continue
        if (
            ev.get("lang") == "ko"
            and ev.get("translation_run_id") != doc["translation_run_id"]
        ):
            continue
        return ev["page"]


def matches(db, doc, pattern, fields, lang, indexed):
    did = doc["document_id"]

    def hit(field, body, page=None, **extra):
        text = normalize(body)
        match = pattern.search(text)
        if match:
            return dict(
                document_id=did,
                job_id=doc["job_id"],
                title=doc["title"],
                revision_id=doc["revision_id"],
                field=field,
                page=page,
                snippet=text[max(0, match.start() - 38) : match.end() + 66],
                match=match[0],
                **extra,
            )

    if not fields or "title" in fields:
        if item := hit("title", doc["title"]):
            yield item
    if not fields or "metadata" in fields:
        data = doc["metadata"]
        if not data and indexed:
            first = db.execute(
                "SELECT body FROM pages WHERE document_id=? AND page=1 AND lang='orig'",
                (did,),
            ).fetchone()
            data = extract(first[0] if first else "", doc["title"])
        values = [
            v
            for k, v in data.items()
            if v and (k != "title" or v != doc["title"] or fields)
        ]
        if item := hit("metadata", " · ".join(values)):
            yield item
    for label in doc["labels"]:
        if not fields or label["kind"] in fields:
            if item := hit(label["kind"], label["name"]):
                yield item
    if indexed and (not fields or fields.intersection({"orig", "ko"})):
        for page, language, text in db.execute(
            """SELECT page,lang,body FROM pages WHERE document_id=? AND (?='' OR lang=?)
               ORDER BY page,lang""",
            (did, lang, lang),
        ):
            if not fields or language in fields:
                if item := hit(language, text, page):
                    yield item
    if not fields or "notes" in fields:
        for rid, body, ids in db.execute(
            """SELECT record_id,body_md,evidence_ids FROM records WHERE document_id=?
               ORDER BY updated DESC,record_id""",
            (did,),
        ):
            if item := hit("notes", body, record_id=rid):
                if indexed:
                    item["page"] = _position(db, doc, json.loads(ids))
                yield item
    if fields and not fields.intersection({"summary", "glossary"}):
        return
    for rid, kind, revision, result in db.execute(
        """SELECT run_id,kind,revision_id,result FROM runs WHERE document_id=?
           AND kind IN ('summary','glossary') AND result IS NOT NULL ORDER BY created DESC,run_id""",
        (did,),
    ):
        if fields and kind not in fields:
            continue
        stale = revision != doc["revision_id"]
        for claim in json.loads(result)["claims"]:
            term = claim.get("term", {})
            values = [term.get(k) for k in ("english", "korean", "abbreviation")]
            text = " · ".join(filter(None, [*values, claim["text"]]))
            if item := hit(kind, text, run_id=rid, previous_revision=stale):
                if indexed and not stale:
                    item["page"] = term.get("first_page") or _position(
                        db, doc, claim["evidence_ids"]
                    )
                yield item
                break
