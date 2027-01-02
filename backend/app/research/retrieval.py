"""Fuse local full-text, glossary, formula and numeric evidence within one paper."""

import json
import re
from collections import defaultdict

from .expressions import FORMULA, QUANTITY, literal, normalize

LIMIT = 6
_STOP = frozenset(
    """
a an the and or to in for of on as from with by what which how does do did is are why
these that this those explain compare please tell show me about it its there
대한 하는 것은 어떤 왜 무엇 어떻게 그리고 설명해 설명해주세요 알려줘 주세요 논문에서
""".split()
)
_SECTIONS = (
    re.compile(r"abstract|introduction|서론|초록", re.I),
    re.compile(r"methods?|approach|methodology|design|방법|설계", re.I),
    re.compile(r"experiments?|results?|evaluation|실험|결과|평가", re.I),
    re.compile(r"discussion|limitations?|논의|한계", re.I),
    re.compile(r"conclusions?|summary|결론|요약", re.I),
)
_HEADING = re.compile(r"(?m)^[ \t]*#*[ \t]*(?:\d+(?:\.\d+)*\.?[ \t]+)?([^\n]{2,80})$")


def representative(db, did, anchor):
    """Pick distinct sections for unprompted summaries, exercises and glossaries."""
    pages = []
    sections = {}
    for page, text in db.execute(
        """SELECT page,body FROM pages WHERE document_id=? AND lang='orig'
        AND trim(body)<>'' ORDER BY page""",
        (did,),
    ):
        pages.append(page)
        for match in _HEADING.finditer(text):
            heading = match[1].strip(" *:：.")
            for i, pattern in enumerate(_SECTIONS):
                if i not in sections and pattern.match(heading):
                    sections[i] = page
    if not pages:
        return [anchor]
    candidates = [
        pages[0],
        anchor,
        *(sections[i] for i in (2, 4, 1, 3, 0) if i in sections),
    ]
    return list(dict.fromkeys(candidates))[:LIMIT]


def aliases(db, did, query):
    """Use only terms supported by evidence in the currently published revision."""
    found = {}
    for (result,) in db.execute(
        """SELECT r.result FROM runs r JOIN documents d USING(document_id)
           WHERE r.document_id=? AND d.state='active' AND r.kind='glossary'
             AND r.revision_id=d.revision_id AND r.state IN ('succeeded','partial')
             AND r.result IS NOT NULL ORDER BY r.created DESC LIMIT 24""",
        (did,),
    ):
        for claim in json.loads(result).get("claims", []):
            term = claim.get("term")
            if not term or not claim.get("evidence_ids"):
                continue
            names = [
                normalize(term[k]).casefold()
                for k in ("english", "korean", "abbreviation")
                if term.get(k)
            ]
            if any(
                len(name) >= 2
                and re.search(
                    r"(?<![a-z0-9])" + re.escape(name) + r"(?![a-z0-9])", query
                )
                for name in names
            ):
                for name in names:
                    if len(name) >= 2:
                        found[name] = None
                if len(found) >= 12:
                    return list(found)[:12]
    return list(found)


def _bm25(db, did, lang, terms):
    if not terms:
        return []
    match = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
    return [
        page
        for (page,) in db.execute(
            """SELECT p.page FROM page_fts JOIN pages p ON p.rowid=page_fts.rowid
           WHERE page_fts MATCH ? AND p.document_id=? AND p.lang=?
           ORDER BY bm25(page_fts),p.page LIMIT 60""",
            (match, did, lang),
        )
    ]


def rank(db, did, query, anchor):
    query = normalize(query)
    if not query:
        return [anchor] if anchor else []
    folded = query.casefold()
    pure = FORMULA.fullmatch(query) or QUANTITY.fullmatch(query)
    symbols = list(dict.fromkeys(m[0] for m in FORMULA.finditer(query)))[:8]
    numbers = list(dict.fromkeys(m[0] for m in QUANTITY.finditer(query)))[:12]
    tokens = re.findall(r"[^\W_]+", folded)
    words = (
        []
        if pure
        else list(
            dict.fromkeys(
                t
                for t in tokens
                if t not in _STOP and not t.isdecimal() and len(t) <= 80
            )
        )[:24]
    )
    expanded = [] if pure else aliases(db, did, folded)
    scores = defaultdict(float)

    def fuse(items):
        for i, page in enumerate(items, 1):
            scores[page] += 1 / (60 + i)

    for lang in ("orig", "ko"):
        fuse(_bm25(db, did, lang, words + expanded))
    checks = [literal(query)] if pure else [literal(s) for s in symbols + numbers]
    if not checks and not words and len(query) <= 64:
        checks.append(literal(query))
    exact, glossary, lexical = {}, {}, {}
    for page, body in db.execute(
        "SELECT page,body FROM pages WHERE document_id=? ORDER BY page", (did,)
    ):
        text = normalize(body)
        lower = text.casefold()
        values = sum(1 for pattern in checks if pattern.search(text))
        translated = sum(name in lower for name in expanded)
        matches = sum(t in lower for t in words if len(t) > 1 or not t.isascii())
        for group, hits in (
            (exact, values),
            (glossary, translated),
            (lexical, matches),
        ):
            if hits:
                group[page] = max(group.get(page, 0), hits)
    for group in (exact, glossary, lexical):
        fuse(sorted(group, key=lambda p: (-group[p], p))[:60])
    if anchor:
        scores[anchor] += 1 / 120
    # Reserve a place for each highly specific source before common search words.
    priority = [max(group, key=group.get) for group in (exact, glossary) if group]
    ordered = sorted(scores, key=lambda page: (-scores[page], page))
    return list(dict.fromkeys(priority + ordered))[:LIMIT]
