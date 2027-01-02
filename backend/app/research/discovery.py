"""Match papers inside the active library without sending any document to a provider."""

import re
from collections import Counter
from math import log

from .sources import normalize

DOI = r"10\.\d{4,9}/[-._;()/:A-Z0-9]+"
ARXIV = r"\d{4}\.\d{4,5}(?:v\d+)?"
REFERENCES = re.compile(
    r"(?im)^[ \t]*#*[ \t]*(?:\d+\.?[ \t]*)?(?:references|bibliography|참고[ \t]*문헌)[ \t]*\r?$"
)
_STOP = frozenset(
    """and the for with from this that are was were which into using have has
    paper study our results introduction abstract experiments proposed references
    research show method methods between based analysis dataset model models
    pdf document doi arxiv https http www com org title pages page figure table
    연구 논문 본문 초록 서론 방법 결과 실험 대한 통해 하는 있다 에서 위한 모델 분석""".split()
)


def _words(text):
    return re.findall(r"[^\W_]+", normalize(text).casefold())


def _title(text):
    return " ".join(_words(re.sub(r"(?i)\.pdf$", "", text)))


def _terms(text):
    return Counter(
        term
        for term in _words(text)
        if term not in _STOP
        and len(term) <= 48
        and term.isalpha()
        and (len(term) >= 3 or len(term) >= 2 and not term.isascii())
    )


def _arxiv(identifier):
    return re.sub(r"v\d+$", "", identifier.casefold())


def _reference_pages(db, did):
    # Find the heading with the index first. Only load the bibliography tail
    # for documents that actually contain a reference section.
    first = None
    for page, body in db.execute(
        """SELECT p.page, p.body FROM page_fts JOIN pages p ON p.rowid=page_fts.rowid
           WHERE page_fts MATCH 'references OR bibliography OR 참고문헌 OR 참고'
           AND p.document_id=? AND p.lang='orig' ORDER BY p.page""",
        (did,),
    ):
        match = REFERENCES.search(body)
        if match:
            first = page
            yield page, body[match.end() :]
            break
    if first is not None:
        for page, body in db.execute(
            "SELECT page,body FROM pages WHERE document_id=? AND page>? AND lang='orig' ORDER BY page",
            (did, first),
        ):
            appendix = re.search(
                r"(?im)^[ \t]*#*[ \t]*(?:appendix|supplementary material|부록)\b", body
            )
            yield page, body[: appendix.start()] if appendix else body
            if appendix:
                break


def _references(db, did):
    ids = {}
    titles = []
    for page, body in _reference_pages(db, did):
        for hit in re.findall(r"\b" + DOI, body, flags=re.I):
            ids.setdefault(("doi", hit.rstrip(".,;").casefold()), page)
        for hit in re.findall(
            r"(?:arxiv:\s*|arxiv\.org/(?:abs|pdf)/)(" + ARXIV + r")\b", body, flags=re.I
        ):
            ids.setdefault(("arxiv", _arxiv(hit)), page)
        titles.append((page, " " + _title(body) + " "))
    return ids, titles


def _match(refs, identity):
    ids, titles = refs
    for field in ("doi", "arxiv"):
        if identity[field] and (field, identity[field]) in ids:
            return ids[field, identity[field]], field
    title = identity["title"]
    if len(title) >= 16 and len(title.split()) >= 3:
        for page, text in titles:
            if " " + title + " " in text:
                return page, "title"
    return None


def _identity(meta):
    return dict(
        doi=meta["doi"].casefold(),
        arxiv=_arxiv(meta["arxiv"]),
        title=_title(meta["title"]),
    )


def _profile(db, did, title):
    # Weight title terms more heavily and ignore formatting artifacts.
    terms = _terms(title)
    terms.update(terms)
    for (body,) in db.execute(
        """SELECT substr(body,1,5000) FROM pages
           WHERE document_id=? AND lang='orig' AND page<=2 ORDER BY page""",
        (did,),
    ):
        front = REFERENCES.split(body, 1)
        terms.update(_terms(re.sub(r"https?://\S+|<[^>]*>", " ", front[0])))
        if len(front) > 1:
            break
    return dict(terms.most_common(64))


def discover(db, did, meta, candidates):
    """Keep duplicates, references, citing papers and term overlap distinct."""
    source = _identity(meta)
    refs = _references(db, did)
    terms = _profile(db, did, meta["title"])
    frequency = Counter()
    scores = []
    result = {
        "internal": [],
        "internal_references": [],
        "internal_citations": [],
        "internal_related": [],
    }
    for other, other_meta in candidates:
        oid = other["document_id"]
        identity = _identity(other_meta)
        entry = dict(
            document_id=oid,
            job_id=other["job_id"],
            title=other_meta["title"],
            year=other_meta["year"],
        )
        same = next(
            (
                k
                for k in ("doi", "arxiv", "title")
                if source[k] and identity[k] == source[k]
            ),
            None,
        )
        if same:
            result["internal"].append(dict(**entry, match=same))
            continue
        outgoing = _match(refs, identity)
        incoming = _match(_references(db, oid), source)
        for label, link in (
            ("internal_references", outgoing),
            ("internal_citations", incoming),
        ):
            if link:
                page, field = link
                result[label].append(dict(**entry, match=field, page=page))
        if outgoing or incoming:
            continue
        other_terms = _profile(db, oid, entry["title"])
        shared = terms.keys() & other_terms.keys()
        frequency.update(shared)
        if len(shared) >= 2:
            scores.append((entry, other_terms, shared))
    ranked = []
    for entry, other_terms, shared in scores:
        weights = {
            t: (1 + log(min(terms[t], other_terms[t])))
            * (1 + log((len(candidates) + 1) / (1 + frequency[t])))
            for t in shared
        }
        topics = sorted(weights, key=lambda t: (-weights[t], t))[:4]
        ranked.append((sum(weights.values()), dict(**entry, terms=topics)))
    result["internal_related"] = [
        entry
        for _, entry in sorted(
            ranked, key=lambda row: (-row[0], row[1]["document_id"])
        )[:10]
    ]
    return result
