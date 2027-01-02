"""Offline, plain-text citation previews with explicit missing-field handling."""

import re
from .db import digest

_ESCAPE = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "^": r"\textasciicircum{}",
    "~": r"\textasciitilde{}",
    **{c: "\\" + c for c in "&%$#_"},
}


def _bib(value):
    return "".join(_ESCAPE.get(c, c) for c in " ".join(value.split()))


def _names(value):
    # Only delimit authors at unambiguous separators. A comma joins family/given names.
    return [s.strip() for s in re.split(r"\s*;\s*|\s+and\s+", value) if s.strip()]


def _author(name, style):
    if "," not in name:
        return name
    family, given = name.split(",", 1)
    initials = " ".join(
        "-".join(part[0].upper() + "." for part in word.split("-") if part)
        for word in given.split()
    )
    if not initials:
        return family.strip()
    return (
        family.strip() + ", " + initials
        if style == "apa"
        else initials + " " + family.strip()
    )


def _join(names, style):
    if len(names) < 2:
        return "".join(names)
    link = " & " if style == "apa" else " and "
    prefix = ", ".join(names[:-1])
    return prefix + ("," if style == "apa" or len(names) > 2 else "") + link + names[-1]


def _sentence(text):
    return text if not text or text.endswith((".", "?", "!")) else text + "."


def citation(meta, fmt, did=""):
    title = meta["title"]
    names = _names(meta["authors"])
    year = meta["year"]
    volume = meta.get("volume", "")
    issue = meta.get("issue", "")
    pages = re.sub(r"(?<=\d)\s*[-–—]+\s*(?=\d)", "–", meta.get("pages", ""))
    doi, arxiv = meta["doi"], meta["arxiv"]
    url = (
        "https://doi.org/" + doi
        if doi
        else "https://arxiv.org/abs/" + arxiv
        if arxiv
        else ""
    )
    venue = meta["venue"]
    if fmt == "bibtex":
        tag = "article" if venue else "misc"
        ident = "paper" + year + "_" + digest([did or title, doi, arxiv])[:10]
        fields = {
            "author": " and ".join(names),
            "title": title,
            "journal": venue,
            "year": year,
            "volume": volume,
            "number": issue,
            "pages": pages.replace("–", "--"),
            "doi": doi,
            "eprint": arxiv,
            "archivePrefix": "arXiv" if arxiv else "",
            "url": url,
        }
        lines = []
        for name, value in fields.items():
            if not value:
                continue
            text = _bib(value)
            if name == "title":
                text = "{" + text + "}"
            lines.append(f"  {name} = {{{text}}}")
        return f"@{tag}{{{ident},\n" + ",\n".join(lines) + "\n}"
    author = _join([_author(n, fmt) for n in names], fmt)
    if fmt == "ieee":
        container = venue or ("arXiv" if arxiv else "")
        label = "“" + title.rstrip(".") + (",” " + container if container else "”")
        parts = [
            author,
            label,
            "vol. " + volume if volume else "",
            "no. " + issue if issue else "",
            ("pp. " if "–" in pages else "p. ") + pages if pages else "",
            year,
            "doi: " + doi if doi else "arXiv:" + arxiv if arxiv else "",
        ]
        return "[1] " + _sentence(", ".join(item.strip() for item in parts if item))
    date = "(" + (year or "n.d.") + ")."
    publication = ", ".join(
        x
        for x in [
            venue or ("arXiv" if arxiv else ""),
            volume + (f"({issue})" if issue else ""),
            pages,
        ]
        if x
    )
    headline = (
        [_sentence(author), date, _sentence(title)]
        if author
        else [_sentence(title), date]
    )
    return " ".join(part for part in [*headline, _sentence(publication), url] if part)
