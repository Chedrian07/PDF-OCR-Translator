"""Local-only retrieval, document isolation and multi-turn source boundaries."""

import pytest

from app.research.analysis import Analysis, inputs
from app.research.db import Library, document, encode
from app.research.expressions import literal
from app.research.retrieval import rank, representative


@pytest.fixture
def library(tmp_path):
    library = Library(tmp_path)
    with library.connect(True) as db:
        for did in ("current", "other"):
            db.execute(
                """INSERT INTO documents(document_id,job_id,title,workflow,updated,revision_id,page_count)
                VALUES(?,?,?,'reader',1,'revision',9)""",
                (did, did, did),
            )
        db.executemany(
            "INSERT INTO pages(document_id,page,lang,body) VALUES('current',?,?,?)",
            [
                (1, "orig", "# Abstract\nA broad overview."),
                (2, "orig", "1. Methods\nWe use Abstain Accuracy (A-Acc)."),
                (3, "orig", "Prior result: 18.7% on 133/36, TN/(TN + FP)"),
                (4, "orig", "Outcome increased by 8.7%p."),
                (5, "orig", "2. Results\nTable 1\nWins on 33 / 36 combinations."),
                (6, "orig", "Mean improvement of 8.7 % with TN / (TN + FN)."),
                (7, "orig", "Breakdown of A-Acc by cohort."),
                (8, "orig", "3. Limitations\nMore validation is needed."),
                (9, "orig", "4. Conclusions\nAn inter-\nnational study."),
                (9, "ko", "다국어 검증 자료"),
            ],
        )
        db.execute(
            "INSERT INTO pages(document_id,page,lang,body) VALUES('other',1,'orig','8.7%')"
        )
        yield db, document(db, "current")


def record(
    db,
    rid,
    result,
    *,
    did="current",
    kind="glossary",
    revision="revision",
    thread="main",
):
    db.execute(
        """INSERT INTO runs(run_id,document_id,revision_id,kind,state,request_key,created,params,result)
         VALUES(?,?,?,?,'succeeded',?,1,?,?)""",
        (
            rid,
            did,
            revision,
            kind,
            rid,
            encode(dict(thread_id=thread, question=rid)),
            encode(result),
        ),
    )


@pytest.mark.parametrize(
    ("term", "expected"),
    [
        ("8.7%", [6]),
        ("8.7%p", [4]),
        ("33/36", [5]),
        ("TN/(TN + FN)", [6]),
        ("다국어", [9]),
        ("검증", [9]),
        ("international", [9]),
        ("999.9%", []),
    ],
)
def test_exact_formula_number_and_translated_hits(library, term, expected):
    db, _ = library
    assert rank(db, "current", term, None) == expected


def test_number_boundaries_and_units():
    assert not literal("8.7%").search("18.7% -8.7% 8.7%p")
    assert not literal("3.14").search("3.14159 123.14 0.3.14")
    assert literal("3.14ms").search("value 3.14 ms")
    assert not literal("TN+FN").search("XTN + FN TN+FNx")


def test_glossary_cannot_leak_from_another_revision_or_document(library):
    db, _ = library
    entry = {
        "term": dict(
            korean="기권 정확도", english="Abstain Accuracy", abbreviation="A-Acc"
        ),
        "evidence_ids": ["ev"],
    }
    result = dict(claims=[entry])
    record(db, "old", result, revision="previous")
    record(db, "foreign", result, did="other")
    record(db, "unsupported", dict(claims=[entry | {"evidence_ids": []}]))
    assert not rank(db, "current", "기권 정확도는?", None)
    record(db, "dictionary", result)
    pages = rank(db, "current", "기권 정확도는?", None)
    assert pages[0] == 2
    assert 7 in pages


def test_automatic_scope_keeps_results_and_conclusions(library):
    db, doc = library
    assert set(representative(db, "current", 6)) == {1, 2, 5, 6, 8, 9}
    assert {5, 6} <= set(rank(db, "current", "Compare 33/36 with the 8.7% result", 1))
    request = Analysis(
        kind="summary",
        revision_id="revision",
        policy_version=1,
        provider="ollama",
        model="mock",
        scope={"mode": "auto", "anchor_page": 6},
    )
    pages, history, _ = inputs(db, doc, request, [])
    assert set(pages) == {1, 2, 5, 6, 8, 9} and not history


def test_followup_reuses_only_the_current_thread_and_never_crosses_a_page_scope(
    library,
):
    db, doc = library
    result = dict(answer="supported answer", coverage=dict(used_pages=[6]))
    record(db, "related", result, kind="chat")
    record(db, "other topic", result, kind="chat", thread="other")
    record(db, "other manuscript", result, kind="chat", did="other")
    request = Analysis(
        kind="chat",
        question="Why?",
        revision_id="revision",
        policy_version=1,
        provider="ollama",
        model="mock",
        scope={"mode": "auto", "anchor_page": 1},
    )
    pages, history, _ = inputs(db, doc, request, [])
    assert set(pages) == {1, 6} and history == [["related", "supported answer"]]
    pinned = dict(auto_pages=[1], history=[])
    pages, history, _ = inputs(db, doc, request, [], pinned)
    assert list(pages) == [1] and not history
    request.scope.mode = "pages"
    request.scope.pages = [1]
    pages, history, _ = inputs(
        db, doc, request, [], dict(auto_pages=[6], history=["unrelated"])
    )
    assert list(pages) == [1] and not history
