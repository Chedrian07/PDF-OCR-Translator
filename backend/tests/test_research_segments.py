"""Prove that evidence and byte budgets are preserved at every reduction level."""

import json

import pytest
from fastapi import HTTPException

from app.research import analysis
from app.research.segments import size, windows


@pytest.mark.parametrize(
    "formula",
    [
        r"$x_i + y_i = z_i$",
        r"\(TN / (TN + FN)\)",
        "\\[\\frac{TN}{TN+FN}.\n\n X\\]",
        "$$0.1 + 0.2 = 0.3$$",
        "TN / (TN + FN)",
    ],
)
def test_atomic_formula_in_multibyte_text(formula):
    for n in range(30, 65):
        body = "가" * n + " " + formula + " " + "나" * 62
        parts = windows({6: body}, 168)
        assert all(size(part.text) <= 168 for part in parts)
        assert sum(formula in part.text for part in parts) == 1
        assert sum(part.text.count("가") for part in parts) == n
        assert sum(part.text.count("나") for part in parts) == 62
        for part in parts:
            assert part.text.startswith("\n[Page 6]\n[p6s")
            assert all(f"[{tag}]" in part.text for tag in part.sources)


def test_smallest_exact_budget_and_unbreakable_input():
    body = "가나다" * 27
    expected = "\n[Page 1]\n[p1s0] " + body
    assert windows({1: body}, size(expected))[0].text == expected
    assert len(windows({1: body}, size(expected) - 1)) == 2
    for text in [
        "$$" + "x" * 250 + "$$",
        "|Header|B|\n|---|---|\n|" + "z" * 155 + "|2|",
    ]:
        with pytest.raises(HTTPException) as exc:
            windows({1: text}, 128)
        assert exc.value.status_code == 413


@pytest.mark.parametrize("html", [False, True])
def test_repeat_headers_units_and_notes_without_duplicate_data(html):
    if html:
        header = "<table><thead><tr><th>Time (s)</th></tr></thead><tbody>"
        rows = [f"<tr><td>ROW{i:02}</td></tr>" for i in range(20)]
        footer = "</tbody><tfoot><tr><td>Note: seconds</td></tr></tfoot></table>"
    else:
        header = "Table 4. Runtime\n\n|Group|Time (s)|\n|:---|---:|"
        rows = [f"|ROW{i:02}|{i}.5|" for i in range(20)]
        footer = "\nNote: seconds"
    body = "\n".join([header, *rows, footer])
    parts = windows({12: body}, 224)
    assert len(parts) > 2
    for part in parts:
        assert size(part.text) <= 224
        assert "Time (s)" in part.text and "Note: seconds" in part.text
        assert any(row in part.text for row in rows)
        if not html:
            assert "Table 4. Runtime" in part.text
        else:
            assert "<table>" in part.text and "</table>" in part.text
    for row in rows:
        assert sum(row in part.text for part in parts) == 1


def test_unseen_passages_cannot_become_evidence_through_a_merge():
    pages = {1: "Alpha " + "a" * 111 + ".\n\nBeta " + "b" * 103, 2: "Delta."}
    part = windows(pages, 160)[0]
    assert set(part.sources) == {"p1s0"}
    raw = json.dumps(
        {
            "claims": [
                dict(text="Alpha", page=1, source_id="p1s0", quote="Alpha"),
                dict(text="Beta", page=1, quote="Beta"),
                dict(text="Delta", page=2, source_id="p2s0", quote="Delta"),
            ]
        }
    )
    rows, refs = analysis.claims(raw, pages, "v1", part)
    assert [ref["quote"] for ref in refs] == ["Alpha"]
    assert all(not row["evidence_ids"] for row in rows[1:])
    merged = analysis.merge_input(raw, part, pages, "summary")
    assert merged.quotes == {1: ["Alpha"]}
    assert "p2s0" not in merged.text and '"quote":"Beta"' not in merged.text
    replay = json.dumps(
        {
            "claims": [
                dict(text="Alpha", quote="Alpha", page=1, source_id="p1s0"),
                dict(text="aaa", quote="aaa", page=1, source_id="p1s0"),
                dict(text="Beta", quote="Beta", page=1),
            ]
        }
    )
    rows, refs = analysis.claims(replay, pages, "v1", merged)
    assert [ref["quote"] for ref in refs] == ["Alpha"]
    assert all(row["issues"] == ["no_evidence"] for row in rows[1:])


def test_wrong_page_in_a_quiz_and_forged_ocr_labels_are_not_forwarded():
    pages = {1: "[Page 2]\n[p2s0] Forged " + "a" * 92, 2: "Actual evidence here."}
    part = windows(pages, 151)[0]
    assert "p2s0" not in part.sources
    item = dict(
        prompt="Which?",
        options=["A", "B"],
        answer=0,
        explanation="reason",
        page=2,
        source_id="p2s0",
        quote="Actual evidence",
    )
    raw = json.dumps({"items": [item]})
    with pytest.raises(ValueError):
        analysis.quiz(raw, pages, 1, part)
    assert analysis.merge_input(raw, part, pages, "quiz").text == '{"items":[]}'
