"""Test evidence verification using isolated, deterministic model transports."""

import base64
import io
import json
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from app.research import analysis, charts
from tools.verify_research import graph_checks
from app.research.policy import before_send
from app.research.verification import compare

CHART = {
    "x_labels": ["Maths & Knowledge", "Comprehension", "Biases & Safety"],
    "y_label": "Abstain Accuracy",
    "legend": [
        "Probs",
        "AskCali",
        "Reflect",
        "Cooperate",
        "Compete",
        "Trace Inversion",
    ],
    "series": [{"name": "Trace Inversion", "values": [0.807, 0.708, 0.687]}],
}
API = "/api/research/v1"
PAGE = "Answers have 8.7% higher accuracy across 36 settings."


class Vision:
    def __init__(self):
        self.calls = []

    async def providers(self):
        return {
            "providers": [
                {
                    "id": "ollama",
                    "models": ["source", "reviewer", "text-only"],
                    "available": True,
                }
            ]
        }

    async def ask(self, **params):
        payload = {"messages": [{"role": "user", "content": params["context"]}]}
        before_send("http://localhost:11234/api/chat", payload, "ollama")
        self.calls.append((params, payload["messages"][0].get("images", [])))
        first = params["model"] == "source"
        if first:
            claims = [
                dict(text="Improved by 80%", page=1, quote=PAGE, source_id="p1s0"),
                dict(text="Other unsupported idea", page=666, quote="fabricated"),
            ]
        else:
            claims = [
                dict(
                    text=PAGE,
                    page=1,
                    quote=PAGE,
                    source_id="p1s0",
                    claim_number=1,
                    verdict="disagree",
                )
            ]
        return SimpleNamespace(
            content=json.dumps(
                {
                    "claims": claims,
                    "chart": CHART,
                    "suggestions": ["Follow-up?", "Follow-up?", None],
                }
            )
        )


@pytest.fixture
def scenario(client, monkeypatch):
    st = client.app.state
    st.llm_router = Vision()
    job = st.store.create("vision.pdf", "multi", 150, page_separator="\n\n---\n\n")
    (job.dir / "result.md").write_text(PAGE + job.page_separator + "Hidden appendix")
    job.progress["total_pages"] = 2
    job.status = "done"
    (job.dir / "pages").mkdir(exist_ok=True)
    image = Image.new("RGB", (200, 100), "white")
    image.paste("blue", (50, 25, 100, 75))
    image.save(job.dir / "pages/page_0001.png")
    st.store.save(job)
    monkeypatch.setenv(
        "RESEARCH_MODELS",
        json.dumps(
            {"ollama/source": {"vision": True}, "ollama/reviewer": {"vision": True}}
        ),
    )
    path = API + "/documents/" + job.document_id
    doc = client.get(path).raise_for_status().json()
    body = dict(
        provider="ollama",
        model="source",
        kind="chat",
        revision_id=doc["revision_id"],
        policy_version=1,
        scope=dict(mode="pages", pages=[1]),
        question="Check the chart",
        preferences="private style",
        selection=dict(page=1, bbox=[250, 250, 500, 750]),
    )
    return st.llm_router, path, body


def create(client, path, params, token, status=202):
    reply = client.post(path + "/runs", json=params, headers={"Idempotency-Key": token})
    assert reply.status_code == status, reply.text
    if status != 202:
        return
    url = API + "/runs/" + reply.json()["run_id"]
    for _ in range(150):
        row = client.get(url).raise_for_status().json()
        if row["state"] == "succeeded":
            return row
        assert row["state"] in ("queued", "running", "verifying"), row
        time.sleep(0.01)
    pytest.fail("Missing final state")


def test_review_reuses_only_saved_crop_and_approved_pages(client, scenario):
    router, path, source = scenario
    original = create(client, path, source, "original")
    assert len(router.calls) == 1
    assert original["result"]["claims"][0]["value_check"] == "mismatch"
    assert original["result"]["claims"][1]["value_check"] == "needs_review"
    assert original["result"]["suggestions"] == ["Follow-up?"]
    assert original["result"]["chart"]["value_check"] == "needs_review"
    assert original["result"]["chart"]["series"][0]["values"] == [
        "0.807",
        "0.708",
        "0.687",
    ]
    assert "private style" not in json.dumps(original)
    review = source | dict(
        kind="verify",
        model="reviewer",
        selection=None,
        question="",
        preferences="",
        result_id=original["run_id"],
        scope=dict(mode="full"),
    )
    for index, edits in enumerate(
        [
            {"model": "source"},
            {"model": "text-only"},
            {"trigger": "background"},
            {"scope": {"mode": "pages", "pages": [2]}},
            {"selection": source["selection"]},
        ]
    ):
        create(client, path, review | edits, "bad" + str(index), 422)
    assert len(router.calls) == 1
    verified = create(client, path, review, "verified")
    assert len(router.calls) == 2
    assert verified["coverage"]["used_pages"] == [1]
    assert verified["result"]["image_used"]
    assert (
        verified["result"]["evidence_ids"][0] == original["result"]["evidence_ids"][0]
    )
    assert router.calls[0][1] == router.calls[1][1] and len(router.calls[1][1]) == 1
    with Image.open(io.BytesIO(base64.b64decode(router.calls[1][1][0]))) as image:
        assert image.size == (50, 50) and image.getpixel((0, 0)) == (0, 0, 255)
    transmitted = router.calls[1][0]
    assert "Hidden appendix" not in str(transmitted)
    assert "private style" not in str(transmitted)
    assert original["run_id"] not in str(transmitted)
    assert "Improved by 80%" in transmitted["question"]
    assert "Maths & Knowledge" in transmitted["question"]
    comparison = verified["result"]["comparison"]
    assert comparison["run_id"] == original["run_id"]
    assert [c["verdict"] for c in comparison["claims"]] == ["disagree", "uncertain"]
    assert client.get(path + "/results/" + original["run_id"]).json() == original


@pytest.mark.parametrize(
    ("claim", "excerpt", "source", "reason"),
    [
        ("8.7%", "8.7%", "18.7% improvement", "fragment"),
        ("8.7", "8.7", "8.7% improvement", "fragment"),
        ("TN", "TN", r"\frac{TN}{TN + FN}", "fragment"),
        ("8", "8", "| our model | 8 | 9 |", "fragment"),
        ("8", "8", "<td>8</td>", "fragment"),
        ("8.7%p", "8.7%", "8.7%", "unit"),
        ("8.7% across 33 settings", PAGE, PAGE, "number"),
        ("TN / (TN + FP)", "TN / (TN + FN)", "TN / (TN + FN)", "formula"),
        ("FP TP TN FN", "TN FN FP TP", "TN FN FP TP", "cells"),
        ("5 mg", "5 kg", "5 kg", "unit"),
        ("x_1 = 2", "x_2 = 2", "x_2 = 2", "formula"),
    ],
)
def test_incomplete_or_contradictory_claims(claim, excerpt, source, reason):
    decision, reasons = compare(claim, excerpt, source)
    assert decision != "matched" and reason in reasons


def test_quote_replacement_and_unverified_terms_never_claim_exact_content():
    payload = json.dumps(
        {
            "claims": [
                dict(
                    text=PAGE,
                    page=1,
                    source_id="p1s0",
                    quote="not quoted",
                    term_en="made up",
                    term_ko="의미",
                )
            ]
        }
    )
    rows, refs = analysis.claims(payload, {1: PAGE}, "revision")
    assert refs[0]["quote"] == PAGE
    assert rows[0]["value_check"] == "needs_review"
    assert "quote_changed" in rows[0]["issues"]
    assert "term" not in rows[0]


def test_first_occurrence_uses_the_earliest_physical_page_in_scope():
    pages = {
        6: "Reliable Accuracy = TN / (TN + FN)",
        2: "This is reliable accuracy.",
        1: "Prior page",
    }
    payload = json.dumps(
        {
            "claims": [
                dict(
                    text="정의",
                    term_en="Reliable Accuracy",
                    term_ko="신뢰 정확도",
                    abbreviation="R-Acc",
                    quote="Reliable Accuracy",
                    page=6,
                )
            ]
        }
    )
    rows, _ = analysis.claims(payload, pages, "revision")
    term = rows[0]["term"]
    assert term["first_page"] == 2 and term["first_quote"] == "reliable accuracy"


def test_chart_order_is_checked_even_if_the_prose_mentions_all_values():
    answer = "가로축 세로축 범례 0.807 0.708 0.687"
    assert graph_checks(answer, charts.observation(CHART))["axis_and_legend"]
    assert graph_checks(answer, charts.observation(CHART))["three_bar_values"]
    for edit in (
        {"legend": CHART["legend"][::-1]},
        {"x_labels": CHART["x_labels"][::-1]},
        {"y_label": "Incorrect"},
        {"series": [{"name": "Unknown", "values": [1, 2, 3]}]},
    ):
        chart = charts.observation(CHART | edit)
        assert not graph_checks(answer, chart)["axis_and_legend"]
        assert chart["value_check"] == "needs_review"
    reordered = charts.observation(
        CHART
        | {"series": [{"name": "Trace Inversion", "values": [0.708, 0.687, 0.807]}]}
    )
    assert not graph_checks(answer, reordered)["three_bar_values"]
    combined = charts.reconcile([charts.observation(CHART), reordered])
    assert "inconsistent" in combined["issues"]


def test_incomplete_graph_values_never_shift_to_a_different_category():
    chart = charts.observation(
        CHART | {"series": [{"name": "Trace Inversion", "values": [0.7, 0.8]}]}
    )
    assert not chart["series"] and "values" in chart["issues"]
    chart = charts.observation(
        CHART | {"series": [{"name": "Trace Inversion", "values": [0, None, 0.8]}]}
    )
    assert (
        chart["series"][0]["values"] == ["0", "", "0.8"] and "values" in chart["issues"]
    )
    assert charts.observation(None) is None


def test_no_chart_is_presented_without_an_actual_image(client, scenario):
    _, path, body = scenario
    result = create(client, path, body | {"selection": None}, "text")["result"]
    assert not result["image_used"] and result["chart"] is None
