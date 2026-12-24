"""Independent evaluation annotations must expose changed cells and operators."""

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pymupdf
import pytest

from app.engine.region_rescue import UNREADABLE_FILLED
from app.pipeline.runner import _FAILED_PAGE_MD

ROOT = Path(__file__).resolve().parents[2]


def _script(monkeypatch, name):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(f"_{name}", ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def metric(monkeypatch):
    return _script(monkeypatch, "score_unlimited2")


@pytest.fixture
def maker(monkeypatch):
    return _script(monkeypatch, "make_unlimited2_eval")


@pytest.mark.parametrize("source", [
    "The pricing follows E = mc^2 style notation.",
    r"\(E = mc^{2}\)",
    r"$$ \mathrm{E} = \mathrm{m c}^{2} $$",
    "(E = mc^2), then the explanation.",
])
def test_math_formatting_differences_preserve_token_transcription(metric, source):
    assert metric.equation_transcription_matches(source, "E = mc^2")


@pytest.mark.parametrize("source", [
    r"\[\text {sigma} = \operatorname{sqrt} ((1 / \mathrm{N}) * \text {sum} (x _ {i} - m u) ^ {2})\]",
    r"$$\mathrm{sigma}=\sqrt{(1/N)\cdot\operatorname{sum}(x_{i}-\mathrm{mu})^{2}}$$",
])
def test_standard_latex_wrappers_and_numeric_script_braces_match(metric, source):
    assert metric.equation_transcription_matches(source, "sigma=sqrt((1/N)*sum(x_i-mu)^2)")


@pytest.mark.parametrize("source", [
    r"\(E = mc^{*2}\)", r"\(E = mc^{*}\)2", r"\(E = mc^2 + x\)",
    r"\(e = mc^2\)", "E = mc^3", "E = mc^2 + x", "E = mc^2 / 2",
    "E = mc^2x", "E = mc^2 x", "E = mc^2 = d", "E = mc^2 % 3",
    "E = mc^2 != d",
    "E=mc^2.1", r"E=mc^2 \div 2",
    "valueE = mc^2", "https://example.org/?E=mc^2", r"\(E = mc^2\text{ style}\)",
])
def test_changed_operators_or_larger_expressions_do_not_receive_math_credit(metric, source):
    assert not metric.equation_transcription_matches(source, "E = mc^2")


def test_malformed_exponent_star_remains_a_korean_equation_mismatch(metric):
    expected = "sigma=sqrt((1/N)*sum(x_i-mu)^2)"
    actual = r"\[\text{sigma}=\operatorname{sqrt}((1/N)^{*}\text{sum}(x_{i}-mu)^{2})\]"
    assert not metric.equation_transcription_matches(actual, expected)
    assert metric.math_tokens("E=mc^{*2}") is None
    assert metric.math_tokens("E=mc^{2}") == "E=mc^2"


def _annotations(pages=None):
    return {"schema_version": 1, "pages": pages or [{
        "page": 1, "tables": [{"cells": [["Item", "Value"], ["base_size", "1,234"]]}],
        "equations": ["E=mc^2"],
    }]}


def _document(last_cell="1, 2 3 4", row_attributes="", extra_cell=""):
    return (
        "<PAGE><table><tr><th>ITEM</th><th>Value</th></tr>"
        f"<tr><td {row_attributes}>base_size</td><td>{last_cell}</td>{extra_cell}</tr></table>"
        r"\(E=mc^{2}\)"
    )


def test_cells_normalize_formatting_while_preserving_numeric_punctuation(metric):
    result = metric.annotated_quality(_document(), _annotations())
    assert result["table_structure_exact_match"]
    assert result["correct_cells"] == result["expected_cells"] == 4
    assert result["matched_equations"] == 1
    wrong = metric.annotated_quality(_document(last_cell="1,235"), _annotations())
    assert wrong["table_structure_exact_match"]
    assert wrong["correct_cells"] == 3
    assert wrong["exact_tables"] == 0
    missing_comma = metric.annotated_quality(_document(last_cell="1234"), _annotations())
    assert missing_comma["correct_cells"] == 3


@pytest.mark.parametrize(("expected", "cell", "exact"), [
    ("1,234", "1,234", 1), ("1,234", " 1,234 ", 1), ("1,234", r"\(1,234\)", 1),
    ("1,234", r"\text{1,234}", 1), ("1,234", r"\(\mathrm{\text{1,234}}\)", 1),
    ("-3.6%", "−3.6%", 1), ("−3.6%", "-3.6%", 1),
    ("1,234", "1, 2 3 4", 0), ("1,234", "1 ,234", 0), ("1,234", r"\(\text{1, 2 3 4}\)", 0),
    ("-3.6%", "− 3.6%", 0), ("1,234", "1,235", 0), ("1,234", "", 0),
])
def test_numeric_cells_must_keep_the_digits_together(metric, expected, cell, exact):
    annotations = _annotations()
    annotations["pages"][0]["tables"][0]["cells"][1][1] = expected
    result = metric.annotated_quality(_document(last_cell=cell), annotations)
    assert result["expected_numeric_cells"] == 1  # "Value" and "base_size" are not numbers
    assert result["exact_numeric_cells"] == result["numeric_cell_accuracy"] == exact
    # The two cell scores differ in whitespace only.
    assert result["correct_cells"] == (3 if cell in ("1,235", "") else 4)


def test_recorded_korean_results_differ_only_in_the_numeric_cell_score(metric):
    folder = ROOT / "benchmark_docs/unlimited2"
    annotations = json.loads((folder / "ko-report.eval-v1.json").read_text())
    for result, exact in (("results/ko-report/baseline", 6), ("results/2026-10-31/ko-report/candidate", 0)):
        quality = metric.annotated_quality(metric.output_text(folder / result), annotations)
        assert (quality["correct_cells"], quality["expected_cells"]) == (12, 12)
        assert (quality["exact_numeric_cells"], quality["expected_numeric_cells"]) == (exact, 6)


def test_korean_table_fixture_embeds_a_font_with_narrow_digits(maker, tmp_path):
    folder = ROOT / "benchmark_docs/unlimited2"
    with pymupdf.open(folder / "ko-table.pdf") as doc:
        fonts = doc.get_page_fonts(0)
        assert [font[1] for font in fonts] == ["ttf"]  # "n/a" means that the font is not embedded
        assert doc.extract_font(fonts[0][0])[3]
        spans = [span for block in doc[0].get_text("rawdict")["blocks"] if "lines" in block
                 for line in block["lines"] for span in line["spans"]]
        digits = [(char["bbox"][2] - char["bbox"][0]) / span["size"]
                  for span in spans for char in span["chars"] if char["c"].isdigit()]
        assert digits and max(digits) < 0.6
        words = {word[4] for word in doc[0].get_text("words")}
    sidecar = json.loads((folder / "ko-table.eval-v1.json").read_text())
    tables = [table["cells"] for table in sidecar["pages"][0]["tables"]]
    assert tables == [rows for _, _, rows in maker.KOREAN_TABLES]
    assert {word for table in tables for row in table for cell in row for word in cell.split()} <= words
    maker.make_korean_table_pdf(tmp_path / "ko-table.pdf")  # the generator still draws this page
    assert maker.pdf_page_texts(tmp_path / "ko-table.pdf") == maker.pdf_page_texts(folder / "ko-table.pdf")


@pytest.mark.parametrize("source", [
    _document(extra_cell="<td>extra</td>"),
    _document(row_attributes='colspan="2"'),
    _document().replace("<td>1, 2 3 4</td>", ""),
])
def test_ragged_rows_spans_and_missing_cells_fail_structure(metric, source):
    assert not metric.annotated_quality(source, _annotations())["table_structure_exact_match"]


def test_page_alignment_prevents_duplicate_page_credit(metric):
    annotations = _annotations([
        {"page": 1, "tables": [], "equations": ["E=mc^2"]},
        {"page": 2, "tables": [], "equations": ["E=mc^2"]},
    ])
    result = metric.annotated_quality(r"<PAGE>\(E=mc^2\)", annotations)
    assert not result["page_count_match"]
    assert result["matched_equations"] == 1
    assert result["expected_equations"] == 2


def test_annotations_are_independent_and_bound_to_frozen_pdfs():
    for stem in ("en-mixed", "ko-report", "ko-table", "scan", "long-32", "columns"):
        folder = ROOT / "benchmark_docs/unlimited2"
        sidecar = json.loads((folder / f"{stem}.eval-v1.json").read_text())
        assert sidecar["schema_version"] == 1
        assert sidecar["input_sha256"] == hashlib.sha256((folder / sidecar["document"]).read_bytes()).hexdigest()
        assert [page["page"] for page in sidecar["pages"]] == list(range(1, len(sidecar["pages"]) + 1))
        if stem == "long-32":
            assert len(sidecar["pages"]) == 32
            assert sum(len(page["equations"]) for page in sidecar["pages"]) == 16


def test_optional_annotations_leave_all_legacy_metrics_unchanged(metric):
    folder = ROOT / "benchmark_docs/unlimited2"
    truth = json.loads((folder / "scan.truth.json").read_text())
    annotations = json.loads((folder / "scan.eval-v1.json").read_text())
    legacy = metric.score(folder / "results/scan/candidate", truth)
    annotated = metric.score(folder / "results/scan/candidate", truth, annotations)
    assert annotated.pop("annotated_quality")["matched_equations"] == 0
    assert annotated == legacy


def test_annotation_cli_writes_supplemental_metrics_without_replacing_legacy_scores(tmp_path):
    folder = ROOT / "benchmark_docs/unlimited2"
    output = tmp_path / "annotated-quality.json"
    subprocess.run([
        sys.executable, str(ROOT / "scripts/score_unlimited2.py"),
        "--truth", str(folder / "scan.truth.json"),
        "--annotations", str(folder / "scan.eval-v1.json"),
        "--baseline", str(folder / "results/scan/baseline"),
        "--candidate", str(folder / "results/scan/candidate"),
        "--out", str(output),
    ], check=True)
    result = json.loads(output.read_text())
    assert result["baseline"]["normalized_alphanumeric_cer"] == 0.066667
    assert result["candidate"]["normalized_alphanumeric_cer"] == 0.071111
    assert result["candidate"]["annotated_quality"]["correct_cells"] == 12
    assert result["candidate"]["annotated_quality"]["matched_equations"] == 0
    assert (result["document_pages"], result["unique_pages"]) == (1, 1)


def _page(topic):
    names = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet")
    return " ".join(f"{topic}{name}" for name in names)


@pytest.mark.parametrize("separator", ["<PAGE>\n", "\n\n---\n\n"], ids=["model-output", "app-markdown"])
def test_text_layer_score_finds_lost_looped_and_failed_pages(metric, separator):
    references = [_page(topic) for topic in ("red", "green", "blue", "white", "black")]
    pages = [
        references[0].replace("redalpha", "**redalpha**"),
        " ".join(references[1].split()[:4]) + "\n" + UNREADABLE_FILLED + references[1],  # not read by the model
        references[2] + "\n" + "the same sentence is written again here\n" * 5,
        _FAILED_PAGE_MD,
        "",
    ]
    text = ("" if separator.startswith("\n") else separator) + separator.join(pages)
    result = metric.text_layer_quality(text, references)
    assert result["page_count_match"]
    assert [page["word_recall"] for page in result["pages"]] == [1.0, 0.4, 1.0, 0.0, 0.0]
    assert (result["mean_page_recall"], result["min_page_recall"]) == (0.48, 0.0)
    assert (result["loop_pages"], result["placeholder_pages"], result["empty_pages"]) == ([3], [4], [5])
    assert result["pages"][2]["word_ratio"] > 1


def test_text_layer_score_does_not_blame_the_document(metric):
    header = "this running header belongs to the original page\n" * 6
    result = metric.text_layer_quality("<PAGE>" + header + "<PAGE>scanned page", [header, ""])
    assert result["loop_pages"] == []  # the repetition is in the PDF as well
    assert result["pages_without_text_layer"] == 1
    assert result["mean_page_recall"] == 1.0
    swapped = metric.text_layer_quality("<PAGE>" + _page("two") + "<PAGE>" + _page("one"), [_page("one"), _page("two")])
    assert swapped["mean_page_recall"] == 0.0
    assert not metric.text_layer_quality("<PAGE>only one", ["only one", "second"])["page_count_match"]


def test_repeated_pages_do_not_count_as_unique(metric):
    truth = json.loads((ROOT / "benchmark_docs/unlimited2/long-32.truth.json").read_text())
    assert len(truth["reference_text"]) == 32
    assert metric.unique_page_count(truth["reference_text"]) == 2
    for name, pages in (("2504.19874v1", 25), ("unlimited-ocr-paper", 14)):
        texts = metric.pdf_page_texts(ROOT / f"sample/{name}.pdf")
        assert len(texts) == metric.unique_page_count(texts) == pages


def test_paper_pages_can_be_selected_and_scored_without_manual_truth(metric, tmp_path):
    paper = ROOT / "sample/2504.19874v1.pdf"
    subprocess.run([
        sys.executable, str(ROOT / "scripts/make_unlimited2_eval.py"),
        "--pdf", str(paper), "--pages", "3,1-2,3", "--out", str(tmp_path),
    ], check=True)
    subset = tmp_path / "2504.19874v1-p3_1-2_3.pdf"
    texts = metric.pdf_page_texts(subset)
    assert texts == metric.pdf_page_texts(paper)[:3]
    recognized = tmp_path / "recognized.md"
    recognized.write_text("\n\n---\n\n".join([texts[0], "", texts[2]]))
    output = tmp_path / "quality.json"
    command = [sys.executable, str(ROOT / "scripts/score_unlimited2.py"),
               "--candidate", str(recognized), "--out", str(output)]
    subprocess.run([*command, "--pdf", str(subset)], check=True)
    result = json.loads(output.read_text())
    assert (result["document_pages"], result["unique_pages"]) == (3, 3)
    assert "baseline" not in result
    assert [page["word_recall"] for page in result["candidate"]["pages"]] == [1.0, 0.0, 1.0]
    assert result["candidate"]["empty_pages"] == [2]
    truth = ROOT / "benchmark_docs/unlimited2/scan.truth.json"
    assert subprocess.run([*command, "--truth", str(truth)], capture_output=True).returncode == 2


@pytest.mark.parametrize("spec", ["0", "4", "2-9", "3-1"])
def test_page_selection_outside_the_document_is_rejected(maker, spec):
    with pytest.raises(ValueError, match="1-3"):
        maker.page_numbers(spec, 3)


def test_page_selection_needs_an_output_folder(tmp_path):
    result = subprocess.run([
        sys.executable, str(ROOT / "scripts/make_unlimited2_eval.py"),
        "--pdf", str(ROOT / "sample/2504.19874v1.pdf"), "--pages", "1",
    ], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 2 and "--out" in result.stderr
    assert list(tmp_path.iterdir()) == []  # the default folder holds the frozen evaluation set
