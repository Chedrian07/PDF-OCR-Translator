# Fixed Unlimited-OCR-2 evaluation set

The committed PDFs are the authoritative inputs (`manifest.json` records their hashes).
They are synthetic and contain no user documents. `scripts/make_unlimited2_eval.py`
generates equivalent documents; the original two PDFs were created before canonical
PDF-ID normalization was added. Use the committed files to reproduce exact byte hashes.

- `en-mixed.pdf`: English, table, inline equation, raster chart and picture, two pages.
- `ko-report.pdf`: Korean/English, Hangul jamo, table, equation and vector chart.
- `ko-table.pdf`: two Korean tables with 32 numeric cells, drawn with an embedded subset of
  Droid Sans Fallback (Apache-2.0, shipped with PyMuPDF). Unlimited-OCR-2 reads all 50 cells
  correctly ([CUDA run on an RTX 5060 Ti](validation/2026-12-28/cuda.json)).
- `scan.pdf`: deterministic rotation, contrast/noise and JPEG degradation of the Korean page.
- `columns.pdf`: two columns with sixteen labelled reading-order landmarks.
- `long-32.pdf`: thirty-two pages with unique physical page numbers and repeated mixed content.

The set has 38 pages but only five different ones: `long-32.pdf` repeats the two pages of
`en-mixed.pdf`, and `scan.pdf` shows the page of `ko-report.pdf`. A perfect score here says
little about real documents; see [Real pages without manual truth](#real-pages-without-manual-truth).

The [December measurements](validation/2026-12-13/) compare the v2 service to
`0bc96d5` on a shared, warmed SGLang runtime. The [development report](../../docs/DEVELOPMENT_REPORT.md)
explains the OCR, browser, archive and translation checks.

October follow-up candidates and scored comparisons are in `results/2026-10-31/<document>/`.
The original `results/<document>/` records remain unchanged. The follow-up fixes math
presentation, washed-paper model inputs, conservative figure bounds, CJK fitting, and
readiness overhead. See the validation report for the still-blocked real provider check.

`results/<document>/{baseline,candidate}/measurements.json` includes one warmup and three
measured runs on the same RTX 5070 Ti. Raster hashes match between both models.
Baseline is commit `cc97954`, model `ee63731b6461c8afcdcc7b15352e7d2ffecc2ead`;
candidate uses model `c14071b549f4fcab10909f3c4acc6a2edb366947` and the pinned official SGLang wheel.
Both use BF16, 200 DPI, 1024 global views, concurrency one, eight pages per chunk.

The first measured output and figure coordinates are retained. `quality.json` records
normalized alphanumeric CER, table shape, formula markup count, landmark order and figure
IoU (missing figures count as zero). These are diagnostics, not a complete formula-semantic
or layout benchmark. Scan figure IoU is unannotated. The synthetic reference text includes
labels inside drawn figures; CER is consequently not a certified recognition score.

Separate `*.eval-v1.json` sidecars annotate table cells and equation transcriptions
from the public synthetic generators and bind them to the frozen PDF hashes. Add
`--annotations benchmark_docs/unlimited2/en-mixed.eval-v1.json` to the scoring command
below to include `annotated_quality`. Cell checks retain punctuation while ignoring
case and whitespace; structure checks include every row and reject merged cells.
Equation checks retain operators and normalize supported LaTeX presentation only.
They measure lexical transcription, not semantic equivalence. Existing reference
files, CER calculations, and committed result scores remain unchanged.

`exact_numeric_cells` counts the numeric cells again without ignoring whitespace: `1, 2 3 4`
is a correct cell but not an exact numeric cell. `ko-report.pdf` and `scan.pdf` draw every
digit as wide as a Hangul syllable, so spaces between their digits are partly in the picture
itself. Use `ko-table.pdf` to judge numbers in normally spaced Korean tables.

```bash
PYTHONPATH=backend backend/.venv/bin/python scripts/benchmark_unlimited2.py \
  --pdf benchmark_docs/unlimited2/en-mixed.pdf --out /tmp/uocr2-reproduce
backend/.venv/bin/python scripts/score_unlimited2.py \
  --truth benchmark_docs/unlimited2/en-mixed.truth.json \
  --baseline benchmark_docs/unlimited2/results/en-mixed/baseline \
  --candidate benchmark_docs/unlimited2/results/en-mixed/candidate \
  --out /tmp/uocr2-quality.json
```

For a new comparison, run the v2 benchmark from each checkout. Use the resulting
directories as `--baseline` and `--candidate` inputs to the scoring script. Keep
the same CUDA runtime and avoid concurrent GPU workloads.
See the [model transition report](../../docs/UNLIMITED_OCR_2_VALIDATION.md) for the original acceptance criteria.

## Real pages without manual truth

`sample/2504.19874v1.pdf` (25 pages) and `sample/unlimited-ocr-paper.pdf` (14 pages) have a
text layer, which serves as the reference. All 39 pages are different. Select a few pages
for a slow device, let a running backend recognize them, and score the Markdown:

```bash
backend/.venv/bin/python scripts/make_unlimited2_eval.py \
  --pdf sample/2504.19874v1.pdf --pages 1-3 --out /tmp/uocr2-pages
# Backend started with OCR_DEVICE=cpu (or cuda), listening on port 8000:
backend/.venv/bin/python scripts/benchmark_ocr_engines.py --warmup 0 --timeout 86400 \
  --endpoint cpu=http://127.0.0.1:8000 --input /tmp/uocr2-pages --out /tmp/uocr2-pages-out
backend/.venv/bin/python scripts/score_unlimited2.py \
  --pdf /tmp/uocr2-pages/2504.19874v1-p1-3.pdf \
  --candidate /tmp/uocr2-pages-out/cpu/2504.19874v1-p1-3.md --out /tmp/uocr2-pages.json
```

`--candidate` and the optional `--baseline` also accept result folders of
`benchmark_unlimited2.py`. The result lists for each page the share of the PDF's words that
was found (`word_recall`), the length compared with the PDF (`word_ratio`), and whether the
page is empty, a failure placeholder or contains a loop. A loop is a run of six words that
occurs at least four times more often than in the PDF.

Compare two results on the same pages; do not expect 1.0. Words inside figures count as
missing, the order of words is not checked, and loops made only of numbers or symbols are not
found. The app stops most loops itself, so they appear as placeholders or warnings of the job.
Lines that the app copied from the PDF because the model could not read them count as missing.
