# Replay check of the recorded OCR output

`scripts/replay_unlimited2.py` sends the recorded Unlimited-OCR-2 output in
`../results/2026-10-31/` through the product: OCR postprocessing, merging, mock translation
and every export. It loads no model and makes no network request. CI runs it on every push
and pull request.

```bash
make replay   # = cd backend && .venv/bin/python ../scripts/replay_unlimited2.py --check
```

The PDF step needs a Korean font: `apt-get install fonts-noto-cjk`, or point
`PDF_EXPORT_FONT` at a font file.

The check exits 1 when

- a value differs from `baseline.json` (`document · field: 기대 …, 실제 …`): page count,
  SHA-256 of the source and translated Markdown, headings, figures, translated, cached,
  skipped and kept units, mock calls, pages of both PDFs and job warnings. Times, memory
  and fonts are not compared.
- a value contradicts the document itself: fewer pages than the source has, headings that
  the outline does not list, or a published figure that does not show the pixels of its box
  in `images/boxes.json` on the page it is named after.
- the replayed Markdown scores below a minimum of `baseline.json` against the truth files
  and annotations: character error rate, table cells, numeric cells, tables, equations,
  formulas, figure overlap (the boxes published after merging), figure links in the text,
  headings and reading order.

## When the baseline may be rewritten

Only when the output is meant to change: a change of postprocessing, merging or translation
whose new output is what you want. Read the difference in the Markdown of each affected
document first, then run

```bash
cd backend && .venv/bin/python ../scripts/replay_unlimited2.py --update
```

and commit `baseline.json` with that change. Review its diff like code: every changed value
must be explained by the change. Do not rewrite it to make a failing run pass when you did
not expect the output to change.

`--update` writes only the expected values. It refuses to write while a score is below its
minimum, a document contradicts itself or cannot be replayed. A minimum is lowered by editing `baseline.json`
by hand, with the reason in the commit message; see `minimums_note` there for the margins.

A library upgrade that changes the Markdown is an output change too.
