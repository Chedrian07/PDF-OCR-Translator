# OCR evaluation

Current model: `baidu/Unlimited-OCR-2`, revision
`c14071b549f4fcab10909f3c4acc6a2edb366947`.

The [fixed evaluation set](unlimited2/README.md) contains English/Korean, scan, table,
equation, figure, two-column and 32-page inputs, references and measured v1/v2 results.
The [current development report](../docs/DEVELOPMENT_REPORT.md) compares two checkouts
on the same v2 runtime. The [earlier validation](../docs/UNLIMITED_OCR_2_VALIDATION.md)
records the model transition and its outstanding quality targets.

```bash
# Real CUDA runtime must already be running.
PYTHONPATH=backend backend/.venv/bin/python scripts/benchmark_unlimited2.py \
  --pdf benchmark_docs/unlimited2/en-mixed.pdf --out /tmp/uocr2-benchmark
# Generate additional equivalent synthetic inputs:
backend/.venv/bin/python scripts/make_unlimited2_eval.py --out /tmp/uocr2-inputs
```

The benchmark warms up once and records three runs with input/raster hashes, first text,
OCR duration, page throughput, GPU memory and artifact counts. Use the same GPU, input,
DPI, precision and concurrency for comparisons. Run the same benchmark separately
in each checkout and give the two result directories to `score_unlimited2.py`.
`scripts/replay_unlimited2.py` tests postprocessing and exports using recorded OCR
and mock translation. It makes no model requests.

The generic HTTP harness `scripts/benchmark_ocr_engines.py` remains available for
comparing running backend deployments. Mock/FakeEngine results are not real OCR evidence.
