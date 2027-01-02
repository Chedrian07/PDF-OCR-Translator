# Changelog

## Unreleased

Upgrading from 0.1.0? Follow [0.1.0에서 업그레이드](README.md#010에서-업그레이드) in the README (written in Korean): stop every old service, back up the job volume, check `.env`, then start the new one.

### Breaking changes

- External document transfers are allowed by default. Upgrading also enables transfers for existing documents that kept the previous default, including those in the trash. Explicit blocks are preserved. Clear the upload checkbox or send `external_allowed=false` to block transfers from the moment a document is registered.
- DELETE now moves a job to shared trash for 30 days. Active library documents are exempt from `JOB_TTL_DAYS`. Back up all of `jobs/`, including `.library/` and `.library-initialized`, before upgrading.
- The backend requires an exclusive directory lock and SQLite FTS5. Automatic OCR sidecar calls only support local and bundled Compose endpoints. Translation redirects are rejected.

- The only OCR model is `baidu/Unlimited-OCR-2` at a pinned revision, on CPU, Metal, MLX and CUDA. The first start downloads it into the new volume `hf-cache-v2`. The old volumes `hf-cache`, `ovis-hf-cache`, `paddle-hf-cache` and `paddle-x-cache` are no longer used and stay on disk until you remove them by hand.
- The textlayer, OvisOCR2 and PaddleOCR-VL engines are gone, with the Compose services `ocr-ovis`, `ovisocr2`, `ocr-paddle` and `paddleocr-vl`, their profiles and the ports 8002 and 8003. Starting the new services does not stop the old containers, so stop everything from the old checkout first, without `-v`.
- CUDA runs through SGLang: `ocr-cuda` is now only the web backend and the model runs in the service `unlimited-ocr2`, which has its own image. The first build and start take much longer than before.
- Under Docker, Compose passes only `OCR_ENGINE`, `MODEL_ID` and `MODEL_REVISION` of the old model settings to the containers, and these three stop the start unless they are empty or name `unlimited2`, `baidu/Unlimited-OCR-2` and the pinned revision. `OCR_ENGINE=unlimited`, `textlayer`, `ovisocr2` and `paddleocr_vl` are all rejected.
- Native runs (`make dev`) also stop on `OCR_FAST_DECODE`, `OCR_DECODE_BLOCK`, `OCR_CUDA_GRAPHS`, `OCR_MOE_FUSED`, `OCR_MOE_FAST`, `OCR_SDPA`, `OCR_NGRAM_HOST`, `OCR_LANGUAGES`, `NATIVE_TEXT_THRESHOLD`, `OCR_REMOTE_PAGE_CONCURRENCY`, `OCR_SIDECAR_RETRIES` and any `OVIS_*` or `PADDLEOCR_*` key. Containers never receive these keys.
- A second backend on the same data directory refuses to start. A 0.1.0 backend does not know this lock: one that is still running is not refused, and the new server records its running job as interrupted.
- Requests that change something (upload, translate, retry, cancel, delete, Q&A) are refused with 403 when another website sends them through the user's browser. Behind a plain-HTTP reverse proxy that changes `Host` or drops its port, pass the original value (`proxy_set_header Host $http_host;`) or set `TRUSTED_ORIGINS`.
- Upload limits are on by default: 60 uploads per minute per client (429), 100 waiting jobs (503) and at least 1024 MB of free disk space (507). Change them with `UPLOAD_RATE_LIMIT_PER_MIN`, `MAX_QUEUED_JOBS` and `MIN_FREE_DISK_MB`; 0 switches a limit off.
- Uploads with pages over the complexity limits are rejected with 400, and more than 4 uploads being checked at once get 503 with `Retry-After`.
- Local runs default to `OCR_DEVICE=auto`: MLX on Apple Silicon, otherwise CUDA if torch sees a GPU, torch MPS or CPU. Set `OCR_DEVICE=cpu` for the old behaviour. Compose services keep their pinned devices.
- Local runs read `.env` only from the working directory or the repository root; a `.env` in the directory above the repository is no longer read. Values are parsed like Compose (an unquoted value ends at ` #`, which starts a comment).
- Out-of-range numeric settings fail at startup instead of being clamped. Translation settings are the exception: `TRANSLATE_CONCURRENCY` and `TRANSLATE_GLOBAL_CONCURRENCY` are still clamped to 1–8, `TRANSLATE_TIMEOUT_S` to at least 5 seconds and `TRANSLATE_MAX_RETRIES` to at least 0, and a `TRANSLATE_MAX_RESPONSE_MB` outside 1–1024 only makes translation unavailable (503). `OCR_SIDECAR_MAX_RESPONSE_MB` and `OCR_SIDECAR_MODEL_WAIT_S` are raised to their minimum.
- Rename `REASONING_EFFORT` in `.env` to `TRANSLATE_REASONING` (translation) or `LLM_REASONING_EFFORT` (Q&A); the old key was never read.
- Translation streams by default in chat mode; set `TRANSLATE_STREAM=0` for gateways that cannot stream.
- With `TRANSLATE_API_MODE=auto`, local servers are asked for streaming chat completions first; public hosts keep the previous order. Cached translations stay valid.
- A translation job fails when a whole wave of units times out with no success; for slow non-streaming endpoints raise `TRANSLATE_TIMEOUT_S` or lower `TRANSLATE_CONCURRENCY`.
- Jobs translated with `TRANSLATE_EXTRA_BODY`, or with `TRANSLATE_REASONING` behind `*.api.openai.com` or `*.localhost`, `*.lan`, `*.home.arpa` and `*.internal` hosts, re-translate once. An internal gateway that forwards to OpenAI must set `TRANSLATE_REASONING_STYLE` explicitly.
- Export failures return 409 instead of 500.
- Layouts with only image blocks (jobs of older engines) count as no layout: coordinate routes return 404 and `/pdf` returns 409.
- A browser that used 0.1.0 may still show its cached page after the upgrade. One normal reload loads the new one: scripts and styles now come from `/assets`, which 0.1.0 never served.
- After upgrading, every cached export PDF and `archive.zip` is rebuilt once, and layout fonts are re-measured once.
- `PDF_EXPORT_MAX_CONCURRENT=1` disables export prewarming. Behind a proxy that is not on loopback, set `TRUSTED_PROXY_IPS`.
- `POST /render-preview` accepts at most 96 KiB per request (before: 256 KiB).
- The automatic API pages `/docs` and `/redoc` are turned off: they load scripts from a CDN that the Content Security Policy blocks, so they only showed a blank page. The schema stays at `/openapi.json`.
- The per-job `MAX_LENGTH` budget warning is replaced by a single INFO note at startup.

Performance figures below were measured on an Apple M4 Max on a quiet machine on 2026-10-02, with nothing else running but the desktop (see `docs/OCR_BENCHMARK.md`). They describe the previous model, `baidu/Unlimited-OCR`, unless an entry names Unlimited-OCR-2; those were measured on 2026-12-25 (the current MLX figures are in `docs/UNLIMITED_OCR_2.md`).

### Research library and reader

- Added a resizable PDF, text and assistant workspace, shared reading positions, folders, tags and full-text search.
- Added versioned evidence, scoped questions, summaries, glossary generation, image analysis, notes, quiz attempts, citation previews and scholarly lookups under `/api/research/v1`.
- Added explicit model capability settings, cancellable analysis, event replay and checkpoint reuse.
- Added optional OpenRouter support with a dedicated QA key, a fixed endpoint and a single configured model.
- Improved automatic source selection with bilingual terms and exact number and formula matches. Long analyses preserve equations, repeat table headers and keep citations within each supplied segment.
- Added chart readings, claim-level checks, follow-up drafts and explicit second-model comparisons that preserve the original answer and crop.
- Added shared quiz history, links to individual library search results and an option to disable automatic scholarly lookups. Reader navigation preserves the original position while inspecting evidence.

### Apple Silicon / MLX

- The MLX engine runs `baidu/Unlimited-OCR-2` with a decoder written for its sparse attention. On an M4 Max a 25-page paper takes 127 s (5.1 s per page) and the process peaks at 9.7 GB. The first port of this model needed 375 s and 45 GB.
- Page-by-page OCR works again on MLX. It sent the prompt of the previous model, so Unlimited-OCR-2 repeated itself and most pages failed, including the recovery of failed chunks.
- Pages that share a header or a table layout with earlier pages no longer lose text on MLX, torch MPS and CPU: the repetition filter starts over on every page.
- A page that reaches `MAX_PAGE_OUTPUT_TOKENS` on MLX stops there, and the finished pages before it are kept.
- When `OCR_DEVICE=auto` cannot use MLX on Apple Silicon, or the MLX warm-up fails, the server logs the reason as a warning and `/api/health` reports the problem in `config_warnings`. `make setup` keeps MLX installed.
- New in-process MLX OCR engine for Apple Silicon (`OCR_DEVICE=mlx`), the default on Macs through `OCR_DEVICE=auto`. It ports the Unlimited-OCR model code from mlx-vlm 0.7.4 without depending on mlx-vlm or torch, and reads the same pinned weights. About 3.8 s per page on 8-page chunks (a whole 25-page job takes 96 s, 3.85 s per page), versus 34 s per page on the previous torch MPS default, with the same text-layer recall.
- Optional 8-bit decoder quantization with `OCR_MLX_QUANT_BITS=8` (about 2.6 s per page, same recall).
- `make setup-mlx` installs the MLX engine, the torch MPS fallback and the C++ module together; `make setup-metal` now does the same, and `make dev-metal` runs the torch MPS fallback.
- Faster, leaner torch MPS fallback for the previous model: fused MoE decode, host-side ring slots and a fixed-size n-gram window took an 8-page chunk from 34 to 9.1 s per page. These patches are not in the Unlimited-OCR-2 code, where one page takes 78 s on torch MPS. Objective-C autorelease pools still stop memory from growing over long sessions.
- MLX does not yet re-read a looping page in regions.
- The device badge shows MLX with the chip name.

### OCR pipeline

- Markdown output, the HTML view and the ZIP now have real headings (at the level the model reports) and a blank line between paragraphs. This applies to new conversions; older jobs keep their old `result.md`.
- Document text that looks like a special token, such as `<|im_start|>` or `<|endoftext|>`, no longer disappears from the Markdown, the layout and the reader. Block names and coordinates no longer leak into the text when the model splits a page further.
- Loading the pinned model no longer contacts huggingface.co when the snapshot is already in the cache, so offline and air-gapped hosts start without network timeouts.
- A chunk that stops at `MAX_LENGTH` or in a repetition loop keeps the pages finished before the stop, checked against the PDF text layer where there is one, and reads only the rest again. A scanned chunk stopped by a loop has nothing to check against and is read again from its first page.
- A failed chunk is read again page by page. A page that loops is also read in regions on CPU, Metal and CUDA (up to 4 minutes per page on CUDA, 15 minutes on CPU and Metal); lines that stay unreadable are inserted as the original image, with a warning or a note. A page that still fails stays marked as failed and is no longer filled from the PDF text layer.
- A region that comes back empty is read once more and otherwise inserted as the original image with a warning, instead of being dropped silently. Text without a block header is kept, and a printed `<BLOCK>` or an endless block header is no longer reported as a lost model server.
- A restart of the CUDA model service during a job no longer turns the remaining pages into placeholders. The job waits and resends the interrupted request. It ends with an error, keeping the finished pages, if the service does not return within `OCR_SIDECAR_MODEL_WAIT_S` or goes down on three pages in a row.
- Jobs uploaded during the first model start stay queued until the model is ready, and jobs queued behind an unavailable service share one wait limit. Errors from the model service (out of memory, rejected request) now appear in the log and in the job.
- A full or unwritable disk ends the conversion with a clear message and keeps the finished pages instead of turning the remaining pages into failures.
- Pages whose text was shifted to a neighbouring page are moved back after a check against the source, and only the skipped page is read again.
- Scanned pages that came back empty or with many text lines missing are read once more, and a warning names the pages that stay incomplete. An invisible OCR layer of poor quality no longer causes needless rereads or false warnings, and one notice names the image-only pages that could not be compared.
- The fidelity check compares letters and digits only and retries lost pages first; after three rereads that brought nothing it reads only completely lost pages again. Pages it skipped are listed with their numbers and scores.
- Merging realigns skipped or split model pages to the right physical page and isolates a page whose layout cannot be parsed.
- Figures after a malformed image box or a padded image label point at the right crop file.
- A debugging overlay image that cannot be written no longer discards the recognised text.
- Cancelling during page-by-page recovery or a fidelity retry stops cleanly.
- Job messages are split into `warnings` (real quality loss) and `notices` (informational). The viewer reports a degraded result only for warnings. Jobs record `started_at` and `finished_at`.
- Queued jobs survive a restart in their original queue order, and each job keeps the page separator it was built with.

### Translation

- A finished translation can be run again: only the paragraphs that kept the source text (`retry_failed`), or the whole document after a cost confirmation (`force`). The earlier translation stays readable while it runs and after a failure or cancel. `retry_failed` answers 409 when the translation settings have changed since that translation.
- A provider rate limit (429) no longer fails a translation: the requests of the job pause together and resume, `Retry-After` is followed up to 3 minutes, and the job gives up only after about 3 minutes without an accepted request. An exhausted quota or a longer wait ends it at once with a message. A single text that alone keeps getting 429 keeps its source text.
- Every temporary 5xx answer is retried, including 520 to 529, and so are provider error events in the middle of a stream.
- Chat requests stream by default (`TRANSLATE_STREAM`). Cancelling closes the connection, also while the server has not answered yet, and `TRANSLATE_TIMEOUT_S` bounds the gap between tokens. Runaway output is cut off early.
- `TRANSLATE_REASONING=off` works on local servers (`TRANSLATE_REASONING_STYLE=auto` sends `chat_template_kwargs` to loopback and private hosts). New settings `TRANSLATE_EXTRA_BODY` and `TRANSLATE_MAX_RESPONSE_MB`.
- `TRANSLATE_API_MODE=auto` asks local servers for Chat Completions first, so oMLX and LM Studio stream and runaway output is cut early. If chat fails, the Responses API is tried once, so a local gateway that only works there keeps working; a single paragraph that chat refuses is also tried there. Fields that only the Responses API understands (such as `reasoning` in `TRANSLATE_EXTRA_BODY`) need `TRANSLATE_API_MODE=responses` on local servers. Public hosts are unchanged.
- Local servers get thinking turned off by default when `TRANSLATE_REASONING` is empty. A server that refuses the field, or answers with nothing because of it, gets the request again without it, and existing translation caches stay valid.
- With `TRANSLATE_REASONING=off` set explicitly, a server that keeps thinking anyway is reported as a warning on the page and in `report.json`. The translation goes on; it only takes more time and tokens.
- Errors that arrive as HTTP 200 with an error body (oMLX) are retried or limited to one unit like other server errors, instead of failing the whole job.
- Truncated, empty and timed-out answers are never used or cached; the unit stays in the original language with a recorded reason. Stricter output checks catch repetition loops, dropped numbers, canned answers repeated across units and the source copied into Korean filler text, and old cache entries are checked again.
- Changed numbers are detected: a table with changed numbers is retried and finally kept in the source language, and prose gets a warning with the pages.
- A model that cannot write Korean stops the run early with an error that names it, and an earlier translation stays available.
- A translation endpoint that stops responding fails the job instead of finishing hours later with English text.
- Markdown and layout translations are matched per unit, so partly covered paragraphs no longer keep English lines, with far fewer model calls. When a Markdown paragraph fails, the layout translation fills the lines it covers.
- Lists and quotes whose wrapped lines were joined keep their translation; long ones are retried in parts. A paragraph after a list stays a separate paragraph.
- Dates or numbers that open a list item or quote, comparison signs (`p>0.05`), punctuation after a URL, DOI or e-mail address, and documents with lone carriage returns are no longer damaged.
- Leftovers of small local models (dollar signs around formulas or numbers, a formula typed twice, stray `>` or `"`, invented heading marks) are cleaned, also from cached translations.
- Retrying a translation no longer stops with a model error when usable translations are already cached, and documents with only references or addresses no longer end with that error.
- Body text below a References or Acknowledgments heading is translated; bibliographies keep their source text.
- One paragraph that times out no longer fails the whole translation at `TRANSLATE_CONCURRENCY` 1 or 2, and "translate missing parts again" sends only those parts, also after a failed glossary request.
- Responses API requests send `store: false`, and the response size cap is enforced while reading.
- Connection errors no longer show the base URL or its query string, `TRANSLATE_EXTRA_BODY` values are no longer written to `state.json`, and a key echoed by the provider is replaced with `<redacted>`.
- The warnings of the last translation appear under the result, `report.json` records requests, retries and tokens, and the "참고문헌 규칙 불일치" warning only appears when there is a real difference.
- README guide for local MLX translation servers (oMLX, LM Studio, mlx_lm.server) with a sample `.env`.

### Page Q&A

- New `local-openai` provider for loopback OpenAI-compatible servers (`LLM_LOCAL_OPENAI_BASE_URL`, `LLM_LOCAL_OPENAI_MODEL`, `LLM_LOCAL_OPENAI_MODELS`, `LLM_LOCAL_OPENAI_API_KEY`).
- Answers are shown with their Markdown and math rendered (the API adds `answer_html`), and `local-openai` answers cut off at the token limit are reported as errors.
- The question tab starts on a provider that is actually available, Thinking starts off for local providers, and a local provider that is briefly unreachable is never swapped for a remote one.
- Questions and answers stay with their document for the browser session (nothing is stored on the server), and each answer can be copied or saved as a note.

### PDF export

- Preserve the approximation sign `≈` in translated PDFs. If the selected font lacks it, the renderer uses searchable `~=` when both characters are available.

- Text on coloured page backgrounds, in callouts, in bordered boxes and in dark table headers, and on gradients or hatching drawn in many pieces, is translated in place and keeps the colour and transparency of the source text; black or white is used where that colour would be unreadable.
- On scanned and image pages, translations are drawn over a cover in the page's background colour instead of over the original pixels. Text blocks are sized from the original, and scans stored as hundreds of image strips are handled like other scans.
- Ruled tables are translated cell by cell, also in scans tilted up to about 3 degrees; rules and unchanged cells stay intact, and each translation stays inside its own ruled cell. Faint hairlines on scans stay intact. Straight and slightly tilted scans, tables with section rows or merged cells, tight row pitches and labels beside form fields are covered, and very large or dense tables no longer block an export. A table whose layout cannot be trusted or whose text cannot be covered without touching a neighbouring figure is kept, with a warning.
- Translations no longer overlap filled form fields: field values stay as they are, the labels next to them are translated, and the fields remain usable. Lines that cannot be split between their fields or check boxes keep the source text.
- Text drawn as outlines and pages with a `UserUnit` scale are kept in the source language and reported, and the report names characters that the font cannot draw.
- Redaction removes a band per text line, so neighbouring lines survive; rotated pages, bullets, emphasis, formulas, large brackets and symbols such as ⟨ ⟩ come out correctly, and no stray formula bars remain.
- Links over translated text are kept, and list items left untranslated keep their original typesetting.
- The translated PDF no longer carries the upload's active content: automatic actions, document JavaScript, XFA forms, attachments (including associated files), and links that run scripts, launch programs, submit forms or open other files are removed. Internal links, web links and the outline stay.
- The side-by-side PDF shows the annotations and form values of the source on both halves, keeps web links, internal links and bookmarks, and places cropped rotated pages correctly. Content on layers that are switched off or print-only in the source is not shown.
- Translated PDFs of documents with thousands of links are built much faster (20,000 links: from 59 to 8 seconds) and are up to 15 % smaller. They use object streams, so they are PDF 1.5 or later.
- An export that runs out of memory says so and names `PDF_WORKER_MEM_LIMIT_MB` instead of reporting a damaged PDF, and large merged documents need less memory.
- `GET /api/jobs/{id}/pdf/report` returns the build report, and the UI lists the reasons for preserved blocks and per-page warnings.
- Builds run in separate worker processes without slowing OCR, and are faster. With the Noto fonts of the image, each PDF takes about six seconds less to build. Export failures return a reason instead of 500, prebuilds that find no free slot wait their turn, and the PDFs of replaced translations are deleted.
- Paragraphs that run over a page break and captions below tables are translated in the PDF. Unlimited-OCR-2 gives them their own block types, which the export did not know. Blocks of any other unknown type are now named in the report.
- `PDF_EXPORT_FORMAT_VERSION` is now 20 (cached translated PDFs are rebuilt once) and `ENRICH_VERSION` 6.

### API and UI

- Failed or canceled conversions can be retried and continue after the last finished part; finished conversions with unreadable pages can read just those pages again (`POST /api/jobs/{id}/retry`; job JSON adds `failed_pages` and `retryable`). Existing translations are withdrawn when re-read pages change the source text. Jobs stopped before this release start again from page 1, and jobs finished before it have no record of failed pages.
- While unreadable pages are read again, the finished result stays available (reader, downloads, Q&A), other tabs follow, and the new pages appear at once when they are ready.
- Failed and canceled jobs show the pages converted so far in the Markdown tab and offer them as partial downloads.
- The history shows dates, loads older jobs with "더 보기" and can be searched by file name (`GET /api/jobs` adds `limit`, `before`, `q`, `has_more` and `total`).
- Uploading several files waits and retries when the server is busy, and stops with the server's explanation when storage is low. Uploads and downloads time out only when they stall, and a slow first PDF build is waited for.
- The header warns about low storage, unreadable jobs, model load failures and a stopped worker. `/api/health` adds `storage`, `quarantined_jobs`, `skipped_jobs`, `config_warnings`, worker progress and PDF worker counters.
- Files left by a killed server are cleaned up at the next start, a confirmed delete is finished, and a full disk during a ZIP download gives a clear 507 instead of a 500.
- The outline follows the heading levels of the document, long file names no longer widen the page on phones, page links in warnings stay on their page, and the keyboard focus is kept after stop, retry and questions.
- A reader search ("본문에서 찾기") finds text in the whole document in the current language, except formulas.
- Highlights, citations and answers are saved per job in the browser, with Markdown export (titled "— 메모"). Up to 200 notes per document and no limit on the number of documents; every removal is announced, and tabs stay in sync.
- On screens 900 px wide or narrower, an opened job scrolls into view and "목록으로" returns to the list. Text selected with touch handles or the keyboard can be highlighted and cited.
- A "주의 N건" chip (or "참고 N건") lists job warnings and notices with page links, and the job list shows a warning badge.
- Cancelling a queued job takes effect immediately, deleting a job closes it in open tabs, and a failed delete shows the server's reason. Holding Enter no longer starts and cancels a translation repeatedly.
- The live preview keeps document text such as `<|im_start|>` and draws large or broken tables quickly; table blocks in the reader are drawn as tables.
- A 503 with `Retry-After` consistently means "retry later", the live preview backs off on 429, and event streams fall back to polling when the first connection fails.
- Layout fonts are re-measured in the background, and reader routes no longer stall behind PDF builds.
- Oversized KaTeX formulas are shown as TeX source so that a hostile PDF cannot freeze the page, and Safari 16.0 to 16.3 no longer shows a blank page.
- `HEAD` works on download and page routes, unsupported methods get 405 with `Allow`, and unknown API paths get a JSON 404.
- The full-screen viewer makes everything outside it inert, and health badges are no longer re-read by screen readers on every poll.
- The upload panel lists the server's `config_warnings` (ignored `.env` keys, a Mac that fell back from MLX to torch, a failed MLX warm-up) under a collapsed '서버 안내' heading. Until now they were only in the log and `/api/health`.

### Security and operations

- PyMuPDF work runs in isolated worker processes with time limits per page and per build (`PDF_PAGE_TIMEOUT_S`, `PDF_EXPORT_BUILD_TIMEOUT_S`, optional `PDF_WORKER_MEM_LIMIT_MB`). Workers drop credential-like environment variables and use private scratch directories.
- An upload complexity check rejects compression and nested-XObject bombs before queuing (`PDF_MAX_PAGE_CONTENT_MB`, `PDF_MAX_PAGE_XOBJECT_CALLS`).
- `X-Content-Type-Options: nosniff` on every response and a Content Security Policy on all HTML responses, including `frame-ancestors 'none'`; downloaded HTML carries its own offline-only policy, and external images are never loaded automatically. KaTeX 0.18.10 with size and expansion limits.
- HTML downloads keep the page images of long scans by shrinking large pages to JPEG; anything that still has to be left out is named at the top of the file and marked with `X-Html-Fallback: 1`. Many simultaneous export requests no longer stop the site from answering.
- Translation requests to local servers no longer go through `HTTP_PROXY`, `HTTPS_PROXY` or `ALL_PROXY`, so document text and the API key do not reach a proxy. `REQUESTS_CA_BUNDLE` still applies.
- `TRUSTED_PROXY_IPS` limits which peers may set `X-Forwarded-For`, proxy hops are counted correctly, rate limits are checked atomically, and live-preview renders and event-stream subscribers are capped.
- The Docker image and `make dev` start uvicorn with `--no-proxy-headers`: only `TRUSTED_PROXY_HOPS` and `TRUSTED_PROXY_IPS` decide whether `X-Forwarded-For` is trusted. If a proxy runs on the same host as a `make dev` server, set `TRUSTED_PROXY_HOPS=1`.
- A wildcard in `TRUSTED_ORIGINS` stops the start with a clear message, a refused cross-site upload always gets its explanation, and Q&A errors no longer repeat the configured API key.
- Stopping or reloading the server no longer cancels jobs in the user's name: waiting jobs stay queued and run after the restart, and running jobs and translations are recorded as interrupted by the restart. `docker stop` during OCR exits with code 0, and canceling a translation or shutting down no longer waits for a model server that has not answered.
- Deleting a job and the automatic cleanup (`JOB_TTL_DAYS`) work on a completely full disk.
- A temporary read or permission error at startup no longer moves healthy documents to `jobs/.recovery`; they are skipped for that start. Only jobs with missing or invalid metadata are moved there.
- New `make backup` and `make restore` for the job volume: they work with any Compose project name, verify the archive and never overwrite existing jobs without confirmation.
- `ocr-cuda` now runs with a read-only root file system and a `/tmp` tmpfs like `ocr-cpu`; all services drop all capabilities and the web backends have a process limit. The optional Ollama overlay keeps the upstream image's root user and default capabilities.
- `unlimited-ocr2` has a health check, so `docker compose ps` shows when the model is ready. New settings: `OCR_WEB_IMAGE`, `OCR_CUDA_WEB_IMAGE`, `OCR_SGLANG_IMAGE`, `OCR_SGLANG_MEM_LIMIT` and `OCR_SGLANG_PIDS_LIMIT` (default: no limit). `HF_HUB_OFFLINE` from `.env` now reaches the web and model containers.
- Unknown keys in a `.env` the app reads itself are reported by name in the log and in `config_warnings`; `.env.example` labels the keys Docker ignores and states that Docker listens on all interfaces by default.
- When a PDF worker cannot start at all (for example `PDF_WORKER_MEM_LIMIT_MB` under emulation), uploads fail with a 500 that names the server configuration instead of calling every PDF corrupt.
- Dependency upgrades: PyMuPDF 1.28.2 (MuPDF CVE-2026-3308), Pillow 13.0.0, urllib3 2.8.0, anyio 4.14.2, FastAPI 0.168.4, Starlette 1.11.2, httpx 0.29.0, python-multipart 0.0.37, NumPy 2.5.5, and markdown-it-py 4.4.0 with mdit-py-plugins 0.8.0, which fix inputs that could stall Markdown rendering. The images build with uv 0.14.0. The SGLang service installs from a hash-checked lock.
- The optional Ollama overlay moves from 0.35.0 to 0.40.26. Ollama converts models downloaded by an older version on first use and keeps the originals as a backup, so the `ollama_models` volume temporarily needs about twice the space.
- The Docker build context excludes `backend/data` and `.env`, key and log files at any depth, and test-only front-end files are no longer served.
- CI audits dependencies, runs the backend tests in parallel, tests the MLX engine on Linux, replays recorded model output through the whole pipeline against a committed baseline (`make replay`), and builds and smoke-tests the CPU image on amd64 and arm64. A weekly workflow builds and scans the SGLang image. Releases wait for CI, gate images on `trivy` and attach offline image tarballs with `SHA256SUMS`.
- New `make test-mps`, `make test-mlx-real` and `make audit` targets.

## 0.1.0 - 2026-09-30

First release of the self-hosted PDF OCR and translation reader.

- Convert PDFs to Markdown with Unlimited-OCR, OvisOCR2, PaddleOCR-VL, or the model-free textlayer engine.
- Read original pages alongside Korean translations, with linked blocks, outlines, and page Q&A.
- Export Markdown, ZIP, HTML, and original/translated comparison PDFs.
- Keep translation requests and progress subscriptions attached to the current document, including rapid document switches.
- Publish a fresh translation state before accepting a rerun and recover cleanly when a worker cannot start.
- Report invalid numeric translation settings as configuration errors.
- Preserve download filenames when the user changes documents during a PDF transfer.
- Close progress streams for jobs canceled while still queued.
- Reserve actual Noto CJK glyph bounds to prevent collisions and keep roomy table headers inside their cells.
- Reject text that cannot fit even at the smallest supported size before expensive native word wrapping, while preserving the original block.
- Identify the release version in the API schema.
- Build and smoke-test CPU Docker images for Linux amd64 and arm64 before publishing to GHCR. Publishing requires successful CI on the exact release commit.

GPU engines remain available through the source Compose profiles; the published container image uses CPU dependencies. Browser and translation E2E checks use local mock LLM providers. Real GPU model inference and external translation providers require deployment-specific validation.
