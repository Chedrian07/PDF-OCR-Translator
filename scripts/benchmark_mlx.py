#!/usr/bin/env python3
"""Apple Silicon in-process MLX 엔진 벤치마크 — 디코더·mlx 버전을 바꾸기 전과 뒤에 한 번씩 돌린다.

사용 (backend/에서 — 앞단이 make dev와 같은 HF 캐시를 찾아 준다, make test-mlx-real과 같은 방식):
    .venv/bin/python ../scripts/require_hf_snapshot.py -- \\
        .venv/bin/python ../scripts/benchmark_mlx.py --json before.json
    … 코드 변경 …
        .venv/bin/python ../scripts/benchmark_mlx.py --json after.json --compare before.json

- 앱과 같은 경로를 잰다: render_pdf_pages로 그린 페이지를 UnlimitedMLXEngine.run_multi(--single이면
  run_single)에 PAGES_PER_CHUNK씩 넣는다 — 어댑터의 프롬프트·스트리밍·저장까지 포함한다. 설정은
  코드 기본값이다(.env를 읽지 않는다). 가중치는 로컬 HF 캐시에서만 읽는다.
- 다른 체크아웃은 PYTHONPATH=<그 트리>/backend로 고른다(잰 커밋을 JSON에 남긴다).
- TTFT = 생성 시작(비전 인코딩·프리필) → 첫 토큰. ms/token = 이웃한 토큰 사이 시간의 중앙값,
  천 토큰별 값은 평균이다(중간의 멈춤이 드러난다).
- 메모리: mlx_peak는 살아 있는 배열만 센다. 돌려주지 않은 버퍼는 pool, 프로세스 전체는
  footprint(활성 상태 보기의 '메모리')에만 보인다 — 피크 10 GB인 디코더가 실제로는 43 GB를 썼다.
  풀은 첫 토큰 전(비전·프리필이 잠깐 쓰는 버퍼)과 디코드 중(토큰마다 쌓이면 결함)을 나눠 적는다.
- CPU 스레드 하나가 토큰마다 다음 계산을 띄우므로 다른 작업이 도는 머신에서는 느리게 나온다. 그런
  값은 비교하지 않는다(실행마다 load average를 남긴다). 속도 요약은 가장 빠른 실행, 메모리 요약은 가장 큰 실행이다.

종료코드: 0 = 끝까지 측정, 1 = 실행 실패·상한 초과, 2 = 측정을 시작하지 못함(mlx·가중치·입력 없음).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
if importlib.util.find_spec("app") is None:
    sys.path.insert(0, str(ROOT / "backend"))

EXIT_FAILED, EXIT_NOT_STARTED = 1, 2
# (JSON 키, 표시 이름, 표시 형식) — 요약과 --compare가 같은 목록을 쓴다. 모두 작을수록 좋다.
METRICS = (
    ("load_s", "로드 (s)", ".2f"),
    ("warmup_s", "워밍업 (s)", ".2f"),
    ("ttft_s", "TTFT (s)", ".3f"),
    ("ms_per_token", "ms/token 중앙값", ".3f"),
    ("seconds_per_page", "s/쪽", ".2f"),
    ("mlx_peak_gb", "MLX 피크 (GB)", ".2f"),
    ("pool_prefill_gb", "풀 최대, 프리필 (GB)", ".2f"),
    ("pool_gb", "풀 최대, 디코드 (GB)", ".2f"),
    ("footprint_gb", "footprint 최대 (GB)", ".2f"),
)
# 이 값이 다르면 다른 작업이라 비율을 내지 않는다
WORKLOAD = ("pdf_sha256", "pages", "mode", "pages_per_chunk", "dpi")


def phys_footprint_gb() -> float:
    """이 프로세스의 phys_footprint(GB, 10⁹) — proc_pid_rusage의 rusage_info_v4 (macOS 전용)."""
    info = (ctypes.c_uint64 * 64)()  # 앞 16바이트는 uuid, 그 뒤 8번째 필드가 ri_phys_footprint
    if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)):
        raise OSError("proc_pid_rusage 실패")
    return info[9] / 1e9


class MemorySampler:
    """MLX 버퍼 풀·프로세스 footprint(GB)의 표본. with 블록 동안 50 ms마다 재고, sample()로 직접 잴 수도 있다."""

    def __init__(self, interval: float = 0.05) -> None:
        self.samples: list[tuple[float, float, float]] = []  # (perf_counter, 풀, footprint)
        self._interval = interval
        self._stop = threading.Event()
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def sample(self) -> None:
        import mlx.core as mx

        self.samples.append((time.perf_counter(), mx.get_cache_memory() / 1e9, phys_footprint_gb()))

    def _run(self) -> None:
        try:
            while not self._stop.wait(self._interval):
                self.sample()
        except Exception as exc:  # noqa: BLE001 — 스레드에서 사라지지 않게 with 블록 끝에서 올린다
            self._error = exc

    def __enter__(self) -> MemorySampler:
        self.sample()
        self._thread.start()
        return self

    def __exit__(self, kind, *exc) -> None:
        self._stop.set()
        self._thread.join()
        if self._error is not None and kind is None:
            raise RuntimeError("메모리 표본을 끝까지 재지 못했다") from self._error


def clock_tokens(inference) -> list[tuple[float, list[float], object]]:
    """vendor generate를 감싸 호출마다 (시작 시각, 토큰 시각들, GenerationResult)를 모은다."""
    calls: list[tuple[float, list[float], object]] = []
    generate = inference.generate

    def timed(*args, on_token=None, **kwargs):
        stamps: list[float] = []

        def tap(token: int) -> None:
            stamps.append(time.perf_counter())
            if on_token is not None:
                on_token(token)

        start = time.perf_counter()
        result = generate(*args, on_token=tap, **kwargs)
        calls.append((start, stamps, result))
        return result

    inference.generate = timed
    return calls


def parse_pages(text: str) -> list[int]:
    """'1-8,10' → [1, …, 8, 10]"""
    pages: list[int] = []
    for part in text.split(","):
        m = re.fullmatch(r"\s*(\d+)(?:\s*-\s*(\d+))?\s*", part)
        first, last = (int(m[1]), int(m[2] or m[1])) if m else (0, 0)
        if not 1 <= first <= last:
            raise argparse.ArgumentTypeError(f"쪽 범위가 아니다: {text!r} (예: 1-8,10)")
        pages.extend(range(first, last + 1))
    return sorted(set(pages))


def summarize_calls(calls, pages: int, seconds: float) -> dict:
    """한 실행의 토큰 시각 → TTFT·토큰당 시간. 청크가 여럿이면 TTFT는 가장 느린 청크의 값이다."""
    gaps = [[(b - a) * 1e3 for a, b in zip(stamps, stamps[1:])] for _, stamps, _ in calls]
    flat = [gap for chunk in gaps for gap in chunk]
    return {
        "seconds": round(seconds, 3),
        "seconds_per_page": round(seconds / pages, 3),
        "prompt_tokens": [result.prompt_length for _, _, result in calls],
        "generated_tokens": [len(result.token_ids) for _, _, result in calls],
        "finish": [result.finish_reason for _, _, result in calls],
        "ttft_s": round(max((stamps[0] - start for start, stamps, _ in calls if stamps), default=0.0), 3),
        "ms_per_token": round(statistics.median(flat), 3) if flat else None,
        "ms_per_1k": [
            [round(statistics.fmean(chunk[i:i + 1000]), 2) for i in range(0, len(chunk), 1000)]
            for chunk in gaps
        ],
        "output_sha256": hashlib.sha256(
            json.dumps([list(map(int, result.token_ids)) for _, _, result in calls]).encode()
        ).hexdigest(),
    }


def summarize_runs(runs: list[dict]) -> dict:
    """속도는 가장 빠른 실행, 메모리는 가장 큰 실행."""
    best = {k: min(r[k] for r in runs if r[k] is not None)
            for k in ("ttft_s", "ms_per_token", "seconds_per_page")
            if any(r[k] is not None for r in runs)}
    return best | {k: max(r[k] for r in runs) for k in ("mlx_peak_gb", "pool_prefill_gb", "pool_gb", "footprint_gb")}


def memory_peaks(samples, calls) -> dict:
    """실행 중 표본의 최댓값 — 풀은 디코드(첫 토큰 ~ 마지막 토큰) 안팎을 나눈다."""
    def decoding(at: float) -> bool:
        return any(stamps and stamps[0] <= at <= stamps[-1] for _, stamps, _ in calls)

    in_decode = [pool for at, pool, _ in samples if decoding(at)]
    if not in_decode:
        raise RuntimeError("디코드 중에 잰 메모리 표본이 없다")
    return {
        "pool_prefill_gb": round(max((pool for at, pool, _ in samples if not decoding(at)), default=0.0), 3),
        "pool_gb": round(max(in_decode), 3),
        "footprint_gb": round(max(footprint for _, _, footprint in samples), 3),
    }


def limit_errors(summary: dict, limits: dict[str, float | None]) -> list[str]:
    """상한을 넘은 항목 — 재지 못한 값도 통과가 아니다."""
    return [
        f"{key} {summary.get(key)} > 상한 {limit}"
        for key, limit in limits.items()
        if limit is not None and not (summary.get(key) is not None and summary[key] <= limit)
    ]


def comparison(old: dict, new: dict) -> list[str]:
    """이전 JSON 대비 비율 표 (같은 작업인지는 부르는 쪽이 먼저 본다)."""
    lines = [f"비교: {old.get('commit')} ({old.get('dtype')}) → {new['commit']} ({new['dtype']})"]
    lines += [f"  주의: {k}가 다르다 — {old.get(k)} → {new.get(k)}"
              for k in ("chip", "mlx", "macos") if old.get(k) != new.get(k)]
    for key, label, form in METRICS:
        a, b = old["summary"].get(key), new["summary"].get(key)
        ratio = f"{b / a:.2f}배" if a and b is not None else "-"
        shown = [format(v, form) if v is not None else "-" for v in (a, b)]
        lines.append(f"  {label:<20} {shown[0]:>9} → {shown[1]:>9}  {ratio}")
    drops = [
        f"{page}쪽 {a:.4f}→{b:.4f}"
        for page, a, b in zip(new["pages"], old["runs"][0]["containment"], new["runs"][0]["containment"])
        if a is not None and b is not None and b < a - 0.01
    ]
    lines.append("  텍스트 레이어 잔존율: " + ("하락 " + ", ".join(drops) if drops else "0.01 넘게 내린 쪽 없음"))
    return lines


def text_layer(pdf: Path, pages: list[int]) -> list[str]:
    """쪽마다 정규화한 텍스트 레이어. 판정하기에 짧은 쪽(스캔·표지)은 빈 문자열."""
    import pymupdf

    from app.pipeline.fidelity import MIN_TRUTH_CHARS, normalize

    with pymupdf.open(pdf) as doc:
        texts = [normalize(doc[page - 1].get_text()) for page in pages]
    return [text if len(text) >= MIN_TRUTH_CHARS else "" for text in texts]


def page_containment(truth: list[str], raw_pages: list[str]) -> list[float | None]:
    """쪽별 텍스트 레이어 잔존율(앱 충실도 게이트의 containment) — 빠진 쪽은 0, 정답이 없으면 None."""
    from app.pipeline.fidelity import containment, normalize

    texts = [normalize(re.sub(r"<\|ref\|>.*?<\|/det\|>", "\n", raw)) for raw in raw_pages]
    texts += [""] * (len(truth) - len(texts))
    return [round(containment(t, text), 4) if t else None for t, text in zip(truth, texts)]


def git_commit(tree: Path) -> str | None:
    """잰 트리의 커밋 — 엔진 코드에 커밋하지 않은 변경이 있으면 +dirty."""
    def git(*args: str) -> str:
        return subprocess.check_output(
            ("git", "--no-optional-locks", "-C", str(tree), *args), text=True, stderr=subprocess.DEVNULL).strip()

    try:
        return git("rev-parse", "--short=12", "HEAD") + ("+dirty" if git("status", "--porcelain", "--", "app") else "")
    except (OSError, subprocess.SubprocessError):
        return None


def measure(engine, calls, chunks: list[list[Path]], single: bool, out: Path, truth: list[str]) -> dict:
    """전 페이지를 한 번 처리한다. 엔진 예외(페이지 상한·잘림·반복)는 그대로 올린다."""
    import mlx.core as mx

    from app.engine.base import NullSink

    calls.clear()
    mx.reset_peak_memory()
    raw_pages: list[str] = []
    row = {"load_average": round(os.getloadavg()[0], 1)}
    with MemorySampler() as memory:
        start = time.perf_counter()
        for i, chunk in enumerate(chunks):
            target = out / f"chunk-{i}"
            if single:
                engine.run_single(chunk[0], target, NullSink(), threading.Event())
            else:
                engine.run_multi(chunk, target, NullSink(), threading.Event())
        seconds = time.perf_counter() - start
    for i in range(len(chunks)):
        raw_pages += json.loads((out / f"chunk-{i}/raw_pages.json").read_text(encoding="utf-8"))["pages"]
    pages = sum(map(len, chunks))
    row |= summarize_calls(calls, pages, seconds)
    row |= memory_peaks(memory.samples, calls)
    row |= {
        "mlx_peak_gb": round(mx.get_peak_memory() / 1e9, 3),
        "pages_out": len(raw_pages),
        "containment": page_containment(truth, raw_pages),
    }
    return row


def print_run(index: int, row: dict) -> None:
    print(f"[{index}] {row['seconds']:.2f} s = {row['seconds_per_page']:.2f} s/쪽 · 프롬프트 {sum(row['prompt_tokens'])} + "
          f"생성 {sum(row['generated_tokens'])}토큰 · TTFT {row['ttft_s']:.3f} s · {row['ms_per_token']} ms/token "
          f"(천 토큰별 {row['ms_per_1k']}) · MLX 피크 {row['mlx_peak_gb']:.2f} · 풀 {row['pool_prefill_gb']:.2f}/{row['pool_gb']:.2f} · "
          f"footprint {row['footprint_gb']:.2f} GB · load {row['load_average']}", flush=True)
    print(f"    종료 {row['finish']} · 텍스트 레이어 잔존율 {row['containment']}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Apple Silicon MLX 엔진의 속도·메모리를 잰다.")
    ap.add_argument("--pdf", type=Path, default=ROOT / "sample/2504.19874v1.pdf")
    ap.add_argument("--pages", type=parse_pages, default=parse_pages("1-8"), help="1부터, 예: 1-8,10")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--single", action="store_true", help="쪽마다 단독 추론(타일 모드) — 재처리 경로")
    ap.add_argument("--quant8", action="store_true", help="OCR_MLX_QUANT_BITS=8과 같은 8비트 디코더")
    ap.add_argument("--json", type=Path, help="결과 JSON을 쓸 파일")
    ap.add_argument("--compare", type=Path, help="이전에 --json으로 쓴 파일 — 비율을 찍는다")
    ap.add_argument("--max-ms-per-token", type=float, help="가장 빠른 실행의 중앙값 상한 (ms) — 칩마다 다르다, M4 Max bf16은 6")
    ap.add_argument("--max-ttft", type=float, help="가장 빠른 실행의 TTFT 상한 (s)")
    ap.add_argument("--max-pool-gb", type=float, help="디코드 중 MLX 버퍼 풀 상한 (GB) — 정상 0.4 이하, 권장 0.5. 토큰마다 버퍼가 "
                                                         "쌓이는 디코더는 풀 상한(있으면)이나 수십 GB까지 찬다")
    args = ap.parse_args(argv)
    if args.runs < 1:
        ap.error("--runs는 1 이상이다")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # huggingface_hub는 import 시점에 읽는다
    import app
    from app.config import Settings
    from app.engine.unlimited_mlx import UnlimitedMLXEngine, mlx_unavailable_reason

    def refuse(message: str) -> int:
        print(f"[benchmark_mlx] {message}", file=sys.stderr)
        return EXIT_NOT_STARTED

    if (why := mlx_unavailable_reason()) is not None:
        return refuse(f"MLX를 쓸 수 없어 재지 않는다: {why}")
    from require_hf_snapshot import find_snapshot

    model_id, revision, snapshot = find_snapshot()
    if snapshot is None:
        return refuse(f"{model_id}@{revision[:12]} 가중치가 HF 캐시에 없다 — "
                      "scripts/require_hf_snapshot.py를 앞에 두거나 HF_HUB_CACHE를 지정한다")
    if not args.pdf.is_file():
        return refuse(f"PDF가 없다: {args.pdf}")
    if args.json and not args.json.resolve().parent.is_dir():
        return refuse(f"--json을 쓸 폴더가 없다: {args.json.parent}")
    old = None
    if args.compare:
        try:
            old = json.loads(args.compare.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return refuse(f"--compare 파일을 읽지 못했다: {exc}")
        if not isinstance(old, dict) or "summary" not in old:
            return refuse(f"{args.compare}에 끝까지 잰 결과가 없다")

    settings = Settings(device="mlx", mlx_quant_bits=8 if args.quant8 else 0)
    engine = UnlimitedMLXEngine(settings)
    chunk_size = 1 if args.single else settings.pages_per_chunk
    report = {
        "schema": 1,
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": git_commit(Path(app.__file__).resolve().parents[1]),
        "model": model_id, "revision": revision, "dtype": engine.dtype_name,
        "chip": engine.gpu_name(), "macos": platform.mac_ver()[0],
        "mlx": importlib.metadata.version("mlx"),
        "pdf": args.pdf.name, "pdf_sha256": hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
        "pages": args.pages, "mode": "single" if args.single else "multi",
        "pages_per_chunk": chunk_size, "dpi": settings.render_dpi,
        "runs": [],
    }
    if old is not None:
        if changed := [k for k in WORKLOAD if old.get(k) != report[k]]:
            return refuse(f"{args.compare}와 작업이 달라 비교할 수 없다: {', '.join(changed)}")
    from app.pipeline import pdf_worker
    from app.pipeline.pdf import render_pdf_pages

    failed = False
    with tempfile.TemporaryDirectory(prefix="benchmark-mlx-") as tmp:
        try:
            images = render_pdf_pages(args.pdf, Path(tmp) / "pages", settings.render_dpi,
                                      settings.max_pages, only_pages=set(args.pages))
        except ValueError as exc:
            return refuse(f"PDF를 그리지 못했다: {exc}")
        finally:
            pdf_worker.shutdown_pools()
        by_page = {int(re.search(r"(\d+)$", path.stem)[1]): path for path in images}
        if missing := [page for page in args.pages if page not in by_page]:
            return refuse(f"PDF에 없는 쪽: {missing}")
        paths = [by_page[page] for page in args.pages]
        chunks = [paths[i:i + chunk_size] for i in range(0, len(paths), chunk_size)]
        truth = text_layer(args.pdf, args.pages)

        import mlx.core as mx

        from app.vendor.unlimited_ocr_mlx import inference

        warm = engine._warmup
        warm_s: list[float] = []

        def timed_warmup(*a) -> None:
            start = time.perf_counter()
            warm(*a)
            warm_s.append(time.perf_counter() - start)

        engine._warmup = timed_warmup
        start = time.perf_counter()
        engine.load()
        load = {"load_s": round(time.perf_counter() - start - warm_s[0], 3), "warmup_s": round(warm_s[0], 3)}
        mx.clear_cache()
        report |= load | {"footprint_loaded_gb": round(phys_footprint_gb(), 3)}
        print(f"{report['chip']} · mlx {report['mlx']} · {report['dtype']} · {report['commit']} · {args.pdf.name} "
              f"{len(args.pages)}쪽 {report['mode']}\n로드 {load['load_s']} s · 워밍업 {load['warmup_s']} s · "
              f"footprint {report['footprint_loaded_gb']} GB", flush=True)

        calls = clock_tokens(inference)
        for run in range(args.runs):
            try:
                row = measure(engine, calls, chunks, args.single, Path(tmp) / f"run-{run}", truth)
            except Exception as exc:  # noqa: BLE001 — 실패한 실행을 성공으로 적지 않는다
                print(f"[{run + 1}] 실패: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                report["runs"].append({"error": f"{type(exc).__name__}: {exc}"})
                failed = True
                break
            report["runs"].append(row)
            print_run(run + 1, row)

    if not failed:
        report["summary"] = load | summarize_runs(report["runs"])
        print("요약: " + " · ".join(f"{label} {report['summary'][key]:{form}}"
                                  for key, label, form in METRICS if key in report["summary"]))
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if failed:
        return EXIT_FAILED
    if old is not None:
        print("\n".join(comparison(old, report)))
    errors = limit_errors(report["summary"], {
        "ms_per_token": args.max_ms_per_token, "ttft_s": args.max_ttft, "pool_gb": args.max_pool_gb,
    })
    for error in errors:
        print(f"[benchmark_mlx] 상한 초과: {error}", file=sys.stderr)
    return EXIT_FAILED if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
