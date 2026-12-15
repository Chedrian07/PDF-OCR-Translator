#!/usr/bin/env python3
"""Unlimited-OCR-2 warmup and three measured runs per checkout.

Example: PYTHONPATH=backend python scripts/benchmark_unlimited2.py --pdf sample/sample.pdf
Use the same GPU, PDF, DPI, precision and concurrency for both revisions.
"""

import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_cuda_environment import GPU_QUERY, gpu_device, gpu_inventory, select_gpu  # noqa: E402


def measurement_gpu(info):
    """Resolve the monitoring device once. Never default to a different adapter."""
    override = os.environ.get("BENCH_GPU", "").strip() or None
    info.update(gpu_device=None, bench_gpu=override, gpu_index=None, gpu_uuid=None,
                pci_bus_id=None, gpu=None)
    try:
        info["gpu_device"] = gpu_device()
        gpus = gpu_inventory(subprocess.check_output(GPU_QUERY, timeout=5, text=True))
        target = select_gpu(gpus, override or info["gpu_device"], nvidia_index=override is not None)
    except (OSError, subprocess.SubprocessError, ValueError, OverflowError, csv.Error) as exc:
        info["gpu_error"] = f"Cannot identify the VRAM device ({type(exc).__name__})"
        print(info["gpu_error"], file=sys.stderr)
        return None
    info.update(gpu_index=target["index"], gpu_uuid=target["uuid"],
                pci_bus_id=target["pci_bus_id"], gpu=target["gpu_name"])
    return target


def sample_vram(target):
    raw = subprocess.check_output([
        "nvidia-smi", "-i", target["uuid"],
        "--query-gpu=index,uuid,pci.bus_id,memory.used", "--format=csv,noheader,nounits",
    ], timeout=3, text=True)
    index, uuid, bus, used = (part.strip() for part in raw.split(","))
    if (int(index) != target["index"] or uuid != target["uuid"]
            or bus != target["pci_bus_id"] or not used.isdecimal()):
        raise ValueError("VRAM sample does not match the selected GPU")
    return int(used)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--pages-per-chunk", type=int, default=8)
    ap.add_argument("--runtime-url", default="http://127.0.0.1:10000")
    args = ap.parse_args()
    import pymupdf as fitz
    from app.config import Settings
    from app.engine.registry import build_engine

    args.out.mkdir(parents=True, exist_ok=True)
    paths = []
    with fitz.open(args.pdf) as doc:
        for i, page in enumerate(doc):
            p = args.out / f"page_{i + 1:04}.png"
            page.get_pixmap(
                matrix=fitz.Matrix(args.dpi / 72, args.dpi / 72), alpha=False
            ).save(p)
            paths.append(p)
    from PIL import Image

    pixel_hashes, model_hashes, adjusted = [], [], []
    from app.engine.image_input import normalize_model_image

    for path in paths:
        with Image.open(path) as source:
            pixel_hashes.append(hashlib.sha256(source.tobytes()).hexdigest())
            view = normalize_model_image(source)
            try:
                model_hashes.append(hashlib.sha256(view.tobytes()).hexdigest())
                adjusted.append(view is not source)
            finally:
                if view is not source:
                    view.close()
    engine = build_engine(Settings(device="cuda", engine="unlimited2", sidecar_url=args.runtime_url))
    engine.load()
    caps = engine.capabilities()
    info = {
        "model": caps.model_id,
        "revision": caps.model_revision,
        "runtime": getattr(caps, "runtime", "torch"),
        "pdf_sha256": hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
        "image_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
        "source_pixel_sha256": pixel_hashes,
        "model_pixel_sha256": model_hashes,
        "contrast_adjusted_pages": adjusted,
        "model_input_policy": "washed-paper-blackpoint-v1",
        "dpi": args.dpi,
        "pages": len(paths),
        "concurrency": 1,
        "mode": "multi/base-1024",
        "pages_per_chunk": args.pages_per_chunk,
        "runs": [],
    }
    gpu = measurement_gpu(info)

    class Sink:
        first = None

        def on_text(self, text):
            if text and self.first is None:
                self.first = time.perf_counter()

    for run in range(4):
        sink = Sink()
        stop = threading.Event()
        memory = []

        def sample(stop=stop, memory=memory):
            while gpu is not None:
                try:
                    memory.append(sample_vram(gpu))
                except (OSError, subprocess.SubprocessError, ValueError):
                    pass
                if stop.wait(0.1):
                    return

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        t = time.perf_counter()
        row = {"run": run, "warmup": run == 0}
        try:
            outputs = []
            for start in range(0, len(paths), args.pages_per_chunk):
                target = args.out / f"run-{run}"
                if len(paths) > args.pages_per_chunk:
                    target = target / f"chunk-{start // args.pages_per_chunk}"
                outputs.append(
                    engine.run_multi(
                        paths[start : start + args.pages_per_chunk],
                        target,
                        sink,
                        threading.Event(),
                    )
                )
            output = "\n".join(outputs)
            (args.out / f"run-{run}" / "document.md").write_text(output)
            row["seconds"] = time.perf_counter() - t
            row["first_text_s"] = None if sink.first is None else sink.first - t
            row["pages_per_s"] = len(paths) / row["seconds"]
            row["page_markers"] = output.count("<PAGE>")
            row["figures"] = len(
                list((args.out / f"run-{run}").glob("**/images/*.jpg"))
            )
            row["warnings"] = engine.drain_warnings()
        except Exception as exc:  # noqa: BLE001 - record failed real-model runs, never claim success
            row["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            stop.set()
            sampler.join(timeout=5)
            row["peak_vram_mib"] = max(memory) if memory else None
            row["vram_samples"] = len(memory)
            if not memory:
                row["vram_error"] = info.get("gpu_error", "No verified VRAM samples")
        info["runs"].append(row)
        measured = [
            r["seconds"] for r in info["runs"] if not r["warmup"] and "seconds" in r
        ]
        info["median_ocr_s"] = (
            statistics.median(measured) if len(measured) == 3 else None
        )
        (args.out / "measurements.json").write_text(
            json.dumps(info, indent=2, ensure_ascii=False) + "\n"
        )
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if "error" in row:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
