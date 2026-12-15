#!/usr/bin/env python3
"""RTX 5070 Ti CUDA 환경 preflight — sidecar 스택 기동 전 호환성 점검.

사용:
    python scripts/check_cuda_environment.py
    (torch 정보까지 보려면: cd backend && uv run python ../scripts/check_cuda_environment.py)

표준 라이브러리만 사용한다. torch는 있으면 추가 정보를 출력한다 (없어도 동작).
종료 코드: 0 = GPU 확인됨, 1 = GPU/드라이버 문제.
"""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys

OK = "\033[32m✓\033[0m"
WARN = "\033[33m⚠\033[0m"
FAIL = "\033[31m✗\033[0m"
GPU_QUERY = [
    "nvidia-smi",
    "--query-gpu=index,name,memory.total,memory.used,driver_version,compute_cap,pci.bus_id,uuid",
    "--format=csv,noheader,nounits",
]


def _run(cmd: list[str], timeout: float = 15.0) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def gpu_device(dotenv: Path | None = None) -> str:
    """Read only GPU_DEVICE. The shell takes precedence, as in Compose."""
    if "GPU_DEVICE" in os.environ:
        return os.environ["GPU_DEVICE"].strip() or "0"
    path = dotenv or Path(__file__).resolve().parents[1] / ".env"
    if not path.is_file():
        return "0"
    value = "0"
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        match = re.match(r"\s*(?:export\s+)?GPU_DEVICE\s*=\s*([^#]*)", line)
        if match:
            value = match[1].strip().strip("'\"") or "0"
    return value


def gpu_inventory(raw: str) -> list[dict]:
    """PCI ordinals are positions in bus order, independent of NVIDIA indices."""
    gpus = []
    for row in csv.reader(raw.splitlines(), skipinitialspace=True):
        idx, name, total_mb, used_mb, driver, cc, bus, uuid = [p.strip() for p in row]
        if (not re.fullmatch(r"[0-9]+", idx)
                or not re.fullmatch(r"[0-9A-Fa-f]+:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7]", bus)
                or not uuid.startswith("GPU-") or len(uuid) <= 4):
            raise ValueError("GPU 장치를 식별할 수 없습니다")
        gpus.append({
            "index": int(idx), "pci_bus_id": bus, "uuid": uuid, "gpu_name": name, "vram_total_mb": int(float(total_mb)),
            "vram_used_mb": int(float(used_mb)), "driver": driver, "compute_cap": cc,
        })
    def pci_key(gpu):
        return tuple(int(n, 16) for n in re.split("[:.]", gpu["pci_bus_id"]))

    if (not gpus or len({pci_key(gpu) for gpu in gpus}) != len(gpus)
            or any(len({gpu[key] for gpu in gpus}) != len(gpus) for key in ("index", "uuid"))):
        raise ValueError("GPU 목록이 비었거나 장치 식별자가 중복됩니다")
    return sorted(gpus, key=pci_key)


def select_gpu(gpus: list[dict], device: str, *, nvidia_index: bool = False) -> dict:
    """GPU_DEVICE uses PCI order. BENCH_GPU explicitly names a raw nvidia-smi device."""
    if device.isascii() and device.isdecimal():
        number = int(device)
        if nvidia_index:
            matches = [gpu for gpu in gpus if gpu["index"] == number]
        else:
            matches = gpus[number:number + 1]
    elif device.startswith("GPU-") and len(device) > 4:
        matches = [gpu for gpu in gpus if gpu["uuid"].startswith(device)]
    else:
        matches = []
    if len(matches) != 1:
        raise ValueError("유효한 GPU 번호 하나 또는 고유 GPU UUID를 지정하세요")
    return matches[0]


def check_nvidia_smi() -> dict | None:
    if not shutil.which("nvidia-smi"):
        print(f"{FAIL} nvidia-smi 없음 — NVIDIA 드라이버가 설치되지 않았습니다")
        return None
    try:
        gpus = gpu_inventory(_run(GPU_QUERY) or "")
    except (ValueError, OverflowError, csv.Error):
        print(f"{FAIL} nvidia-smi 질의 실패 — 드라이버/GPU 상태를 확인하세요")
        return None
    for ordinal, gpu in enumerate(gpus):
        print(f"{OK} GPU_DEVICE={ordinal} · {gpu['gpu_name']} · PCI {gpu['pci_bus_id']}")
        print(f"   VRAM {gpu['vram_total_mb']} MiB / 사용 중 {gpu['vram_used_mb']} MiB")
        print(f"   드라이버 {gpu['driver']} · compute capability {gpu['compute_cap']}")
    try:
        device = gpu_device()
        target = select_gpu(gpus, device)
    except (ValueError, OSError):
        print(f"{FAIL} GPU_DEVICE에 유효한 PCI 순번 하나 또는 고유 GPU UUID를 지정하세요")
        return None
    print(f"{OK} 선택한 GPU · {target['gpu_name']} (nvidia-smi {target['index']})")
    info = {k: v for k, v in target.items() if k != "index"}
    info["gpu_index"] = target["index"]
    info["gpu_device"] = device
    info["gpus"] = gpus

    smi = _run(["nvidia-smi"]) or ""
    # 구형 헤더는 "CUDA Version: 12.x", 신형(예: 610.xx)은 "CUDA UMD Version: 13.x" —
    # 마지막 "Version:" 뒤 값을 취하면 두 형식 모두에서 CUDA 버전이 나온다.
    cuda_line = next(
        (line for line in smi.splitlines() if "CUDA" in line and "Version" in line), "")
    if cuda_line:
        cuda_ver = cuda_line.split("Version:")[-1].strip().rstrip("|").strip()
        info["driver_cuda"] = cuda_ver
        print(f"   드라이버 CUDA 지원: {cuda_ver}")
    return info


def check_torch() -> None:
    try:
        import torch
    except ImportError:
        print(f"{WARN} torch 미설치 프로세스 — BF16/torch 런타임 점검 생략 "
              "(backend venv에서 실행하면 포함: cd backend && uv run python ../scripts/…)")
        return
    print(f"{OK} torch {torch.__version__} (CUDA runtime {torch.version.cuda})")
    if not torch.cuda.is_available():
        print(f"{WARN} 이 Python 환경은 CUDA를 제공하지 않습니다. SGLang 환경에서 확인하세요.")
        return
    cap = torch.cuda.get_device_capability(0)
    print(f"   torch가 본 GPU: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]})")
    bf16 = torch.cuda.is_bf16_supported()
    print(f"{OK if bf16 else FAIL} BF16 지원: {bf16}")
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(f"   현재 가용 VRAM: {free_b // 2**20}MB / {total_b // 2**20}MB")


def check_docker_gpu() -> None:
    if not shutil.which("docker"):
        print(f"{WARN} docker 없음 — compose 배포 대신 로컬 실행만 가능")
        return
    runtimes = _run(["docker", "info", "--format", "{{json .Runtimes}}"])
    if runtimes and "nvidia" in runtimes:
        print(f"{OK} docker nvidia runtime 등록됨")
    else:
        print(f"{WARN} docker runtime 목록에서 nvidia 미확인 — "
              "nvidia-container-toolkit 설치/설정 확인 필요 "
              "(gpus: all이 실패하면 sidecar가 CUDA를 못 씁니다)")
    ver = _run(["docker", "compose", "version", "--short"])
    if ver:
        print(f"{OK} docker compose {ver}")


def sidecar_compat_warnings(info: dict) -> None:
    print("\n── Unlimited-OCR-2 SGLang ─────────────────────")
    print("   SGLang 0.5.20.dev13+g75b9b06b02 (OCR build 1ocr), torch 2.13 / CUDA 13")
    print("   Verify the service environment with services/unlimited_ocr2/check_install.py")
    print("   Default: SGLANG_CONCURRENCY=1, SGLANG_MEM_FRACTION=0.65")
    print("   GPU_DEVICE selects the serving GPU; run one OCR runtime per GPU.")
    if info.get("vram_total_mb", 0) < 15000:
        print(f"{WARN} VRAM below 16GB: validate the memory budget before serving")
    print("   WSL SIGSEGV: inspect the loaded libnvidia-ml.so.1 and the installed")
    print("   /usr/lib/wsl/drivers/nv* libraries. See docs/UNLIMITED_OCR_2.md.")


def main() -> int:
    print("── GPU / 드라이버 ─────────────────────────────")
    info = check_nvidia_smi()
    if info is None:
        return 1
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = info["uuid"]
    print("\n── torch ─────────────────────────────────────")
    check_torch()
    print("\n── docker ────────────────────────────────────")
    check_docker_gpu()
    sidecar_compat_warnings(info)
    print("\n" + json.dumps(info, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
