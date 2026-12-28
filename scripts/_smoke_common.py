"""smoke/benchmark 스크립트 공용 헬퍼 — 표준 라이브러리만 사용.

backend REST API(업로드/폴링/결과)와 nvidia-smi VRAM 샘플러를 감싼다.
"""

from __future__ import annotations

import csv
import http.client
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from check_cuda_environment import GPU_QUERY, gpu_device, gpu_inventory, select_gpu

# 전송 계층에서 올 수 있는 예외 묶음. URLError·TimeoutError는 OSError의 서브클래스라
# OSError 하나로 덮이지만, 서버가 응답 도중 끊는 경우(RemoteDisconnected·
# IncompleteRead)는 http.client.HTTPException이라 별도로 잡아야 한다 —
# 기동 직후 backend에 붙으면 ConnectionResetError로 스크립트가 죽었다(실측).
_TRANSPORT_ERRORS = (OSError, http.client.HTTPException)


class SmokeError(RuntimeError):
    pass


def http_json(url: str, timeout: float = 10.0) -> dict:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            body = r.read().decode("utf-8")
    except _TRANSPORT_ERRORS as e:
        raise SmokeError(f"요청 실패 {url}: {e.__class__.__name__}: {e}") from e
    try:
        return json.loads(body)
    except json.JSONDecodeError as e:
        raise SmokeError(f"JSON 응답이 아닙니다 {url}: {body[:120]}") from e


def http_text(url: str, timeout: float = 30.0) -> str:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read().decode("utf-8")
    except _TRANSPORT_ERRORS as e:
        raise SmokeError(f"요청 실패 {url}: {e.__class__.__name__}: {e}") from e


def upload_pdf(base_url: str, pdf_path: Path, mode: str = "multi", timeout: float = 120.0) -> str:
    """multipart/form-data 업로드 (stdlib) → job_id."""
    boundary = f"----smoke{uuid.uuid4().hex}"
    body = bytearray()

    def field(name: str, value: str) -> None:
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.extend(f"{value}\r\n".encode())

    body.extend(f"--{boundary}\r\n".encode())
    body.extend(
        f'Content-Disposition: form-data; name="file"; filename="{pdf_path.name}"\r\n'
        "Content-Type: application/pdf\r\n\r\n".encode()
    )
    body.extend(pdf_path.read_bytes())
    body.extend(b"\r\n")
    field("mode", mode)
    body.extend(f"--{boundary}--\r\n".encode())

    req = urllib.request.Request(
        f"{base_url}/api/jobs",
        data=bytes(body),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            resp = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise SmokeError(f"업로드 실패 HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from e
    except _TRANSPORT_ERRORS as e:
        raise SmokeError(f"업로드 실패: {e.__class__.__name__}: {e}") from e
    return resp["job_id"]


# 잡 상태 폴링 간격(초) = 시간 측정 해상도. 예전 2초 고정 폴링은 짧은 문서의 처리 시간을
# 2초 단위로 반올림하는 오차가 있었다.
POLL_INTERVAL_S = 0.25


def wait_job(base_url: str, job_id: str, timeout_s: float,
             poll_s: float = POLL_INTERVAL_S) -> dict:
    """잡이 터미널 상태가 될 때까지 폴링한다.

    반환 dict의 `_timing`에 처음 queued가 아닌 상태를 본 시각(running_seen)과 터미널
    상태를 본 시각(finished_seen)을 time.monotonic() 값으로 남긴다 — 둘의 차가 큐 대기와
    업로드를 뺀 서버 처리 시간이다(오차 ≤ poll_s)."""
    deadline = time.monotonic() + timeout_s
    running_seen: float | None = None
    while time.monotonic() < deadline:
        body = http_json(f"{base_url}/api/jobs/{job_id}")
        now = time.monotonic()
        if running_seen is None and body["status"] != "queued":
            running_seen = now
        if body["status"] in ("done", "error", "canceled"):
            body["_timing"] = {
                "running_seen": running_seen if running_seen is not None else now,
                "finished_seen": now,
                "poll_s": poll_s,
            }
            return body
        time.sleep(poll_s)
    raise SmokeError(f"잡이 {timeout_s:.0f}s 안에 끝나지 않았습니다 (job={job_id})")


def wait_model_loaded(base_url: str, timeout_s: float) -> dict:
    """health의 model_loaded가 true가 될 때까지 대기 (최초 모델 다운로드 감안)."""
    deadline = time.monotonic() + timeout_s
    last: dict = {}
    while time.monotonic() < deadline:
        try:
            last = http_json(f"{base_url}/api/health")
        except SmokeError:
            time.sleep(3.0)
            continue
        if last.get("model_loaded") or last.get("preload_model") is False:
            return last
        ph = last.get("provider_health") or {}
        print(f"  … 모델 로딩 대기 (provider={ph.get('status', 'n/a')}, "
              f"load_error={last.get('model_load_error')})")
        time.sleep(5.0)
    raise SmokeError(f"모델이 {timeout_s:.0f}s 안에 로드되지 않았습니다: {last}")


def _measured_gpu() -> str | None:
    """잴 카드의 UUID — BENCH_GPU, 없으면 GPU_DEVICE(셸·.env). 첫 카드를 재면 GPU가 둘인 PC에서
    모델을 돌리지 않는 카드의 값이 나온다. 카드를 확인하지 못하면 재지 않는다(None)."""
    override = os.environ.get("BENCH_GPU", "").strip()
    try:
        gpus = gpu_inventory(subprocess.check_output(GPU_QUERY, timeout=5, text=True))
        return select_gpu(gpus, override or gpu_device(), nvidia_index=bool(override))["uuid"]
    except (OSError, subprocess.SubprocessError, ValueError, OverflowError, csv.Error):
        return None


class VramSampler:
    """nvidia-smi 폴링으로 선택한 GPU의 peak VRAM(MB)을 기록한다. GPU가 없으면 no-op."""

    def __init__(self, interval_s: float = 1.0) -> None:
        self.interval_s = interval_s
        self.peak_mb = 0
        self._uuid = _measured_gpu()
        self.available = self._uuid is not None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> int:
        try:
            out = subprocess.run(
                ["nvidia-smi", "-i", self._uuid, "--query-gpu=memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5.0,
            )
            if out.returncode == 0 and out.stdout.strip():
                return int(float(out.stdout.strip().splitlines()[0]))
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
        return 0

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.peak_mb = max(self.peak_mb, self._sample())

    def __enter__(self) -> "VramSampler":
        if self.available:
            self.peak_mb = self._sample()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)


def ensure_sample_pdf(path: Path) -> Path:
    """샘플 PDF 확보 — 없으면 scripts/make_sample_pdf.py로 생성 (pymupdf 필요)."""
    if path.is_file():
        return path
    import sys

    script = Path(__file__).resolve().parent / "make_sample_pdf.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([sys.executable, str(script), str(path)],
                          capture_output=True, text=True)
    if proc.returncode != 0 or not path.is_file():
        raise SmokeError(
            f"샘플 PDF 생성 실패 — pymupdf가 있는 환경(backend venv)에서 실행하거나 "
            f"--pdf로 기존 PDF를 지정하세요. stderr: {proc.stderr.strip()[:300]}"
        )
    return path


def count_markers(markdown: str) -> dict:
    """결과 markdown의 구조 요소 집계 (정확도 점수가 아니라 존재 확인용)."""
    import re

    return {
        "chars": len(markdown),
        "figures": len(re.findall(r"!\[\]\(images/", markdown)),
        "tables": markdown.count("<table") + len(re.findall(r"^\|.+\|$", markdown, re.M)),
        "formulas": len(re.findall(r"\\\(|\\\[|\$\$", markdown)),
        "failed_pages": markdown.count("이 페이지는 변환에 실패했습니다"),
    }
