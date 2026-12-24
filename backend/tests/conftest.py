import atexit
import io
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

# ── 테스트 격리: app 패키지를 import하기 **전에** 고정한다 ──
# 개발자의 실제 .env(실키)가 Settings.from_env()의 자동 탐색으로 테스트 프로세스
# (와 자식 프로세스) 환경에 주입되지 않게 끄고, 기본 DATA_DIR(backend/data — 개발
# 서버의 실잡 저장소)을 어떤 경로로도 건드리지 않도록 세션 전용 임시 디렉터리로
# 돌린다. 이미 설정돼 있어도 덮어쓴다 — 테스트가 실데이터를 고를 이유는 없다.
os.environ["DISABLE_DOTENV"] = "1"
os.environ["OCR_TEST_MODE"] = "1"
# PyMuPDF 작업은 기본적으로 테스트 프로세스 안에서(inline) 실행한다 — 많은 테스트가
# pymupdf·pdf_export 내부를 monkeypatch하는데, 워커 프로세스에는 그 패치가 닿지 않는다.
# 프로세스 격리(시간 상한·비정상 종료·취소)는 pdf_worker_processes 픽스처를 쓰는 전용
# 테스트가 실제 워커로 검증한다(app/pipeline/pdf_worker.py).
os.environ["PDF_WORKER_MODE"] = "inline"
_SESSION_DATA_DIR = tempfile.mkdtemp(prefix="pdfocr-pytest-data-")
os.environ["DATA_DIR"] = _SESSION_DATA_DIR
atexit.register(shutil.rmtree, _SESSION_DATA_DIR, ignore_errors=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import config as _config  # noqa: E402
from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402

# TestClient는 Host: testserver로 요청한다 — 프로덕션 기본값(ALLOWED_HOSTS)은 그대로 두고
# 테스트 프로세스의 기본 화이트리스트에만 추가한다 (Settings를 직접 생성하는 테스트 포함).
_config._DEFAULT_ALLOWED_HOSTS += ",testserver"


def make_pdf_bytes(pages: int = 3, with_image: bool = True) -> bytes:
    import fitz
    from PIL import Image, ImageDraw

    doc = fitz.open()
    for i in range(pages):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 80), f"Sample page {i + 1}", fontsize=24)
        page.insert_text((72, 120), "Unlimited-OCR pipeline test document.", fontsize=12)
        if with_image and i == 0:
            img = Image.new("RGB", (240, 140), (245, 245, 245))
            d = ImageDraw.Draw(img)
            for bi, h in enumerate((40, 90, 60, 110)):
                x = 20 + bi * 55
                d.rectangle((x, 130 - h, x + 40, 130), fill=(70, 90, 200))
            buf = io.BytesIO()
            img.save(buf, "PNG")
            page.insert_image(fitz.Rect(72, 200, 372, 375), stream=buf.getvalue())
    data = doc.tobytes()
    doc.close()
    return data


# 번역 완료 예열 스레드 이름 접두(app.pipeline.derived.warm_translated_pdf_async)와 테스트 끝에서
# 기다리는 상한 — 테스트 PDF의 예열 빌드는 1초 안팎이고, 느린 CI(에뮬레이션·커버리지)에도 넉넉하다.
_PREWARM_THREAD_PREFIX = "pdf-warm-"
_PREWARM_JOIN_TIMEOUT_S = 60.0


def _prewarm_threads() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if t.name.startswith(_PREWARM_THREAD_PREFIX)}


@pytest.fixture(autouse=True)
def _fresh_pdf_export_slots(monkeypatch):
    """테스트마다 PDF 내보내기 빌드·예열 슬롯을 새로 만들고, 그 테스트가 띄운 예열 스레드를 거둔다.

    슬롯은 app.pipeline.derived의 모듈 전역이고 번역 완료 예열은 데몬 스레드라 TestClient보다
    오래 산다. 앞 테스트의 예열 빌드가 아직 돌면 예열 몫(PDF_EXPORT_MAX_CONCURRENT-1 = 1)을
    쥔 채 다음 테스트로 넘어와, 새 예열이 대기 없이 포기했다(CI 러너 속도에서 '번역 직후에
    PDF가 준비돼 있어야 한다'가 간헐 실패). 남은 스레드는 자기가 잡은 옛 세마포어에
    반납하므로 새 슬롯과 섞이지 않는다.

    끝날 때는 이 테스트 동안 새로 뜬 예열 스레드(pdf-warm-*)가 끝나기를 기다린다. 번역 API
    테스트가 남긴 예열 빌드가 다음 테스트까지 살아 build_translated_pdf를 돌리면, 그 테스트가
    pdf_export 내부에 건 monkeypatch(호출 횟수 세기 등)로 남의 3쪽 PDF 호출이 섞였다(무작위
    순서에서 [0] 대신 [0, 0, 1, 2]). monkeypatch를 받아 두는 것은 순서 때문이다 — 패치 되돌리기가
    이 정리 **뒤에** 일어나, 남은 예열이 자기 테스트의 패치 아래에서 끝난다.
    """
    from app.pipeline import derived

    with derived._PDF_EXPORT_SLOTS_GUARD:
        derived._PDF_EXPORT_SLOTS = None
        derived._PDF_EXPORT_SLOTS_SIZE = 0
        derived._WARM_SLOTS = None
        derived._WARM_SLOTS_SIZE = 0
    derived._WARM_QUEUE.clear()
    before = _prewarm_threads()
    yield
    deadline = time.monotonic() + _PREWARM_JOIN_TIMEOUT_S
    # 끝나는 예열이 줄 선 다음 예열을 띄울 수 있다 — 줄을 비우고 더 뜨지 않을 때까지 거둔다.
    while started := _prewarm_threads() - before:
        derived._WARM_QUEUE.clear()
        for thread in started:
            thread.join(max(0.0, deadline - time.monotonic()))
        if time.monotonic() >= deadline:
            break
    derived._WARM_QUEUE.clear()
    stuck = sorted(t.name for t in started if t.is_alive())
    if stuck:
        pytest.fail(
            f"이 테스트가 띄운 PDF 예열 스레드가 {_PREWARM_JOIN_TIMEOUT_S:g}초 안에 끝나지 않음: {stuck}"
        )


@pytest.fixture
def sample_pdf() -> bytes:
    return make_pdf_bytes()


@pytest.fixture
def pdf_worker_processes(monkeypatch):
    """이 테스트에서만 PyMuPDF 작업을 실제 spawn 워커 프로세스로 격리한다.

    앞뒤로 풀을 닫아 다른 테스트의 워커·카운터가 섞이지 않게 한다. 워커는 테스트
    프로세스의 sys.path를 물려받으므로 tests/pdf_worker_tasks.py의 보조 작업도 실행할 수 있다.
    """
    from app.pipeline import pdf_worker

    pdf_worker.shutdown_pools()
    monkeypatch.setenv("PDF_WORKER_MODE", "process")
    yield pdf_worker
    pdf_worker.shutdown_pools()


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        engine="fake",
        device="cpu",
        data_dir=tmp_path / "data",
        preload_model=False,
        fake_delay=0.0,
        frontend_dir=tmp_path / "no-frontend",  # 정적 마운트 비활성화
    )


@pytest.fixture
def client(settings):
    from fastapi.testclient import TestClient

    app = create_app(settings)
    with TestClient(app) as c:
        yield c


def wait_done(client, job_id: str, timeout: float = 15.0) -> dict:
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200, r.text
        body = r.json()
        if body["status"] in ("done", "error", "canceled"):
            return body
        time.sleep(0.03)
    raise AssertionError(f"잡이 제한시간 내에 끝나지 않음: {client.get(f'/api/jobs/{job_id}').json()}")
