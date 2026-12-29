"""운영 계약(CI·compose·네이티브 빌드·하네스 격리) 회귀 테스트.

여기 있는 것들은 전부 "고쳐도 아무도 안 보면 다시 조용히 풀리는" 종류다.
compose 스레딩 누락은 컨테이너 배포 후에야, 빌드 핀 해제는 몇 달 뒤 이미지 재빌드
실패로, 하네스 작업 디렉터리 충돌은 원인 불명의 하네스 실패로 드러난다.
다른 하네스 판정 로직 테스트는 tests/test_verify_e2e_harness.py 에 있다.
"""

import fnmatch
import importlib.util
import json
import os
import posixpath
import re
import subprocess
import sys
import threading
import tomllib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_ciops_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


verify_e2e = _load("verify_e2e")
mock_llm = _load("mock_llm")


# ─────────────────── docker-compose 환경변수 스레딩 ───────────────────
# .env는 .dockerignore로 이미지 안에 없다 → compose environment에 없는 키는
# 컨테이너에서 조용히 무시된다. "문서에는 있는데 전달되지 않는" 상태의 재발 방지.

BACKEND_SERVICES = ("ocr-cpu", "ocr-cuda")


@pytest.fixture(scope="module")
def compose() -> dict:
    yaml = pytest.importorskip("yaml", reason="PyYAML 없음 — compose 계약 검사 생략")
    return yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("svc", BACKEND_SERVICES)
def test_engine_independent_knobs_reach_every_backend_service(compose, svc):
    """엔진과 무관한 노브는 backend 2개 서비스 전부에 있어야 한다.

    PAGE_SEPARATOR는 merge.py(result.md 조립)·render.py(doc-page 분할)·
    qa.py(페이지 컨텍스트)가 읽는다 — OCR 엔진 선택과 아무 관계가 없다.
    """
    env = compose["services"][svc]["environment"]
    for key in ("PAGE_SEPARATOR", "LLM_OPENAI_API_KEY"):
        assert key in env, f"{svc}에 {key} 스레딩 누락"


# ── 코드가 읽는 env 키 ↔ compose·.env.example 전수 대조 ──
# 위 두 테스트는 "이미 터진 누락"만 고정한다. 새 노브가 생길 때마다 사람이 여기에
# 줄을 추가해야 한다면 다음 사이클에 또 빠진다 — 실제로 TRUSTED_PROXY_HOPS·
# PDF_EXPORT_MAX_CONCURRENT·PDF_EXPORT_QUEUE_TIMEOUT_S와 남용 방어 4종이 그렇게
# 누락됐다(문서에는 있는데 컨테이너에는 전달되지 않아 "조였다고 믿는" 상태).
# 그래서 키 목록을 **코드에서 뽑아** 대조한다: 새 키는 기본적으로 "전 서비스 + 문서"
# 를 요구하고, 예외는 아래 표에 이유와 함께 명시해야만 통과한다.

# env 키를 읽는 모듈 — 여기 없는 파일에 새 키가 생기면 스캔에 잡히지 않는다.
ENV_SOURCE_FILES = (
    "backend/app/config.py",            # Settings.from_env (대부분의 노브)
    "backend/app/api.py",               # TRUSTED_PROXY_HOPS
    "backend/app/pipeline/derived.py",  # PDF_EXPORT_MAX_CONCURRENT/_QUEUE_TIMEOUT_S
    "backend/app/pipeline/pdf_worker.py",  # PDF 워커 시간·메모리 상한, 업로드 게이트
    "backend/app/translate/types.py",   # TranslateConfig.from_env
)
_ENV_KEY_RE = re.compile(r'"([A-Z][A-Z0-9_]{3,})"')

# .env.example에 적지 않는 키 — 운영자가 조정할 대상이 아니다.
NOT_OPERATOR_KNOBS = {
    "OCR_TEST_MODE",
    "DATA_DIR",     # Dockerfile ENV(/data) + compose 볼륨이 정한다
    "FRONTEND_DIR", # 이미지 안 경로 — 리포 상대 탐색이 기본
    "FAKE_DELAY",   # FakeEngine 전용(테스트/데모)
    "DISABLE_DOTENV",  # 테스트·하네스 격리 스위치 — 컨테이너에는 .env 자체가 없다
    # 테스트·디버깅 스위치 — inline은 PyMuPDF 격리(시간 상한·프로세스 분리)를 끈다.
    # 운영 노브로 광고하지 않는다(conftest가 테스트 세션에서 켠다).
    "PDF_WORKER_MODE",
}

# 소비처가 일부 스택에만 있는 키 → 그 서비스에만 둔다 (§8: 전부에 복붙하면
# 소비되지 않는 값이 문서와 함께 굳는다). 그 외 키는 backend 2개 전부에 있어야 한다.
_UNLIMITED_ONLY = frozenset({"ocr-cpu", "ocr-cuda"})   # 로컬 모델 생성 경로만 읽는다
_SIDECAR_ONLY = frozenset({"ocr-cuda"})  # sidecar HTTP 클라이언트만 읽는다
SERVICE_SCOPED: dict[str, frozenset[str]] = {
    "MAX_LENGTH": _UNLIMITED_ONLY,
    "MAX_PAGE_OUTPUT_CHARS": _UNLIMITED_ONLY,
    "MAX_PAGE_OUTPUT_TOKENS": _UNLIMITED_ONLY,
    "MODEL_ID": _UNLIMITED_ONLY,
    "MODEL_REVISION": _UNLIMITED_ONLY,
    "OCR_DTYPE": _UNLIMITED_ONLY,
    "PAGES_PER_CHUNK": _UNLIMITED_ONLY,
    "OCR_CPU_THREADS": frozenset({"ocr-cpu"}),  # CUDA 스택은 torch CPU 스레드가 무의미
    # MLX 엔진은 macOS 호스트 네이티브 전용(컨테이너에는 Metal이 없다) — 어느 서비스도 소비하지 않는다
    "OCR_MLX_QUANT_BITS": frozenset(),
    "OCR_SIDECAR_URL": _SIDECAR_ONLY,
    "OCR_SIDECAR_CONNECT_TIMEOUT_S": _SIDECAR_ONLY,
    "OCR_SIDECAR_READ_TIMEOUT_S": _SIDECAR_ONLY,
    "OCR_SIDECAR_HEALTH_TIMEOUT_S": _SIDECAR_ONLY,
    "OCR_SIDECAR_MAX_RESPONSE_MB": _SIDECAR_ONLY,
    "OCR_SIDECAR_MODEL_WAIT_S": _SIDECAR_ONLY,
    **dict.fromkeys(NOT_OPERATOR_KNOBS, frozenset()),
}


def _env_keys_read_by_code() -> set[str]:
    keys: set[str] = set()
    for rel in ENV_SOURCE_FILES:
        keys |= set(_ENV_KEY_RE.findall((REPO / rel).read_text(encoding="utf-8")))
    return keys


def test_env_key_scanner_still_sees_the_known_knobs():
    """스캐너가 조용히 0개를 반환하면 아래 두 계약이 통과하며 무력화된다."""
    keys = _env_keys_read_by_code()
    sentinel = {
        "TRUSTED_PROXY_HOPS", "PDF_EXPORT_MAX_CONCURRENT", "PDF_EXPORT_QUEUE_TIMEOUT_S",
        "QA_RATE_LIMIT_PER_MIN", "TRANSLATE_MAX_ACTIVE", "OPENAI_BASE_URL",
    }
    assert sentinel <= keys, f"env 키 스캐너가 놓친 키: {sorted(sentinel - keys)}"


def test_every_env_key_the_code_reads_is_documented_in_env_example():
    """코드가 읽는 키는 .env.example에 있어야 한다 — 없으면 존재 자체를 모른다."""
    text = (REPO / ".env.example").read_text(encoding="utf-8")
    missing = sorted(
        k for k in _env_keys_read_by_code() - NOT_OPERATOR_KNOBS
        if not re.search(rf"\b{k}\b", text)
    )
    assert not missing, f".env.example에 없는 노브: {missing}"


@pytest.mark.parametrize("svc", BACKEND_SERVICES)
def test_every_env_key_the_code_reads_is_threaded_into_compose(compose, svc):
    """엔진 무관 노브는 backend 2개 전부에, 스택 전용 노브는 그 스택에만.

    양방향 계약이다 — 누락(컨테이너에서 조용히 무시)과 과잉 복붙(소비처 없는 값이
    문서와 함께 굳음)을 같은 자로 잡는다. 새 키는 예외 표에 없으면 '전부' 취급이라
    기본값이 안전한 쪽이다.
    """
    env = compose["services"][svc]["environment"]
    for key in sorted(_env_keys_read_by_code()):
        expected = svc in SERVICE_SCOPED.get(key, frozenset(BACKEND_SERVICES))
        assert (key in env) is expected, (
            f"{svc}: {key} 스레딩 {'누락' if expected else '과잉'} "
            "(SERVICE_SCOPED에 이유를 적거나 compose를 고칠 것)"
        )


def test_max_length_only_where_a_consumer_exists(compose):
    """MAX_LENGTH는 torch와 SGLang에 모두 전달한다."""
    assert '"max_tokens": self._settings.max_length' in (
        REPO / "backend/app/engine/sglang.py"
    ).read_text()
    src = (REPO / "backend" / "app" / "engine" / "unlimited.py").read_text(encoding="utf-8")
    assert "max_length=s.max_length" in src, "MAX_LENGTH 소비처가 바뀌었다 — 이 계약 재검토"
    for svc in ("ocr-cpu", "ocr-cuda"):
        assert "MAX_LENGTH" in compose["services"][svc]["environment"]
    assert "MAX_LENGTH" not in compose["services"]["unlimited-ocr2"]["environment"]


@pytest.mark.parametrize(("svc", "image"), [
    ("ocr-cpu", "${OCR_WEB_IMAGE:-unlimited-ocr-web:cpu}"),
    ("ocr-cuda", "${OCR_CUDA_WEB_IMAGE:-unlimited-ocr-web:cuda}"),
    ("unlimited-ocr2", "${OCR_SGLANG_IMAGE:-unlimited-ocr2-sglang:0.5.20.dev13-g75b9b06b02-ocr1}"),
])
def test_image_names_can_be_replaced_without_an_override_file(compose, svc, image):
    """배포된 이미지(GHCR·오프라인 tar.gz)를 재태깅 없이 쓴다 — 기본값은 로컬 빌드 이름 그대로."""
    assert compose["services"][svc]["image"] == image


@pytest.mark.parametrize("svc", (*BACKEND_SERVICES, "unlimited-ocr2"))
def test_hub_offline_switch_reaches_every_process_that_downloads_the_model(compose, svc):
    """.env의 HF_HUB_OFFLINE=1이 컨테이너에서 조용히 무시되면 폐쇄망에서도 허브에 접속한다."""
    assert compose["services"][svc]["environment"]["HF_HUB_OFFLINE"] == "${HF_HUB_OFFLINE:-0}"


def _run_healthcheck(spec: dict, port: int) -> int:
    kind, python, *args = spec["test"]
    assert (kind, python) == ("CMD", "python"), "모델 이미지에는 curl이 없다"
    assert any("127.0.0.1:10000/ready" in a for a in args), args
    args = [a.replace("127.0.0.1:10000", f"127.0.0.1:{port}") for a in args]
    # Docker 클라이언트 설정의 프록시는 컨테이너 env로 들어온다 — 루프백 확인이 프록시를 타면 안 된다
    env = {**os.environ, "HTTP_PROXY": "http://127.0.0.1:9", "http_proxy": "http://127.0.0.1:9"}
    env = {k: v for k, v in env.items() if k.lower() != "no_proxy"}
    return subprocess.run([sys.executable, *args], env=env, capture_output=True, timeout=60).returncode


def test_model_service_reports_healthy_only_when_it_is_ready(compose):
    """`docker compose ps`가 다운로드·로드 중이거나 멈춘 모델 서비스를 정상처럼 보이지 않게 한다."""
    spec = compose["services"]["unlimited-ocr2"].get("healthcheck")
    assert spec, "unlimited-ocr2에 healthcheck가 없다"
    status = {"code": 503}
    paths = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            self.send_response(status["code"])
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        assert _run_healthcheck(spec, port) != 0, "준비 전(503)인데 정상으로 판정한다"
        status["code"] = 200
        assert _run_healthcheck(spec, port) == 0
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
    assert _run_healthcheck(spec, port) != 0, "닫힌 포트를 정상으로 판정한다"
    # /health·/health_generate는 추론을 한 번 돌린다 — 확인마다 GPU를 쓰지 않는다
    assert set(paths) == {"/ready"}
    # 첫 기동의 모델 다운로드를 '비정상'으로 표시하지 않는다 (웹 이미지 HEALTHCHECK와 같은 값)
    assert spec["start_period"] == "30m"
    # 웹은 준비될 때까지 스스로 기다린다 — 기동을 healthy에 묶으면 첫 다운로드 내내 웹이 뜨지 않는다
    assert compose["services"]["ocr-cuda"]["depends_on"] == ["unlimited-ocr2"]


def test_model_service_limits_are_adjustable_and_off_by_default(compose):
    """필요한 메모리를 아무도 재지 않았다 — 0(상한 없음)이 기본이고 운영자만 켠다."""
    limits = compose["services"]["unlimited-ocr2"]["deploy"]["resources"]["limits"]
    assert limits == {
        "memory": "${OCR_SGLANG_MEM_LIMIT:-0}", "pids": "${OCR_SGLANG_PIDS_LIMIT:-0}",
    }


# ─────────────────── .env.example 안내 ───────────────────

_EXAMPLE_KEY_LINE = re.compile(r"^#\s*([A-Z][A-Z0-9_]+)=(.*)$")


def _env_example_entries() -> dict[str, tuple[str, str]]:
    """키 → (예시 값, 안내문). 안내문 = 바로 위의 설명 주석(키 묶음이 나눠 쓴다) + 아래 들여쓴 설명."""
    entries: dict[str, tuple[str, str]] = {}
    lines = (REPO / ".env.example").read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        m = _EXAMPLE_KEY_LINE.match(line)
        if not m:
            continue
        above, j = [], i - 1
        while j >= 0 and _EXAMPLE_KEY_LINE.match(lines[j]):
            j -= 1
        while j >= 0 and re.match(r"#(?!  )", lines[j]) and not _EXAMPLE_KEY_LINE.match(lines[j]):
            above.insert(0, lines[j])
            j -= 1
        below, j = [], i + 1
        while j < len(lines) and lines[j].startswith("#  "):
            below.append(lines[j])
            j += 1
        entries[m.group(1)] = (m.group(2), "\n".join(above + below))
    return entries


def test_env_example_says_docker_is_exposed_by_default(compose):
    """주석 처리된 루프백 값을 기본값으로 읽으면 무인증 서비스가 망에 열린 채 뜬다."""
    entries = _env_example_entries()
    ports = "".join(str(p) for p in compose["services"]["ocr-cpu"]["ports"])
    exposed = re.search(r"\$\{BIND_HOST:-([^}]+)\}", ports).group(1)
    for key in ("BIND_HOST", "ALLOWED_HOSTS"):
        note = entries[key][1]
        assert "Docker" in note and exposed in note and "*" in note, f"{key}: {note!r}"


def test_env_example_labels_keys_docker_ignores():
    """compose가 넘기지 않는 키를 표시 없이 두면 Docker 사용자가 적용된 줄로 안다."""
    text = "".join(
        (REPO / name).read_text(encoding="utf-8")
        for name in ("docker-compose.yml", "compose.ollama.yaml")
    )
    passed = set(re.findall(r"\$\{([A-Z][A-Z0-9_]*)", text))
    entries = _env_example_entries()
    passed |= {key for key in entries if key.startswith("COMPOSE_")}  # compose가 직접 읽는다
    native = sorted(set(entries) - passed)
    assert "DATA_DIR" in native, native
    unlabeled = [k for k in native if "네이티브" not in entries[k][1]]
    assert not unlabeled, f"네이티브 실행 전용 표시가 없는 키: {unlabeled}"
    mislabeled = [k for k in entries if k in passed and "네이티브 실행 전용" in entries[k][1]]
    assert not mislabeled, f"Docker에서도 듣는 키를 네이티브 전용으로 적었다: {mislabeled}"


def test_env_example_cpu_threads_matches_the_default(compose):
    default = compose["services"]["ocr-cpu"]["environment"]["OCR_CPU_THREADS"]
    assert default == f"${{OCR_CPU_THREADS:-{_env_example_entries()['OCR_CPU_THREADS'][0]}}}"


# ─────────────────── 네이티브 빌드 의존성 고정 ───────────────────

def test_native_build_requirements_are_exactly_pinned():
    """선택 설치 C++ 빌드도 고정 툴체인을 사용한다."""
    data = tomllib.loads((REPO / "native" / "pyproject.toml").read_text(encoding="utf-8"))
    reqs = data["build-system"]["requires"]
    assert reqs, "build-system.requires가 비었다"
    for spec in reqs:
        assert "==" in spec, f"고정되지 않은 빌드 의존성: {spec}"
    names = {re.split(r"[=<>!~ ]", s, maxsplit=1)[0] for s in reqs}
    assert {"scikit-build-core", "pybind11", "ninja"} <= names


def test_native_is_optional_and_cuda_runs_only_in_the_model_service(compose):
    df = (REPO / "backend/Dockerfile").read_text()
    assert "/src/native" not in df and "build-essential" not in df
    services = compose["services"]
    for name in BACKEND_SERVICES:
        assert "ocr-data:/data" in services[name]["volumes"]
        assert "gpus" not in services[name]
    runtime = services["unlimited-ocr2"]["environment"]
    assert runtime["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert runtime["CUDA_VISIBLE_DEVICES"] == "${GPU_DEVICE:-0}"


# ─────────────────── CI가 실제로 무엇을 돌리는가 ───────────────────

@pytest.fixture(scope="module")
def ci() -> dict:
    yaml = pytest.importorskip("yaml", reason="PyYAML 없음 — CI 계약 검사 생략")
    return yaml.safe_load((REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8"))


def _job_script(job: dict) -> str:
    return "\n".join(str(s.get("run", "")) for s in job["steps"])


def test_real_model_e2e_requires_explicit_gpu_runner_opt_in(ci):
    """기본 CI는 모델 없이 돌고 실모델은 준비된 CUDA 러너에서만 명시적으로 실행한다."""
    job = ci["jobs"]["verify-e2e"]
    # PyYAML's YAML 1.1 loader parses the GitHub Actions `on` key as True.
    triggers = ci.get("on", ci.get(True))
    opt_in = triggers["workflow_dispatch"]["inputs"]["run_real_ocr"]
    assert opt_in["type"] == "boolean" and opt_in["default"] is False
    assert job["if"] == "github.event_name == 'workflow_dispatch' && inputs.run_real_ocr"
    assert job["runs-on"] == ["self-hosted", "linux", "x64", "ocr-gpu"]


def test_real_model_e2e_keeps_ocr_real_and_providers_mocked(ci):
    job = ci["jobs"]["verify-e2e"]
    script = _job_script(job)
    browser = next(s for s in job["steps"] if s.get("run") == "npm run test:e2e-mock")
    assert browser["env"]["E2E_OCR_ENGINE"] == "unlimited2"
    assert browser["env"]["E2E_OCR_DEVICE"] == "cuda"
    assert "verify_e2e.py" not in script and "test:e2e-live" not in script
    assert "uv sync --locked --extra cpu" in script  # Web adapter dependencies only.
    assert "sudo " not in script and "apt-get " not in script
    assert "playwright install chromium" in script and "--with-deps" not in script
    assert "NotoSansCJK-Regular.ttc" in script and "NotoSerifCJK-Regular.ttc" in script
    # The ordinary browser gate continues to use its model-free defaults.
    mock = ci["jobs"]["e2e-mock"]
    assert mock["if"] == "github.event_name != 'pull_request'"
    assert not any(
        s.get("env", {}).get("E2E_OCR_ENGINE") == "unlimited2" for s in mock["steps"]
    )


def test_real_model_e2e_waits_for_ready_and_cleans_only_its_unique_project(ci):
    job = ci["jobs"]["verify-e2e"]
    project = job["env"]["COMPOSE_PROJECT_NAME"]
    assert "github.run_id" in project and "github.run_attempt" in project
    steps = job["steps"]
    ready_index = next(i for i, s in enumerate(steps) if "/ready" in s.get("run", ""))
    browser_index = next(
        i for i, s in enumerate(steps) if s.get("run") == "npm run test:e2e-mock"
    )
    assert ready_index < browser_index
    ready = steps[ready_index]["run"]
    assert "900" in ready and "docker inspect" in ready and ".IPAddress" in ready
    assert "OCR_SIDECAR_URL=" in ready and "GITHUB_ENV" in ready
    script = _job_script(job)
    compose_calls = [line for line in script.splitlines() if "docker compose " in line]
    assert compose_calls
    assert all(
        ('--project-name "$COMPOSE_PROJECT_NAME"' in line and "--file docker-compose.yml" in line)
        or line.strip() == "docker compose version"
        for line in compose_calls
    )
    starts = [line for line in compose_calls if " up " in line]
    assert len(starts) == 1 and "--no-deps" in starts[0] and starts[0].endswith("unlimited-ocr2")
    cleanup = next(s for s in steps if " down " in s.get("run", ""))
    assert cleanup["if"] == "always()" and "--volumes" in cleanup["run"]
    assert not re.search(r"docker\s+(?:system|container|volume|network)\s+prune", script)


def test_backend_native_job_exercises_the_installed_native_path(ci):
    """uocr_native가 설치된 backend 경로가 CI에서 실제로 도는가.

    uocr-native는 backend 의존성 그래프 밖이라, 설치 스텝이 사라지면 이 잡은
    backend 잡의 복제가 되고 test_native_ops.py의 패리티 검사는 통째로 skip된다.
    """
    script = _job_script(ci["jobs"]["backend-native"])
    assert "../native" in script, "네이티브 설치 스텝이 사라졌다"
    assert "HAVE_NATIVE" in script, "조용한 skip을 막는 단언 스텝이 사라졌다"
    # uv run은 환경을 uv.lock에 맞춰 재동기화한다. uocr-native는 lock 밖이라 정리
    # 대상이 될지가 uv 버전·설정에 달려 있어, 설치 뒤에는 인터프리터를 직접 부른다.
    after_install = script.split("../native", 1)[1]
    assert "uv run" not in after_install, "설치 후 uv run 재동기화에 운을 맡기고 있다"


def test_backend_mlx_cpu_job_runs_the_mlx_tests_on_the_pinned_mlx(ci):
    """기본 잡에는 mlx가 없어 MLX 테스트가 전부 건너뛰어진다 — v2 디코더가 3~4배 느려지고
    single 모드가 깨진 것도 그래서 아무도 몰랐다. 이 잡만은 실제로 계산해야 한다."""
    job = ci["jobs"]["backend-mlx-cpu"]
    script = _job_script(job)
    native = ci["jobs"]["backend-native"]
    assert [s["uses"] for s in job["steps"] if "uses" in s] == [
        s["uses"] for s in native["steps"] if "uses" in s
    ]
    install = next(s["run"] for s in job["steps"] if "uv pip install" in s.get("run", ""))
    # 설치할 버전을 적힌 그대로의 스크립트로 풀어 pyproject의 핀과 대조한다
    read_pin = re.search(r"\.venv/bin/python -c '([^']+)'", install).group(1)
    pin = subprocess.run(
        [sys.executable, "-c", read_pin], cwd=REPO / "backend", capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert re.fullmatch(r"mlx==\d+\.\d+\.\d+", pin), pin
    data = tomllib.loads((REPO / "backend/pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["optional-dependencies"]["mlx"][0].startswith(f"{pin};")
    assert '"${pin/mlx==/mlx[cpu]==}"' in install and "--python .venv/bin/python" in install
    after_install = script.split(install, 1)[1]
    assert "uv run" not in after_install and "uv sync" not in after_install
    check, tests = after_install.strip().split("\n", 1)
    assert "import mlx.core" in check and "assert" in check, "조용한 skip을 막는 단언 스텝이 사라졌다"
    assert job["steps"][-1]["env"] == {"OCR_MLX_CPU_TESTS": "1"}
    # 같은 이름 규칙을 make test-mlx와 나눠 쓴다(목록의 완전성은 test_makefile_targets.py)
    makefile = (REPO / "Makefile").read_text(encoding="utf-8")
    assert tests.strip().startswith(".venv/bin/python -m pytest -rs tests/test_mlx_*.py")
    assert tests.strip() in makefile


def test_every_ci_job_has_a_time_limit(ci):
    """멈춘 테스트가 GitHub 기본 상한(6시간)까지 러너와 릴리스 대기를 붙잡지 않게 한다."""
    limits = {name: job.get("timeout-minutes") for name, job in ci["jobs"].items()}
    assert not [name for name, minutes in limits.items() if not minutes], limits
    # release.yml은 이 커밋의 CI를 90분까지 기다린다 — 그 안에 결론이 나야 한다
    assert max(limits.values()) < 90, limits


@pytest.mark.parametrize("name", ("backend", "backend-native"))
def test_backend_jobs_run_the_whole_suite_in_parallel(ci, name):
    """병렬화로 테스트가 빠지면 안 된다 — 경로·-k·-m 선택 없이 전체를 돌린다.

    backend는 테스트마다 나눠 준다(load): 가장 긴 파일 하나가 한 프로세스에서 전체만큼 걸린다.
    backend-native는 파일마다 나눠(loadfile) 같은 파일의 테스트를 한 프로세스에서 잇달아 돌린다.
    """
    script = _job_script(ci["jobs"][name])
    line = next(ln for ln in script.splitlines() if re.search(r"pytest .*--dist", ln))
    args = line.replace("${{ matrix.tests }}", "PART").rsplit("pytest ", 1)[1].split()
    dist = "load" if name == "backend" else "loadfile"
    assert args[:5] == ["-n", "auto", "--dist", dist, "--durations=25"], line
    # backend만 둘로 나뉜다 — 두 부분의 합이 전체인지는 아래 테스트가 본다
    rest = [a for a in args[5:] if not a.startswith("--cov")]
    assert rest == (["PART"] if name == "backend" else []), f"일부만 고르는 인자: {line}"
    assert "pytest-xdist" in script


def test_backend_parts_cover_every_test_file_exactly_once(ci):
    """나눠 돌려도 테스트가 빠지거나 두 번 돌면 안 된다 — 한쪽이 고르는 패턴을 다른 쪽이 그대로 뺀다."""
    job = ci["jobs"]["backend"]
    assert job["strategy"]["fail-fast"] is False
    assert set(job["strategy"]["matrix"]) == {"include"}
    parts = {p["part"]: p["tests"] for p in job["strategy"]["matrix"]["include"]}
    assert len(parts) == len(job["strategy"]["matrix"]["include"]) == 2
    ignore = "--ignore-glob="
    [left_out] = [t.removeprefix(ignore) for t in parts.values() if t.startswith(ignore)]
    [picked] = [t for t in parts.values() if not t.startswith(ignore)]
    assert picked == left_out and re.fullmatch(r"tests/test_[\w*\[\]-]+\.py", picked), parts
    # 셸의 glob과 pytest의 --ignore-glob이 같은 파일을 가리키고, 어느 쪽도 비지 않는다
    backend = REPO / "backend"
    every = set(backend.glob("tests/**/test_*.py"))
    chosen = set(backend.glob(picked))
    assert chosen == {f for f in every if fnmatch.fnmatch(str(f), str(backend / left_out))}
    assert chosen and every - chosen


def test_backend_coverage_is_reported_for_both_parts_together(ci):
    """한쪽만의 수치는 전체로 오해된다 — 합치는 잡만 보고서를 낸다."""
    job, combine = ci["jobs"]["backend"], ci["jobs"]["backend-coverage"]
    assert "--cov --cov-report= " in _job_script(job)
    upload = next(s for s in job["steps"] if "upload-artifact" in s.get("uses", ""))["with"]
    download = next(s for s in combine["steps"] if "download-artifact" in s.get("uses", ""))["with"]
    prefix = download["pattern"].removesuffix("*")
    assert upload["name"] == prefix + "${{ matrix.part }}" and download["merge-multiple"] is True
    data = next(s for s in job["steps"] if "--cov" in s.get("run", ""))["env"]["COVERAGE_FILE"]
    assert upload["path"] == f"backend/{data}"
    assert combine["needs"] == "backend" and "if" not in combine, "한쪽이 실패하면 합치지 않는다"
    # 파일을 하나씩 적어야 한쪽이 없을 때 실패한다. 실패한 잡만 다시 돌리는 30일 동안 데이터가 남는다
    names = [data.replace("${{ matrix.part }}", p["part"]) for p in job["strategy"]["matrix"]["include"]]
    lines = _job_script(combine).splitlines()
    at = lines.index("coverage combine " + " ".join(names))
    assert lines[at + 1:at + 3] == ["coverage report", "coverage xml"]
    assert upload["retention-days"] >= 30 and upload["if-no-files-found"] == "error"
    assert combine["steps"][-1]["uses"].startswith("actions/upload-artifact@")
    assert combine["steps"][-1]["with"] == {
        "name": "backend-coverage", "path": "backend/coverage.xml", "if-no-files-found": "error",
    }


def test_recorded_model_output_is_replayed_on_every_push_and_pull_request(ci, monkeypatch):
    """실모델이 낸 출력을 제품에 다시 통과시키는 검사가 CI와 make에 걸려 있는가.

    FakeEngine·손으로 쓴 픽스처만 돌면 후처리·병합·내보내기가 실제 v2 출력을 바꿔도 통과한다.
    """
    triggers = ci.get("on", ci.get(True))
    assert {"push", "pull_request"} <= set(triggers)
    command = "replay_unlimited2.py --check"
    found = [(job, i) for job in ci["jobs"].values()
             for i, step in enumerate(job["steps"]) if command in str(step.get("run", ""))]
    assert len(found) == 1, "재생 검사 단계가 CI에 없다"
    job, index = found[0]
    step = job["steps"][index]
    assert "if" not in job
    # pytest가 실패해도 재생 결과가 보여야 하고, 나뉜 잡 중 하나에서만 돈다
    parts = [p["part"] for p in job["strategy"]["matrix"]["include"]]
    assert step["if"] in {f"${{{{ !cancelled() && matrix.part == '{part}' }}}}" for part in parts}
    assert step["timeout-minutes"] <= 15
    # PDF 단계는 한글 폰트가 있어야 하고, 앞에서 설치한다
    assert any("fonts-noto-cjk" in str(s.get("run", "")) for s in job["steps"][:index])
    assert "uv sync --locked --extra cpu" in _job_script(job)
    makefile = (REPO / "Makefile").read_text(encoding="utf-8")
    assert re.search(r"^replay:.*\n\tcd backend && " + re.escape(step["run"]) + "$", makefile, re.M)
    assert re.search(r"^\.PHONY:(?:.*\\\n)*.*\breplay\b", makefile, re.M)
    baseline = json.loads(
        (REPO / "benchmark_docs/unlimited2/replay/baseline.json").read_text(encoding="utf-8"))
    monkeypatch.syspath_prepend(str(SCRIPTS))  # 재생 스크립트는 같은 폴더의 mock·채점 모듈을 쓴다
    documents = set(_load("replay_unlimited2").DOCUMENTS)
    assert set(baseline["expected"]) == set(baseline["minimums"]) == documents


# ─────────────────── 하네스 작업 디렉터리 격리 ───────────────────

def test_work_lock_blocks_a_concurrent_run(tmp_path):
    """포트는 갈리지만 작업 디렉터리는 안 갈린다 — 겹치면 서로의 잡을 rmtree 한다."""
    lock = verify_e2e.acquire_work_lock(tmp_path / "w")
    assert lock.is_file()
    # 살아 있는 다른 프로세스가 잡고 있는 것처럼 위조 (init pid 1은 항상 살아 있다).
    lock.write_text("1 0\n")
    with pytest.raises(SystemExit) as e:
        verify_e2e.acquire_work_lock(tmp_path / "w")
    # 종료코드 2 = 단언 실패(1)가 아니라 실행 자체를 못 함 — 감싸는 쪽이 구분해야 한다.
    assert e.value.code == 2


def test_work_lock_takes_over_a_stale_lock(tmp_path):
    """kill -9/정전으로 남은 락 때문에 다음 실행이 영영 막히면 안 된다."""
    work = tmp_path / "w"
    work.mkdir()
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    (work / verify_e2e.LOCK_NAME).write_text(f"{dead.pid} 0\n")
    lock = verify_e2e.acquire_work_lock(work)
    assert lock.read_text().split()[0] == str(os.getpid())


def test_release_work_lock_does_not_delete_someone_elses(tmp_path):
    work = tmp_path / "w"
    work.mkdir()
    lock = work / verify_e2e.LOCK_NAME
    lock.write_text("1 0\n")
    verify_e2e.release_work_lock(lock)
    assert lock.is_file(), "남의 락을 지웠다"


# ─────────────────── 목 결함 모드가 실제로 배선됐는가 ───────────────────

def test_all_mock_fault_modes_are_exercised_by_the_harness():
    """목이 제공하는 결함 모드 중 하네스가 안 도는 것이 없어야 한다.

    문서(§11.1)는 5+2종 커버리지를 주장했는데 하네스는 4종만 돌았다 —
    drop_placeholder·http429는 코드만 있고 한 번도 실행되지 않았다.
    """
    declared = set(re.findall(r"[?&]fault=([a-z0-9|_]+)", mock_llm.__doc__))
    modes = {m for group in declared for m in group.split("|")}
    assert modes, "목 docstring에서 결함 모드 목록을 못 읽었다"
    src = (SCRIPTS / "verify_e2e.py").read_text(encoding="utf-8")
    wired = set(verify_e2e._FAULT_EXPECT) | set(re.findall(r'"(http\d{3})"', src))
    assert modes <= wired, f"하네스가 안 도는 결함 모드: {sorted(modes - wired)}"


def test_mock_placeholder_vocabulary_matches_masking_module():
    """목이 `<m…>`만 알면 수식 없는 문서에서 drop_placeholder가 no-op이 된다.

    실측: 논문 6페이지의 보호 토큰은 c(인용) 23 · f(참조) 5 · u(URL) 4 · m(수식) 0.
    옛 정규식으로는 지울 것이 하나도 없어 결함 주입이 통과했다.
    """
    from app.translate.masking import _PLACEHOLDER_RE

    def kinds(pattern: str) -> set[str]:
        return set(re.search(r"\[([a-z]+)\]", pattern).group(1))

    assert kinds(mock_llm.PLACEHOLDER_RE.pattern) == kinds(_PLACEHOLDER_RE.pattern)


def test_mock_drop_placeholder_removes_non_math_placeholders():
    """접두 집합이 맞는지 동작으로도 확인한다 (정규식 리팩터에 견디게)."""
    from app.translate.masking import mask

    masked, mapping = mask("See Figure 3 and [12] at https://example.com/x for details.")
    assert mapping and not any(k[0] == "m" for k in mapping)
    dropped = mock_llm._apply_fault("drop_placeholder", masked)
    assert not mock_llm.PLACEHOLDER_RE.search(dropped), "비수식 플레이스홀더가 안 지워졌다"


def test_fault_query_route_survives_base_url_join():
    """문서가 주장하는 `?fault=` 경로가 실제로 목에 도달하는가.

    client._endpoint_url()이 base의 query를 버리도록 바뀌면 하네스의
    drop_placeholder 주입이 조용히 무력화된다(= 정상 번역이 돼 결함이 안 잡힌다).
    """
    from app.translate.client import _endpoint_url, _normalize_base_url

    base = _normalize_base_url("http://127.0.0.1:8899/v1?fault=drop_placeholder")
    url = _endpoint_url(base, "chat/completions")
    assert url == "http://127.0.0.1:8899/v1/chat/completions?fault=drop_placeholder"
    # 목 쪽 판정도 같은 문자열에 걸린다.
    path = url.split("127.0.0.1:8899", 1)[1]
    assert "fault=" in path and path.split("fault=", 1)[1].split("&")[0] == "drop_placeholder"


def test_protected_token_count_uses_the_real_masker():
    """하네스가 보호 토큰을 세는 자 — 마스킹 규칙이 바뀌어도 같은 자를 쓴다."""
    text = "See Figure 3 and [12] at https://example.com/x for details."
    assert verify_e2e.protected_token_count(text) == 3
    assert verify_e2e.protected_token_count("plain sentence") == 0


# ─────────────────── 컨테이너 하드닝 (감사 security-6·infra-docs-13) ───────────────────
# CPU 스택 실측으로 검증한 하드닝이 새 서비스 추가·리팩터에서 조용히 빠지지 않게 한다.

ALL_COMPOSE_SERVICES = (*BACKEND_SERVICES, "unlimited-ocr2")
# 같은 CPU 이미지를 쓰는 백엔드 — 쓰기 경로가 /data·/tmp뿐이다(read_only 대상). ocr-cuda도
# GPU를 직접 쓰지 않고 HTTP로 모델 서비스를 부른다. unlimited-ocr2는 드라이버 JIT·컴파일
# 캐시 쓰기를 GPU 호스트에서 확인하기 전까지 read_only를 걸지 않는다.
READ_ONLY_SERVICES = BACKEND_SERVICES


@pytest.mark.parametrize("svc", ALL_COMPOSE_SERVICES)
def test_every_compose_service_drops_all_capabilities(compose, svc):
    spec = compose["services"][svc]
    assert spec.get("cap_drop") == ["ALL"], f"{svc}: cap_drop: [ALL] 누락"
    assert "no-new-privileges:true" in spec.get("security_opt", []), f"{svc}: no-new-privileges 누락"


@pytest.mark.parametrize("svc", READ_ONLY_SERVICES)
def test_cpu_image_backends_run_with_a_read_only_root(compose, svc):
    spec = compose["services"][svc]
    assert spec.get("read_only") is True, f"{svc}: read_only 누락"
    tmpfs = spec.get("tmpfs", [])
    assert any(str(t).startswith("/tmp:") for t in tmpfs), f"{svc}: /tmp tmpfs가 없으면 업로드 스풀이 실패한다"
    assert any("/data" in str(v) for v in spec.get("volumes", [])), f"{svc}: /data는 볼륨이어야 쓴다"


@pytest.mark.parametrize("svc", BACKEND_SERVICES)
def test_backends_cap_process_count(compose, svc):
    limits = compose["services"][svc]["deploy"]["resources"]["limits"]
    assert int(limits.get("pids", 0)) > 0, f"{svc}: pids 상한 누락(fork 폭주 차단)"


@pytest.mark.parametrize("svc", BACKEND_SERVICES)
def test_hardening_keeps_the_owner_network_defaults(compose, svc):
    """하드닝은 노출 기본값을 바꾸지 않는다 — 0.0.0.0 게시·ALLOWED_HOSTS='*'는 소유자 결정이다."""
    spec = compose["services"][svc]
    assert any(str(p).startswith("${BIND_HOST:-0.0.0.0}:") for p in spec["ports"]), spec["ports"]
    assert spec["environment"]["ALLOWED_HOSTS"] == "${ALLOWED_HOSTS:-*}"


_FROM_RE = re.compile(r"^FROM\s+(\S+)", re.MULTILINE)
DOCKERFILES = ("backend/Dockerfile", "services/unlimited_ocr2/Dockerfile")


@pytest.mark.parametrize("path", DOCKERFILES)
def test_base_images_are_pinned_by_digest(path):
    """가변 태그는 재빌드마다 OS·툴체인이 바뀌어 같은 버전 라벨에 다른 이미지가 나간다."""
    text = (REPO / path).read_text(encoding="utf-8")
    images = _FROM_RE.findall(text)
    assert images, f"{path}: FROM을 못 찾았다"
    unpinned = [i for i in images if not re.search(r"@sha256:[0-9a-f]{64}$", i)]
    assert not unpinned, f"{path}: digest 미고정 베이스 {unpinned}"


@pytest.mark.parametrize("path", ("backend/Dockerfile", "services/unlimited_ocr2/Dockerfile"))
def test_digest_pinned_debian_bases_still_get_security_updates(path):
    """digest 고정만 하면 OS 보안 패치가 영구 동결된다 — apt-get upgrade와 반드시 함께 간다."""
    assert "apt-get upgrade -y" in (REPO / path).read_text(encoding="utf-8")


def test_runtime_image_code_is_read_only_and_shutdown_is_bounded():
    df = (REPO / "backend" / "Dockerfile").read_text(encoding="utf-8")
    copies = [line for line in df.splitlines() if line.startswith("COPY") and "/srv/" in line]
    assert copies and not any("--chown" in c for c in copies), f"앱 코드가 실행 사용자 소유다: {copies}"
    assert "UV_COMPILE_BYTECODE=1" in df and "compileall" in df, "바이트코드 사전 컴파일이 빠졌다"
    assert re.search(r"^USER app$", df, re.MULTILINE)
    # 열린 SSE가 graceful shutdown을 막아 SIGKILL(137)로 죽던 문제(감사 concurrency-11)
    assert "--timeout-graceful-shutdown" in df


@pytest.mark.parametrize("svc", ("unlimited_ocr2",))
def test_sidecar_locks_are_hashed_and_installed_with_hash_checking(svc):
    base = REPO / "services" / svc
    lock = (base / "requirements.lock").read_text(encoding="utf-8")
    reqs = re.findall(r"^([A-Za-z0-9._-]+)(?:==| @ )", lock, re.MULTILINE)
    assert reqs, "requirements.lock에 고정된 요구사항이 없다"
    blocks = re.split(r"\n(?=[A-Za-z0-9])", lock.split("\n", 1)[1] if lock.startswith("#") else lock)
    unhashed = [b.split()[0] for b in blocks if re.match(r"[A-Za-z0-9]", b) and "--hash=sha256:" not in b]
    assert not unhashed, f"해시 없는 요구사항: {unhashed}"
    df = (base / "Dockerfile").read_text(encoding="utf-8")
    assert "--require-hashes" in df and ("--no-deps" in df or "uv pip sync" in df) and "requirements.lock" in df


# ─────────────────── 공급망 — CI·릴리스 게이트 (감사 gap2-8·infra-docs-16~19) ───────────────────

WORKFLOWS = sorted((REPO / ".github" / "workflows").glob("*.yml"))


@pytest.mark.parametrize("wf", WORKFLOWS, ids=lambda p: p.name)
def test_every_action_is_pinned_to_a_full_commit_sha(wf):
    """태그는 다른 커밋으로 다시 밀릴 수 있다 — 버전은 주석으로만 남긴다."""
    uses = re.findall(r"^\s*-?\s*uses:\s*(\S+)", wf.read_text(encoding="utf-8"), re.MULTILINE)
    assert uses, f"{wf.name}: uses를 못 찾았다"
    loose = [u for u in uses if not u.startswith("./") and not re.search(r"@[0-9a-f]{40}$", u)]
    assert not loose, f"{wf.name}: SHA 미고정 액션 {loose}"


def test_ci_audits_dependencies_without_silent_skips(ci):
    script = _job_script(ci["jobs"]["dependency-audit"])
    assert "pip-audit" in script and "--extra cpu" in script
    # torch '+cpu' 같은 로컬 버전은 PyPI에 없어 '감사 불가'로 조용히 빠진다 — --strict가 막는다
    assert "--strict" in script
    for svc in ("unlimited_ocr2",):
        assert svc in script, f"sidecar 잠금 {svc}를 감사하지 않는다"


_ADVISORY_ID = re.compile(r"\b(?:PYSEC-\d{4}-\d+|CVE-\d{4}-\d+|GHSA(?:-[0-9a-z]{4}){3})\b")


def _audit_policy(text: str) -> tuple[set[str], set[str], set[str]]:
    """감사 스크립트 → (수용 권고 ID, 재검토 기한, pip-audit 버전 고정)."""
    block = re.search(r"\b(?:ignores|IGNORES)=\((.*?)^\s*\)", text, re.MULTILINE | re.DOTALL)
    assert block, "수용 권고 목록(ignores=(…))을 못 찾았다"
    return (
        set(_ADVISORY_ID.findall(block.group(1))),
        set(re.findall(r"\b20\d\d-\d\d-\d\d\b", text)),
        set(re.findall(r"pip-audit==[\w.]+", text)),
    )


def test_local_dependency_audit_matches_the_ci_job(ci):
    """make audit(scripts/dependency_audit.sh)는 CI 잡과 같은 수용 목록·기한·도구 버전이어야
    한다 — 한쪽만 고치면 로컬은 통과하는데 CI가 실패하거나, 만료된 수용이 로컬에 남는다."""
    ci_ids, ci_dates, ci_tool = _audit_policy(_job_script(ci["jobs"]["dependency-audit"]))
    local = (SCRIPTS / "dependency_audit.sh").read_text(encoding="utf-8")
    ids, dates, tool = _audit_policy(local)
    assert ci_ids and ids == ci_ids
    assert ci_dates == {"2027-04-01"} and dates == ci_dates
    assert ci_tool and tool == ci_tool
    for flag in ("--extra cpu", "--strict", "--no-deps"):
        assert flag in local, f"CI와 다른 감사 방식: {flag} 없음"


def test_torch_pin_reason_cites_records_that_exist():
    """근거로 든 패치 번호가 지금 벤더 기록에 없으면 재검토 때 무엇을 다시 시험할지 알 수 없다."""
    vendor = REPO / "backend/app/vendor/unlimited_ocr2/PROVENANCE.md"
    recorded = set(re.findall(r"\bP\d+\b", vendor.read_text(encoding="utf-8")))
    for rel in ("backend/pyproject.toml", ".github/workflows/ci.yml", "scripts/dependency_audit.sh"):
        text = (REPO / rel).read_text(encoding="utf-8")
        cited = set(re.findall(r"\bP\d+\b", text))
        assert cited <= recorded, f"{rel}: PROVENANCE.md에 없는 번호 {sorted(cited - recorded)}"
        for test_file in re.findall(r"\btest_\w+\.py\b", text):
            assert (REPO / "backend/tests" / test_file).is_file(), f"{rel}: {test_file}"


def test_ci_builds_and_smokes_the_image_without_pushing(ci):
    job = ci["jobs"]["docker-image"]
    build = next(s for s in job["steps"] if "build-push-action" in str(s.get("uses", "")))
    assert build["with"]["push"] is False and build["with"]["file"] == "backend/Dockerfile"
    assert "scripts/smoke_image.sh" in _job_script(job)


@pytest.fixture(scope="module")
def release() -> dict:
    yaml = pytest.importorskip("yaml", reason="PyYAML 없음 — 릴리스 계약 검사 생략")
    return yaml.safe_load((REPO / ".github/workflows/release.yml").read_text(encoding="utf-8"))


def test_release_scans_the_image_before_pushing(release):
    steps = release["jobs"]["publish-images"]["steps"]
    runs = [str(s.get("run", "")) for s in steps]
    scan = next(i for i, r in enumerate(runs) if "trivy" in r)
    push = next(i for i, r in enumerate(runs) if "docker push" in r)
    assert scan < push, "취약점 스캔이 push 뒤에 있다"
    assert "--exit-code 1" in runs[scan] and "--ignorefile" in runs[scan]
    assert re.search(r"aquasec/trivy:[\w.]+@sha256:[0-9a-f]{64}", runs[scan]), "trivy 이미지 digest 미고정"


_TRIVY_IMAGE = re.compile(r"aquasec/trivy:\S+")


def test_model_service_image_is_built_and_scanned_outside_the_gates(release):
    """CPU 이미지만 빌드하던 CI는 SGLang 이미지의 베이스·잠금 갱신이 깨져도 초록이었다.

    오래 걸리고 외부 다운로드에 기대므로 push·PR·릴리스를 막지 않는 별도 워크플로다.
    """
    yaml = pytest.importorskip("yaml", reason="PyYAML 없음 — 모델 이미지 계약 검사 생략")
    path = REPO / ".github/workflows/model-image.yml"
    assert path.is_file(), "모델 서비스 이미지를 빌드하는 워크플로가 없다"
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"schedule", "workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    (job,) = workflow["jobs"].values()
    assert "permissions" not in job and job["timeout-minutes"]
    assert job["runs-on"].startswith("ubuntu-"), "GPU 없는 호스티드 러너에서 돈다"
    script = _job_script(job)
    build = script.index("services/unlimited_ocr2/Dockerfile")
    scan = script.index("aquasec/trivy")
    assert script.index("rm -rf") < build < scan, "디스크 확보 → 빌드 → 스캔 순서여야 한다"
    assert "docker push" not in script and "login" not in str(job["steps"])
    # 릴리스 게이트와 같은 스캐너·같은 기준
    release_scan = next(
        s["run"] for s in release["jobs"]["publish-images"]["steps"] if "trivy" in s.get("run", "")
    )
    assert _TRIVY_IMAGE.findall(script) == _TRIVY_IMAGE.findall(release_scan)
    for flag in ("--severity HIGH,CRITICAL", "--ignore-unfixed", "--exit-code 1",
                 "--ignorefile /trivyignore.yaml", ".github/trivyignore.yaml:/trivyignore.yaml:ro"):
        assert flag in script and flag in release_scan, flag


def test_image_scan_accepts_the_reviewed_model_service_advisories():
    """SGLang 감사가 수용한 권고 중 수정판이 있는 것은 이미지 스캔에도 같은 버전으로 걸려야 한다 —
    빠지면 모델 이미지 스캔이 늘 빨갛고, 새 권고가 그 뒤에 묻힌다."""
    yaml = pytest.importorskip("yaml")
    audit = _load("audit_unlimited_ocr2")
    entries = yaml.safe_load((REPO / ".github/trivyignore.yaml").read_text(encoding="utf-8"))
    accepted = {(e["id"], purl): str(e["expired_at"])
                for e in entries["vulnerabilities"] for purl in e["purls"]}
    for advisory, pin in audit.ACCEPTED.items():
        package, version = pin.split("==")
        if package == "pillow":
            continue  # 수정판이 없다 — --ignore-unfixed가 뺀다. 나오면 스캔이 알려야 한다
        key = (advisory, f"pkg:pypi/{package}@{version}")
        assert accepted.get(key) == str(audit.REVIEW_BY), key


def test_release_waits_for_ci_and_ships_checksummed_assets(release):
    verify = "\n".join(str(s.get("run", "")) for s in release["jobs"]["verify-release"]["steps"])
    assert "sleep" in verify and "status != \"completed\"" in verify, "CI 진행 중이면 기다려야 한다"
    build = next(s for s in release["jobs"]["publish-images"]["steps"]
                 if "build-push-action" in str(s.get("uses", "")))
    assert "cache-to" not in build["with"], "태그 ref 캐시는 다음 태그에서 복원되지 않는다"
    assets = release["jobs"]["release-assets"]
    assert assets["permissions"] == {"contents": "write"}
    assert "SHA256SUMS" in _job_script(assets) and "gh release upload" in _job_script(assets)


def test_accepted_image_advisories_carry_a_reason_and_expiry():
    yaml = pytest.importorskip("yaml")
    entries = yaml.safe_load((REPO / ".github/trivyignore.yaml").read_text(encoding="utf-8"))
    for e in entries["vulnerabilities"]:
        assert e.get("statement") and e.get("expired_at"), f"{e['id']}: 이유·재검토 기한 누락"
        assert e.get("purls"), f"{e['id']}: purl로 현재 고정 버전에만 걸어야 한다"


# ─────────────────── 문서·스크립트 드리프트 ───────────────────

def test_security_policy_does_not_contradict_the_compose_wiring(compose):
    """SECURITY.md만 'compose가 남용 방어 변수를 전달하지 않는다'고 적어 운영자가 .env 조정을
    포기하게 만들었다(감사 security-5·infra-docs-10). 문서의 변수는 실제로 전달돼야 한다."""
    text = (REPO / "SECURITY.md").read_text(encoding="utf-8")
    assert "do not thread" not in text
    for key in ("QA_RATE_LIMIT_PER_MIN", "QA_MAX_CONCURRENT",
                "TRANSLATE_RATE_LIMIT_PER_MIN", "TRANSLATE_MAX_ACTIVE"):
        assert key in text
        for svc in BACKEND_SERVICES:
            assert key in compose["services"][svc]["environment"], f"{svc}: {key}"


def test_scripts_do_not_import_the_legacy_fitz_module():
    """app 코드와 같은 규칙 — PyMuPDF 1.28+는 `import fitz` 때 폐지 경고를 찍는다."""
    offenders = [
        f"{p.name}:{n}" for p in sorted(SCRIPTS.glob("*.py"))
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if re.match(r"\s*(import fitz\b|from fitz\b)", line)
    ]
    assert not offenders, f"레거시 fitz 임포트: {offenders}"


# ─────────────────── sidecar CI 웹 계층 = 배포 lock (감사 sidecar-6) ───────────────────



# ─────────────────── Docker 빌드 컨텍스트 (감사 infra-docs-6) ───────────────────
# .dockerignore 패턴은 .gitignore와 달리 컨텍스트 루트 기준이다 — `.env`·`data/`는 backend/.env
# (make dev가 cwd에서 먼저 찾는 실키)·backend/data(개발 서버 잡 저장소 — 사용자 PDF)를 거르지
# 못했다. BuildKit은 COPY 대상만 보내 드러나지 않았지만 레거시 빌더·넓은 COPY에서는 이미지에
# 실린다. 판정은 moby/patternmatcher 규칙을 옮긴 것이다(BuildKit `COPY . /ctx` 실측과 대조).

def _docker_pattern(pattern: str) -> re.Pattern:
    """`**`는 디렉터리 0개 이상, `*`·`?`는 '/'를 넘지 않는다."""
    out, i = "^", 0
    while i < len(pattern):
        if pattern.startswith("**", i):
            i += 2
            if pattern.startswith("/", i):
                i += 1
            out += ".*" if i == len(pattern) else "(.*/)?"
            continue
        ch = pattern[i]
        out += "[^/]*" if ch == "*" else "[^/]" if ch == "?" else re.escape(ch)
        i += 1
    return re.compile(out + "$")


def _dockerignore_rules() -> list[tuple[bool, re.Pattern]]:
    rules = []
    for raw in (REPO / ".dockerignore").read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        negate = line.startswith("!")
        pattern = posixpath.normpath(line[1:].strip() if negate else line).lstrip("/")
        assert "[" not in pattern, f"문자 클래스는 이 판정기가 다루지 않는다: {raw}"
        rules.append((negate, _docker_pattern(pattern)))
    return rules


def _docker_excludes(rel: str, rules: list[tuple[bool, re.Pattern]]) -> bool:
    """파일이나 상위 디렉터리가 걸리면 제외 — 마지막으로 일치한 규칙이 이긴다."""
    parts = rel.split("/")
    candidates = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    excluded = False
    for negate, rx in rules:
        if negate != excluded:
            continue
        if any(rx.match(c) for c in candidates):
            excluded = not negate
    return excluded


@pytest.mark.parametrize("rel", (
    ".env", "backend/.env", "backend/.env.local", "frontend/.env",
    "backend/data/jobs/0123abcd/source.pdf", "backend/data/jobs/.owner.lock",
    "data/jobs/0123abcd/source.pdf", "backend/certs/dev.pem", "backend/server.key",
    "backend/credentials/gcp.json", "backend/secrets/token", "backend/uvicorn.log",
    "backend/hf-cache/hub/blob", "backend/tmp/verify-e2e/api.log",
))
def test_docker_context_drops_dev_job_data_and_secrets_at_any_depth(rel):
    assert _docker_excludes(rel, _dockerignore_rules()), f"빌드 컨텍스트에 들어간다: {rel}"


# Node 테스트 러너 전용 매니페스트 — `COPY frontend`가 정적 서빙 루트(/srv/frontend)에 실어
# 무인증으로 공개했다(GET /package.json 200, 감사 security-4). 브라우저·서버는 쓰지 않는다.
_FRONTEND_DEV_ONLY = ("frontend/package.json", "frontend/package-lock.json")


@pytest.mark.parametrize("rel", _FRONTEND_DEV_ONLY)
def test_docker_context_drops_frontend_dev_manifests(rel):
    assert _docker_excludes(rel, _dockerignore_rules()), f"정적 루트에 실린다: {rel}"
    runtime = [REPO / "frontend" / "index.html", REPO / "frontend" / "app.js",
               *sorted((REPO / "frontend" / "js").glob("*.js"))]
    for path in runtime:                       # 런타임이 읽지 않는다는 전제
        assert "package.json" not in path.read_text(encoding="utf-8"), path
    smoke = (REPO / "scripts" / "smoke_image.sh").read_text(encoding="utf-8")
    assert "/srv/frontend/$f" in smoke and "package-lock.json" in smoke, \
        "이미지 스모크가 정적 루트의 개발 매니페스트를 검사하지 않는다"


def test_docker_context_keeps_every_build_input():
    """반대 방향 — 패턴을 넓히다(예: `**/data/`) 앱 내장 데이터(backend/app/translate/data)를 빼면
    이미지가 조용히 깨진다. Dockerfile이 COPY하는 추적 파일은 의도한 제외(frontend/tests)
    말고는 전부 컨텍스트에 남아야 한다."""
    df = (REPO / "backend" / "Dockerfile").read_text(encoding="utf-8")
    sources = [
        src
        for line in df.splitlines() if line.startswith("COPY ") and "--from=" not in line
        for src in line.split()[1:-1] if not src.startswith("--")
    ]
    assert {"backend/app", "frontend"} <= set(sources) and "native" not in sources, sources
    try:
        listed = subprocess.run(
            ["git", "-C", str(REPO), "ls-files", "-z", "--", *sources],
            capture_output=True, text=True, check=True, timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        pytest.skip("git 체크아웃이 아니다 — 추적 파일 목록 없음")
    files = [f for f in listed.split("\0") if f]
    assert any(f.startswith("backend/app/translate/data/") for f in files)
    rules = _dockerignore_rules()
    dropped = [
        f for f in files
        if _docker_excludes(f, rules)
        and not f.startswith("frontend/tests/") and f not in _FRONTEND_DEV_ONLY
    ]
    assert not dropped, f".dockerignore가 빌드 입력을 뺀다: {dropped[:10]}"


def test_gpu_preflight_uses_the_same_pci_order_and_dotenv_precedence_as_compose(
    monkeypatch, tmp_path,
):
    checker = _load("check_cuda_environment")
    env = tmp_path / ".env"
    env.write_text('export GPU_DEVICE="1" # secondary\n')
    monkeypatch.delenv("GPU_DEVICE", raising=False)
    assert checker.gpu_device(env) == "1"
    monkeypatch.setattr(checker.shutil, "which", lambda _: "nvidia-smi")
    rows = (
        "0, Model B, 8192, 50, 610.0, 12.0, 0000:12:00.0, GPU-bbb\n"
        "1, Model A, 16384, 20, 610.0, 12.0, 0000:01:00.0, GPU-aaa"
    )
    monkeypatch.setattr(checker, "_run", lambda argv: rows if len(argv) > 1 else "")
    for value, index in [("0", 1), ("1", 0), ("GPU-aaa", 1)]:
        monkeypatch.setenv("GPU_DEVICE", value)
        assert checker.gpu_device(env) == value
        assert checker.check_nvidia_smi()["gpu_index"] == index
    for value in ["0,1", "9", "-1", "GPU-"]:
        monkeypatch.setenv("GPU_DEVICE", value)
        assert checker.check_nvidia_smi() is None


def test_browser_and_release_checks_are_in_regular_ci(ci):
    mock = _job_script(ci["jobs"]["e2e-mock"])
    assert "npm run test:e2e-resilience" in mock
    assert "npm run test:e2e-markdown" in mock
    assert "scripts/verify_release.py" in _job_script(ci["jobs"]["backend"])


@pytest.mark.parametrize(("device", "override", "index", "uuid"), [
    ("0", "", 1, "GPU-aaa"),
    ("1", "", 0, "GPU-bbb"),
    ("GPU-aaa", "", 1, "GPU-aaa"),
    ("0", "0", 0, "GPU-bbb"),
    ("9", "GPU-bbb", 0, "GPU-bbb"),
    ("9", "", None, None),
    ("GPU-", "", None, None),
    ("1", "9", None, None),
])
def test_benchmark_samples_the_resolved_gpu(tmp_path, sample_pdf, monkeypatch, device, override, index, uuid):
    from types import SimpleNamespace

    from app.engine import registry

    bench = _load("benchmark_unlimited2")
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(sample_pdf)
    out = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", ["bench", "--pdf", str(pdf), "--out", str(out), "--dpi", "72"])
    monkeypatch.setenv("GPU_DEVICE", device)
    monkeypatch.setenv("BENCH_GPU", override)
    calls = []
    sampled = threading.Event()
    rows = [
        "0, Model B, 8192, 50, 610.0, 12.0, 0000:12:00.0, GPU-bbb",
        "1, Model A, 16384, 20, 610.0, 12.0, 0000:01:00.0, GPU-aaa",
    ]

    def smi(args, **kwargs):
        assert args[0] == "nvidia-smi"
        if "-i" not in args:
            return "\n".join(rows)
        target = args[args.index("-i") + 1]
        calls.append(target)
        sampled.set()
        actual = 1 if target in ("1", "GPU-aaa") else 0
        row = rows[actual].split(", ")
        if "--query-gpu=name,memory.used" in args:
            return f"{row[1]}, {row[3]}"
        return f"{row[0]}, {row[7]}, {row[6]}, {row[3]}"

    class Engine:
        def load(self):
            pass

        def capabilities(self):
            return SimpleNamespace(model_id="mock", model_revision="mock")

        def run_multi(self, paths, target, sink, cancel):
            target.mkdir(parents=True)
            if index is not None:
                assert sampled.wait(2)
            sampled.clear()
            return "sample"

        def drain_warnings(self):
            return []

    monkeypatch.setattr(bench.subprocess, "check_output", smi)
    monkeypatch.setattr(registry, "build_engine", lambda settings: Engine())
    assert bench.main() == 0
    result = json.loads((out / "measurements.json").read_bytes())
    if index is not None:
        assert set(calls) == {uuid}
        assert {row["peak_vram_mib"] for row in result["runs"]} == {20 if index else 50}
    else:
        assert not calls
        assert all(row["peak_vram_mib"] is None for row in result["runs"])
        assert result["gpu_error"]
    assert result["gpu_device"] == device
    assert result["bench_gpu"] == (override or None)
    assert result["gpu_index"] == index and result["gpu_uuid"] == uuid


def test_gpu_inventory_failure_or_ambiguous_uuid_never_chooses_first_gpu(monkeypatch):
    checker = _load("check_cuda_environment")
    monkeypatch.setenv("GPU_DEVICE", "GPU-")
    monkeypatch.setattr(checker.shutil, "which", lambda _: "nvidia-smi")
    for bad in ("malformed", "0, Model A, 8192, 50, 610.0, 12.0, 0000:12:00.0, GPU-aaa"):
        monkeypatch.setattr(checker, "_run", lambda args: bad)
        assert checker.check_nvidia_smi() is None


def test_engine_benchmark_measures_the_selected_gpu(monkeypatch):
    """GPU가 둘일 때 첫 카드가 아니라 모델을 돌리는 카드(GPU_DEVICE)의 VRAM을 잰다."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    common = _load("_smoke_common")
    rows = (
        "0, Model A, 16384, 155, 610.0, 12.0, 0000:01:00.0, GPU-aaa\n"
        "1, Model B, 16384, 11361, 610.0, 12.0, 0000:10:00.0, GPU-bbb"
    )
    asked = []

    def run(argv, **_kwargs):
        asked.append(argv[argv.index("-i") + 1])
        return SimpleNamespace(returncode=0, stdout="11361\n")

    monkeypatch.setattr(common.subprocess, "check_output", lambda *a, **kw: rows)
    monkeypatch.setattr(common.subprocess, "run", run)
    monkeypatch.delenv("BENCH_GPU", raising=False)
    monkeypatch.setenv("GPU_DEVICE", "1")
    with common.VramSampler(interval_s=60) as vram:
        pass
    assert (vram.available, vram.peak_mb, asked) == (True, 11361, ["GPU-bbb"])

    monkeypatch.setenv("GPU_DEVICE", "9")  # 확인할 수 없는 카드 — 다른 카드로 대신하지 않는다
    with common.VramSampler(interval_s=60) as vram:
        pass
    assert (vram.available, vram.peak_mb, len(asked)) == (False, 0, 1)


def test_vram_sample_rejects_wrong_or_unverified_device(monkeypatch):
    bench = _load("benchmark_unlimited2")
    selected = {"index": 1, "pci_bus_id": "0000:01:00.0", "uuid": "GPU-aaa"}
    for raw in ("0, GPU-bbb, 0000:12:00.0, 999", "1, GPU-aaa, 0000:12:00.0, 999",
                "0, GPU-aaa, 0000:01:00.0, 999", "1, GPU-aaa, 0000:01:00.0, N/A", ""):
        monkeypatch.setattr(bench.subprocess, "check_output", lambda *a, **kw: raw)
        with pytest.raises(ValueError):
            bench.sample_vram(selected)
