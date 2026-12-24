"""사용자 문서(CHANGELOG·README·SECURITY·운영 문서) ↔ 코드·compose 대조.

업그레이드 안내가 틀리거나 빠지면 사용자는 옛 서버를 남긴 채 새 서버를 띄우고, 복원할
백업 없이 되돌아간다. v0.1.0에 있던 이름은 이미 나간 릴리스라 여기에 상수로 둔다.
"""

import re
from pathlib import Path

import pytest

from app.config import Settings

REPO = Path(__file__).resolve().parents[2]

_REMOVED_SERVICES = ("ocr-ovis", "ovisocr2", "ocr-paddle", "paddleocr-vl")
_REMOVED_VOLUMES = ("hf-cache", "ovis-hf-cache", "paddle-hf-cache", "paddle-x-cache")
_UPGRADE_HEADING = "## 0.1.0에서 업그레이드"
_UPGRADE_ANCHOR = "README.md#010에서-업그레이드"


def _read(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


def _section(text: str, heading: str) -> str:
    """heading부터 같은 깊이 이하의 다음 제목 직전까지(코드 블록 안의 '#' 줄은 제목이 아니다)."""
    lines = text.splitlines()
    assert heading in lines, f"제목이 없다: {heading}"
    start = lines.index(heading)
    depth = len(heading) - len(heading.lstrip("#"))
    fenced = False
    for end in range(start + 1, len(lines)):
        if lines[end].lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced and re.match(rf"#{{1,{depth}}} ", lines[end]):
            return "\n".join(lines[start:end])
    return "\n".join(lines[start:])


def _constant(path: str, name: str) -> str:
    match = re.search(rf"^{name} = (.+?)\s*$", _read(path), re.M)
    assert match, f"{path}: {name}"
    return match.group(1)


def _compose() -> dict:
    yaml = pytest.importorskip("yaml", reason="PyYAML 없음 — compose 대조 생략")
    return yaml.safe_load(_read("docker-compose.yml"))


def _retired_keys() -> list[str]:
    block = re.search(r'retired = tuple\("""(.*?)"""', _read("backend/app/config.py"), re.S)
    assert block, "config.py의 은퇴 키 목록을 찾지 못했다"
    return block.group(1).split()


# ── CHANGELOG ───────────────────────────────────────────────────────────────


def _breaking() -> str:
    unreleased = _section(_read("CHANGELOG.md"), "## Unreleased")
    headings = re.findall(r"^### .+$", unreleased, re.M)
    assert headings[:1] == ["### Breaking changes"], headings
    return _section(unreleased, "### Breaking changes")


def test_changelog_leads_with_the_model_switch_and_what_it_removes():
    breaking = _breaking()
    compose = _compose()
    assert not set(_REMOVED_SERVICES) & set(compose["services"]), "전제가 바뀌었다"
    assert not set(_REMOVED_VOLUMES) & set(compose["volumes"]), "전제가 바뀌었다"
    for name in ("baidu/Unlimited-OCR-2", "SGLang", *_REMOVED_SERVICES, *_REMOVED_VOLUMES,
                 *(v for v in compose["volumes"] if v != "ocr-data"),
                 "textlayer", "OvisOCR2", "PaddleOCR-VL", "8002", "8003"):
        assert f"{name}" in breaking, f"Breaking changes에 {name}이 없다"


def test_changelog_says_which_retired_settings_stop_a_docker_start():
    """compose는 은퇴 키를 컨테이너에 넘기지 않는다 — Docker 기동을 막는 것은 세 키뿐이다."""
    breaking = _breaking()
    compose = _compose()
    passed = {key for spec in compose["services"].values() for key in spec.get("environment", {})}
    retired = _retired_keys()
    assert not passed & set(retired), "전제가 바뀌었다: compose가 은퇴 키를 넘긴다"
    for key in (*retired, "OVIS_", "PADDLEOCR_"):
        assert key in breaking, f"Breaking changes에 은퇴 설정 {key}가 없다"
    docker = next((item for item in re.split(r"\n(?=- )", breaking) if "Under Docker" in item), "")
    for key in ("OCR_ENGINE", "MODEL_ID", "MODEL_REVISION"):
        assert key in passed and f"`{key}`" in docker, key


def test_changelog_does_not_announce_removed_engines_as_current_work():
    unreleased = _section(_read("CHANGELOG.md"), "## Unreleased")
    rest = unreleased.replace(_breaking(), "")
    stale = re.findall(r"textlayer|\bovis|\bpaddle|\bsidecar|OCR_REMOTE_PAGE_CONCURRENCY", rest, re.I)
    assert not stale, stale


# ── README의 업그레이드 절 ──────────────────────────────────────────────────


def test_readme_upgrade_section_is_linked_and_stops_every_old_service():
    assert _UPGRADE_ANCHOR in _section(_read("CHANGELOG.md"), "## Unreleased")
    section = _section(_read("README.md"), _UPGRADE_HEADING)
    profiles = {p for spec in _compose()["services"].values() for p in spec.get("profiles", [])}
    down = re.search(r"^\s*docker compose ((?:--profile \S+ )+)down$", section, re.M)
    assert down, "옛 체크아웃에서 모두 멈추는 명령이 없다(-v를 붙이지 않는다)"
    assert set(down.group(1).split()[1::2]) == profiles | {"ovis", "paddle"}
    assert not re.search(r"down [^\n`]*(-v\b|--volumes)", section), "볼륨을 지우면 작업이 사라진다"


def test_readme_upgrade_section_names_values_that_now_stop_the_start(monkeypatch):
    """0.1.0이 받아 주던 범위 밖 숫자도 기동을 막는다 — 예로 든 값이 실제로 거부되는지 본다."""
    section = _section(_read("README.md"), _UPGRADE_HEADING)
    sentence = next((p for p in section.split("\n\n") if "범위 밖" in p), "")
    examples = re.findall(r"`([A-Z_]+)=(-?\d+)`", sentence)
    assert examples, "업그레이드 절에 범위 밖 숫자 안내가 없다"
    for key, value in examples:
        with monkeypatch.context() as env:
            env.setenv(key, value)
            with pytest.raises(ValueError, match=key):
                Settings.from_env()


def _clamped(key: str, value: str, monkeypatch) -> float | None:
    """범위 밖 값으로 기동한 뒤 실제로 쓰이는 값. 번역만 막히면 None."""
    from app.translate import TranslateConfig, TranslateError

    with monkeypatch.context() as env:
        env.setenv("OPENAI_BASE_URL", "http://127.0.0.1:1/v1")
        env.setenv("OPENAI_MODEL", "m")
        env.setenv(key, value)
        settings = Settings.from_env()
        try:
            translate = TranslateConfig.from_env()
        except TranslateError:
            return None
    return {
        "TRANSLATE_CONCURRENCY": translate.concurrency,
        "TRANSLATE_GLOBAL_CONCURRENCY": settings.translate_global_concurrency,
        "TRANSLATE_TIMEOUT_S": translate.timeout_s,
        "TRANSLATE_MAX_RETRIES": translate.max_retries,
        "OCR_SIDECAR_MAX_RESPONSE_MB": settings.sidecar_max_response_mb,
        "OCR_SIDECAR_MODEL_WAIT_S": settings.sidecar_model_wait_s,
    }[key]


def test_docs_name_the_numbers_that_do_not_stop_the_start(monkeypatch):
    """'범위 밖 숫자는 기동이 실패한다'만 적으면, 정상 기동을 값이 적용된 증거로 읽는다."""
    changelog = next(line for line in _section(_read("CHANGELOG.md"), "## Unreleased").splitlines()
                     if line.startswith("- Out-of-range numeric settings"))
    architecture = _section(_read("docs/ARCHITECTURE.md"), "## 7. 환경변수")
    validation = architecture[architecture.index("- **기동 시 검증**"):]
    validation = validation[:validation.index("\n- **", 1)]
    for key, value, used in (
        ("TRANSLATE_CONCURRENCY", "99", 8), ("TRANSLATE_CONCURRENCY", "0", 1),
        ("TRANSLATE_GLOBAL_CONCURRENCY", "99", 8), ("TRANSLATE_GLOBAL_CONCURRENCY", "0", 1),
        ("TRANSLATE_TIMEOUT_S", "-5", 5), ("TRANSLATE_MAX_RETRIES", "-2", 0),
        ("TRANSLATE_MAX_RESPONSE_MB", "5000", None),
        ("OCR_SIDECAR_MAX_RESPONSE_MB", "0", 1), ("OCR_SIDECAR_MODEL_WAIT_S", "-1", 0),
    ):
        assert _clamped(key, value, monkeypatch) == used, (key, value)
        assert f"`{key}`" in changelog, f"CHANGELOG: {key}"
        assert f"`{key}`" in validation, f"ARCHITECTURE §7: {key}"


def test_health_example_says_which_jobs_each_counter_holds():
    """손상된 작업은 quarantined_jobs로 세는데 '삭제 결과가 불확실한 작업'이라고만 적혀 있었다."""
    architecture = _read("docs/ARCHITECTURE.md")
    health = _section(architecture, "### GET /api/health")
    quarantined, skipped = health.split('"quarantined_jobs"')[1].split('"skipped_jobs"')
    assert ".recovery" in quarantined and "meta.json" in quarantined
    assert "권한·I/O" in skipped
    # 접수를 마치지 못한 업로드는 옮기기만 하고 세지 않는다
    assert ".incoming-" not in quarantined
    restart = _section(architecture, "## 4. 처리 파이프라인").split("**재시작 시 잔여물 정리**")[1]
    counted, uploads = restart.split("\n- **")[0].split("`.incoming-j_…`")
    assert "`quarantined_jobs`" in counted and "세지 않는다" in uploads.split(". ")[0]


def test_upgrade_notes_cover_a_dev_server_behind_a_local_proxy():
    """uvicorn이 X-Forwarded-For를 읽지 않게 되어, 홉 수가 0이면 모든 사용자가 한 버킷을 쓴다."""
    note = _read("docs/ARCHITECTURE.md").split("- **프록시 배포**")[1].split("\n- **")[0]
    assert "`make dev`" in note and "`TRUSTED_PROXY_HOPS=1`" in note


def test_readme_upgrade_section_restores_before_leaving_the_new_checkout():
    """백업·복원 명령은 새 체크아웃에만 있다 — v0.1.0으로 옮긴 뒤에는 복원할 수 없다."""
    section = _section(_read("README.md"), _UPGRADE_HEADING)
    makefile = _read("Makefile")
    for target, variable in (("backup", "BACKUP_DIR"), ("restore", "ARCHIVE")):
        assert re.search(rf"^{target}:", makefile, re.M)
        assert f"make {target} {variable}=" in section
    restore = re.search(r"make restore ARCHIVE=\S+ REPLACE=1", section)
    assert restore, "되돌릴 때의 복원 명령이 없다"
    assert restore.start() < section.index("v0.1.0\n", restore.start())


# ── 코드의 상한과 같은 말 ───────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["README.md", "SECURITY.md"])
def test_live_preview_limit_matches_the_code(name):
    kib = int(_constant("backend/app/api.py", "_PREVIEW_MAX_BYTES").split("*")[0])
    text = _read(name)
    assert re.search(rf"{kib} KiB[^\n]*(\n[^\n]*)?render-preview|render-preview[^\n]*(\n[^\n]*)?{kib} KiB",
                     text), f"{name}: 라이브 미리보기 상한 {kib} KiB"
    assert "256 KiB" not in text


@pytest.mark.parametrize("name", ["README.md", "SECURITY.md"])
def test_cross_site_protection_is_described(name):
    assert "CrossSiteRequestMiddleware" in _read("backend/app/main.py"), "전제가 바뀌었다"
    text = _read(name)
    assert not re.search(r"no CSRF\s+protection|CSRF 방어도 없", text)
    assert "TRUSTED_ORIGINS" in text and "403" in text


def test_operations_doc_states_the_rescue_limits_of_the_code():
    section = _section(_read("docs/UNLIMITED_OCR_2.md"), "### 반복 생성 페이지의 영역 재처리")
    calls = _constant("backend/app/engine/sglang.py", "RESCUE_MAX_CALLS")
    cuda = int(float(_constant("backend/app/engine/sglang.py", "RESCUE_MAX_SECONDS")))
    cpu = int(float(_constant("backend/app/engine/unlimited.py", "RESCUE_MAX_SECONDS"))) // 60
    share = round(float(_constant("backend/app/pipeline/runner.py", "_RESCUE_MAX_UNREADABLE_SHARE")) * 100)
    for expected in (f"{calls}회", f"{cuda}초", f"{cpu}분", f"{share}%", "MLX"):
        assert expected in section, expected


def test_service_doc_describes_retry_and_resume():
    text = _read("docs/SERVICE_ARCHITECTURE.md")
    for name in ("/api/jobs/{id}/retry", "resume.json", ".retry/", "retry_failed", "507",
                 "작업을 읽지 못해 이번 시작에서 건너뜁니다"):
        assert name in text, name
