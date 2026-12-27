#!/usr/bin/env bash
# 의존성 취약점 감사 — CI dependency-audit 잡(.github/workflows/ci.yml)과 같은 검사를
# 로컬에서 돌린다 (= make audit). 네트워크(PyPI·OSV 권고 DB)가 필요하다.
#
#   1) backend uv.lock — 배포 이미지와 같은 cpu extra 집합을 pip-audit --strict로
#   2) sidecar 잠금(services/*/requirements.lock)
#      커스텀 SGLang 휠은 SHA-256·METADATA를 검증하고 정확한 버전으로 OSV 조회
#      (이쪽의 수용 권고는 scripts/audit_unlimited_ocr2.py의 ACCEPTED에 있다)
#
# 한쪽이 실패해도 둘 다 돌리고, 하나라도 실패하면 1로 끝난다.
#
# 수용한 권고(IGNORES)와 재검토 기한(DEADLINE)은 CI 잡과 **같은 목록**이어야 한다 —
# backend/tests/test_ci_ops_contracts.py가 두 곳의 일치를 강제한다. 바꿀 때는 ci.yml과
# .github/trivyignore.yaml(이미지 쪽 같은 기한·이유)도 함께 고친다.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIP_AUDIT="pip-audit==2.10.1"
DEADLINE="2027-04-01"
IGNORES=(
  # torch 2.10.0 — v1 벤더 패치를 이 버전에서 검증했고 v2도 이 버전으로 돌려 고정(backend/pyproject.toml 주석)
  PYSEC-2025-194   # CVE-2025-3000 jit.script 메모리 손상: 벤더 quick_gelu 정의만 script, 업로드 입력 미도달
  PYSEC-2026-139   # CVE-2026-4538 pt2 로딩 역직렬화: 가중치는 safetensors로만 읽는다(.pt/.pt2 없음)
  # transformers 4.57.1 — 벤더 모델 코드가 4.57.1 API에 묶여 고정. 리비전 SHA 고정·신뢰 저장소만
  PYSEC-2025-217   # CVE-2025-14929 X-CLIP 체크포인트 변환 스크립트: 쓰지 않는다
  PYSEC-2025-218   # CVE-2025-14930 GLM4 로딩 경로: GLM4를 로드하지 않는다
  PYSEC-2026-2288  # CVE-2026-1839 Trainer._load_rng_state의 torch.load: Trainer를 쓰지 않는다
  PYSEC-2026-2289  # CVE-2026-4372 config의 원격 attn 구현 로드: 리비전 SHA 고정 저장소만 로드
  PYSEC-2026-2290  # CVE-2026-5241 LightGlue trust_remote_code 우회: LightGlue를 로드하지 않는다
  PYSEC-2026-3929  # CVE-2026-9856 save_pretrained chat_template 경로 탈출: 저장하지 않는다
  CVE-2026-80047   # load_custom_generate 신뢰 확인 전 원격 파일 기록: custom_generate 미사용
  CVE-2026-145808  # transformers serve의 /load_model이 모델 고정을 무시: serve 명령을 쓰지 않는다
  # pillow 13.0.0 — 수정판이 아직 없다. 나오면 올리고 아래 줄을 지운다
  CVE-2026-137940  # ImageMath 정수 나눗셈(INT32_MIN / -1) 크래시: ImageMath를 쓰지 않는다
)

command -v uv >/dev/null || { echo "uv가 필요합니다 — https://docs.astral.sh/uv/" >&2; exit 2; }

[[ "$(date -u +%F)" < "$DEADLINE" ]] \
  || { echo "수용 권고 재검토 기한($DEADLINE)이 지났다 — 다시 판단하고 ci.yml과 함께 날짜를 옮긴다" >&2; exit 1; }

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

args=()
for id in "${IGNORES[@]}"; do args+=(--ignore-vuln "$id"); done

echo "== backend (uv.lock · cpu extra)"
(cd "$REPO/backend" && uv export --quiet --frozen --no-hashes --extra cpu --no-emit-project \
  -o "$tmp/req.raw.txt")  # --quiet: -o를 줘도 stdout에 전체 목록을 다시 찍는다
# torch CPU 휠의 로컬 버전(+cpu)은 PyPI에 없어 '감사 불가'로 조용히 빠진다 — 로컬 표기를 떼어
# 같은 릴리스로 감사하고, --strict로 그런 누락 자체를 실패시킨다. (sed -i는 BSD/GNU가 달라 쓰지 않는다)
sed -E 's/^([A-Za-z0-9._-]+==[^ ;+]+)\+[A-Za-z0-9._]+/\1/' "$tmp/req.raw.txt" > "$tmp/req.txt"
status=0
uvx "$PIP_AUDIT" -r "$tmp/req.txt" --disable-pip --no-deps --strict "${args[@]}" || status=1

echo "== services/unlimited_ocr2"
python3 "$REPO/scripts/audit_unlimited_ocr2.py" || status=1
exit "$status"
