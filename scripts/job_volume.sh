#!/usr/bin/env bash
# 작업 볼륨(ocr-data) 백업·복원 — make backup / make restore가 부른다.
#
#   scripts/job_volume.sh [-p 프로젝트] backup 폴더
#   scripts/job_volume.sh [-p 프로젝트] restore 백업파일 [--replace]
#
# 볼륨은 Compose 설정에서 찾는다(-p·COMPOSE_PROJECT_NAME·.env·폴더 이름 순서 그대로). 웹 서비스가
# 볼륨을 쓰는 동안에는 멈춘다. 백업에는 업로드한 원본 PDF가 들어 있다 — 파일은 소유자만 읽는다.
# tar는 이미 받아 둔 웹 이미지 안에서 돌린다: 호스트의 tar 종류와 무관하고 새로 받는 것이 없다.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

die() { echo "오류: $*" >&2; exit 1; }
usage() {
  cat >&2 <<'EOF'
사용법:
  make backup BACKUP_DIR=/백업/폴더
  make restore ARCHIVE=/백업/폴더/파일.tar.gz [REPLACE=1]
  scripts/job_volume.sh [-p 프로젝트] backup 폴더
  scripts/job_volume.sh [-p 프로젝트] restore 백업파일 [--replace]
EOF
  exit 2
}

compose=(docker compose)
if [ "${1:-}" = -p ]; then
  [ -n "${2:-}" ] || usage
  compose+=(-p "$2")
  shift 2
fi
command="${1:-}"
path="${2:-}"
replace=0
[ -n "$path" ] || usage
case "$command:$#:${3:-}" in
  backup:2:|restore:2:) ;;
  restore:3:--replace) replace=1 ;;
  *) usage ;;
esac

if [ "$command" = backup ]; then
  [ -d "$path" ] || die "백업 폴더가 없습니다: $path"
  path="$(cd "$path" && pwd)"
else
  [ -f "$path" ] && [ -r "$path" ] || die "백업 파일을 읽을 수 없습니다: $path"
fi

# 연결이 안 되면 아래 조회가 모두 '없음'으로 보인다 — 먼저 확인한다.
docker version >/dev/null || die "Docker에 연결하지 못했습니다"

# 설정에는 API 키가 들어 있다 — 변수에만 두고 출력하지 않는다.
config="$(cd "$REPO" && "${compose[@]}" --profile cuda config)" || die "Compose 설정을 읽지 못했습니다"
config_value() {  # 최상위 절, 항목, 키 → 값 (`docker compose config`의 정규화된 들여쓰기 기준)
  awk -v top="$1:" -v item="  $2:" -v key="$3:" '
    /^[^ ]/ { in_top = ($0 == top); in_item = 0; next }
    in_top && /^  [^ ]/ { in_item = ($0 == item); next }
    in_item && /^    [^ ]/ && $1 == key { print $2; exit }' <<<"$config" | tr -d "\"'"
}
project="$(awk '$1 == "name:" && /^name:/ { print $2; exit }' <<<"$config" | tr -d "\"'")"
volume="$(config_value volumes ocr-data name)"
[ -n "$project" ] && [ -n "$volume" ] || die "Compose 설정에서 ocr-data 볼륨을 찾지 못했습니다"

image=""
images="$(config_value services ocr-cpu image) $(config_value services ocr-cuda image)"
for candidate in $images; do
  if docker image inspect "$candidate" >/dev/null 2>&1; then image="$candidate"; break; fi
done
[ -n "$image" ] || die "웹 이미지가 없습니다($images). 먼저 docker compose build ocr-cpu 를 실행하세요"

volume_exists() { docker volume inspect "$volume" >/dev/null 2>&1; }

in_container() {  # 마운트(빈 값 = 없음), sh 스크립트, 인자… — 이미지의 비루트 사용자로 돈다
  local mount="$1" script="$2"
  shift 2
  docker run --rm -i --pull never --network none --read-only --cap-drop ALL \
    --security-opt no-new-privileges:true ${mount:+--mount "$mount" -w /data} \
    --entrypoint sh "$image" -c "$script" sh "$@"
}
data="type=volume,src=$volume,dst=/data"

# 웹 서버와 같은 락(backend/app/owner_lock.py) — 아래 docker ps 확인 뒤에 웹이 떠도 겹치지 않는다.
# shellcheck disable=SC2016
LOCK='set -e
if [ -e jobs/.owner.lock ]; then exec 9<jobs/.owner.lock; flock -n 9 || exit 75; fi
'
explain() {  # 컨테이너 종료코드 → 멈춘 이유
  [ "$1" != 75 ] || die "다른 서버가 작업 저장소를 사용 중입니다. 웹 서비스를 멈춘 뒤 다시 실행하세요"
  [ "$1" != 73 ] || die "확인하는 사이에 볼륨에 작업이 생겼습니다. 복원하지 않았습니다"
}

require_stopped() {
  local users
  users="$(docker ps --filter "volume=$volume" --format '{{.Names}}')"
  [ -z "$users" ] || die "볼륨 $volume 을 사용 중인 컨테이너가 있습니다: ${users//$'\n'/, }
  docker compose -p $project --profile cuda stop ocr-cpu ocr-cuda 로 멈춘 뒤 다시 실행하세요"
}

list_jobs() {
  in_container "$data,readonly" \
    'if [ -d jobs ]; then find jobs -mindepth 1 -maxdepth 1 ! -name .owner.lock; fi' </dev/null
}
count_jobs() { grep -c '/j_[^/]*$' <<<"$1" || true; }

stamp="$(date -u +%Y%m%dT%H%M%SZ)"

backup() {
  local archive="$path/${volume}_$stamp.tar.gz" jobs status=0
  if ! volume_exists; then
    die "작업 볼륨이 없습니다: $volume
  다른 프로젝트 이름으로 실행했다면 COMPOSE_PROJECT_NAME(또는 -p)으로 지정하세요. 있는 볼륨:
$(docker volume ls --filter label=com.docker.compose.volume=ocr-data --format '{{.Name}}' | sed 's/^/    /')"
  fi
  require_stopped
  [ ! -e "$archive" ] || die "같은 이름의 백업이 이미 있습니다: $archive"
  jobs="$(list_jobs)" || die "작업 볼륨을 읽지 못했습니다: $volume"
  [ -n "$jobs" ] || die "백업할 작업이 없습니다: $volume"

  partial="$(mktemp "$path/.ocr-backup.XXXXXX")" || die "백업 폴더에 쓸 수 없습니다: $path"
  trap 'rm -f "$partial"' EXIT
  echo "백업 중: $volume"
  in_container "$data,readonly" \
    "$LOCK"'tar --numeric-owner --exclude=./jobs/.owner.lock -czf - ./jobs' \
    </dev/null >"$partial" || status=$?
  explain "$status"
  [ "$status" = 0 ] || die "백업을 만들지 못했습니다(종료코드 $status)"
  # 압축을 끝까지 풀어 볼륨의 파일과 내용까지 대조한다.
  in_container "$data,readonly" "$LOCK"'tar --numeric-owner -dzf -' <"$partial" >&2 || status=$?
  explain "$status"
  [ "$status" = 0 ] || die "백업이 볼륨의 내용과 다릅니다. 저장하지 않았습니다"
  # noclobber: 그사이 생긴 같은 이름의 파일도 덮어쓰지 않는다.
  (set -C; : >"$archive") 2>/dev/null || die "같은 이름의 백업이 이미 있습니다: $archive"
  mv -f "$partial" "$archive"
  echo "백업 완료: $archive (작업 $(count_jobs "$jobs")개, $(du -h "$archive" | cut -f1))"
}

restore() {
  local names jobs="" status=0
  echo "백업 확인 중: $path"
  names="$(in_container "" 'tar -tzf -' <"$path")" || die "백업 파일이 손상되었습니다: $path"
  if [ -z "$names" ] || grep -qv '^\./jobs/' <<<"$names"; then
    die "이 명령으로 만든 작업 백업이 아닙니다: $path"
  fi
  if volume_exists; then
    require_stopped
    jobs="$(list_jobs)" || die "작업 볼륨을 읽지 못했습니다: $volume"
    if [ -n "$jobs" ] && [ "$replace" = 0 ]; then
      die "볼륨 $volume 에 이미 작업이 있습니다($(count_jobs "$jobs")개). 바꾸려면 REPLACE=1(또는 --replace)을 붙이세요
  기존 작업은 지우지 않고 볼륨 안 before-restore-$stamp 폴더로 옮깁니다"
    fi
  else
    # Compose가 자기 볼륨으로 알아보게 하는 라벨이다.
    docker volume create --label "com.docker.compose.project=$project" \
      --label com.docker.compose.volume=ocr-data "$volume" >/dev/null
  fi
  echo "복원 중: $volume"
  # 옆에 다 푼 다음 이름만 바꾼다 — 도중에 실패하면 기존 작업은 그대로다.
  # shellcheck disable=SC2016
  in_container "$data" "$LOCK"'
    stage=".restore-$1"; aside="before-restore-$1"
    mkdir "$stage"
    trap '\''rm -rf "$stage"'\'' EXIT
    tar -xpzf - -C "$stage"
    if [ -d jobs ]; then
      if [ -n "$(find jobs -mindepth 1 -maxdepth 1 ! -name .owner.lock)" ]; then
        [ "$2" = 1 ] || exit 73
        mkdir "$aside"
        mv jobs "$aside/"
      else
        rm -f jobs/.owner.lock
        rmdir jobs
      fi
    fi
    mv -T "$stage/jobs" jobs' "$stamp" "$replace" <"$path" || status=$?
  explain "$status"
  [ "$status" = 0 ] || die "복원하지 못했습니다(종료코드 $status). 백업 파일은 그대로 있습니다"
  echo "복원 완료: $volume (작업 $(grep -c '^\./jobs/j_[^/]*/$' <<<"$names" || true)개)"
  if [ -n "$jobs" ]; then
    echo "기존 작업은 볼륨 안 before-restore-$stamp 폴더에 있습니다. 필요 없으면 아래 명령으로 지웁니다."
    echo "  docker run --rm -v $volume:/data --entrypoint rm $image -rf /data/before-restore-$stamp"
  fi
}

"$command"
