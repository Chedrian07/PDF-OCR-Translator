"""작업 볼륨 백업·복원(scripts/job_volume.sh, make backup·restore) 계약.

Docker 없이 PATH의 대역 `docker`로 돈다. 대역은 받은 인자를 기록하고, 볼륨을 임시 디렉터리로,
`docker run`을 그 디렉터리에서의 `sh -c` 실행으로 바꾼다. 모르는 명령은 종료코드 99로 실패한다.
"""

import fcntl
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "job_volume.sh"
STAMP = "20260102T030405Z"

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or not all(map(shutil.which, ("bash", "tar", "flock"))),
    reason="컨테이너 안에서 도는 GNU tar·flock이 필요하다",
)

FAKE_DOCKER = r'''#!%(python)s
import json, os, subprocess, sys
from pathlib import Path

root = Path(os.environ["FAKE_DOCKER_ROOT"])
argv = sys.argv[1:]
with open(root / "calls.jsonl", "a") as log:
    log.write(json.dumps(argv) + "\n")
state = json.loads((root / "state.json").read_text())
volumes = root / "volumes"

def option(name):
    return argv[argv.index(name) + 1]

if argv == ["version"]:
    sys.exit("Cannot connect to the Docker daemon" if state.get("down") else 0)
elif argv[0] == "compose":
    assert argv[-1] == "config", argv
    project = option("-p") if "-p" in argv else os.environ.get("COMPOSE_PROJECT_NAME") or "folder"
    print(f"""name: {project}
services:
  ocr-cpu:
    environment:
      OPENAI_API_KEY: sk-must-not-be-printed
      name: decoy
    image: web:cpu
    volumes:
      - type: volume
        source: ocr-data
        target: /data
        volume: {{}}
  ocr-cuda:
    image: web:cuda
networks:
  default:
    name: {project}_default
volumes:
  hf-cache-v2:
    name: {project}_hf-cache-v2
  ocr-data:
    name: {project}_ocr-data
x-logging:
  driver: json-file""")
elif argv[:2] == ["volume", "inspect"]:
    sys.exit(0 if (volumes / argv[2]).is_dir() else 1)
elif argv[:2] == ["volume", "create"]:
    (volumes / argv[-1]).mkdir()
elif argv[:2] == ["volume", "ls"]:
    print("\n".join(sorted(p.name for p in volumes.iterdir() if p.name.endswith("_ocr-data"))))
elif argv[:2] == ["image", "inspect"]:
    sys.exit(0 if argv[2] in state["images"] else 1)
elif argv[0] == "ps":
    (key, _, volume) = option("--filter").partition("=")
    assert key == "volume", argv
    print("\n".join(state["running"].get(volume, [])))
elif argv[0] == "run":
    cwd = root / "no-volume"
    cwd.mkdir(exist_ok=True)
    if "--mount" in argv:
        mount = dict(p.partition("=")[::2] for p in option("--mount").split(","))
        assert mount["type"] == "volume" and mount["dst"] == option("-w") == "/data", argv
        cwd = volumes / mount["src"]
        assert cwd.is_dir(), "docker run would silently create an empty volume"
    assert option("--entrypoint") == "sh" and option("--pull") == "never", argv
    command = argv[argv.index("-c"):]
    assert argv[argv.index("-c") - 1] in state["images"], argv
    sys.exit(subprocess.run(["sh", *command], cwd=cwd).returncode)
else:
    sys.exit(99)
'''


class Host:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.bin = root / "bin"
        self.backups = root / "백업 폴더"
        for path in (self.bin, self.backups, root / "volumes"):
            path.mkdir(parents=True)
        self.command("docker", FAKE_DOCKER % {"python": sys.executable})
        self.command("date", f"#!/bin/sh\necho {STAMP}\n")
        self.state(images=["web:cpu"], running={})

    def command(self, name: str, text: str) -> None:
        path = self.bin / name
        path.write_text(text, encoding="utf-8")
        path.chmod(0o755)

    def state(self, **values) -> None:
        path = self.root / "state.json"
        old = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps(old | values))

    def volume(self, project: str = "folder", jobs: dict[str, str] | None = None) -> Path:
        path = self.root / "volumes" / f"{project}_ocr-data"
        (path / "hf").mkdir(parents=True)          # 모델 캐시 볼륨의 마운트 지점
        (path / "jobs").mkdir()
        (path / "jobs/.owner.lock").touch()
        for name, text in (jobs or {}).items():
            target = path / "jobs" / name / "meta.json"
            target.parent.mkdir()
            target.write_text(text, encoding="utf-8")
        return path

    def run(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        base = {k: v for k, v in os.environ.items() if not k.startswith("COMPOSE_")}
        return subprocess.run(
            args, cwd=self.root, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
            env={**base, "PATH": f"{self.bin}:{os.environ['PATH']}",
                 "FAKE_DOCKER_ROOT": str(self.root), **env},
        )

    def script(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        return self.run("bash", str(SCRIPT), *args, **env)

    def calls(self) -> list[list[str]]:
        log = self.root / "calls.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def archives(self) -> list[Path]:
        return sorted(self.backups.iterdir())


@pytest.fixture
def host(tmp_path):
    host = Host(tmp_path)
    yield host
    # 어떤 경로에서도 볼륨 삭제·정리나 스택 종료를 부르지 않는다
    for call in host.calls():
        assert not {"rm", "prune", "down", "stop", "kill"} & set(call[:2]), call


def _tree(path: Path) -> dict[str, str]:
    return {str(p.relative_to(path)): p.read_text(encoding="utf-8")
            for p in sorted(path.rglob("*")) if p.is_file() and p.name != ".owner.lock"}


JOBS = {"j_one": '{"filename": "논문.pdf"}', "j_two": "{}"}


def test_backup_then_restore_into_another_project(host):
    source = host.volume("folder", JOBS)
    (source / "jobs/j_one/meta.json").chmod(0o640)
    before = _tree(source)
    out = host.script("backup", str(host.backups))
    assert out.returncode == 0, out.stderr
    (archive,) = host.archives()
    assert archive.name == f"folder_ocr-data_{STAMP}.tar.gz"
    assert str(archive) in out.stdout and "2" in out.stdout
    assert stat.S_IMODE(archive.stat().st_mode) == 0o600, "문서 원문이 든 백업을 남이 읽는다"
    assert _tree(source) == before
    with tarfile.open(archive) as tar:
        names = tar.getnames()
    assert "./jobs/j_one/meta.json" in names
    assert not [n for n in names if n.endswith(".owner.lock") or "/hf" in n], names

    # 새 컴퓨터·새 프로젝트 이름 — 볼륨이 아직 없다. Compose가 자기 볼륨으로 알아보게 만든다
    out = host.script("-p", "moved", "restore", str(archive))
    assert out.returncode == 0, out.stderr
    target = host.root / "volumes/moved_ocr-data"
    assert _tree(target / "jobs") == _tree(source / "jobs")
    assert stat.S_IMODE((target / "jobs/j_one/meta.json").stat().st_mode) == 0o640
    assert [p.name for p in target.iterdir()] == ["jobs"], "임시 디렉터리가 남았다"
    (create,) = [c for c in host.calls() if c[:2] == ["volume", "create"]]
    assert "com.docker.compose.project=moved" in create
    assert "com.docker.compose.volume=ocr-data" in create
    assert "sk-must-not-be-printed" not in out.stdout + out.stderr


def test_restore_into_a_started_but_empty_volume(host):
    host.volume("folder", JOBS)
    assert host.script("backup", str(host.backups)).returncode == 0
    fresh = host.volume("fresh")
    out = host.script("restore", str(host.archives()[0]), COMPOSE_PROJECT_NAME="fresh")
    assert out.returncode == 0, out.stderr
    assert set(_tree(fresh / "jobs")) == {"j_one/meta.json", "j_two/meta.json"}
    assert not list(fresh.glob("before-restore-*"))


def test_helper_containers_are_confined_and_backup_never_writes_the_volume(host):
    host.volume("folder", JOBS)
    assert host.script("backup", str(host.backups)).returncode == 0
    runs = [c for c in host.calls() if c[0] == "run"]
    assert runs
    for call in runs:
        line = " ".join(call)
        for flag in ("--rm", "--network none", "--read-only", "--cap-drop ALL", "no-new-privileges"):
            assert flag in line, call
        assert "src=folder_ocr-data" in line and ",readonly" in line, call


@pytest.mark.parametrize("select", ["-p", "COMPOSE_PROJECT_NAME"])
def test_project_name_selects_the_volume(host, select):
    host.volume("folder", {"j_other": "{}"})
    host.volume("mine", JOBS)
    if select == "-p":
        out = host.script("-p", "mine", "backup", str(host.backups))
    else:
        out = host.script("backup", str(host.backups), COMPOSE_PROJECT_NAME="mine")
    assert out.returncode == 0, out.stderr
    assert [p.name for p in host.archives()] == [f"mine_ocr-data_{STAMP}.tar.gz"]
    assert not any("folder_ocr-data" in arg for call in host.calls() for arg in call)


@pytest.mark.parametrize("command", ["backup", "restore"])
def test_refuses_while_a_container_uses_the_volume(host, command):
    volume = host.volume("folder", JOBS)
    assert host.script("backup", str(host.backups)).returncode == 0
    (archive,) = host.archives()
    before = _tree(volume)
    host.state(running={"folder_ocr-data": ["folder-ocr-cuda-1"]})
    (host.root / "calls.jsonl").unlink()
    args = ["backup", str(host.backups)] if command == "backup" else ["restore", str(archive), "--replace"]
    out = host.script(*args)
    assert out.returncode == 1 and "folder-ocr-cuda-1" in out.stderr, out.stderr
    assert host.archives() == [archive] and _tree(volume) == before
    assert not any("src=folder_ocr-data" in arg for call in host.calls() for arg in call)


@pytest.mark.parametrize("select", ["folder", "-p", "COMPOSE_PROJECT_NAME"])
def test_stop_hint_targets_the_project_that_uses_the_volume(host, select):
    """안내한 명령을 그대로 붙여 넣어도 다른 프로젝트의 웹을 멈추지 않는다."""
    project = "folder" if select == "folder" else "mine"
    host.volume(project, JOBS)
    host.state(running={f"{project}_ocr-data": [f"{project}-ocr-cuda-1"]})
    args = ["-p", "mine"] if select == "-p" else []
    env = {"COMPOSE_PROJECT_NAME": "mine"} if select == "COMPOSE_PROJECT_NAME" else {}
    out = host.script(*args, "backup", str(host.backups), **env)
    assert out.returncode == 1, out.stderr
    assert f"docker compose -p {project} --profile cuda stop ocr-cpu ocr-cuda" in out.stderr


@pytest.mark.parametrize("command", ["backup", "restore"])
def test_refuses_when_a_server_owns_the_job_store(host, command):
    """확인과 실행 사이에 웹이 떠도 반쪽 백업이나 실행 중 교체가 되지 않는다."""
    volume = host.volume("folder", JOBS)
    assert host.script("backup", str(host.backups)).returncode == 0
    (archive,) = host.archives()
    before = _tree(volume)
    other = host.root / "other"
    other.mkdir()
    with open(volume / "jobs/.owner.lock") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args = ["backup", str(other)] if command == "backup" else ["restore", str(archive), "--replace"]
        out = host.script(*args)
    assert out.returncode == 1 and "사용 중" in out.stderr, out.stderr
    assert not list(other.iterdir()) and _tree(volume) == before


def test_never_overwrites_an_existing_archive(host):
    volume = host.volume("folder", JOBS)
    assert host.script("backup", str(host.backups)).returncode == 0
    (archive,) = host.archives()
    content = archive.read_bytes()
    (volume / "jobs/j_two/meta.json").write_text('{"changed": true}')
    out = host.script("backup", str(host.backups))      # 같은 시각
    assert out.returncode == 1 and archive.name in out.stderr
    assert host.archives() == [archive] and archive.read_bytes() == content


@pytest.mark.parametrize("failure", ["create", "verify"])
def test_a_failed_backup_leaves_no_archive(host, failure):
    host.volume("folder", JOBS)
    tar = shutil.which("tar")
    match = {"create": "-c*", "verify": "-d*"}[failure]
    host.command("tar", f'''#!/bin/sh
for arg; do case "$arg" in {match}) {tar} "$@"; exit 2;; esac; done
exec {tar} "$@"
''')
    out = host.script("backup", str(host.backups))
    assert out.returncode == 1 and "백업" in out.stderr
    assert host.archives() == [], "실패한 백업이 정상 백업처럼 남았다"


def test_restore_keeps_existing_jobs_unless_confirmed(host):
    volume = host.volume("folder", JOBS)
    assert host.script("backup", str(host.backups)).returncode == 0
    (archive,) = host.archives()
    shutil.rmtree(volume / "jobs/j_two")
    (volume / "jobs/j_new").mkdir()
    (volume / "jobs/j_new/meta.json").write_text("new")
    before = _tree(volume)

    out = host.script("restore", str(archive))
    assert out.returncode == 1 and "--replace" in out.stderr and "REPLACE=1" in out.stderr
    assert _tree(volume) == before

    out = host.script("restore", str(archive), "--replace")
    assert out.returncode == 0, out.stderr
    assert set(_tree(volume / "jobs")) == {"j_one/meta.json", "j_two/meta.json"}
    kept = volume / f"before-restore-{STAMP}" / "jobs"
    assert _tree(kept)["j_new/meta.json"] == "new", "기존 작업을 지웠다"
    assert kept.parent.name in out.stdout


@pytest.mark.parametrize("damage", ["truncated", "foreign", "text"])
def test_restore_rejects_a_bad_archive_before_touching_the_volume(host, damage):
    volume = host.volume("folder", JOBS)
    assert host.script("backup", str(host.backups)).returncode == 0
    (archive,) = host.archives()
    if damage == "truncated":
        archive.write_bytes(archive.read_bytes()[:-20])
    elif damage == "text":
        archive.write_text("not an archive")
    else:
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(volume / "jobs/j_one", arcname="./other/j_one")
    before = _tree(volume)
    for args in (["restore", str(archive), "--replace"], ["-p", "new", "restore", str(archive)]):
        out = host.script(*args)
        assert out.returncode == 1 and archive.name in out.stderr, out.stderr
    assert _tree(volume) == before
    assert not (host.root / "volumes/new_ocr-data").exists()


def test_a_failed_extraction_leaves_the_jobs_as_they_were(host):
    volume = host.volume("folder", JOBS)
    assert host.script("backup", str(host.backups)).returncode == 0
    before = _tree(volume)
    tar = shutil.which("tar")
    host.command("tar", f'''#!/bin/sh
for arg; do case "$arg" in -x*) {tar} "$@"; exit 2;; esac; done
exec {tar} "$@"
''')
    out = host.script("restore", str(host.archives()[0]), "--replace")
    assert out.returncode == 1 and "복원" in out.stderr
    assert _tree(volume) == before
    assert not list(volume.glob(".restore-*"))


def test_wrong_project_name_is_reported_with_the_existing_volumes(host):
    host.volume("old-folder", JOBS)
    out = host.script("backup", str(host.backups))
    assert out.returncode == 1
    assert "folder_ocr-data" in out.stderr and "old-folder_ocr-data" in out.stderr
    assert host.archives() == []
    assert not (host.root / "volumes/folder_ocr-data").exists(), "빈 볼륨을 새로 만들었다"


def test_an_unreachable_docker_is_not_reported_as_missing_data(host):
    host.volume("folder", JOBS)
    host.state(down=True)
    out = host.script("backup", str(host.backups))
    assert out.returncode == 1 and "연결하지 못했습니다" in out.stderr
    assert "볼륨이 없습니다" not in out.stderr and host.archives() == []


def test_an_empty_job_store_is_not_a_backup(host):
    host.volume("folder")
    out = host.script("backup", str(host.backups))
    assert out.returncode == 1 and "작업이 없" in out.stderr
    assert host.archives() == []


def test_uses_whichever_web_image_exists(host):
    host.volume("folder", JOBS)
    host.state(images=["web:cuda"])
    assert host.script("backup", str(host.backups)).returncode == 0
    host.state(images=[])
    out = host.script("backup", str(host.backups))
    assert out.returncode == 1 and "web:cpu" in out.stderr


@pytest.mark.parametrize("args", [
    (), ("backup",), ("backup", ""), ("restore",), ("restore", ""), ("erase", "x"),
    ("backup", "a", "b"), ("restore", "a", "--force"), ("-p",),
])
def test_wrong_usage_stops_before_docker(host, args):
    out = host.script(*args)
    assert out.returncode == 2 and "make backup" in out.stderr, out.stderr
    assert host.calls() == []


def test_missing_paths_stop_before_docker(host):
    out = host.script("backup", str(host.root / "unmounted"))
    assert out.returncode == 1 and "unmounted" in out.stderr
    assert not (host.root / "unmounted").exists()
    out = host.script("restore", str(host.root / "none.tar.gz"))
    assert out.returncode == 1 and "none.tar.gz" in out.stderr
    assert host.calls() == []


@pytest.mark.skipif(shutil.which("make") is None, reason="make 없음")
def test_make_targets_run_the_script(host):
    volume = host.volume("mine", JOBS)
    make = ("make", "-s", "-C", str(REPO))
    out = host.run(*make, "backup", f"BACKUP_DIR={host.backups}", "COMPOSE_PROJECT_NAME=mine")
    assert out.returncode == 0, out.stderr
    (archive,) = host.archives()
    refused = host.run(*make, "restore", f"ARCHIVE={archive}", "COMPOSE_PROJECT_NAME=mine")
    assert refused.returncode != 0 and "REPLACE=1" in refused.stderr
    out = host.run(*make, "restore", f"ARCHIVE={archive}", "REPLACE=1", "COMPOSE_PROJECT_NAME=mine")
    assert out.returncode == 0, out.stderr
    assert (volume / f"before-restore-{STAMP}").is_dir()
    assert host.run(*make, "backup").returncode != 0      # 폴더를 정하지 않으면 멈춘다
