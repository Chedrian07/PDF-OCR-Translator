"""The OCR-only launcher cannot enable optional pickle-backed grammar caches."""

import importlib.util
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[2] / "services/unlimited_ocr2/launch.py"
    spec = importlib.util.spec_from_file_location("_test_sglang_launch", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        module, "snapshot_download", lambda *a, **kw: "/pinned/snapshot"
    )
    monkeypatch.setattr(module.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("OUTLINES_CACHE_DIR", "/untrusted/reused/cache")
    monkeypatch.setenv("SGLANG_DISABLE_OUTLINES_DISK_CACHE", "false")
    return module


@pytest.mark.parametrize("offline", [True, False])
def test_pinned_snapshot_follows_hub_offline_mode(launcher, monkeypatch, offline):
    calls = []

    def snapshot(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        return "/pinned/snapshot"

    monkeypatch.setattr(launcher.constants, "HF_HUB_OFFLINE", offline)
    monkeypatch.setattr(launcher, "snapshot_download", snapshot)
    args = launcher.command([])
    assert args[args.index("--model-path") + 1] == "/pinned/snapshot"
    assert calls == [(launcher.MODEL_ID, {
        "revision": launcher.REVISION,
        "allow_patterns": ["*.json", "*.safetensors", "*.py"],
        "local_files_only": offline,
    })]


def test_launcher_enforces_disabled_grammar_and_private_cache(launcher):
    args = launcher.command([])
    assert args[args.index("--grammar-backend") + 1] == "none"
    assert args.count("--grammar-backend") == 1
    assert "--disable-outlines-disk-cache" in args
    assert os.environ["SGLANG_DISABLE_OUTLINES_DISK_CACHE"] == "true"
    cache = Path(os.environ["OUTLINES_CACHE_DIR"])
    assert stat.S_IMODE(cache.stat().st_mode) == 0o700
    assert cache.stat().st_uid == os.getuid()
    assert list(cache.iterdir()) == []
    previous = cache
    launcher.command([])
    assert Path(os.environ["OUTLINES_CACHE_DIR"]) != previous


@pytest.mark.parametrize(
    "extra",
    [
        ["--grammar-backend", "outlines"],
        ["--grammar-backend=outlines"],
        ["--grammar-back", "outlines"],
        ["--grammar", "outlines"],
        ["--config", "untrusted.yaml"],
        ["--config=untrusted.yaml"],
        ["--disable-outlines-disk-cache=false"],
        ["--enable-disk-cache"],
        ["--model-path", "/different/model"],
    ],
)
def test_launcher_rejects_arbitrary_config_grammar_cache_and_abbreviated_overrides(
    launcher, extra
):
    with pytest.raises(SystemExit) as error:
        launcher.command(extra)
    assert error.value.code == 2


def test_launcher_allows_explicit_network_binding_without_arbitrary_forwarding(
    launcher,
):
    args = launcher.command(["--host", "0.0.0.0", "--port", "11000"])
    assert args[args.index("--host") + 1] == "0.0.0.0"
    assert args[args.index("--port") + 1] == "11000"


def test_ocr_process_and_spawned_workers_cannot_import_excluded_packages(launcher, tmp_path):
    """Exercise the deployed entry point with a stub model and no external calls."""
    (tmp_path / "huggingface_hub.py").write_text(
        "from types import SimpleNamespace\n"
        "constants = SimpleNamespace(HF_HUB_OFFLINE=True)\n"
        "def snapshot_download(*a, **kw): return '/pinned/snapshot'\n"
    )
    (tmp_path / "diskcache.py").write_text("installed = True\n")
    (tmp_path / "orjson.py").write_text("installed = True\n")
    (tmp_path / "probe.py").write_text(
        "def check():\n"
        "    for module in ('diskcache', 'orjson'):\n"
        "        try:\n"
        "            __import__(module)\n"
        "        except ModuleNotFoundError:\n"
        "            continue\n"
        "        raise AssertionError(f'{module} must be unavailable in the OCR service')\n"
    )
    package = tmp_path / "sglang"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "launch_server.py").write_text(
        "import multiprocessing, sys\n"
        "from probe import check\n"
        "assert sys.argv[sys.argv.index('--port')+1] == '11000'\n"
        "check()\n"
        "child = multiprocessing.get_context('spawn').Process(target=check)\n"
        "child.start()\n"
        "child.join(10)\n"
        "assert child.exitcode == 0\n"
    )
    env = dict(os.environ, PYTHONPATH=str(tmp_path), TMPDIR=str(tmp_path))
    subprocess.run(
        [sys.executable, "-c", "import diskcache, orjson; assert diskcache.installed and orjson.installed"],
        cwd=tmp_path, env=env, timeout=10, check=True,
    )
    result = subprocess.run(
        [sys.executable, launcher.__file__, "--port", "11000"],
        cwd=tmp_path, env=env, timeout=20, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
