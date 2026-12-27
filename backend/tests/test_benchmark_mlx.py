"""scripts/benchmark_mlx.py의 계약 — 가중치·mlx 없이 도는 부분(인자·집계·상한·비교·종료코드)."""

import argparse
import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pymupdf  # noqa: F401 — capsys 안에서 처음 임포트하면 곧 닫힐 stdout을 붙잡아 다른 테스트가 깨진다
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/benchmark_mlx.py"


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    spec = importlib.util.spec_from_file_location("_benchmark_mlx", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_page_ranges(bench):
    assert bench.parse_pages("3, 1-2,2") == [1, 2, 3]
    for bad in ("0", "3-1", "a", "1,", ""):
        with pytest.raises(argparse.ArgumentTypeError):
            bench.parse_pages(bad)


def test_missing_mlx_or_weights_is_refused_before_measuring(bench, monkeypatch, capsys):
    """잴 수 없는 머신이 0이나 추적 덤프로 끝나면 안 된다 — 2 = 측정을 시작하지 못함."""
    import require_hf_snapshot
    from app.engine import unlimited_mlx

    monkeypatch.setattr(unlimited_mlx, "mlx_unavailable_reason", lambda: "Apple Silicon 전용")
    assert bench.main([]) == 2
    assert "Apple Silicon 전용" in capsys.readouterr().err
    monkeypatch.setattr(unlimited_mlx, "mlx_unavailable_reason", lambda: None)
    monkeypatch.setattr(require_hf_snapshot, "find_snapshot", lambda: ("model", "f" * 40, None))
    assert bench.main([]) == 2
    assert "HF 캐시에 없다" in capsys.readouterr().err


def _call(start, stamps):
    ids = list(range(len(stamps)))
    return start, stamps, SimpleNamespace(prompt_length=10, token_ids=ids, finish_reason="eos")


def test_token_clock_keeps_the_engine_callback(bench):
    seen = []

    def generate(*args, on_token=None, **kwargs):
        for token in (5, 6, 1):
            on_token(token)
        return SimpleNamespace(token_ids=[5, 6, 1])

    inference = SimpleNamespace(generate=generate)
    calls = bench.clock_tokens(inference)
    assert inference.generate("model", on_token=seen.append).token_ids == [5, 6, 1]
    assert seen == [5, 6, 1] and len(calls) == 1 and len(calls[0][1]) == 3


def test_run_summary_does_not_count_the_gap_between_chunks(bench):
    row = bench.summarize_calls([_call(0.0, [1.0, 1.005, 1.010]), _call(5.0, [7.0, 7.005])], pages=4, seconds=8.0)
    assert row["ttft_s"] == 2.0  # 가장 느린 청크
    assert row["ms_per_token"] == 5.0 and row["ms_per_1k"] == [[5.0], [5.0]]
    assert row["seconds_per_page"] == 2.0 and row["generated_tokens"] == [3, 2]


def test_decode_pool_is_reported_apart_from_prefill(bench):
    """프리필의 임시 버퍼(정상, 수 GB)가 디코드 중 쌓이는 풀(결함)을 가리지 않게 한다."""
    calls = [_call(0.0, [1.0, 2.0])]
    samples = [(0.5, 2.4, 10.7), (1.5, 0.1, 8.9), (2.5, 0.6, 8.0)]
    assert bench.memory_peaks(samples, calls) == {
        "pool_prefill_gb": 2.4, "pool_gb": 0.1, "footprint_gb": 10.7}


def test_a_run_without_a_sample_during_decode_is_not_measured(bench):
    with pytest.raises(RuntimeError, match="표본"):
        bench.memory_peaks([(0.5, 0.2, 8.0)], [_call(0.0, [1.0, 2.0])])


def test_a_memory_sampler_that_dies_fails_the_run(bench):
    sampler, taken = bench.MemorySampler(interval=0.001), []

    def sample():
        taken.append(1)
        if len(taken) > 1:
            raise OSError("proc_pid_rusage")

    sampler.sample = sample
    with pytest.raises(RuntimeError, match="메모리"), sampler:
        sampler._thread.join(timeout=5)


def _report(**summary):
    values = {"load_s": 2.0, "warmup_s": 0.5, "ttft_s": 1.0, "ms_per_token": 5.0, "seconds_per_page": 5.0,
              "mlx_peak_gb": 8.0, "pool_prefill_gb": 2.0, "pool_gb": 0.1, "footprint_gb": 8.5}
    return {"commit": "a", "dtype": "bfloat16", "chip": "M", "mlx": "0", "macos": "1", "pages": [1, 2],
            "summary": values | summary, "runs": [{"containment": [0.99, None]}]}


def test_speed_is_the_best_run_and_memory_the_worst(bench):
    slow, fast = _report()["summary"], _report(ms_per_token=4.0, ttft_s=1.2, pool_gb=0.3)["summary"]
    summary = bench.summarize_runs([slow, fast])
    assert (summary["ms_per_token"], summary["ttft_s"], summary["pool_gb"]) == (4.0, 1.0, 0.3)


def test_limits_fail_on_excess_and_on_missing_values(bench):
    summary = _report(pool_gb=34.7, ms_per_token=None)["summary"]
    assert bench.limit_errors(summary, {"ms_per_token": None, "ttft_s": 1.0, "pool_gb": None}) == []
    errors = bench.limit_errors(summary, {"ms_per_token": 6.0, "ttft_s": 1.0, "pool_gb": 0.5})
    assert [error.split()[0] for error in errors] == ["ms_per_token", "pool_gb"]


def test_comparison_prints_ratios_and_containment_drops(bench):
    old = _report()
    new = copy.deepcopy(_report(ms_per_token=15.0, pool_gb=0.0))
    new["runs"][0]["containment"] = [0.90, None]
    text = "\n".join(bench.comparison(old, new))
    assert "3.00배" in text and "0.00배" in text and "1쪽 0.9900→0.9000" in text
    assert "하락" not in "\n".join(bench.comparison(old, old))


@pytest.fixture
def ready(monkeypatch, bench, tmp_path):
    """mlx와 가중치가 있는 것으로 보이게 한다 — 모델을 올리기 전에 거절하는 입력만 시험한다."""
    import require_hf_snapshot
    from app.engine import unlimited_mlx

    monkeypatch.setattr(bench.importlib.metadata, "version", lambda name: "0")
    monkeypatch.setattr(unlimited_mlx, "mlx_unavailable_reason", lambda: None)
    monkeypatch.setattr(require_hf_snapshot, "find_snapshot", lambda: ("model", "f" * 40, tmp_path))


@pytest.mark.parametrize("content", ["{", "{}", "null", "3", '"x"', json.dumps({"summary": {}, "pages": [1]})])
def test_an_unusable_earlier_file_is_refused_before_loading_the_model(bench, ready, tmp_path, content):
    earlier = tmp_path / "before.json"
    earlier.write_text(content)
    assert bench.main(["--compare", str(earlier)]) == 2


def test_a_missing_output_folder_is_refused_before_measuring(bench, ready, tmp_path, capsys):
    """다 잰 뒤에 쓰기가 실패하면 결과를 잃는다."""
    assert bench.main(["--json", str(tmp_path / "none/after.json")]) == 2
    assert "폴더가 없다" in capsys.readouterr().err


def test_a_file_that_is_not_a_pdf_is_refused(bench, ready, tmp_path, capsys):
    broken = tmp_path / "broken.pdf"
    broken.write_text("not a pdf")
    assert bench.main(["--pdf", str(broken)]) == 2
    assert "그리지 못했다" in capsys.readouterr().err
