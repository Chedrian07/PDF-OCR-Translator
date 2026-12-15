#!/usr/bin/env python3
"""Measure the list handler on synthetic jobs, excluding JSON encoding and the network.

Run with PYTHONPATH pointing at the backend checkout to be measured.
"""

from __future__ import annotations

import json
import statistics
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from app.api import list_jobs
from app.jobs import Job, JobStore


def measure():
    rows = []
    with tempfile.TemporaryDirectory(prefix="uocr-queue-") as folder:
        store = JobStore(Path(folder))
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(store=store)))
        for size, limit in ((500, 50), (500, 500), (2000, 500), (5000, 500)):
            for index in range(len(store._jobs), size):
                job_id = f"j_{index:012x}"
                store._jobs[job_id] = Job(
                    job_id, "x.pdf", "multi", 100, store.jobs_dir / job_id,
                    submitted=True, submit_seq=index,
                )
            times = []
            for _ in range(7):
                start = time.perf_counter()
                result = list_jobs(request, limit)
                times.append((time.perf_counter() - start) * 1000)
                assert len(result["jobs"]) == limit
                assert all(
                    row["queue_position"] == int(row["job_id"][2:], 16) + 1
                    for row in result["jobs"]
                )
            rows.append({
                "size": size, "limit": limit,
                "median_ms": statistics.median(times), "times": times,
            })
    return rows


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
