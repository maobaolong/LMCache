# SPDX-License-Identifier: Apache-2.0
"""CPU smoke tests for the L1 benchmark entry point."""

# Standard
from pathlib import Path
import json
import subprocess
import sys

# Third Party
import pytest

RUNNER = Path(__file__).with_name("bench_l1_manager.py")


def test_compare_l1_paths(tmp_path: Path) -> None:
    """Keep both packed adapters, direct Rust and both manager paths distinct."""
    pytest.importorskip("lmcache_l1_index_rs")
    pytest.importorskip("lmcache.v1.distributed._rust_core")
    subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "all",
            "--objects",
            "4096",
            "--batch",
            "64",
            "--calls",
            "8",
            "--threads",
            "1,2",
            "--scaling-seconds",
            "0.05",
            "--out-dir",
            str(tmp_path),
        ],
        check=True,
    )
    names = {"rust", "rust_manager", "python", "rust_manager_keys", "python_keys"}
    assert {p.stem for p in tmp_path.glob("*.json")} == names
    for name in names:
        result = json.loads((tmp_path / f"{name}.json").read_text())
        assert result["impl"] == name
        assert len(result["latency"]) == 7
        assert len(result["scaling"]) == 8
        if name.endswith("_keys"):
            for point in result["scaling"]:
                assert point["keys_per_s"] > 0
                assert point["gc_seconds"] >= 0
                if point["workload"] == "write":
                    assert 0 < point["committed_keys"] <= point["attempted_keys"]
                    work = 2 * point["attempted_keys"] + point["committed_keys"]
                    assert point["keys_per_s"] == pytest.approx(work / point["seconds"])
                    if point["key_set"] == "disjoint":
                        assert point["committed_keys"] == point["attempted_keys"]
    report = (tmp_path / "summary.md").read_text()
    assert all(name in report for name in names)
    assert "unsafe_read" in report and "p90" in report and "mean" in report
    assert "committed" in report and "GC" in report
    assert "write overlapping 2T committed/s" in report
    assert all(f"vs {name}" in report for name in names - {"rust_manager_keys"})


def test_reject_incompatible_runs(tmp_path: Path) -> None:
    """A stale JSON with different workload settings must not be compared."""
    for name, batch in (("python_keys", 64), ("rust_manager_keys", 128)):
        (tmp_path / f"{name}.json").write_text(
            json.dumps({"impl": name, "params": {"batch": batch}})
        )
    result = subprocess.run(
        [sys.executable, str(RUNNER), "report", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "different parameters" in result.stderr
