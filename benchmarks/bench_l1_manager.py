# SPDX-License-Identifier: Apache-2.0
"""Compare packed and prebuilt L1 requests in separate processes.

From the repo root with LMCache and the prototype Rust wheel installed:
    PYTHONPATH=. python benchmarks/bench_l1_manager.py all --out-dir results
    python benchmarks/bench_l1_manager.py report results

Packed runs delegate to the original drivers. The two *_keys runs time
manager calls with prebuilt ObjectKey inputs, retaining real buffer and
result handling inside the managers. Neither path measures GPU transfers.
"""

# Standard
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import math
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "prototype" / "native_l1_index" / "bench"
sys.path.insert(0, str(BENCH))

# Third Party
import bench_l1_index as driver  # noqa: E402

LANES = ("rust", "python", "rust_manager", "python_keys", "rust_manager_keys")


def _metrics(result: dict) -> dict[str, float]:
    values = {
        "fill (s)": result["fill"]["seconds"],
        "fill (keys/s)": result["fill"]["keys_per_s"],
        "peak RSS after fill (MiB)": result["rss_mb_after_fill"],
        "GC tracked objects": result["gc"]["tracked_objects"],
        "GC median (ms)": result["gc"]["collect_ms_median"],
    }
    for i, value in enumerate(result["gc"]["collect_ms_all"], 1):
        values[f"GC {i} (ms)"] = value
    for method in driver.LATENCY_METHODS:
        for stat, value in result["latency"][method].items():
            values[f"{method} {stat}"] = value
    expected = {
        (op, keys, count)
        for op in ("read", "write")
        for keys in ("disjoint", "overlapping")
        for count in result["params"]["threads"]
    }
    for point in result["scaling"]:
        point_id = (point["workload"], point["key_set"], point["threads"])
        if point_id not in expected:
            raise SystemExit(f"Duplicate or unexpected scaling point {point_id}")
        expected.remove(point_id)
        label = "{workload} {key_set} {threads}T".format(**point)
        for key in ("seconds", "keys_per_s", "calls_per_s", "gc_seconds"):
            if key in point:
                values[f"{label} {key}"] = point[key]
        if point["workload"] == "write" and "committed_keys" in point:
            for field in ("attempted_keys", "committed_keys"):
                values[f"{label} {field}"] = point[field]
            values[f"{label} committed/s"] = point["committed_keys"] / point["seconds"]
    if expected:
        raise SystemExit(f"Missing scaling points in {result['impl']}: {expected}")
    return values


def _delta(label: str, current: float | None, base: float | None) -> str:
    if current is None or not base:
        return "—"
    if label.endswith(("/s)", "_per_s", "committed/s")):
        change = current - base
    elif (
        label.endswith(("_ms", "(ms)", "(MiB)", "objects", "gc_seconds"))
        or label == "fill (s)"
    ):
        change = base - current
    else:
        return "—"
    return f"{100 * change / base:+.2f}%"


def _report(folder: Path) -> str:
    runs = {
        name: json.loads(path.read_text())
        for name in LANES
        if (path := folder / f"{name}.json").is_file()
    }
    if not runs:
        raise SystemExit("No L1 benchmark results found")
    first = next(iter(runs.values()))
    for name, result in runs.items():
        if result["impl"] != name or result["params"] != first["params"]:
            raise SystemExit(f"{name}: wrong implementation or different parameters")
        if result.get("env") != first.get("env"):
            raise SystemExit(f"{name}: different environments")
    metrics = {name: _metrics(r) for name, r in runs.items()}
    # Put additional write counters next to their corresponding thread points.
    labels = dict.fromkeys(
        label for data in reversed(metrics.values()) for label in data
    )
    baselines = [name for name in runs if name != "rust_manager_keys"]
    headers = ["Metric", *runs, *(f"vs {b}" for b in baselines)]
    lines = [
        "# L1 benchmark",
        f"\nParameters `{json.dumps(first['params'])}`",
        f"\nEnvironment `{json.dumps(first['env'])}`",
        "\nDeltas compare rust_manager_keys to each baseline. Positive is better. "
        "A dash means unavailable or no meaningful percentage.",
        "\nPacked runs include benchmark input/output conversion where applicable. "
        "`*_keys` excludes key construction. Fill timing therefore differs. "
        "keys_per_s counts operations including evictions. committed/s counts "
        "successful finish_write results. gc_seconds tracks gen 2 in scaling.\n",
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
    ]
    for label in labels:
        current = metrics.get("rust_manager_keys", {}).get(label)
        cells = [
            f"{row[label]:,.6g}" if label in row else "—" for row in metrics.values()
        ]
        cells.extend(_delta(label, current, metrics[b].get(label)) for b in baselines)
        lines.append("| " + " | ".join([label, *cells]) + " |")
    return "\n".join(lines) + "\n"


def _launch(args: argparse.Namespace, name: str, folder: Path) -> None:
    script = BENCH / "bench_l1_index.py"
    if name == "rust_manager":
        script = HERE / "prototype_rust_l1_manager.py"
        name = "rust"
    elif name.endswith("_keys"):
        script = Path(__file__).resolve()
    command = [
        sys.executable,
        str(script),
        "run",
        "--impl",
        name,
        "--out-dir",
        str(folder),
    ]
    for key, value in vars(args).items():
        if key not in ("cmd", "impl", "out_dir"):
            arg = ",".join(map(str, value)) if key == "threads" else str(value)
            command.extend(["--" + key.replace("_", "-"), arg])
    subprocess.run(command, check=True)


def main() -> None:
    """Run an isolated benchmark or report comparable JSON results."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("report").add_argument("out_dir", type=Path)
    run = commands.add_parser("run")
    run.add_argument("--impl", choices=LANES, required=True)
    for sub in (run, commands.add_parser("all")):
        driver._add_run_args(sub)
        sub.set_defaults(out_dir="results")
    args = parser.parse_args()
    folder = Path(args.out_dir)
    if args.cmd == "report":
        print(_report(folder), end="")
        return
    if not __debug__:
        parser.error("The prototype driver requires asserts enabled")
    if (
        min(args.batch, args.objects, args.calls, args.hash_len) <= 0
        or args.objects % args.batch
    ):
        parser.error("Use positive sizes and whole batches")
    if args.calls * args.batch > args.objects // 2:
        parser.error("Latency evictions would reach the read set")
    if (
        not args.threads
        or min(args.threads) < 1
        or len(set(args.threads)) != len(args.threads)
    ):
        parser.error("Supply distinct positive thread counts")
    if not math.isfinite(args.scaling_seconds) or args.scaling_seconds <= 0:
        parser.error("Supply a positive scaling duration")
    if args.objects // 2 < args.batch * max(
        driver.OVERLAP_BATCHES, max(args.threads) + 1
    ):
        parser.error("Read set too small for overlapping or disjoint batches")
    if args.cmd == "run":
        if args.impl.endswith("_keys"):
            # Third Party
            from prebuilt_l1 import run_prebuilt

            run_prebuilt(args)
        else:
            _launch(args, args.impl, folder)
        return
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        for name in LANES:
            _launch(args, name, Path(tmp))
        summary = _report(Path(tmp))
        for name in LANES:
            (Path(tmp) / f"{name}.json").replace(folder / f"{name}.json")
        (folder / "summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
