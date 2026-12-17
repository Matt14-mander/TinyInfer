"""Summarize independent checkpoint_bench panel64/k4 runs in MiB and ms."""
import csv
from pathlib import Path
from statistics import median
import sys


def report(path):
    with path.open(encoding="ascii", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if sorted(row["mode"] for row in rows) != ["k4"] * 4 + ["panel64"] * 4:
        raise ValueError("expected four independent runs per layout")
    for field in ("packed_bytes", "workspace_bytes"):
        if len({int(r[field]) for r in rows}) != 1:
            raise ValueError(f"size mismatch in {field}")
    print("mode packed_MiB workspace_KiB load_peak_MiB run_peak_MiB load_ms prepare_ms")
    for mode in ("panel64", "k4"):
        samples = [r for r in rows if r["mode"] == mode]

        def mid(field):
            return median(float(r[field]) for r in samples)

        print(mode, *(f"{value:.4f}" for value in (
            mid("packed_bytes") / 2**20, mid("workspace_bytes") / 1024,
            mid("load_peak_bytes") / 2**20, mid("run_peak_bytes") / 2**20,
            mid("load_ms"), mid("prepare_ms"))))


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("memory.csv"))
