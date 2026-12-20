"""Fresh-process MPFQ0003 startup and independent model sharing benchmark."""
import argparse
import csv
import ctypes
import itertools
import math
import mmap
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

from int4_deploy import write, SOURCE

FIELDS = ("load_ms", "prefill_ms", "total_ms", "load_faults", "first_faults",
          "major", "peak", "private", "token")
MODES = ("copy", "map")
TRIALS = 6


def resident(file):
    """Use mincore without reading the data. Counts Linux guest page cache only."""
    with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as region:
        count = (len(region) + mmap.PAGESIZE - 1)//mmap.PAGESIZE
        flags = (ctypes.c_ubyte*count)()
        address = ctypes.addressof(ctypes.c_char.from_buffer(region))
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.mincore(ctypes.c_void_p(address), ctypes.c_size_t(len(region)), flags):
            raise OSError(ctypes.get_errno(), "mincore")
        return sum(x & 1 for x in flags), count


def prepare(file, cold):
    if cold:
        os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    else:
        file.seek(0)
        while file.read(1024*1024):
            pass
    if not sys.platform.startswith("linux"):
        return "", ""
    pages, count = resident(file)
    if pages != (0 if cold else count):
        raise RuntimeError(f"unexpected page cache residency {pages}/{count}")
    return pages, count


def parse(line):
    values = line.strip().split(",")
    if len(values) != len(FIELDS):
        raise RuntimeError("missing startup counters")
    row = dict(zip(FIELDS, values))
    if os.name == "nt":
        row["major"] = ""
    else:
        row["private"] = ""
    return row


def sharing(command, mode, linux):
    children, counters, rows = [], [], []
    try:
        for i in range(4):
            child = subprocess.Popen([*command, mode], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True)
            children.append(child)
            counters.append(parse(child.stdout.readline()))
            if len(children) not in (1, 2, 4):
                continue
            key = "pss" if linux else "private_commit"
            for slot, (proc, data) in enumerate(zip(children, counters)):
                if linux:
                    info = Path(f"/proc/{proc.pid}/smaps_rollup").read_text().splitlines()
                    value = next(int(r.split()[1])*1024 for r in info if r.startswith("Pss:"))
                else:
                    value = int(data["private"])
                rows.append(dict(mode=mode, instances=i+1, slot=slot, metric=key,
                                 bytes=value, token=data["token"]))
    finally:
        for proc in children:
            proc.stdin.close()
        for proc in children:
            proc.wait()
    if any(p.returncode for p in children):
        raise RuntimeError("sharing worker failed")
    return rows


def measure(bench, path, out):
    linux = sys.platform.startswith("linux")
    samples = SOURCE / "samples.txt"
    rows, shared = [], []
    with path.open("rb", buffering=0) as file:
        for cache in (("cold", "warm") if linux else ("warm",)):
            for trial in range(TRIALS):
                for mode in MODES[::1 if trial % 2 == 0 else -1]:
                    pages, count = prepare(file, cache == "cold")
                    result = subprocess.check_output([bench, "startup", path, samples, mode], text=True)
                    rows.append(dict(cache=cache, trial=trial, mode=mode, resident=pages, pages=count,
                                     **parse(result)))
            print(cache, "startup complete", flush=True)
        write(out / "startup.csv", rows)
        for mode in MODES:
            shared.extend(sharing([bench, "hold", path, samples], mode, linux))
        write(out / "sharing.csv", shared)
    print("checking per-token logits", flush=True)
    result = subprocess.check_output([bench, "verify-map", path, samples], text=True)
    write(out / "logits.csv", [dict(text=t, identical_positions=n, vocab=v)
                              for t, n, v in csv.reader(result.splitlines())])


def summarize(out):
    def read(name):
        with (out / name).open(encoding="ascii") as f:
            return list(csv.DictReader(f))
    checks, runs, shared = read("logits.csv"), read("startup.csv"), read("sharing.csv")
    texts = [s.split()[1] for s in (SOURCE/"samples.txt").read_text().splitlines() if s.startswith("text ")]
    if ([r["text"] for r in checks] != texts or
            any((r["identical_positions"], r["vocab"]) != ("65", "49152") for r in checks)):
        raise ValueError("incomplete verification")
    if len({r["token"] for r in runs+shared}) != 1:
        raise ValueError("first token mismatch")
    result = []
    metric, = {r["metric"] for r in shared}
    caches = ("cold", "warm") if metric == "pss" else ("warm",)
    if len(runs) != len(caches)*TRIALS*2 or len(shared) != 14:
        raise ValueError("invalid number of samples")
    for cache, mode in itertools.product(caches, MODES):
        group = [r for r in runs if r["cache"] == cache and r["mode"] == mode]
        if [int(r["trial"]) for r in group] != list(range(TRIALS)):
            raise ValueError("invalid trials")
        for r in group:
            if metric == "pss" and (int(r["pages"]) <= 0 or
                    int(r["resident"]) != (0 if cache == "cold" else int(r["pages"]))):
                raise ValueError("invalid cache residency")
            if not math.isclose(float(r["total_ms"]), float(r["prefill_ms"])+float(r["load_ms"]), rel_tol=1e-8):
                raise ValueError("inconsistent startup timing")
        row = dict(cache=cache, mode=mode)
        for field in FIELDS[:-1]:
            unit = 2**20 if field in ("peak", "private") else 1
            row[field + ("_MiB" if unit != 1 else "")] = (
                round(statistics.median(float(r[field]) for r in group)/unit, 3) if group[0][field] else "")
        result.append(row)
    write(out / "summary.csv", result)
    totals = []
    for mode, count in itertools.product(MODES, (1, 2, 4)):
        children = [r for r in shared if r["mode"] == mode and int(r["instances"]) == count]
        if [int(r["slot"]) for r in children] != list(range(count)):
            raise ValueError("invalid sharing sample")
        totals.append(dict(mode=mode, instances=count, metric=metric,
                           total_MiB=round(sum(int(r["bytes"]) for r in children)/2**20, 3)))
    write(out / "totals.csv", totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--bench", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.bench or args.model:
        if not (args.bench and args.model):
            parser.error("measurement requires both --bench and --model")
        args.out.mkdir(parents=True, exist_ok=True)
        if sys.platform.startswith("linux"):
            # Only evict a disposable local copy, never the source or global cache.
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "weights.mpfq"
                shutil.copyfile(args.model, path)
                with path.open("rb") as file:
                    os.fsync(file.fileno())
                measure(args.bench, path, args.out)
        else:
            measure(args.bench, args.model, args.out)
    summarize(args.out)
