"""Exercise the stateful probe with a real SmolLM2 checkpoint."""
import argparse
import subprocess
from pathlib import Path

from int4_joint import HEAD, mask, packed, prior
from int4_quality import finite


def check(exe, model, tokens):
    items = prior()
    full = frozenset(items)
    head = frozenset([HEAD])
    mixed = head | {0, 3, 6, 8, HEAD-1}
    sequence = [full, head, mixed, frozenset(), mixed, head, full]
    # Feed an invalid mask last so failure also verifies the stream error path.
    data = "".join(mask(p) + "\n" for p in sequence) + ("0"*HEAD + "x\n")
    proc = subprocess.run([exe, model / "model.mpf", tokens, "64", "joint"],
                          input=data, text=True, capture_output=True, timeout=180)
    rows = proc.stdout.splitlines()
    if (proc.returncode == 0 or "invalid joint calibration mask" not in proc.stderr
            or len(rows) != len(sequence)):
        raise RuntimeError("unexpected protocol result " + proc.stderr)
    if rows != rows[::-1]:
        raise ValueError("switching plans changed a repeated measurement")
    for p, row in zip(sequence, rows):
        size, kl = row.split()
        if int(size) != packed(items, p) or finite(kl) < 0 or (finite(kl) == 0) != (p == full):
            raise ValueError("unexpected budget or divergence")
    print("Joint probe verified across repeated masks and malformed input")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("probe", type=Path)
    args = parser.parse_args()
    check(args.probe, args.model, args.folder / "tokens.txt")
