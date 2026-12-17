"""Compare labeled Prefill NLL with independent P10.6.3 teacher-forced Decode."""
import argparse
import math
from pathlib import Path
import subprocess
import tempfile

import int4_quality as quality
from int4_joint import HEAD, mask, packed, prior
from int4_objective import FROZEN


def check(exe, model, folder):
    from tokenizers import Tokenizer
    from int4_objective import examples

    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    raw = (folder / "calibration.txt").read_text(encoding="utf-8").splitlines()
    expected = [row for line in raw for row in examples(tok.encode(line, add_special_tokens=False).ids)]
    actual = [list(map(int, r.split())) for r in (folder / "targets.txt").read_text().splitlines()]
    if actual != expected:
        raise ValueError("frozen calibration targets differ from tokenizer output")
    # The prior sweep used a G64 W4A8 plan with only the head restored.
    losses = {(r["text"], int(r["position"])): r for r in quality.read(FROZEN / "loss.csv")
              if r["variant"] == "g64_head"}
    texts = quality.frozen_texts(FROZEN)
    samples = [(key, pos) for key in ("english", "market", "python") for pos in (1, 16, 32, 64)]
    lines = []
    for key, pos in samples:
        ids = texts[key][:pos+1]
        if ids[-1] != int(losses[key, pos]["target"]):
            raise ValueError("old target mismatch")
        lines.append(" ".join(map(str, ids)))
    nll = math.fsum(float(losses[k]["nll"]) for k in samples) / len(samples)
    items = prior()
    head, full = mask({HEAD}), mask(items)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "labeled.txt"

        def run(data):
            path.write_text(data, encoding="ascii")
            return subprocess.run([exe, model / "model.mpf", path, "64", "labeled"],
                                  input=f"{head}\n{full}\n{head}\n", capture_output=True,
                                  text=True, timeout=180)

        result = run("\n".join(lines))
        if result.returncode:
            raise RuntimeError(result.stderr)
        first, reference, last = result.stdout.splitlines()
        size, kl, loss = first.split()
        if (first != last or int(size) != packed(items, {HEAD}) or quality.finite(kl) <= 0
                or quality.finite(reference.split()[1]) != 0
                or not math.isclose(quality.finite(loss), nll, rel_tol=1e-6)):
            raise ValueError(f"expected {nll}, got {result.stdout}")
        print(f"Decode NLL {nll:.10f}, labeled Prefill NLL {loss}")
        for bad, error in (("1", "prefix and one target"), ("1 49152", "invalid calibration target")):
            result = run(bad)
            if not result.returncode or error not in result.stderr:
                raise ValueError("bad target accepted or wrong failure")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("probe", type=Path)
    args = parser.parse_args()
    check(args.probe, args.model, args.folder)
