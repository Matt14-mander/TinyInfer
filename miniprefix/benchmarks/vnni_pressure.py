"""Inspect AVX-VNNI K-loop pressure in an MSVC x64 /Gy COFF object using GNU objdump."""
import argparse
import csv
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

SYMBOLS = {"baseline": "?gemm4x32@", "r4": "??$reuse_bias@$03@",
           "r5": "??$reuse_bias@$04@", "r6": "??$reuse_bias@$05@"}


def loop_stats(text):
    # Only count the inner dot loop. Exclude vector saves in the ABI prologue,
    # the separate bias pass, the epilogue and the one/two-row remainder.
    lines = [s.strip() for s in text.splitlines() if re.match(r"^\s*[0-9a-f]+:", s)]
    index = {s.split(":")[0]: i for i,s in enumerate(lines)}
    candidates = []
    for j, line in enumerate(lines):
        branch = re.search(r"\bj(?:ne|b|l)\s+0x([0-9a-f]+)", line)
        if not branch:
            continue
        i = index.get(branch[1], j)
        body = "\n".join(lines[i:j+1])
        dots = body.count("vpdpbusd")
        if dots < 8:
            continue
        loads = len(re.findall(r"ymm\d+,YMMWORD PTR \[r[bs]p\b", body))
        stores = len(re.findall(r"YMMWORD PTR \[r[bs]p[^]]*\],ymm\d+", body))
        candidates.append(dict(start=hex(int(branch[1],16)), end=hex(int(line.split(":")[0],16)),
                               dot_instructions=dots, ymm_names=len(set(re.findall(r"\bymm\d+",body))),
                               vector_stack_loads=loads, vector_stack_stores=stores))
    if not candidates:
        raise ValueError("unrecognized dot loop, inspect disassembly manually")
    return candidates[0]


def inspect(path):
    data = path.read_bytes()
    if data[:2] != b"\x64\x86":
        raise ValueError("expected a standard AMD64 COFF object")
    headers = 20 + struct.unpack_from("<H",data,16)[0]
    symbols = subprocess.check_output(["objdump","-t",str(path)], text=True, errors="replace")
    # Disassemble the isolated COMDAT bytes to avoid unrelated section-local
    # labels confusing objdump when many sections have the same name.
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp)/"kernel.bin"
        for name, prefix in SYMBOLS.items():
            line, = [s for s in symbols.splitlines() if s.split() and s.split()[-1].startswith(prefix)]
            section = int(re.search(r"\(sec\s*(\d+)\)",line)[1])
            size, start = struct.unpack_from("<II",data,headers+40*(section-1)+16)
            binary.write_bytes(data[start:start+size])
            text = subprocess.check_output(["objdump","-D","-b","binary","-m","i386:x86-64",
                                            "-Mintel","--no-show-raw-insn",str(binary)], text=True)
            stats = loop_stats(text)
            if stats["dot_instructions"] != {"baseline":10,"r4":8,"r5":10,"r6":12}[name]:
                raise ValueError(f"unexpected {name} unrolling, inspect disassembly manually")
            yield dict(tile=name, **stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("obj",type=Path)
    rows = list(inspect(parser.parse_args().obj))
    writer = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
