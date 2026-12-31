"""Shared CLI settings for clients of the native worker."""
import argparse
from pathlib import Path

from miniprefix.bindings.python.client import AFFINITIES, CPU_POLICIES, LATENCY_POLICIES


def parse_worker_args(parser, argv=None):
    parser.add_argument("--worker", required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    # Forward only explicit options. NativeEngine owns the Python defaults.
    group = parser.add_argument_group("Native worker options")
    keys = []

    def option(name, **kwargs):
        action = group.add_argument(name, default=argparse.SUPPRESS, **kwargs)
        keys.append(action.dest)

    option("--backend", choices=("cpu", "cpu-w8a8", "cpu-w8a8-paged", "cuda", "cuda-fp16", "cuda-bf16"),
           help="cuda uses FP32. cuda-fp16 and cuda-bf16 use FP16 paged KV.")
    option("--cuda-graphs", action="store_true", help="Replay CUDA Graphs for small decode batches")
    option("--threads", type=int, help="CPU team including caller (cpu: 1, W8A8: 4)")
    option("--affinity", choices=AFFINITIES, help="CPU placement or macOS QoS preference")
    option("--cpu-policy", choices=CPU_POLICIES, help="Thread pool waiting policy")
    option("--latency-policy", choices=LATENCY_POLICIES)
    option("--decode-target-us", type=int, help="Positive target for dynamic, joint and auto")
    option("--dense-kv-bytes", type=int, help="cpu-w8a8 dense KV budget in bytes")
    for name in ("--context", "--batch-size", "--token-budget", "--chunk-size", "--block-tokens",
                 "--kv-blocks", "--prefix-cache-blocks", "--max-waiting-requests",
                 "--max-event-slots", "--history-capacity", "--history-ttl-ms"):
        option(name, type=int)
    args = parser.parse_args(argv)
    return args, {key: getattr(args, key) for key in keys if hasattr(args, key)}
