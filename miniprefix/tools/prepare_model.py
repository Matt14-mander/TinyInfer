"""Download a pinned HF Llama or Qwen2 checkpoint and export native FP32 MPF.

Never invoked by CMake or inference. Tokenizer/config/license stay alongside
the native file; metadata records exact model revision and all source hashes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_format(c, names):
    qwen = c.get("model_type") == "qwen2"
    if (c.get("model_type") not in ("llama", "qwen2") or c.get("hidden_act") != "silu"
            or c.get("attention_bias", qwen) != qwen or c.get("mlp_bias", False)
            or c.get("rope_scaling") is not None or c.get("rope_interleaved", False)
            or c.get("use_sliding_window", False) or c.get("pretraining_tp", 1) != 1
            or c.get("head_dim", c["hidden_size"] // c["num_attention_heads"])
            * c["num_attention_heads"] != c["hidden_size"]):
        raise ValueError("expected unscaled split-half RoPE Llama or full-attention Qwen2")
    biases = {f"model.layers.{i}.self_attn.{proj}_proj.bias"
              for i in range(c["num_hidden_layers"]) for proj in "qkv"} if qwen else set()
    if {name for name in names if name.endswith(".bias")} != biases:
        raise ValueError("checkpoint bias tensors disagree with model_type")
    return "MPFX0002" if qwen else "MPFX0001"


def secondary_eos(source, eos):
    path = source / "generation_config.json"
    ids = json.loads(path.read_text(encoding="utf-8")).get("eos_token_id", eos) if path.exists() else eos
    ids = ids if isinstance(ids, list) else [ids]
    if eos not in ids or len(ids) > 2 or any(type(t) is not int or t < 0 for t in ids):
        raise ValueError("expected the configured EOS and at most one alternative")
    return next((t for t in ids if t != eos), -1)


def write_tensor(stream, name, tensor):
    import numpy as np
    if tensor.ndim == 2 and name != "model.embed_tokens.weight":
        tensor = tensor.T
    if tensor.ndim not in (1, 2):
        raise ValueError(f"unsupported rank: {name}")
    encoded = name.encode("utf-8")
    stream.write(struct.pack("<I", len(encoded)) + encoded)
    stream.write(struct.pack("<I", tensor.ndim))
    stream.write(struct.pack("<" + "i" * tensor.ndim, *tensor.shape))
    stream.write(struct.pack("<Q", tensor.numel() * 4))
    # Bound the conversion buffer even for Qwen's 151936-row embedding.
    rows = max(1, (4 << 20) // (tensor.shape[1] if tensor.ndim == 2 else 1))
    for start in range(0, tensor.shape[0], rows):
        data = np.asarray(tensor[start:start + rows].float().numpy(), dtype="<f4", order="C")
        if not np.isfinite(data).all():
            raise ValueError(f"nonfinite source weights: {name}")
        stream.write(memoryview(data).cast("B"))


def export_model(source, output):
    from safetensors import safe_open
    source, output = Path(source), Path(output)
    c = json.loads((source / "config.json").read_text())
    paths = sorted(source.glob("*.safetensors"))
    if len(paths) != 1:
        raise ValueError("expected exactly one safetensors file")
    with safe_open(paths[0], framework="pt", device="cpu") as reader:
        names = sorted(reader.keys())
        fmt = checkpoint_format(c, names)
        if c.get("tie_word_embeddings", False):
            names = [n for n in names if n != "lm_head.weight"]
        temp = output.with_suffix(output.suffix + ".tmp")
        try:
            with temp.open("wb") as stream:
                stream.write(fmt.encode("ascii"))
                stream.write(struct.pack("<8i2fI", c["num_hidden_layers"], c["hidden_size"], c["intermediate_size"],
                                         c["num_attention_heads"], c.get("num_key_value_heads", c["num_attention_heads"]),
                                         c["vocab_size"], c["max_position_embeddings"], c["eos_token_id"],
                                         c["rms_norm_eps"], c["rope_theta"], int(c.get("tie_word_embeddings", False))))
                if fmt == "MPFX0002":
                    stream.write(struct.pack("<i", secondary_eos(source, c["eos_token_id"])))
                stream.write(struct.pack("<I", len(names)))
                for name in names:
                    write_tensor(stream, name, reader.get_tensor(name))
            os.replace(temp, output)
            return fmt
        finally:
            if temp.exists():
                temp.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--revision", default="main", help="Resolved to immutable commit before download")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-only", action="store_true", help="Export files already in --output without network access")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    files = ["config.json", "generation_config.json", "*.safetensors", "tokenizer*",
             "merges.txt", "vocab.json", "special_tokens_map.json", "README.md", "LICENSE*"]
    if args.local_only:
        if args.revision == "main":
            parser.error("--local-only requires an explicit --revision")
        revision = args.revision
    else:
        from huggingface_hub import HfApi, snapshot_download
        revision = HfApi().model_info(args.model_id, revision=args.revision).sha
        snapshot_download(args.model_id, revision=revision, local_dir=args.output, allow_patterns=files)
    target = args.output / "model.mpf"
    fmt = export_model(args.output, target)
    metadata = {"model_id": args.model_id, "revision": revision, "format": fmt, "dtype": "float32",
                "source": {p.name: sha256(p) for pattern in files + ["model.mpf"]
                           for p in args.output.glob(pattern) if p.is_file()}, "native_bytes": target.stat().st_size}
    (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"model_id": args.model_id, "revision": revision, "native_bytes": metadata["native_bytes"]}))


if __name__ == "__main__":
    main()
