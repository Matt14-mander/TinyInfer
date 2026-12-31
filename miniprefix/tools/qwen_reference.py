"""Build a small teacher-forced FP32 reference from the original HF weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import Qwen2Model, Qwen2RotaryEmbedding


@torch.inference_mode()
def reference(root, tokens, positions):
    # Use the Transformers eager decoder, loading one FP32 layer at a time so
    # the reference itself does not require a second 6 GB resident checkpoint.
    config = AutoConfig.from_pretrained(root, local_files_only=True)
    if config.model_type != "qwen2" or not config.tie_word_embeddings:
        raise ValueError("expected a tied Qwen2 checkpoint")
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = Qwen2Model(config).eval()
    model.rotary_emb = Qwen2RotaryEmbedding(config=config)
    with safe_open(root / "model.safetensors", framework="pt", device="cpu") as source:
        embedding = source.get_tensor("model.embed_tokens.weight")
        model.norm.load_state_dict({"weight": source.get_tensor("model.norm.weight").float()},
                                   assign=True)

        def load_layer(layer, args, prefix):
            state = {name: source.get_tensor(prefix + name).float() for name in layer.state_dict()}
            layer.load_state_dict(state, assign=True)

        def release_layer(layer, args, output):
            layer.to_empty(device="meta")

        for i, layer in enumerate(model.layers):
            prefix = f"model.layers.{i}."
            layer.register_forward_pre_hook(lambda m, args, p=prefix: load_layer(m, args, p))
            layer.register_forward_hook(release_layer)
        inputs = embedding[torch.tensor(tokens)].float().unsqueeze(0)
        hidden = model(inputs_embeds=inputs, use_cache=False).last_hidden_state[0, positions]
        logits = torch.cat([torch.nn.functional.linear(hidden, part.float())
                            for part in embedding.split(4096)], dim=-1)
        return logits.numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = args.model_dir
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "请用一句话回答，中国的首都是哪里？"}],
        add_generation_prompt=True)
    tokens = prompt + tokenizer.encode("中国的首都是北京。", add_special_tokens=False)
    positions = list(range(len(tokens) - 16, len(tokens)))
    logits = reference(root, tokens, positions)
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite reference")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, tokens=tokens, positions=positions, prompt=prompt, logits=logits,
             source_sha256=manifest["source"]["model.safetensors"])
    print(f"Reference shape {logits.shape}, top-1 IDs {logits.argmax(axis=1).tolist()}")


if __name__ == "__main__":
    main()
