"""Regenerate the static decoder fixture and independent ONNX reference outputs."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator


def build(positions=3, vocab=5, hidden=4, ffn=8):
    rng = np.random.default_rng(731)
    nodes, constants = [], []

    def constant(name, values):
        constants.append(numpy_helper.from_array(np.asarray(values, dtype=np.float32), name))
        return name

    def weight(name, rows, cols):
        return constant(name, rng.integers(-12, 13, size=(rows, cols)) / 16)

    def op(kind, name, *inputs, **attrs):
        nodes.append(helper.make_node(kind, inputs, [name], name=name, **attrs))
        return name

    def info(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    tokens = info("tokens", [positions, vocab])
    embedding = op("MatMul", "embedded", "tokens", weight("embedding", vocab, hidden))
    x = op("Add", "hidden", embedding, weight("position", positions, hidden))
    scale = constant("norm_scale", np.ones(hidden))
    norm = op("LayerNormalization", "pre_attention", x, scale)
    q, k, v = [op("MatMul", name, norm, weight(name + "_weight", hidden, hidden))
               for name in ("query", "key", "value")]
    scores = op("Gemm", "scores", q, k, transB=1, alpha=float(1 / np.sqrt(hidden)))
    mask = constant("causal_mask", np.triu(np.full((positions, positions), -10000), k=1))
    attention = op("Softmax", "attention", op("Add", "masked", scores, mask), axis=-1)
    mixed = op("MatMul", "mixed", attention, v)
    projected = op("MatMul", "projected", mixed, weight("out_weight", hidden, hidden))
    residual = op("Add", "after_attention", x, projected)
    norm = op("LayerNormalization", "pre_ffn", residual, scale)
    up = op("MatMul", "up", norm, weight("up_weight", hidden, ffn))
    down = op("MatMul", "down", op("Relu", "activated", up), weight("down_weight", ffn, hidden))
    block = op("Add", "block_output", residual, down)
    final = op("LayerNormalization", "final_norm", block, scale)
    op("MatMul", "logits", final, weight("lm_head", hidden, vocab))

    outputs = [info("attention", [positions, positions]), info("block_output", [positions, hidden]), info("logits", [positions, vocab])]
    graph = helper.make_graph(nodes, "single_head_causal_decoder", [tokens], outputs, constants)
    return helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])


def write_fixture(name, positions, vocab, hidden, ffn, sequences):
    fixture = Path(__file__).resolve().parents[1] / "tests/fixtures" / name
    model = build(positions, vocab, hidden, ffn)
    onnx.checker.check_model(model, full_check=True)
    reference = ReferenceEvaluator(model)
    lines = []
    for ids in sequences:
        outputs = reference.run(None, {"tokens": np.eye(vocab, dtype=np.float32)[ids]})
        lines.append(" ".join(map(str, ids)))
        lines.extend(" ".join(format(v, ".9g") for v in tensor.flat) for tensor in outputs)
    fixture.write_bytes(model.SerializeToString())
    fixture.with_suffix(".golden").write_text("\n".join(lines) + "\n")

if __name__ == "__main__":
    write_fixture("graph_transformer.onnx", 3, 5, 4, 8,
                  [[0, 2, 4], [0, 2, 1], [3, 2, 4]])
    write_fixture("graph_transformer_h6.onnx", 5, 7, 6, 11,
                  [[0, 6, 2, 3, 4], [0, 6, 2, 3, 1], [5, 2, 1, 6, 0]])
