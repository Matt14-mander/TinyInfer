"""Regenerate the static decoder fixture and independent ONNX reference outputs."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator


def build():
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

    tokens = info("tokens", [3, 5])
    embedding = op("MatMul", "embedded", "tokens", weight("embedding", 5, 4))
    x = op("Add", "hidden", embedding, weight("position", 3, 4))
    scale = constant("norm_scale", np.ones(4))
    norm = op("LayerNormalization", "pre_attention", x, scale)
    q, k, v = [op("MatMul", name, norm, weight(name + "_weight", 4, 4))
               for name in ("query", "key", "value")]
    scores = op("Gemm", "scores", q, k, transB=1, alpha=0.5)
    mask = constant("causal_mask", np.triu(np.full((3, 3), -10000), k=1))
    attention = op("Softmax", "attention", op("Add", "masked", scores, mask), axis=-1)
    mixed = op("MatMul", "mixed", attention, v)
    projected = op("MatMul", "projected", mixed, weight("out_weight", 4, 4))
    residual = op("Add", "after_attention", x, projected)
    norm = op("LayerNormalization", "pre_ffn", residual, scale)
    up = op("MatMul", "up", norm, weight("up_weight", 4, 8))
    down = op("MatMul", "down", op("Relu", "activated", up), weight("down_weight", 8, 4))
    block = op("Add", "block_output", residual, down)
    final = op("LayerNormalization", "final_norm", block, scale)
    op("MatMul", "logits", final, weight("lm_head", 4, 5))

    outputs = [info("attention", [3, 3]), info("block_output", [3, 4]), info("logits", [3, 5])]
    graph = helper.make_graph(nodes, "single_head_causal_decoder", [tokens], outputs, constants)
    return helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])


if __name__ == "__main__":
    fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/graph_transformer.onnx"
    model = build()
    onnx.checker.check_model(model, full_check=True)
    reference = ReferenceEvaluator(model)
    lines = []
    for ids in ([0, 2, 4], [0, 2, 1], [3, 2, 4]):
        outputs = reference.run(None, {"tokens": np.eye(5, dtype=np.float32)[ids]})
        lines.append(" ".join(map(str, ids)))
        lines.extend(" ".join(format(v, ".9g") for v in tensor.flat) for tensor in outputs)
    fixture.write_bytes(model.SerializeToString())
    fixture.with_suffix(".golden").write_text("\n".join(lines) + "\n")
