"""Regenerate the opset-17 Conv -> Relu fixture with ONNX 1.16 and NumPy."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator


def main():
    rng = np.random.default_rng(314)
    weights = rng.integers(-8, 9, size=(3, 2, 2, 3)).astype(np.float32) / 8
    bias = np.array([-0.5, 0.25, 1.5], dtype=np.float32)
    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2, 4, 5])]
    outputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [2, 3, 2, 6])
               for name in ("raw", "y")]
    nodes = [
        helper.make_node("Conv", ["x", "weight", "bias"], ["raw"], name="conv",
                         strides=[2, 1], dilations=[2, 1], pads=[1, 2, 0, 1],
                         kernel_shape=[2, 3], group=1),
        helper.make_node("Relu", ["raw"], ["y"], name="relu"),
    ]
    graph = helper.make_graph(nodes, "conv_relu", inputs, outputs,
                              [numpy_helper.from_array(weights, "weight"),
                               numpy_helper.from_array(bias, "bias")])
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model, full_check=True)
    evaluator = ReferenceEvaluator(model)
    lines = []
    for _ in range(2):
        x = rng.integers(-12, 13, size=(2, 2, 4, 5)).astype(np.float32) / 4
        raw, y = evaluator.run(["raw", "y"], {"x": x})
        assert raw.shape == y.shape == (2, 3, 2, 6) and raw.min() < 0 < raw.max()
        lines.extend(" ".join(format(v, ".9g") for v in tensor.flat) for tensor in (x, raw, y))
    fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/conv_relu.onnx"
    fixture.write_bytes(model.SerializeToString())
    fixture.with_suffix(".golden").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
