"""Export fixed-size EMA logits to TorchScript and optionally ONNX.

TorchScript parity is checked against eager on a separate random input. ONNX
uses the legacy exporter to require only onnx, with runtime parity when
onnxruntime is installed, otherwise ONNX ReferenceEvaluator.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from .infer import checkpoint_sha256, load_checkpoint


@torch.inference_mode()
def export_checkpoint(checkpoint, output, *, onnx=True):
    """Export Bx9xHxW BGR input in [0,1] to Bx3xHxW logits, fixed B=1."""
    torch.set_num_threads(2)
    model, size = load_checkpoint(checkpoint, "cpu")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(20261202)
    example = torch.rand((1, 9, size[1], size[0]), generator=generator)
    traced = torch.jit.trace(model, example, check_trace=False)
    script_path = output / "ballnet.torchscript.pt"
    traced.save(str(script_path))
    probe = torch.rand(example.shape, generator=generator)
    eager = model(probe).numpy()
    actual = torch.jit.load(str(script_path))(probe).numpy()
    np.testing.assert_allclose(actual, eager, rtol=1e-4, atol=1e-5)
    report = {"checkpoint_sha256": checkpoint_sha256(checkpoint), "size": list(size),
              "input": "1x9xHxW BGR float32 [0,1]", "output": "1x3xHxW logits",
              "torchscript": {"path": str(script_path), "max_abs_error": float(np.max(np.abs(actual - eager)))}}
    if not onnx:
        report["onnx"] = {"status": "disabled"}
    elif importlib.util.find_spec("onnx") is None:
        report["onnx"] = {"status": "skipped", "reason": "onnx is not installed"}
    else:
        import onnx as onnx_package
        onnx_path = output / "ballnet.onnx"
        torch.onnx.export(model, example, str(onnx_path), input_names=["frames"],
                          output_names=["logits"], opset_version=17, dynamo=False)
        graph = onnx_package.load(str(onnx_path))
        onnx_package.checker.check_model(graph)
        if importlib.util.find_spec("onnxruntime"):
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])
            result = session.run(None, {"frames": probe.numpy()})[0]
            backend = "onnxruntime"
        else:
            from onnx.reference import ReferenceEvaluator
            result = ReferenceEvaluator(graph).run(None, {"frames": probe.numpy()})[0]
            backend = "onnx.reference"
        np.testing.assert_allclose(result, eager, rtol=1e-3, atol=1e-4)
        report["onnx"] = {"status": "passed", "path": str(onnx_path), "backend": backend,
                          "max_abs_error": float(np.max(np.abs(result - eager)))}
    (output / "export.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/wasb512/final.pt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-onnx", action="store_true")
    args = parser.parse_args()
    print(json.dumps(export_checkpoint(args.checkpoint, args.out, onnx=not args.no_onnx), indent=2))


if __name__ == "__main__":
    main()
