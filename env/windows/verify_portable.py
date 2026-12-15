"""Fail the portable build if a required backend cannot actually execute."""

import importlib.metadata as metadata
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def verify() -> None:
    import torch
    import onnx
    import onnxruntime as ort
    import tensorrt as trt
    import rfdetr
    from onnx import TensorProto, helper

    for package in ("torch", "torchvision", "rfdetr", "numpy", "onnx", "onnxruntime-gpu", "tensorrt-cu12"):
        print(f"{package}: {metadata.version(package)}", flush=True)
    distributions = metadata.packages_distributions().get("onnxruntime", [])
    # create_package.bat (step 6.6) replaces onnxruntime (CPU) with onnxruntime-gpu: the two cannot coexist.
    if set(distributions) != {"onnxruntime-gpu"}:
        raise RuntimeError(f"Expected only onnxruntime-gpu, not mixed with the CPU package: {distributions}")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError(f"onnxruntime-gpu without CUDAExecutionProvider: {ort.get_available_providers()}")
    if torch.version.cuda != "12.8" or not torch.cuda.is_available():
        raise RuntimeError("PyTorch with CUDA 12.8 and a working NVIDIA GPU are required.")
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    with tempfile.TemporaryDirectory(prefix="portable-check-") as temporary:
        directory = Path(temporary)
        graph = helper.make_graph(
            [helper.make_node("Relu", ["input"], ["output"])], "portable-check",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 8, 8])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
        onnx.checker.check_model(model)
        source = directory / "check.onnx"
        onnx.save(model, source)
        sample = np.linspace(-1, 1, 192, dtype=np.float32).reshape(1, 3, 8, 8)
        expected = np.maximum(sample, 0)
        for provider in ("CPUExecutionProvider", "CUDAExecutionProvider"):
            session = ort.InferenceSession(str(source), providers=[provider])
            if session.get_providers()[0] != provider:
                raise RuntimeError(f"ONNX Runtime could not use {provider}: {session.get_providers()}")
            np.testing.assert_allclose(session.run(None, {"input": sample})[0], expected)
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        if builder is None:
            raise RuntimeError("Could not create the TensorRT Builder.")
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, logger)
        if not parser.parse(source.read_bytes()):
            raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
        config = builder.create_builder_config()
        config.set_flag(trt.BuilderFlag.FP16)
        engine = builder.build_serialized_network(network, config)
        if engine is None:
            raise RuntimeError("TensorRT could not build the test ONNX.")
        artifact = directory / "check.trt"
        artifact.write_bytes(bytes(engine))
        from tensorrt_runtime import TensorRTRuntime

        np.testing.assert_allclose(TensorRTRuntime(artifact)(sample)[0], expected, atol=1e-3)

    print("OK: RF-DETR import; ONNX CPU+CUDA and TensorRT FP16 GPU execution.", flush=True)


if __name__ == "__main__":
    verify()
