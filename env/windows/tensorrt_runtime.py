"""Fixed-shape TensorRT 10 runtime using torch CUDA buffers, without PyCUDA."""

import json
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray


def cuda_device(device: str) -> torch.device:
    resolved = torch.device(f"cuda:{device}" if device.isdecimal() else device)
    if resolved.type != "cuda":
        raise ValueError("TensorRT requires --device 0 or cuda:0, not CPU.")
    if not torch.cuda.is_available():
        raise RuntimeError("TensorRT requires an NVIDIA GPU and a working CUDA driver.")
    return torch.device("cuda", resolved.index if resolved.index is not None else torch.cuda.current_device())


def build_engine_from_onnx(onnx_path: Path, engine_path: Path, fp16: bool = False,
                           device: str = "cuda:0", workspace_gb: int = 4) -> Path:
    """Compile a fixed-shape ONNX into a native TensorRT engine (.trt, no metadata header).

    Used for models without their own TensorRT exporter (YOLOX). INT8 would need a
    calibrator and is not supported here.
    """
    import tensorrt as trt

    resolved = cuda_device(device)
    logger = trt.Logger(trt.Logger.WARNING)
    with torch.cuda.device(resolved):
        builder = trt.Builder(logger)
        network = builder.create_network(0)  # TensorRT 10: explicit batch always
        parser = trt.OnnxParser(network, logger)
        if not parser.parse(Path(onnx_path).read_bytes()):
            errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"TensorRT cannot parse the ONNX {onnx_path}: {errors}")
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
        if fp16:
            if not builder.platform_has_fast_fp16:
                raise RuntimeError("This GPU has no fast FP16 support for TensorRT.")
            config.set_flag(trt.BuilderFlag.FP16)
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError(f"TensorRT could not build {onnx_path}.")
    engine_path = Path(engine_path)
    engine_path.write_bytes(bytes(serialized))
    return engine_path


class TensorRTRuntime:
    """Load RF-DETR .trt or Ultralytics .engine, preserving binding order."""

    def __init__(self, artifact: Path, device: str = "cuda:0") -> None:
        import tensorrt as trt

        self.device = cuda_device(device)
        data = artifact.read_bytes()
        self.metadata = {}
        if artifact.suffix.lower() == ".engine":
            # Ultralytics prefixes the engine with a length and JSON metadata.
            length = int.from_bytes(data[:4], "little", signed=True)
            if not 0 < length <= len(data) - 4:
                raise ValueError(f"Invalid Ultralytics header: {artifact}")
            metadata = json.loads(data[4:4 + length].decode("utf-8"))
            if not isinstance(metadata, dict):
                raise ValueError(f"Invalid Ultralytics metadata: {artifact}")
            self.metadata = metadata
            data = data[4 + length:]
        self.logger = trt.Logger(trt.Logger.WARNING)
        with torch.cuda.device(self.device):
            if not trt.init_libnvinfer_plugins(self.logger, ""):
                raise RuntimeError("Could not initialize the TensorRT plugins.")
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(data)
            if self.engine is None:
                raise RuntimeError(f"TensorRT cannot deserialize {artifact}. Re-export it for this GPU/version.")
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError(f"TensorRT cannot create an execution context for {artifact}.")
            self.inputs = []
            self.outputs = []
            self.buffers: dict[str, torch.Tensor] = {}
            for index in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(index)
                shape = tuple(self.engine.get_tensor_shape(name))
                if not shape or any(value <= 0 for value in shape):
                    raise ValueError(f"Only engines with static shapes are supported: {name}={shape}.")
                dtype = torch.from_numpy(np.empty((), dtype=trt.nptype(self.engine.get_tensor_dtype(name)))).dtype
                self.buffers[name] = torch.empty(shape, dtype=dtype, device=self.device)
                if not self.context.set_tensor_address(name, self.buffers[name].data_ptr()):
                    raise RuntimeError(f"Could not bind the TensorRT buffer: {name}.")
                (self.inputs if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else self.outputs).append(name)
            if len(self.inputs) != 1 or not self.outputs:
                raise ValueError("The engine must have one input and at least one output.")
            if self.buffers[self.inputs[0]].dtype not in (torch.float32, torch.float16):
                raise ValueError("The TensorRT input must be FP32 or FP16.")
            self.shape = tuple(self.buffers[self.inputs[0]].shape)
            self.output_shapes = [tuple(self.buffers[name].shape) for name in self.outputs]
            self.stream = torch.cuda.Stream(device=self.device)

    def __call__(self, tensor: NDArray[np.float32]) -> list[NDArray[np.float32]]:
        if tuple(tensor.shape) != self.shape:
            raise ValueError(f"TensorRT expected {self.shape}, got {tensor.shape}.")
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            self.buffers[self.inputs[0]].copy_(torch.from_numpy(np.ascontiguousarray(tensor)))
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT inference failed.")
            self.stream.synchronize()
            return [self.buffers[name].float().cpu().numpy().copy() for name in self.outputs]
