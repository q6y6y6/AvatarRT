"""Optional fixed-batch TensorRT decoder for the MuseTalk VAE."""
import argparse
import logging
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ..portrait import fingerprint


def engine_path(models, cache, trt):
    weights = models / "diffusion_pytorch_model.safetensors"
    if not weights.exists():
        weights = weights.with_suffix(".bin")
    trt_version = getattr(trt, "__version__", None) or version("tensorrt-cu12-bindings")
    signature = (f"vae-b4-fp16-v1/{trt_version}/{torch.cuda.get_device_name()}/"
                 f"{torch.cuda.get_device_capability()}")
    return cache / (fingerprint(signature, [models / "config.json", weights]) + ".engine")


class Decoder:
    def __init__(self, path, trt):
        self.runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise ValueError(f"无法载入引擎 {path}")
        for name, shape in (("x", (4, 4, 32, 32)), ("image", (4, 3, 256, 256))):
            if tuple(self.engine.get_tensor_shape(name)) != shape or self.engine.get_tensor_dtype(name) != trt.float16:
                raise ValueError(f"引擎张量 {name} 与 MuseTalk 不匹配")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("无法创建 VAE 解码上下文")
        self.output = torch.empty((4, 3, 256, 256), device="cuda", dtype=torch.float16)

    def __call__(self, latent):
        latent = latent.contiguous()
        self.context.set_tensor_address("x", latent.data_ptr())
        self.context.set_tensor_address("image", self.output.data_ptr())
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("VAE TensorRT 解码失败")
        return self.output


def load_decoder(models, cache):
    try:
        import tensorrt as trt

        path = engine_path(models, cache, trt)
        return Decoder(path, trt) if path.is_file() else None
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        logging.getLogger(__name__).warning("使用 PyTorch VAE 解码：%s", exc)
        return None


def main():
    import tensorrt as trt
    from .models import VAE

    parser = argparse.ArgumentParser(description="在当前 GPU 上生成 MuseTalk 四帧 VAE 解码引擎")
    parser.add_argument("--models", type=Path, required=True, help="sd-vae 权重目录")
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    path = engine_path(args.models, args.cache, trt)
    path.parent.mkdir(parents=True, exist_ok=True)

    class Export(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.core = VAE(args.models).model

        def forward(self, x):
            return self.core.decode(x).sample

    with TemporaryDirectory(dir=path.parent) as tmp:
        graph = Path(tmp) / "decoder.onnx"
        with torch.inference_mode():
            torch.onnx.export(Export().eval(), torch.zeros(4, 4, 32, 32, device="cuda", dtype=torch.float16),
                              str(graph), input_names=["x"], output_names=["image"], opset_version=17, dynamo=False)
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        onnx_parser = trt.OnnxParser(network, logger)
        if not onnx_parser.parse_from_file(str(graph)):
            raise RuntimeError([str(onnx_parser.get_error(i)) for i in range(onnx_parser.num_errors)])
        config = builder.create_builder_config()
        config.set_flag(trt.BuilderFlag.FP16)
        config.builder_optimization_level = 1
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 768 << 20)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError("VAE 引擎构建失败")
        staged = Path(tmp) / "decoder.engine"
        staged.write_bytes(bytes(plan))
        staged.replace(path)
    print(path)


if __name__ == "__main__":
    main()
