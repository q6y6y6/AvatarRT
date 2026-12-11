"""Build the 512-pixel Ditto TensorRT engines from the published model files."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from ._vendor.trt_warp_hybrid import (
    A_OUT_GRID, A_OUT_VOL, B_OUT_DEFORM, B_OUT_OCC, GS1_IN, GS2_OUT,
)


def export_graphs(weights, staging):
    import onnx
    import torch
    from onnx import shape_inference
    from onnx.utils import Extractor

    from ._vendor.core.models.modules.spade_generator import SPADEDecoder

    names = ["feature_3d", "kp_source", "kp_driving"]
    segments = (
        ("hyb_segA", names, [A_OUT_VOL, A_OUT_GRID]),
        ("hyb_segB", [*names, GS1_IN], [B_OUT_DEFORM, B_OUT_OCC]),
        ("hyb_segC", [GS2_OUT, B_OUT_OCC], ["out"]),
    )
    warp = onnx.load(weights / "ditto_onnx/warp_network.onnx")
    extractor = Extractor(shape_inference.infer_shapes(warp))
    for name, inputs, outputs in segments:
        model = extractor.extract_model(inputs, outputs)
        onnx.checker.check_model(model)
        onnx.save(model, staging / f"{name}.onnx")
    del warp, extractor, model

    decoder = SPADEDecoder().eval()
    state = torch.load(weights / "ditto_pytorch/models/decoder.pth", map_location="cpu", weights_only=True)
    decoder.load_state_dict(state)
    decoder = decoder.to("cuda")
    with torch.no_grad():
        torch.onnx.export(
            decoder, (torch.zeros((10, 256, 64, 64), device="cuda"),),
            staging / "decoder_b10.onnx", input_names=["feature"], output_names=["output"],
            opset_version=17, dynamo=False,
        )
    del decoder
    torch.cuda.empty_cache()


def build_engine(source):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(source)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"{source.name}: {errors}")
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    data = builder.build_serialized_network(network, config)
    if data is None:
        raise RuntimeError(f"TensorRT could not build {source.name}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True, help="Ditto weights directory")
    parser.add_argument("--lmdm-only", action="store_true", help="build only the motion engine from the published ONNX")
    args = parser.parse_args()
    weights = args.models.resolve()
    if args.lmdm_only:
        graph = weights / "ditto_onnx/lmdm_v0.4_hubert.onnx"
        if not graph.is_file():
            parser.error(f"Download ditto_onnx/lmdm_v0.4_hubert.onnx from digital-avatar/ditto-talkinghead to {graph}")
        with TemporaryDirectory(prefix=".engine-build-", dir=weights) as directory:
            engine = Path(directory) / "lmdm_v0.4_hubert_fp16_trt10.engine"
            engine.write_bytes(build_engine(graph))
            engine.replace(weights / engine.name)
        return
    paths = {
        "hyb_segA": "warp_hybrid_engines/hyb_segA.engine",
        "hyb_segB": "warp_hybrid_engines/hyb_segB.engine",
        "hyb_segC": "warp_hybrid_engines/hyb_segC.engine",
        "decoder_b10": "warp_b10_engines/decoder_b10_fp16.engine",
    }
    with TemporaryDirectory(prefix=".engine-build-", dir=weights) as directory:
        staging = Path(directory)
        export_graphs(weights, staging)
        for graph in paths:
            print(f"Building {graph}", flush=True)
            (staging / graph).write_bytes(build_engine(staging / f"{graph}.onnx"))
        for key, name in paths.items():
            destination = weights / name
            destination.parent.mkdir(exist_ok=True)
            (staging / key).replace(destination)


if __name__ == "__main__":
    main()
