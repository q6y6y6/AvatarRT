def load_model(model_path: str, device: str = "cuda", **kwargs):
    if kwargs.get("force_ori_type", False):
        # for hubert, landmark, retinaface, mediapipe
        model = load_force_ori_type(model_path, device, **kwargs)
        return model, "ori"

    if model_path.endswith(".onnx"):
        # onnx
        import onnxruntime

        if device == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        model = onnxruntime.InferenceSession(model_path, providers=providers)
        return model, "onnx"

    elif model_path.endswith(".engine") or model_path.endswith(".trt"):
        # tensorRT
        from .tensorrt_utils import TRTWrapper

        model = TRTWrapper(model_path)
        return model, "tensorrt"

    elif model_path.endswith(".pt") or model_path.endswith(".pth"):
        # pytorch
        model = create_model(model_path, device, **kwargs)
        return model, "pytorch"

    else:
        raise ValueError(f"Unsupported model file type: {model_path}")


def create_model(
    model_path: str,
    device: str = "cuda",
    module_name="",
    package_name="..models.modules",
    **kwargs,
):
    import importlib

    # module = getattr(importlib.import_module('..models.modules', __package__), module_name)
    module = getattr(importlib.import_module(package_name, __package__), module_name)
    # from <package_name> import <module_name>

    if "device" in kwargs:
        model = module(**kwargs)
    else:
        # Upstream drops `device` here: torch classes with a device='cuda'
        # DEFAULT (e.g. LMDM) keep self.device='cuda' and later allocate noise
        # and timesteps with it, so the cfg value must reach the ctor, not just
        # .to(). Classes with no device param fall back to upstream behaviour.
        try:
            model = module(**kwargs, device=device)
        except TypeError:
            model = module(**kwargs)
    model.load_model(model_path).to(device)
    return model


def load_force_ori_type(
    model_path: str,
    device: str = "cuda",
    module_name="",
    package_name="..aux_models.modules",
    force_ori_type=False,
    **kwargs,
):
    import importlib

    module = getattr(importlib.import_module(package_name, __package__), module_name)
    # Forward `device` to the ctor: aux ORT classes have device='cuda' as a
    # DEFAULT, and without this the session requests the CUDA EP even when the
    # cfg says cpu (dxgkrnl SIGBUS on this box). Mirror create_model's rule:
    # cfg kwargs win; otherwise inject, falling back when the ctor lacks it.
    if "device" in kwargs:
        model = module(**kwargs)
    else:
        try:
            model = module(**kwargs, device=device)
        except TypeError:
            model = module(**kwargs)
    return model
