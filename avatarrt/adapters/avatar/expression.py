"""Validated, phrase-local controls shared by the gateway and the avatar worker."""
from math import fsum

TAGS = ("neutral", "happy", "sad", "angry", "surprise", "fear", "disgust", "contempt")
MAX_EXPRESSIONS = 32


def unit(value):
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("表情强度和权重必须在 0 到 1 之间")
    return float(value)


def expression(value):
    if not isinstance(value, dict):
        raise ValueError("需要表情对象")
    strength = {"strength": unit(value["strength"])} if "strength" in value else {}
    if value.keys() <= {"emotion", "strength"} and value.get("emotion") in TAGS:
        return {"emotion": value["emotion"], **strength}
    mix = value.get("mix")
    if (not value.keys() <= {"mix", "strength"} or not isinstance(mix, dict)
            or not mix or not mix.keys() <= set(TAGS)):
        raise ValueError("请选择一种表情或提供混合权重")
    weights = {tag: unit(share) for tag, share in mix.items()}
    if not 0 < fsum(weights.values()) <= 1:
        raise ValueError("混合权重之和应大于 0 且不超过 1")
    return {"mix": weights, **strength}


def schedule(values):
    if not isinstance(values, list) or not 1 <= len(values) <= MAX_EXPRESSIONS:
        raise ValueError("表情序列需要 1 至 32 个句段")
    return tuple(expression(value) for value in values)
