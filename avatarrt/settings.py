"""Shared CLI and deployment settings without model dependencies."""
from pathlib import Path
from urllib.parse import urlsplit


def max_sessions(value: str | int) -> int:
    if type(value) not in (str, int):
        raise ValueError("并发会话上限须为整数")
    count = int(value)
    if not 1 <= count <= 32:
        raise ValueError("并发会话上限须在 1 至 32 之间")
    return count


def public_origin(value: str) -> str:
    origin = urlsplit(value)
    if (origin.scheme not in ("http", "https") or not origin.hostname or origin.port == 0
            or origin.username is not None or origin.path or origin.query or origin.fragment
            or any(c.isspace() for c in value)):
        raise ValueError("来源只接受协议、主机名和可选端口")
    return value


def prompt_text(path):
    with Path(path).open(encoding="utf-8-sig") as source:
        value = source.read(4097)
    if not value.strip() or len(value) > 4096:
        raise ValueError("系统提示文件需为 1 至 4096 个字符的非空文本")
    return value.strip()
