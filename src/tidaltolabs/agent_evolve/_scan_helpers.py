"""字节级私钥/标记词扫描与 JSON 字符串转义递归展开辅助（供状态存储与归档共用）。"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Any

_PRIVATE_KEY_BYTES_RE = re.compile(rb"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
_PRIVATE_KEY_TEXT_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
_UNICODE_ESCAPE_RUN_RE = re.compile(r"(?:\\+u[0-9a-fA-F]{4})+")
_UNICODE_ESCAPE_TOKEN_RE = re.compile(r"\\+u([0-9a-fA-F]{4})")
_MAX_JSON_SCAN_DEPTH = 32
_MAX_NESTED_JSON_STRING_DEPTH = 8
_MAX_UNICODE_UNESCAPE_PASSES = 8


def _has_marker_bytes(low_bytes: bytes, markers: Sequence[bytes]) -> bool:
    for marker in markers:
        if marker and marker in low_bytes:
            return True
    return False


def _has_marker_text(low_text: str, markers: Sequence[str]) -> bool:
    for marker in markers:
        if marker and marker in low_text:
            return True
    return False


def _decode_unicode_escape_run(match: re.Match[str]) -> str:
    """将连续的 `\\uXXXX`（含双重转义 `\\\\uXXXX`）序列解码并正确合并 UTF-16 代理对。"""
    chars = "".join(chr(int(tok.group(1), 16)) for tok in _UNICODE_ESCAPE_TOKEN_RE.finditer(match.group(0)))
    return chars.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def _scan_text_raw(
    text: str,
    *,
    low_markers: Sequence[str],
    check_markers: bool,
    error_factory: Callable[[str], Exception],
    label: str,
) -> None:
    if _PRIVATE_KEY_TEXT_RE.search(text):
        raise error_factory(f"{label}疑似包含明文私钥，已拒绝。")
    if check_markers and low_markers and _has_marker_text(text.lower(), low_markers):
        raise error_factory(f"{label}命中防泄密标记词，已拒绝。")


def _scan_text_value(
    text: str,
    *,
    low_markers: Sequence[str],
    check_markers: bool,
    error_factory: Callable[[str], Exception],
    label: str,
) -> None:
    """扫描原始文本及其内嵌 `\\uXXXX` 转义段（最多 8 轮，覆盖单行散文与多层转义）。"""
    _scan_text_raw(
        text,
        low_markers=low_markers,
        check_markers=check_markers,
        error_factory=error_factory,
        label=label,
    )
    if "\\u" not in text:
        return
    current = text
    for _ in range(_MAX_UNICODE_UNESCAPE_PASSES):
        decoded = _UNICODE_ESCAPE_RUN_RE.sub(_decode_unicode_escape_run, current)
        if decoded == current:
            break
        _scan_text_raw(
            decoded,
            low_markers=low_markers,
            check_markers=check_markers,
            error_factory=error_factory,
            label=label,
        )
        if "\\u" not in decoded:
            break
        current = decoded


def _scan_json_obj_iterative(
    root: Any,
    *,
    low_markers: Sequence[str],
    check_markers: bool,
    error_factory: Callable[[str], Exception],
    label: str,
) -> None:
    """使用显式栈遍历 JSON 键值并递归展开嵌套 JSON 字符串值（实施结构与字符串深度双护栏）。"""
    stack: list[tuple[Any, int, int]] = [(root, 0, 0)]
    while stack:
        node, depth, nested_str_depth = stack.pop()
        if depth > _MAX_JSON_SCAN_DEPTH:
            raise error_factory(f"{label} JSON 嵌套层级超过防泄密扫描上限 ({_MAX_JSON_SCAN_DEPTH})，已拒绝。")
        if isinstance(node, str):
            _scan_text_value(
                node,
                low_markers=low_markers,
                check_markers=check_markers,
                error_factory=error_factory,
                label=label,
            )
            if "\\" in node:
                inner = node.lstrip("\ufeff \t\r\n").strip()
                if inner and inner[0] in ("{", "[", '"'):
                    try:
                        nested_obj = json.loads(inner)
                    except RecursionError as exc:
                        raise error_factory(f"{label} 嵌套 JSON 字符串层级过深，已拒绝防泄密扫描。") from exc
                    except ValueError:
                        nested_obj = None
                    if isinstance(nested_obj, (str, dict, list)):
                        if nested_str_depth >= _MAX_NESTED_JSON_STRING_DEPTH:
                            raise error_factory(
                                f"{label} 嵌套 JSON 字符串递归深度超过防泄密扫描上限"
                                f" ({_MAX_NESTED_JSON_STRING_DEPTH})，已拒绝。"
                            )
                        stack.append((nested_obj, depth + 1, nested_str_depth + 1))
        elif isinstance(node, dict):
            for k, v in node.items():
                if isinstance(k, str):
                    _scan_text_value(
                        k,
                        low_markers=low_markers,
                        check_markers=check_markers,
                        error_factory=error_factory,
                        label=label,
                    )
                if isinstance(v, (str, dict, list)):
                    stack.append((v, depth + 1, nested_str_depth))
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (str, dict, list)):
                    stack.append((item, depth + 1, nested_str_depth))


def _scan_decoded_json_escapes(
    text: str,
    *,
    low_markers: Sequence[str],
    check_markers: bool,
    error_factory: Callable[[str], Exception],
    label: str,
) -> None:
    """尝试剥离 UTF-8 BOM 后将整段或逐行 NDJSON 解析并递归展开转义后复扫。"""
    if "\\" not in text:
        return
    stripped = text.lstrip("\ufeff \t\r\n").strip()
    if not stripped:
        return
    parsed_whole = False
    if stripped[0] in ("{", "[", '"'):
        try:
            obj = json.loads(stripped)
            parsed_whole = True
        except RecursionError as exc:
            raise error_factory(f"{label} JSON 嵌套层级过深，已拒绝防泄密扫描。") from exc
        except ValueError:
            obj = None
        if parsed_whole:
            _scan_json_obj_iterative(
                obj,
                low_markers=low_markers,
                check_markers=check_markers,
                error_factory=error_factory,
                label=label,
            )
            return

    if "\n" not in stripped:
        return
    for line in stripped.splitlines():
        item = line.lstrip("\ufeff \t\r\n").strip()
        if not item or "\\" not in item or item[0] not in ("{", "[", '"'):
            continue
        try:
            obj = json.loads(item)
        except RecursionError as exc:
            raise error_factory(f"{label} NDJSON 嵌套层级过深，已拒绝防泄密扫描。") from exc
        except ValueError:
            continue
        _scan_json_obj_iterative(
            obj,
            low_markers=low_markers,
            check_markers=check_markers,
            error_factory=error_factory,
            label=label,
        )


def scan_bytes_and_json_markers(
    payload: bytes,
    *,
    markers: Sequence[str] = (),
    reject_invalid_utf8: bool = True,
    check_markers: bool = True,
    error_factory: Callable[[str], Exception],
    label: str = "载荷",
) -> None:
    """执行字节正则、lossy 解码复扫、严格 UTF-8 拒收与 JSON 转义递归展开防泄密扫描。"""
    raw = bytes(payload)
    norm_markers = [m for m in markers if m]
    low_str_markers = [m.lower() for m in norm_markers]
    low_byte_markers = [m.encode("utf-8").lower() for m in norm_markers]

    if _PRIVATE_KEY_BYTES_RE.search(raw):
        raise error_factory(f"{label}疑似包含明文私钥，已拒绝。")
    if check_markers and low_byte_markers and _has_marker_bytes(raw.lower(), low_byte_markers):
        raise error_factory(f"{label}命中防泄密标记词，已拒绝。")

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        # 即使非严格 UTF-8 也先以 errors="replace" 复扫，阻断混杂非法字节的私钥/标记词走私
        replaced = raw.decode("utf-8", errors="replace")
        _scan_text_value(
            replaced,
            low_markers=low_str_markers,
            check_markers=check_markers,
            error_factory=error_factory,
            label=label,
        )
        if reject_invalid_utf8:
            raise error_factory(f"{label}包含非法 UTF-8 字节序列，已拒绝。") from exc
        return

    _scan_text_value(
        text,
        low_markers=low_str_markers,
        check_markers=check_markers,
        error_factory=error_factory,
        label=label,
    )
    _scan_decoded_json_escapes(
        text,
        low_markers=low_str_markers,
        check_markers=check_markers,
        error_factory=error_factory,
        label=label,
    )


__all__ = ["scan_bytes_and_json_markers"]
