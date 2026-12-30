"""线性时间 JSON 对象提取与 `<think>` / 代码围栏词法扫描辅助（供 `proposal_helpers` 复用）。"""

from __future__ import annotations

import json
import re
import sys
from typing import Any

from ._json_fence_index import _FENCE_CLOSE_LINE_RE, _FenceCloseIndex, _find_fence_close_line

_THINK_START_RE = re.compile(r"<(/?)think(?=\s|/?>)", re.IGNORECASE)
_FENCE_OPEN_RE = re.compile(r"(?P<ticks>`{3,})[ \t]*(?P<lang>[A-Za-z0-9_+-]*)[ \t]*")
_SCAN_TRIGGER_RE = re.compile(r"[<`{]")
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_MAX_JSON_DEPTH = 1000
_JSON_RECURSION_ERROR_MSG = "JSON 嵌套层级过深，无法解析"

# JSON 嵌套结构有限状态（严格遵循 RFC 8259 局部语法约束）
_OBJ_START = 0  # `{` 刚打开，期待 `"` 或 `}`
_OBJ_KEY = 1  # `{` 内 `,` 后，期待 `"`
_OBJ_COLON = 2  # 对象键后，期待 `:`
_OBJ_VAL = 3  # `:` 后，期待合法值
_OBJ_COMMA = 4  # 对象值后，期待 `,` 或 `}`
_ARR_START = 5  # `[` 刚打开，期待合法值或 `]`
_ARR_VAL = 6  # `[` 内 `,` 后，期待合法值
_ARR_COMMA = 7  # 数组元素后，期待 `,` 或 `]`


def _check_json_depth_limit(text: str, start: int = 0, limit: int | None = None) -> None:
    """线性检测候选 JSON 文本是否存在超深结构嵌套（兼容 Python 3.14 取消 C 递归限制后的防御）。

    区分对象与数组容器：仅在数组起点/逗号后或对象冒号后的合法值上下文递增深度，
    避免 `{"a":1,{"a":1,...` 或散落 `{ {` 等非值语法错误被误判为超深嵌套。
    """
    end = len(text) if limit is None else limit
    stack: list[bool] = []  # True 表示 `{` 对象，False 表示 `[` 数组
    expect_value = True
    in_string = False
    escaped = False
    pos = start
    while pos < end:
        ch = text[pos]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            pos += 1
            continue
        if ch in " \t\r\n":
            pos += 1
            continue
        if ch == '"':
            in_string = True
            expect_value = False
        elif ch == "[" and expect_value:
            stack.append(False)
            if len(stack) > _MAX_JSON_DEPTH:
                raise ValueError(_JSON_RECURSION_ERROR_MSG)
            expect_value = True
        elif ch == "{" and expect_value:
            stack.append(True)
            if len(stack) > _MAX_JSON_DEPTH:
                raise ValueError(_JSON_RECURSION_ERROR_MSG)
            expect_value = False
        elif ch == "}":
            if stack and stack[-1]:
                stack.pop()
            expect_value = False
        elif ch == "]":
            if stack and not stack[-1]:
                stack.pop()
            expect_value = False
        elif ch == ":":
            expect_value = bool(stack and stack[-1])
        elif ch == ",":
            expect_value = bool(stack and not stack[-1])
        else:
            expect_value = False
        pos += 1


def _find_tag_close_gt(text: str, start: int) -> int:
    """从标签属性区起点线性定位闭合 `>`，跳过成对单/双引号内的字符。"""
    quote: str | None = None
    pos = start
    length = len(text)
    while pos < length:
        ch = text[pos]
        if quote is not None:
            if ch == quote:
                quote = None
        elif ch == '"' or ch == "'":
            quote = ch
        elif ch == ">":
            return pos
        pos += 1
    return -1


def _build_think_tag(text: str, match: re.Match[str]) -> tuple[int, int, bool, bool]:
    """根据 `_THINK_START_RE` 匹配结果线性定位闭合 `>` 并返回标签四元组。"""
    is_closing = bool(match.group(1))
    gt = _find_tag_close_gt(text, match.end())
    if gt == -1:
        # 尾部存在未闭合 `<think` 标签或未闭合属性引号，直接收敛至文本末尾以消除 O(n²) 回溯
        return (match.start(), len(text), is_closing, False)
    is_self_closing = (not is_closing) and text[match.end() : gt].rstrip().endswith("/")
    return (match.start(), gt + 1, is_closing, is_self_closing)


def _find_think_tag(text: str, start: int = 0) -> tuple[int, int, bool, bool] | None:
    """从 `start` 起线性搜索首个 `<think>` / `</think>` / `<think/>` 标签。

    返回 `(tag_start, tag_end, is_closing, is_self_closing)`；未找到返回 `None`。
    """
    match = _THINK_START_RE.search(text, start)
    if match is None:
        return None
    return _build_think_tag(text, match)


def _match_think_tag_at(text: str, pos: int) -> tuple[int, int, bool, bool] | None:
    """在指定偏移 `pos` 处匹配 `<think>` 系列标签（不跨越后续字符）。"""
    match = _THINK_START_RE.match(text, pos)
    if match is None:
        return None
    return _build_think_tag(text, match)


def _skip_think_block(text: str, open_end: int) -> int | None:
    """从已匹配的 `<think>` 开标签末尾起线性跳过嵌套思考块；未闭合则返回 `None`。"""
    depth = 1
    scan_pos = open_end
    while True:
        tag = _find_think_tag(text, scan_pos)
        if tag is None:
            return None
        _, tag_end, is_closing, is_self_closing = tag
        if not is_self_closing:
            if is_closing:
                depth -= 1
                if depth == 0:
                    return tag_end
            else:
                depth += 1
        scan_pos = tag_end


def _is_line_leading_whitespace(text: str, pos: int) -> bool:
    """判断偏移 `pos` 之前至行首是否仅包含水平空白。"""
    idx = pos - 1
    while idx >= 0:
        ch = text[idx]
        if ch == "\n" or ch == "\r":
            return True
        if ch != " " and ch != "\t":
            return False
        idx -= 1
    return True


def _match_fence_open(
    text: str,
    pos: int,
    *,
    line_end_cache: list[int] | None = None,
) -> tuple[int, str, int, bool] | None:
    """在 `pos` 处匹配开围栏（兼容 3+ 反引号与可选语言标识），避免对无换行长行反复扫至行尾。

    返回 `(fence_len, lower_lang, body_start, is_multiline)`；不构成开围栏则返回 `None`。
    """
    match = _FENCE_OPEN_RE.match(text, pos)
    if match is None:
        return None
    fence_len = len(match.group("ticks"))
    lang = match.group("lang").lower()
    after_ws = match.end()
    length = len(text)

    if after_ws < length and text[after_ws] in ("\r", "\n"):
        after_line = after_ws
        if text[after_line] == "\r":
            after_line += 1
        if after_line < length and text[after_line] == "\n":
            after_line += 1
        return (fence_len, lang, after_line, True)

    if after_ws >= length:
        return None

    # 空语言或 json 围栏：兼容紧凑单行 `{...}` / `[...]`（无须扫至行尾）
    if (not lang or lang == "json") and text[after_ws] in ("{", "["):
        return (fence_len, lang, after_ws, False)

    if not lang:
        return None

    # 带有 info string 的多行围栏或单行非 JSON 围栏：缓存当前行尾避免 O(n²)
    if line_end_cache is not None and line_end_cache[0] >= after_ws:
        nl = line_end_cache[1]
    else:
        nl = text.find("\n", after_ws)
        if line_end_cache is not None:
            line_end_cache[0] = nl if nl != -1 else length
            line_end_cache[1] = nl
    if nl != -1:
        # CommonMark 禁止反引号围栏的 info string 含反引号；
        # 非 JSON 且同行存在同长度闭合反引号时按行内代码段跳过，否则不视为开围栏
        if "`" in text[after_ws:nl]:
            if lang != "json" and text.find("`" * fence_len, after_ws, nl) != -1:
                return (fence_len, lang, after_ws, False)
            return None
        return (fence_len, lang, nl + 1, True)
    if lang != "json" and text.find("`" * fence_len, after_ws) != -1:
        return (fence_len, lang, after_ws, False)
    return None


def _scan_json_string(text: str, pos: int, end: int) -> tuple[int, bool]:
    """线性扫描 JSON 双引号字符串并校验 RFC 8259 转义与控制字符规则。"""
    pos += 1
    valid = True
    hex_digits = _HEX_DIGITS
    while pos < end:
        ch = text[pos]
        if ch == '"':
            return (pos + 1, valid)
        if ch == "\\":
            pos += 1
            if pos >= end:
                return (end, False)
            esc = text[pos]
            if esc in '"\\/bfnrt':
                pos += 1
            elif esc == "u":
                if (
                    pos + 4 < end
                    and text[pos + 1] in hex_digits
                    and text[pos + 2] in hex_digits
                    and text[pos + 3] in hex_digits
                    and text[pos + 4] in hex_digits
                ):
                    pos += 5
                else:
                    valid = False
                    pos += 1
            else:
                valid = False
                pos += 1
        else:
            if ord(ch) < 0x20:
                valid = False
            pos += 1
    return (end, False)


def _scan_json_number(text: str, pos: int, end: int, max_int_digits: int) -> tuple[int, bool]:
    """线性扫描 JSON 数字字面量，拒绝前导零、缺位小数/指数与超大纯整数。"""
    valid = True
    has_frac = False
    has_exp = False
    if text[pos] == "-":
        pos += 1
        if pos >= end or not ("0" <= text[pos] <= "9"):
            return (pos, False)
    int_start = pos
    if text[pos] == "0":
        pos += 1
        if pos < end and "0" <= text[pos] <= "9":
            valid = False
            while pos < end and "0" <= text[pos] <= "9":
                pos += 1
    else:
        while pos < end and "0" <= text[pos] <= "9":
            pos += 1
    int_len = pos - int_start
    if pos < end and text[pos] == ".":
        has_frac = True
        pos += 1
        if pos >= end or not ("0" <= text[pos] <= "9"):
            valid = False
        while pos < end and "0" <= text[pos] <= "9":
            pos += 1
    if pos < end and text[pos] in ("e", "E"):
        has_exp = True
        pos += 1
        if pos < end and text[pos] in ("+", "-"):
            pos += 1
        if pos >= end or not ("0" <= text[pos] <= "9"):
            valid = False
        while pos < end and "0" <= text[pos] <= "9":
            pos += 1
    if (not has_frac) and (not has_exp) and max_int_digits > 0 and int_len > max_int_digits:
        valid = False
    return (pos, valid)


def _build_valid_json_objects(
    text: str,
    start: int = 0,
    *,
    fence_cache: list[_FenceCloseIndex | None] | None = None,
) -> dict[int, int]:
    """单遍严格 `O(n)` 状态机构建语法合法且深度受限的 JSON 对象 `{start: end}` 映射。

    - 在任何局部语法错、非法转义、控制字符、超大纯整数或错配括号处立即标记所属栈帧为无效，
      外层 `{` 绝不触发 `text[hit:end]` 切片或 `scan_once`，彻底根除嵌套 `O(n²)` CPU DoS；
    - 仅在合法值嵌套上下文（`:`、`[`、`,`）递增深度，超上限立即抛 `ValueError` 防栈溢出；
    - 字符串外跳过 `<think>` 块与非 JSON 代码围栏，避免草稿或未闭合引号污染后续对象配对。
    """
    valid_objects: dict[int, int] = {}
    f_pos: list[int] = []
    f_is_obj: list[bool] = []
    f_state: list[int] = []
    f_err: list[bool] = []
    f_depth: list[int] = []
    f_is_val: list[bool] = []
    open_obj_count = 0
    open_arr_count = 0
    in_fence_len = 0
    in_fence_is_json = False
    line_end_cache = [-1, -1]
    fc: list[_FenceCloseIndex | None] = fence_cache if fence_cache is not None else [None]
    max_int_digits = sys.get_int_max_str_digits()
    max_depth = _MAX_JSON_DEPTH
    pos = start
    length = len(text)

    while pos < length:
        ch = text[pos]
        if ch == " " or ch == "\t" or ch == "\r" or ch == "\n":
            pos += 1
            continue

        if ch == "{":
            if not f_pos:
                is_val = True
                depth = 1
            else:
                st = f_state[-1]
                if st == _OBJ_VAL or st == _ARR_START or st == _ARR_VAL:
                    is_val = True
                    depth = f_depth[-1] + 1
                else:
                    # 非值位置出现 `{`：仅标记父帧非法，内层仍作为独立候选继续扫描
                    f_err[-1] = True
                    is_val = False
                    depth = 1
            if depth > max_depth:
                raise ValueError(_JSON_RECURSION_ERROR_MSG)
            f_pos.append(pos)
            f_is_obj.append(True)
            f_state.append(_OBJ_START)
            f_err.append(False)
            f_depth.append(depth)
            f_is_val.append(is_val)
            open_obj_count += 1
            pos += 1
            continue

        if ch == "[":
            if not f_pos:
                is_val = True
                depth = 1
            else:
                st = f_state[-1]
                if st == _OBJ_VAL or st == _ARR_START or st == _ARR_VAL:
                    is_val = True
                    depth = f_depth[-1] + 1
                else:
                    f_err[-1] = True
                    is_val = False
                    depth = 1
            if depth > max_depth:
                raise ValueError(_JSON_RECURSION_ERROR_MSG)
            f_pos.append(pos)
            f_is_obj.append(False)
            f_state.append(_ARR_START)
            f_err.append(False)
            f_depth.append(depth)
            f_is_val.append(is_val)
            open_arr_count += 1
            pos += 1
            continue

        if ch == "}":
            if open_obj_count > 0:
                skipped_mismatch = False
                while f_pos:
                    popped_pos = f_pos.pop()
                    popped_is_obj = f_is_obj.pop()
                    popped_st = f_state.pop()
                    popped_err = f_err.pop()
                    f_depth.pop()
                    popped_is_val = f_is_val.pop()
                    if popped_is_obj:
                        open_obj_count -= 1
                        is_bad = (
                            popped_err
                            or skipped_mismatch
                            or (popped_st != _OBJ_START and popped_st != _OBJ_COMMA)
                        )
                        if not is_bad:
                            valid_objects[popped_pos] = pos + 1
                        if f_pos:
                            if is_bad:
                                f_err[-1] = True
                            if popped_is_val:
                                f_state[-1] = _OBJ_COMMA if f_is_obj[-1] else _ARR_COMMA
                        break
                    open_arr_count -= 1
                    skipped_mismatch = True
            pos += 1
            continue

        if ch == "]":
            if open_arr_count > 0:
                skipped_mismatch = False
                while f_pos:
                    f_pos.pop()
                    popped_is_obj = f_is_obj.pop()
                    popped_st = f_state.pop()
                    popped_err = f_err.pop()
                    f_depth.pop()
                    popped_is_val = f_is_val.pop()
                    if not popped_is_obj:
                        open_arr_count -= 1
                        is_bad = (
                            popped_err
                            or skipped_mismatch
                            or (popped_st != _ARR_START and popped_st != _ARR_COMMA)
                        )
                        if f_pos:
                            if is_bad:
                                f_err[-1] = True
                            if popped_is_val:
                                f_state[-1] = _OBJ_COMMA if f_is_obj[-1] else _ARR_COMMA
                        break
                    open_obj_count -= 1
                    skipped_mismatch = True
            pos += 1
            continue

        if ch == '"':
            if not f_pos:
                pos += 1
                continue
            s_end, s_ok = _scan_json_string(text, pos, length)
            st = f_state[-1]
            if st == _OBJ_START or st == _OBJ_KEY:
                if not s_ok:
                    f_err[-1] = True
                f_state[-1] = _OBJ_COLON
            elif st == _OBJ_VAL or st == _ARR_START or st == _ARR_VAL:
                if not s_ok:
                    f_err[-1] = True
                f_state[-1] = _OBJ_COMMA if f_is_obj[-1] else _ARR_COMMA
            else:
                f_err[-1] = True
            pos = s_end
            continue

        if ch == ":":
            if f_pos:
                if f_state[-1] == _OBJ_COLON:
                    f_state[-1] = _OBJ_VAL
                else:
                    f_err[-1] = True
            pos += 1
            continue

        if ch == ",":
            if f_pos:
                st = f_state[-1]
                if st == _OBJ_COMMA:
                    f_state[-1] = _OBJ_KEY
                elif st == _ARR_COMMA:
                    f_state[-1] = _ARR_VAL
                else:
                    f_err[-1] = True
            pos += 1
            continue

        if ch == "<":
            if f_pos:
                f_err[-1] = True
            tag = _match_think_tag_at(text, pos)
            if tag is not None:
                _, tag_end, is_closing, is_self_closing = tag
                if is_self_closing or is_closing:
                    pos = tag_end
                    continue
                after_think = _skip_think_block(text, tag_end)
                if after_think is None:
                    # 遇未闭合 `<think>` 立即停止建表，阻止草稿对象被匹配
                    break
                pos = after_think
                continue
            pos += 1
            continue

        if ch == "`":
            if f_pos:
                f_err[-1] = True
            if in_fence_len > 0 and in_fence_is_json and _is_line_leading_whitespace(text, pos):
                close_line = _FENCE_CLOSE_LINE_RE.match(text, pos)
                if close_line is not None and len(close_line.group("ticks")) >= in_fence_len:
                    in_fence_len = 0
                    in_fence_is_json = False
                    pos = close_line.end()
                    continue
            fence = _match_fence_open(text, pos, line_end_cache=line_end_cache)
            if fence is not None:
                fence_len, lang, body_start, is_multiline = fence
                if lang and lang != "json":
                    if is_multiline:
                        close_match = _find_fence_close_line(
                            text,
                            body_start,
                            fence_len,
                            fence_cache=fc,
                        )
                        if close_match is None:
                            break
                        pos = close_match[1]
                        continue
                    inline_close = text.find("`" * fence_len, body_start)
                    if inline_close != -1:
                        pos = inline_close + fence_len
                        continue
                else:
                    if is_multiline:
                        in_fence_len = fence_len
                        in_fence_is_json = True
                    pos = body_start
                    continue
            tick_end = pos + 1
            while tick_end < length and text[tick_end] == "`":
                tick_end += 1
            pos = tick_end
            continue

        if f_pos:
            st = f_state[-1]
            if st == _OBJ_VAL or st == _ARR_START or st == _ARR_VAL:
                if ch == "-" or ("0" <= ch <= "9"):
                    n_end, n_ok = _scan_json_number(text, pos, length, max_int_digits)
                    if not n_ok:
                        f_err[-1] = True
                    f_state[-1] = _OBJ_COMMA if f_is_obj[-1] else _ARR_COMMA
                    pos = n_end
                    continue
                if ch == "t" and text.startswith("true", pos):
                    f_state[-1] = _OBJ_COMMA if f_is_obj[-1] else _ARR_COMMA
                    pos += 4
                    continue
                if ch == "f" and text.startswith("false", pos):
                    f_state[-1] = _OBJ_COMMA if f_is_obj[-1] else _ARR_COMMA
                    pos += 5
                    continue
                if ch == "n" and text.startswith("null", pos):
                    f_state[-1] = _OBJ_COMMA if f_is_obj[-1] else _ARR_COMMA
                    pos += 4
                    continue
            f_err[-1] = True
        pos += 1

    return valid_objects


def _parse_json_dict_strict(
    raw: str,
    err_prefix: str,
    *,
    reraise_recursion: bool = True,
) -> dict[str, Any] | None:
    """严格尝试解析整段 JSON 对象；超深嵌套或合法非 `dict` 抛 `ValueError`，语法错返回 `None`。"""
    if raw and raw[0] in ("{", "["):
        _check_json_depth_limit(raw)
    try:
        parsed = json.loads(raw)
    except RecursionError as exc:
        if reraise_recursion:
            raise ValueError(_JSON_RECURSION_ERROR_MSG) from exc
        return None
    except ValueError:
        return None
    if isinstance(parsed, dict):
        return parsed
    raise ValueError(f"{err_prefix}必须为对象（dict），实际为 {type(parsed).__name__}")


def _try_parse_whole_json_dict(text: str) -> dict[str, Any] | None:
    # 先经 _check_json_depth_limit 拦截深度 > 1000；若深度 <= 1000 仍因 Python 3.10/3.11/3.13
    # 栈余量触发 RecursionError，则回落线性扫描器处理畸形前缀+合法尾对象
    return _parse_json_dict_strict(text, "JSON 解析结果", reraise_recursion=False)


def _try_parse_fence_dict(text: str, body_start: int, close_idx: int) -> dict[str, Any] | None:
    body = text[body_start:close_idx].strip()
    # 与整段解析对齐：仅深度 <= 1000 遇 RecursionError 时回落线性扫描器，超 1000 仍立即抛 ValueError
    return _parse_json_dict_strict(body, "代码块内 JSON 解析结果", reraise_recursion=False) if body else None


def _scan_json_dict(
    text: str,
    start: int = 0,
    limit: int | None = None,
    *,
    allow_fences: bool = True,
    collect_outside: list[str] | None = None,
    brace_cache: list[dict[int, int]] | None = None,
) -> tuple[dict[str, Any] | None, bool, int]:
    """线性扫描感知 `<think>`、代码围栏与 JSON 语法；返回 `(首个合法 dict, 是否遇未闭合 <think>, 恢复偏移)`。"""
    end = len(text) if limit is None else limit
    cache = brace_cache if brace_cache is not None else []
    fence_cache: list[_FenceCloseIndex | None] = [None]
    min_unclosed_fence_len: int | None = None
    line_end_cache = [-1, -1]
    pos = start
    while pos < end:
        match = _SCAN_TRIGGER_RE.search(text, pos, end)
        if match is None:
            if collect_outside is not None:
                collect_outside.append(text[pos:end])
            pos = end
            break
        hit = match.start()
        if collect_outside is not None and hit > pos:
            collect_outside.append(text[pos:hit])
        ch = text[hit]
        if ch == "<":
            tag = _match_think_tag_at(text, hit)
            if tag is not None:
                _, tag_end, is_closing, is_self_closing = tag
                if is_self_closing:
                    pos = tag_end
                    continue
                if is_closing:
                    if collect_outside is not None:
                        collect_outside.append(text[hit:tag_end])
                    pos = tag_end
                    continue
                after_think = _skip_think_block(text, tag_end)
                if after_think is None:
                    # 遇到未闭合 `<think>` 立即终止后续扫描，防止草稿泄漏
                    return None, True, hit
                pos = after_think
                continue
            if collect_outside is not None:
                collect_outside.append(ch)
            pos = hit + 1
            continue

        if ch == "`" and allow_fences:
            fence = _match_fence_open(text, hit, line_end_cache=line_end_cache)
            if fence is not None:
                fence_len, lang, body_start, is_multiline = fence
                if min_unclosed_fence_len is not None and fence_len >= min_unclosed_fence_len:
                    close_line: tuple[int, int] | None = None
                elif is_multiline:
                    close_line = _find_fence_close_line(
                        text,
                        body_start,
                        fence_len,
                        fence_cache=fence_cache,
                    )
                    if close_line is None:
                        min_unclosed_fence_len = (
                            fence_len
                            if min_unclosed_fence_len is None
                            else min(min_unclosed_fence_len, fence_len)
                        )
                else:
                    close_line = None

                # 非 JSON 围栏整段跳过，不扫描其中的 `{`、`<think>` 或 `[1, 2]`
                if lang and lang != "json":
                    if is_multiline:
                        pos = close_line[1] if close_line is not None else end
                        continue
                    inline_close = text.find("`" * fence_len, body_start, end)
                    pos = (inline_close + fence_len) if inline_close != -1 else end
                    continue

                if close_line is not None:
                    close_start, close_end = close_line
                else:
                    inline_close = text.find("`" * fence_len, body_start)
                    if inline_close != -1:
                        close_start, close_end = inline_close, inline_close + fence_len
                    else:
                        pos = body_start
                        continue

                direct = _try_parse_fence_dict(text, body_start, close_start)
                if direct is not None:
                    return direct, False, close_end
                # 正文解析失败（如前缀说明或字符串内含 ``` 提前截断）：复用合法对象表扫描
                inner_found, unclosed, resume_pos = _scan_json_dict(
                    text,
                    body_start,
                    close_start,
                    allow_fences=False,
                    brace_cache=cache,
                )
                if inner_found is not None:
                    return inner_found, False, resume_pos
                if unclosed:
                    return None, True, resume_pos
                pos = max(close_end, resume_pos)
                continue

            tick_end = hit + 1
            while tick_end < end and text[tick_end] == "`":
                tick_end += 1
            if collect_outside is not None:
                collect_outside.append(text[hit:tick_end])
            pos = tick_end
            continue

        if ch == "{":
            if not cache:
                cache.append(_build_valid_json_objects(text, hit, fence_cache=fence_cache))
            obj_end = cache[0].get(hit)
            if obj_end is not None:
                try:
                    parsed = json.loads(text[hit:obj_end])
                except RecursionError as exc:
                    raise ValueError(_JSON_RECURSION_ERROR_MSG) from exc
                except ValueError:
                    pass
                else:
                    if isinstance(parsed, dict):
                        return parsed, False, obj_end
            if collect_outside is not None:
                collect_outside.append(ch)
            pos = hit + 1
            continue

        if collect_outside is not None:
            collect_outside.append(ch)
        pos = hit + 1
    return None, False, pos


__all__ = [
    "_find_think_tag",
    "_scan_json_dict",
    "_try_parse_whole_json_dict",
]
