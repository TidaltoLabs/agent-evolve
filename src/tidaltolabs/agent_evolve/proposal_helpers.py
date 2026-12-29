"""提案解析、手术式 Prompt 编辑与共享单轮诊断提案生成器原语。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from abc import ABC, abstractmethod
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tidaltolabs.agent_core.checkpoint import HarnessBundle

from tidaltolabs.agent_evolve.engine import EvolveProposal, ProposalDimension

_THINK_START_RE = re.compile(r"<(/?)think(?=\s|/?>)", re.IGNORECASE)
_FENCE_OPEN_RE = re.compile(r"(?P<ticks>`{3,})[ \t]*(?P<lang>[A-Za-z0-9_+-]*)[ \t]*")
_FENCE_CLOSE_LINE_RE = re.compile(r"(?m)^[ \t]*(?P<ticks>`{3,})[ \t]*(?:\r?\n|$)")
_SCAN_TRIGGER_RE = re.compile(r"[<`{]")
_JSON_DECODER = json.JSONDecoder()
_JSON_RECURSION_ERROR_MSG = "JSON 嵌套层级过深，无法解析"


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


def strip_think_blocks(text: str, *, drop_unclosed: bool = True) -> str:
    """剥离多段、多行大小写不敏感 `<think>...</think>` 思考块及可选未闭合尾部 `<think>...` 块。

    采用无回溯线性词法扫描支持嵌套 `<think>` 标签与 `<think/>` 自闭合标签透传；
    当 `drop_unclosed=False` 时仅剥离已闭合块并保留末尾未闭合 `<think>` 片段。
    """
    if not text:
        return ""
    parts: list[str] = []
    scan_pos = 0
    cursor = 0
    depth = 0
    open_start: int | None = None
    while True:
        tag = _find_think_tag(text, scan_pos)
        if tag is None:
            break
        tag_start, tag_end, is_closing, is_self_closing = tag
        if is_self_closing:
            if depth == 0:
                parts.append(text[cursor:tag_start])
                cursor = tag_end
            scan_pos = tag_end
            continue
        if not is_closing:
            if depth == 0:
                parts.append(text[cursor:tag_start])
                open_start = tag_start
            depth += 1
            cursor = tag_end
        elif depth > 0:
            depth -= 1
            if depth == 0:
                open_start = None
                cursor = tag_end
        else:
            # 游离闭合标签保留原文，避免误删正文
            parts.append(text[cursor:tag_end])
            cursor = tag_end
        scan_pos = tag_end
    if depth == 0:
        parts.append(text[cursor:])
    elif not drop_unclosed and open_start is not None:
        parts.append(text[open_start:])
    return "".join(parts).strip()


def _first_think_open_pos(text: str) -> int | None:
    """返回文本中首个非闭合且非自闭合 `<think...>` 标签的起始偏移；不存在则返回 `None`。"""
    scan_pos = 0
    while True:
        tag = _find_think_tag(text, scan_pos)
        if tag is None:
            return None
        tag_start, tag_end, is_closing, is_self_closing = tag
        if not is_closing and not is_self_closing:
            return tag_start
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

    # 带有 info string 的多行围栏（如 ` ```python title\n `）或单行非 JSON 围栏：缓存当前行尾避免 O(n²)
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
        # 仅在确实为多行头（非 JSON 或 json 带 info string）时作为开围栏
        return (fence_len, lang, nl + 1, True)
    if lang != "json" and text.find("`" * fence_len, after_ws) != -1:
        return (fence_len, lang, after_ws, False)
    return None


def _find_fence_close_line(text: str, start: int, fence_len: int) -> tuple[int, int] | None:
    """从 `start` 起线性查找至少 `fence_len` 个反引号构成的独占闭合围栏行。"""
    scan = start
    while True:
        close_match = _FENCE_CLOSE_LINE_RE.search(text, scan)
        if close_match is None:
            return None
        if len(close_match.group("ticks")) >= fence_len:
            return (close_match.start(), close_match.end())
        scan = close_match.end()


def _build_brace_match_map(text: str, start: int = 0) -> dict[int, int]:
    """单遍线性 `O(n)` 构建 `{` 到闭合 `}` 末尾偏移（开区间）的配对表。

    仅在 `stack` 非空时进入 JSON 字符串引号状态，避免普通散文中的孤立 `"` 吞掉后续合法 JSON；
    在字符串外跳过 `<think>` 块与非 JSON 代码围栏，避免块内未闭合引号污染后续配对。
    """
    matched: dict[int, int] = {}
    stack: list[int] = []
    in_string = False
    escaped = False
    in_fence_len = 0
    in_fence_is_json = False
    line_end_cache = [-1, -1]
    pos = start
    length = len(text)
    while pos < length:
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

        if ch == '"':
            if stack:
                in_string = True
            pos += 1
            continue
        if ch == "{":
            stack.append(pos)
            pos += 1
            continue
        if ch == "}":
            if stack:
                open_idx = stack.pop()
                matched[open_idx] = pos + 1
            pos += 1
            continue
        if ch == "<":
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
        elif ch == "`":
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
                        close_match = _find_fence_close_line(text, body_start, fence_len)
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
        pos += 1
    return matched


def _try_parse_whole_json_dict(text: str) -> dict[str, Any] | None:
    """尝试将整段文本解析为 JSON；非 JSON 返回 `None`，超深嵌套或合法非 `dict` 立即抛 `ValueError`。"""
    try:
        parsed = json.loads(text)
    except RecursionError as exc:
        raise ValueError(_JSON_RECURSION_ERROR_MSG) from exc
    except ValueError:
        return None
    if isinstance(parsed, dict):
        return parsed
    raise ValueError(f"JSON 解析结果必须为对象（dict），实际为 {type(parsed).__name__}")


def _try_parse_fence_dict(text: str, body_start: int, close_idx: int) -> dict[str, Any] | None:
    """尝试直接解析闭合代码围栏正文；超深嵌套或合法非 `dict` 抛 `ValueError`，语法错误返回 `None`。"""
    body = text[body_start:close_idx].strip()
    if not body:
        return None
    try:
        parsed = json.loads(body)
    except RecursionError as exc:
        raise ValueError(_JSON_RECURSION_ERROR_MSG) from exc
    except ValueError:
        return None
    if isinstance(parsed, dict):
        return parsed
    raise ValueError(f"代码块内 JSON 解析结果必须为对象（dict），实际为 {type(parsed).__name__}")


def _scan_json_dict(
    text: str,
    start: int = 0,
    limit: int | None = None,
    *,
    allow_fences: bool = True,
    collect_outside: list[str] | None = None,
    brace_cache: list[dict[int, int]] | None = None,
    poison_positions: list[int] | None = None,
) -> tuple[dict[str, Any] | None, bool, int]:
    """线性扫描感知 `<think>`、代码围栏与 JSON 字符串；返回 `(首个合法 dict, 是否遇未闭合 <think>, 恢复偏移)`。"""
    end = len(text) if limit is None else limit
    cache = brace_cache if brace_cache is not None else []
    poisons = poison_positions if poison_positions is not None else []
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
                    close_line = _find_fence_close_line(text, body_start, fence_len)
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
                # 正文解析失败（如前缀说明或字符串内含 ``` 提前截断）：
                # 复用括号配对表扫描围栏内首个合法 dict，未命中则跳过闭合围栏行避免错位配对
                inner_found, unclosed, resume_pos = _scan_json_dict(
                    text,
                    body_start,
                    close_start,
                    allow_fences=False,
                    brace_cache=cache,
                    poison_positions=poisons,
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
                cache.append(_build_brace_match_map(text, hit))
            obj_end = cache[0].get(hit)
            if obj_end is not None:
                p_idx = bisect_right(poisons, hit)
                has_poison = p_idx < len(poisons) and poisons[p_idx] < obj_end
                if not has_poison:
                    try:
                        parsed, decoded_end = _JSON_DECODER.raw_decode(text, hit)
                    except RecursionError as exc:
                        raise ValueError(_JSON_RECURSION_ERROR_MSG) from exc
                    except json.JSONDecodeError as exc:
                        if hit < exc.pos < obj_end:
                            ins_idx = bisect_right(poisons, exc.pos)
                            if ins_idx == 0 or poisons[ins_idx - 1] != exc.pos:
                                poisons.insert(ins_idx, exc.pos)
                    except ValueError:
                        pass
                    else:
                        if decoded_end == obj_end and isinstance(parsed, dict):
                            return parsed, False, obj_end
            if collect_outside is not None:
                collect_outside.append(ch)
            pos = hit + 1
            continue

        if collect_outside is not None:
            collect_outside.append(ch)
        pos = hit + 1
    return None, False, pos


def extract_json_object(text: str) -> dict[str, Any]:
    """从模型输出中提取并解析首个合法 JSON 对象（`dict`）。

    采用两段线性扫描策略兼顾零草稿泄漏与 JSON 字符串字面量完整性：
    1. 原始整体 JSON 快路径；
    2. 统一线性扫描器（感知 `<think>` 嵌套/未闭合、代码围栏与 JSON 字符串转义）。
    """
    raw_stripped = text.strip() if text else ""
    if not raw_stripped:
        raise ValueError("模型输出为空，无法提取 JSON 对象")

    # Path 1: 原始整体 JSON 快路径（保留字符串内任何 <think> 或 ``` 字面量）
    whole_raw = _try_parse_whole_json_dict(raw_stripped)
    if whole_raw is not None:
        return whole_raw

    # Path 2: 统一线性扫描器，跳过已闭合 <think>、遇未闭合 <think> 立即终止且绝不篡改 JSON 字符串
    outside_parts: list[str] = []
    found, unclosed, _ = _scan_json_dict(text, collect_outside=outside_parts)
    if found is not None:
        return found
    if not unclosed:
        outside = "".join(outside_parts).strip()
        if outside:
            _try_parse_whole_json_dict(outside)

    raise ValueError("未能从模型输出中提取合法 JSON 对象（dict）")


@dataclass(frozen=True, kw_only=True)
class SurgicalReplaceBlock:
    """单条手术式文本替换指令。"""

    search: str
    replace: str
    label: str = ""
    replace_all: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.search, str) or not self.search:
            raise ValueError("SurgicalReplaceBlock.search 必须为非空字符串")
        if not isinstance(self.replace, str):
            raise ValueError("SurgicalReplaceBlock.replace 必须为字符串")


@dataclass(frozen=True, kw_only=True)
class SurgicalEditResult:
    """手术式 Prompt 编辑结果摘要。"""

    content: str
    applied_count: int
    appended_count: int
    unmatched_blocks: tuple[str, ...]
    changed: bool


def _coerce_replace_block(item: SurgicalReplaceBlock | Mapping[str, Any]) -> SurgicalReplaceBlock:
    if isinstance(item, SurgicalReplaceBlock):
        return item
    if not isinstance(item, Mapping):
        raise TypeError(f"replace_blocks 元素必须为 SurgicalReplaceBlock 或 Mapping，实际为 {type(item).__name__}")
    raw_search = item.get("search")
    raw_replace = item.get("replace")
    if not isinstance(raw_search, str) or not raw_search:
        raise ValueError("replace_blocks 项缺少非空字符串字段 'search'")
    if not isinstance(raw_replace, str):
        raise ValueError("replace_blocks 项缺少字符串字段 'replace'")
    raw_label = item.get("label", "")
    raw_replace_all = item.get("replace_all", False)
    if not isinstance(raw_replace_all, bool):
        raise ValueError("replace_blocks 项字段 'replace_all' 必须为布尔值")
    return SurgicalReplaceBlock(
        search=raw_search,
        replace=raw_replace,
        label=str(raw_label) if raw_label else "",
        replace_all=raw_replace_all,
    )


def apply_surgical_prompt_edits(
    base_prompt: str,
    *,
    replace_blocks: Sequence[SurgicalReplaceBlock | Mapping[str, Any]] = (),
    append_rules: Sequence[str] = (),
) -> SurgicalEditResult:
    """按顺序执行手术式 Prompt 替换与去重规则追加。

    - 未命中的替换块仅记录至 `unmatched_blocks`，绝不抛错或毁损原 Prompt；
    - `append_rules` 仅追加尚未存在于当前 Prompt 中的非空规则文本；
    - 返回结果包含精确的 `changed` 布尔标志，便于配合零产出 `UNSAFE` 检查。
    """
    current = base_prompt
    applied_count = 0
    unmatched: list[str] = []

    for raw_block in replace_blocks:
        block = _coerce_replace_block(raw_block)
        if block.search not in current:
            unmatched.append(block.label or block.search[:80])
            continue
        if block.replace_all:
            current = current.replace(block.search, block.replace)
        else:
            current = current.replace(block.search, block.replace, 1)
        applied_count += 1

    appended_count = 0
    for raw_rule in append_rules:
        if not isinstance(raw_rule, str):
            continue
        rule = raw_rule.strip()
        if not rule or rule in current:
            continue
        if current and not current.endswith("\n"):
            current += "\n"
        current += rule
        appended_count += 1

    return SurgicalEditResult(
        content=current,
        applied_count=applied_count,
        appended_count=appended_count,
        unmatched_blocks=tuple(unmatched),
        changed=(current != base_prompt),
    )


class SharedDiagnosisProposalGenerator(ABC):
    """支持 `INV` / `DOM` 双维共享单轮诊断的提案生成器抽象基类。

    按 `(str(evidence_dir.resolve()), base_bundle.compute_content_sha256())` 键加 `asyncio.Lock`
    缓存单轮诊断结果，确保并发执行双维提案时仅发起一次诊断，并向子类透传确定性
    `diagnosis_charge_id` 供 `EvolveBudgetGuard.record(..., charge_id=...)` 防双计。
    """

    def __init__(self) -> None:
        self._diagnosis_lock = asyncio.Lock()
        self._diagnosis_cache: dict[tuple[str, str], Any] = {}

    @staticmethod
    def diagnosis_charge_id(*, evidence_dir: Path, base_bundle: HarnessBundle) -> str:
        """为当前证据树与基线 Bundle 组合生成确定性诊断计费幂等键。"""
        ev_digest = hashlib.sha256(str(evidence_dir.resolve()).encode("utf-8")).hexdigest()[:12]
        bundle_sha = base_bundle.compute_content_sha256()[:16]
        return f"diagnosis:{bundle_sha}:{ev_digest}"

    def clear_diagnosis_cache(self) -> None:
        """清空本地缓存的单轮诊断结果。"""
        self._diagnosis_cache.clear()

    async def _get_or_create_diagnosis(self, *, evidence_dir: Path, base_bundle: HarnessBundle) -> Any:
        key = (str(evidence_dir.resolve()), base_bundle.compute_content_sha256())
        if key in self._diagnosis_cache:
            return self._diagnosis_cache[key]
        async with self._diagnosis_lock:
            if key in self._diagnosis_cache:
                return self._diagnosis_cache[key]
            charge_id = self.diagnosis_charge_id(evidence_dir=evidence_dir, base_bundle=base_bundle)
            diagnosis = await self.diagnose(
                evidence_dir=evidence_dir,
                base_bundle=base_bundle,
                charge_id=charge_id,
            )
            self._diagnosis_cache[key] = diagnosis
            return diagnosis

    @abstractmethod
    async def diagnose(
        self,
        *,
        evidence_dir: Path,
        base_bundle: HarnessBundle,
        charge_id: str,
    ) -> Any:
        """执行单轮共享诊断（建议透传 `charge_id` 至 LLM 客户端以防重复计费）。"""

    @abstractmethod
    async def propose_for_dimension(
        self,
        dimension: ProposalDimension,
        *,
        evidence_dir: Path,
        base_bundle: HarnessBundle,
        diagnosis: Any,
        validation_feedback: tuple[str, ...] = (),
        attempt: int = 0,
    ) -> EvolveProposal | None:
        """基于共享诊断结果为指定维度（`INV` / `DOM`）生成演进提案。"""

    async def generate(
        self,
        dimension: ProposalDimension,
        *,
        evidence_dir: Path,
        base_bundle: HarnessBundle,
        validation_feedback: tuple[str, ...] = (),
        attempt: int = 0,
    ) -> EvolveProposal | None:
        """满足 `ProposalGenerator` 协议：共享单次诊断并分发至单维提案生成。"""
        diagnosis = await self._get_or_create_diagnosis(evidence_dir=evidence_dir, base_bundle=base_bundle)
        return await self.propose_for_dimension(
            dimension,
            evidence_dir=evidence_dir,
            base_bundle=base_bundle,
            diagnosis=diagnosis,
            validation_feedback=validation_feedback,
            attempt=attempt,
        )


__all__ = [
    "SharedDiagnosisProposalGenerator",
    "SurgicalEditResult",
    "SurgicalReplaceBlock",
    "apply_surgical_prompt_edits",
    "extract_json_object",
    "strip_think_blocks",
]
