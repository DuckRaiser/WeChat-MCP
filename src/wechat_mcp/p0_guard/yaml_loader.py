"""
[INPUT]: 依赖 Python 标准库 json、typing
[OUTPUT]: 导出 parse_simple_yaml、parse_strict_json
[POS]: p0_guard 的单一语义严格 JSON/YAML 解析器，拒绝重复键、未消费尾部、Tab 缩进与歧义标量，供 config.py 调用
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

import json
from typing import Any


def _reject_duplicate_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def parse_strict_json(text: str) -> Any:
    """Parse JSON while strictly rejecting duplicate object keys."""
    return json.loads(text, object_pairs_hook=_reject_duplicate_json_pairs)


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _split_mapping_kv(content: str) -> tuple[str, str] | None:
    """
    Split a YAML mapping line on `:` only when `:` is outside quotes and followed
    by whitespace or end-of-line (so unquoted `A:B` or URLs are treated as scalars).
    """
    in_single = False
    in_double = False
    escaped = False
    n = len(content)
    for idx, ch in enumerate(content):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            if idx == n - 1 or content[idx + 1] in (" ", "\t"):
                return content[:idx].strip(), content[idx + 1 :].strip()
    return None


def _split_inline_list(inner: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    in_s = False
    in_d = False
    escaped = False
    for ch in inner:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_d:
            buf.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
            buf.append(ch)
        elif ch == '"' and not in_s:
            in_d = not in_d
            buf.append(ch)
        elif ch == "," and not in_s and not in_d:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    if in_s or in_d:
        raise ValueError(f"Unterminated quote in inline YAML list: [{inner}]")
    if buf:
        parts.append("".join(buf))
    return parts


def _parse_yaml_scalar(token: str) -> Any:
    s = token.strip()
    if not s:
        return ""
    if s.startswith('"'):
        if len(s) < 2 or not s.endswith('"'):
            raise ValueError(f"Unterminated double-quoted YAML scalar: {s!r}")
        return json.loads(s)
    if s.startswith("'"):
        if len(s) < 2 or not s.endswith("'"):
            raise ValueError(f"Unterminated single-quoted YAML scalar: {s!r}")
        return s[1:-1].replace("''", "'")
    if s.startswith("["):
        if not s.endswith("]"):
            raise ValueError(f"Unterminated inline YAML list: {s!r}")
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(p) for p in _split_inline_list(inner) if p.strip()]
    low = s.casefold()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def _is_seq_line(content: str) -> bool:
    return content == "-" or content.startswith("- ")


def parse_simple_yaml(text: str) -> Any:
    """
    Single-semantic strict parser for chat policy YAML files.

    Supports mappings, indented and same-indent sequences, inline lists with escaped
    quotes, quoted/unquoted scalars, and `#` comments. Rejects tabs in indentation,
    duplicate mapping keys, malformed quotes, and unconsumed trailing lines.
    """
    raw_lines: list[tuple[int, str]] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        leading_ws_len = len(cleaned) - len(cleaned.lstrip(" \t"))
        if "\t" in cleaned[:leading_ws_len]:
            raise ValueError(f"Tabs are not allowed for YAML indentation (line {line_no})")
        raw_lines.append((leading_ws_len, cleaned[leading_ws_len:]))

    if not raw_lines:
        return {}

    def parse_block(start: int, base_indent: int) -> tuple[Any, int]:
        idx = start
        _, first_content = raw_lines[idx]
        if _is_seq_line(first_content):
            items: list[Any] = []
            while idx < len(raw_lines):
                ind, content = raw_lines[idx]
                if ind != base_indent or not _is_seq_line(content):
                    break
                rest = content[2:].strip() if content.startswith("- ") else ""
                idx += 1
                if not rest:
                    if idx < len(raw_lines) and raw_lines[idx][0] > ind:
                        child, idx = parse_block(idx, raw_lines[idx][0])
                        items.append(child)
                    else:
                        items.append(None)
                    continue

                kv = _split_mapping_kv(rest)
                if kv is not None:
                    key_raw, val_s = kv
                    key = str(_parse_yaml_scalar(key_raw))
                    entry: dict[str, Any] = {}
                    if val_s:
                        entry[key] = _parse_yaml_scalar(val_s)
                    elif idx < len(raw_lines) and (
                        raw_lines[idx][0] > ind
                        or (raw_lines[idx][0] == ind + 2 and _is_seq_line(raw_lines[idx][1]))
                    ):
                        child, idx = parse_block(idx, raw_lines[idx][0])
                        entry[key] = child
                    else:
                        entry[key] = None
                    if idx < len(raw_lines) and raw_lines[idx][0] > ind:
                        extra, idx = parse_block(idx, raw_lines[idx][0])
                        if not isinstance(extra, dict):
                            raise ValueError(f"Expected mapping continuation under {key!r}")
                        for ek, ev in extra.items():
                            if ek in entry:
                                raise ValueError(f"Duplicate YAML key: {ek!r}")
                            entry[ek] = ev
                    items.append(entry)
                else:
                    items.append(_parse_yaml_scalar(rest))
            return items, idx

        mapping: dict[str, Any] = {}
        while idx < len(raw_lines):
            ind, content = raw_lines[idx]
            if ind < base_indent:
                break
            if ind > base_indent:
                raise ValueError(f"Unexpected YAML indentation at line: {content!r}")
            kv = _split_mapping_kv(content)
            if kv is None:
                raise ValueError(f"Expected 'key: value' in YAML line: {content!r}")
            key_raw, val_s = kv
            key = str(_parse_yaml_scalar(key_raw))
            if key in mapping:
                raise ValueError(f"Duplicate YAML key: {key!r}")
            idx += 1
            if val_s:
                mapping[key] = _parse_yaml_scalar(val_s)
            elif idx < len(raw_lines) and (
                raw_lines[idx][0] > ind
                or (raw_lines[idx][0] == ind and _is_seq_line(raw_lines[idx][1]))
            ):
                child, idx = parse_block(idx, raw_lines[idx][0])
                mapping[key] = child
            else:
                mapping[key] = []
        return mapping, idx

    parsed, next_idx = parse_block(0, raw_lines[0][0])
    if next_idx != len(raw_lines):
        raise ValueError(
            f"Unconsumed trailing YAML content starting at: {raw_lines[next_idx][1]!r}"
        )
    return parsed
