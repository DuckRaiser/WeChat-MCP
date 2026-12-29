"""
[INPUT]: 依赖 Python 标准库 json、typing
[OUTPUT]: 导出 parse_simple_yaml
[POS]: p0_guard 的零依赖 YAML 子集解析器，供 config.py 在未安装 PyYAML 时加载 `.yaml`/`.yml` 策略配置
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

import json
from typing import Any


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


def _parse_yaml_scalar(token: str) -> Any:
    s = token.strip()
    if not s:
        return ""
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        if len(s) >= 2:
            if s[0] == '"':
                return json.loads(s)
            return s[1:-1].replace("''", "'")
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        parts: list[str] = []
        buf: list[str] = []
        in_s = False
        in_d = False
        for ch in inner:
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
        if buf:
            parts.append("".join(buf))
        return [_parse_yaml_scalar(p) for p in parts if p.strip()]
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


def parse_simple_yaml(text: str) -> Any:
    """Zero-dependency parser for the YAML subset used by chat policy config files."""
    raw_lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        if "\t" in cleaned[:indent]:
            raise ValueError("Tabs are not allowed for YAML indentation")
        raw_lines.append((indent, cleaned.lstrip(" ")))

    if not raw_lines:
        return {}

    def parse_block(start: int, base_indent: int) -> tuple[Any, int]:
        idx = start
        _, first_content = raw_lines[idx]
        if first_content.startswith("- ") or first_content == "-":
            items: list[Any] = []
            while idx < len(raw_lines):
                ind, content = raw_lines[idx]
                if ind != base_indent or not (content.startswith("- ") or content == "-"):
                    break
                rest = content[2:].strip() if content.startswith("- ") else ""
                idx += 1
                if not rest:
                    if idx < len(raw_lines) and raw_lines[idx][0] > ind:
                        child, idx = parse_block(idx, raw_lines[idx][0])
                        items.append(child)
                    else:
                        items.append(None)
                elif ":" in rest and not (rest.startswith('"') or rest.startswith("'")):
                    key, _, val = rest.partition(":")
                    entry: dict[str, Any] = {}
                    val_s = val.strip()
                    if val_s:
                        entry[key.strip()] = _parse_yaml_scalar(val_s)
                    elif idx < len(raw_lines) and raw_lines[idx][0] > ind:
                        child, idx = parse_block(idx, raw_lines[idx][0])
                        entry[key.strip()] = child
                    else:
                        entry[key.strip()] = None
                    if idx < len(raw_lines) and raw_lines[idx][0] > ind:
                        extra, idx = parse_block(idx, raw_lines[idx][0])
                        if not isinstance(extra, dict):
                            raise ValueError(f"Expected mapping continuation under {key!r}")
                        entry.update(extra)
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
            if ":" not in content:
                raise ValueError(f"Expected 'key: value' in YAML line: {content!r}")
            key_raw, _, val_raw = content.partition(":")
            key = str(_parse_yaml_scalar(key_raw.strip()))
            val_s = val_raw.strip()
            idx += 1
            if val_s:
                mapping[key] = _parse_yaml_scalar(val_s)
            elif idx < len(raw_lines) and raw_lines[idx][0] > ind:
                child, idx = parse_block(idx, raw_lines[idx][0])
                mapping[key] = child
            else:
                mapping[key] = []
        return mapping, idx

    parsed, _ = parse_block(0, raw_lines[0][0])
    return parsed
