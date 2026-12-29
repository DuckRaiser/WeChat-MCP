"""
[INPUT]: 依赖 cli.py 的 main 函数
[OUTPUT]: 提供 `python -m wechat_mcp.p0_guard` 可执行入口
[POS]: p0_guard 子包的模块直接执行入口
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
