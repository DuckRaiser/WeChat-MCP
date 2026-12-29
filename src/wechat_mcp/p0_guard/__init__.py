"""
[INPUT]: 依赖 allowlist.py、attachments.py、cli.py、config.py、cursor_store.py、pinned_radar.py、red_dot_detector.py、server_guard.py、title_cache.py
[OUTPUT]: 导出 p0_guard 子包的对外公共符号（配置、名单策略、MCP 物理只读挂载、红点巡检雷达、游标存储、标题缓存与三层附件直取）
[POS]: wechat_mcp.p0_guard 独立外挂子包的唯一公开聚合出口
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from .allowlist import (
    AllowlistMatch,
    ChatAllowlist,
    ChatPolicy,
    ChatRule,
    PolicyDecision,
    PolicyMode,
    normalize_chat_name,
)
from .attachments import (
    AttachmentClue,
    AttachmentRetriever,
    extract_attachment_clues,
    find_local_attachments,
    parse_size_to_bytes,
)
from .cli import (
    add_p0_cli_arguments,
    config_from_cli_args,
    configure_mcp_server_from_args,
    maybe_run_p0_cli_command,
)
from .config import (
    P0GuardConfig,
    build_p0_config,
    load_allowlist_file,
    parse_bool_flag,
    parse_inline_allow_chats,
)
from .cursor_store import (
    CursorDiffResult,
    MessageCursorStore,
    compute_message_base_hash,
)
from .pinned_radar import (
    OpenedChatSnapshot,
    PinnedWhitelistRadar,
    ProductionWeChatRadarAdapter,
    SidebarFrame,
    SidebarRowObservation,
    SidebarSweepAdapter,
)
from .red_dot_detector import (
    BoxRect,
    RedBadgeDetection,
    detect_row_red_badge,
    is_screen_locked_or_black,
    is_wechat_red_rgb,
)
from .server_guard import (
    PER_CHAT_GUARDED_PARAMS,
    READ_ONLY_TOOL_ALLOWLIST,
    apply_p0_guard,
    reset_p0_guard,
)
from .title_cache import (
    TitleMappingCache,
    TitleMappingEntry,
    atomic_write_json,
)

__all__ = [
    "AllowlistMatch",
    "AttachmentClue",
    "AttachmentRetriever",
    "BoxRect",
    "ChatAllowlist",
    "ChatPolicy",
    "ChatRule",
    "CursorDiffResult",
    "MessageCursorStore",
    "OpenedChatSnapshot",
    "P0GuardConfig",
    "PER_CHAT_GUARDED_PARAMS",
    "PinnedWhitelistRadar",
    "PolicyDecision",
    "PolicyMode",
    "ProductionWeChatRadarAdapter",
    "READ_ONLY_TOOL_ALLOWLIST",
    "RedBadgeDetection",
    "SidebarFrame",
    "SidebarRowObservation",
    "SidebarSweepAdapter",
    "TitleMappingCache",
    "TitleMappingEntry",
    "add_p0_cli_arguments",
    "apply_p0_guard",
    "atomic_write_json",
    "build_p0_config",
    "compute_message_base_hash",
    "config_from_cli_args",
    "configure_mcp_server_from_args",
    "detect_row_red_badge",
    "extract_attachment_clues",
    "find_local_attachments",
    "is_screen_locked_or_black",
    "is_wechat_red_rgb",
    "load_allowlist_file",
    "maybe_run_p0_cli_command",
    "normalize_chat_name",
    "parse_bool_flag",
    "parse_inline_allow_chats",
    "parse_size_to_bytes",
    "reset_p0_guard",
]
