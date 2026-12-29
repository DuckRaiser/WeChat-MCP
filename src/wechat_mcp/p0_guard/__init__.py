"""
[INPUT]: 依赖 allowlist.py、attachments.py、cli.py、config.py、cursor_store.py、gui_lock.py、pinned_radar.py、red_dot_detector.py、server_guard.py、title_cache.py
[OUTPUT]: 导出 p0_guard 子包的对外公共符号（配置、名单策略、单例 GUI 锁、MCP 物理只读挂载、两阶段巡检雷达、游标存储、标题缓存与三层附件直取）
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
    SharedCooldownTracker,
    extract_attachment_clues,
    find_local_attachments,
    open_file_safely_under_root,
    parse_size_to_bytes,
)
from .cli import (
    add_p0_cli_arguments,
    config_from_cli_args,
    configure_mcp_server_from_args,
    configure_mcp_server_from_env,
    maybe_run_p0_cli_command,
)
from .config import (
    P0GuardConfig,
    ReadOnlyProfile,
    build_p0_config,
    load_allowlist_file,
    parse_bool_flag,
    parse_inline_allow_chats,
)
from .cursor_store import (
    CursorDiffResult,
    MessageCursorStore,
    OverlapStatus,
    StagedCursorUpdate,
    compute_message_base_hash,
)
from .gui_lock import (
    GuiLockUnavailableError,
    get_gui_lock_context_factory,
    get_shared_gui_lock_object,
    process_gui_mutex,
    register_gui_lock_context,
)
from .pinned_radar import (
    FrameErrorKind,
    MessagePageSnapshot,
    PinnedWhitelistRadar,
    ProductionWeChatRadarAdapter,
    SelectedChatHeader,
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
    COMPAT_READ_ONLY_EXTRA_TOOLS,
    PER_CHAT_GUARDED_PARAMS,
    READ_ONLY_TOOL_ALLOWLIST,
    STRICT_READ_ONLY_BASE_TOOLS,
    apply_p0_guard,
    effective_readonly_tools,
    reset_p0_guard,
)
from .title_cache import (
    CorruptStateError,
    TitleMappingCache,
    TitleMappingEntry,
    atomic_write_json,
    file_lock,
    merge_title_mapping_dicts,
    quarantine_corrupt_file,
)

__all__ = [
    "AllowlistMatch",
    "AttachmentClue",
    "AttachmentRetriever",
    "BoxRect",
    "COMPAT_READ_ONLY_EXTRA_TOOLS",
    "ChatAllowlist",
    "ChatPolicy",
    "ChatRule",
    "CorruptStateError",
    "CursorDiffResult",
    "FrameErrorKind",
    "GuiLockUnavailableError",
    "MessageCursorStore",
    "MessagePageSnapshot",
    "OverlapStatus",
    "P0GuardConfig",
    "PER_CHAT_GUARDED_PARAMS",
    "PinnedWhitelistRadar",
    "PolicyDecision",
    "PolicyMode",
    "ProductionWeChatRadarAdapter",
    "READ_ONLY_TOOL_ALLOWLIST",
    "ReadOnlyProfile",
    "RedBadgeDetection",
    "STRICT_READ_ONLY_BASE_TOOLS",
    "SelectedChatHeader",
    "SharedCooldownTracker",
    "SidebarFrame",
    "SidebarRowObservation",
    "SidebarSweepAdapter",
    "StagedCursorUpdate",
    "TitleMappingCache",
    "TitleMappingEntry",
    "add_p0_cli_arguments",
    "apply_p0_guard",
    "atomic_write_json",
    "build_p0_config",
    "compute_message_base_hash",
    "config_from_cli_args",
    "configure_mcp_server_from_args",
    "configure_mcp_server_from_env",
    "detect_row_red_badge",
    "effective_readonly_tools",
    "extract_attachment_clues",
    "file_lock",
    "find_local_attachments",
    "get_gui_lock_context_factory",
    "get_shared_gui_lock_object",
    "is_screen_locked_or_black",
    "is_wechat_red_rgb",
    "load_allowlist_file",
    "maybe_run_p0_cli_command",
    "merge_title_mapping_dicts",
    "normalize_chat_name",
    "open_file_safely_under_root",
    "parse_bool_flag",
    "parse_inline_allow_chats",
    "parse_size_to_bytes",
    "process_gui_mutex",
    "quarantine_corrupt_file",
    "register_gui_lock_context",
    "reset_p0_guard",
]
