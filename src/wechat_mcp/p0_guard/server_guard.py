"""
[INPUT]: 依赖 Python 标准库 json、pathlib、typing；依赖 mcp.types 的 CallToolResult、TextContent、ToolAnnotations；依赖 attachments.py、config.py、cursor_store.py、pinned_radar.py、title_cache.py
[OUTPUT]: 导出 READ_ONLY_TOOL_ALLOWLIST、PER_CHAT_GUARDED_PARAMS、apply_p0_guard、reset_p0_guard
[POS]: p0_guard 的 MCPServer 双重防线挂载层，负责物理只读裁剪、调度前阻断、名单双模式门禁与新增 P0 只读工具注册
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mcp.types import CallToolResult, TextContent, ToolAnnotations

from .attachments import AttachmentRetriever, find_local_attachments
from .config import P0GuardConfig
from .cursor_store import MessageCursorStore
from .pinned_radar import (
    PinnedWhitelistRadar,
    ProductionWeChatRadarAdapter,
    SidebarSweepAdapter,
)
from .title_cache import TitleMappingCache

# Strict default-deny read-only allowlist (verified from src/wechat_mcp/mcp_server.py).
READ_ONLY_TOOL_ALLOWLIST: frozenset[str] = frozenset(
    {
        "list_recent_chats",
        "fetch_messages_by_chat",
        "search_chat_messages",
        "search_chat_history",
        "get_chat_info",
        "download_chat_media",
        "read_chat_link",
        "read_moments",
        "poll_unread_sweep",
        "poll_pinned_whitelist",
        "find_local_attachments",
    }
)

# Per-chat / per-contact arguments validated BEFORE any upstream GUI function runs.
PER_CHAT_GUARDED_PARAMS: dict[str, tuple[str, ...]] = {
    "fetch_messages_by_chat": ("chat_name",),
    "search_chat_messages": ("chat_name",),
    "search_chat_history": ("chat_name",),
    "get_chat_info": ("chat_name",),
    "download_chat_media": ("chat_name",),
    "read_chat_link": ("chat_name",),
    "read_moments": ("chat_name",),
    "reply_to_messages_by_chat": ("chat_name",),
    "forward_message_by_chat": ("from_chat_name", "to_chat_name"),
    "edit_contact_info": ("chat_name",),
    "edit_group_chat_info": ("chat_name",),
    "interact_moment": ("chat_name",),
}

_P0_READ_ONLY_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)
_BASELINE_ATTR = "_p0_guard_baseline"


def _to_tool_result(payload: dict[str, Any], *, convert_result: bool) -> Any:
    if not convert_result:
        return payload
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
        structured_content=payload,
    )


def _extract_dict_payload(result: Any) -> dict[str, Any] | None:
    if isinstance(result, dict):
        return result
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return structured
    for block in getattr(result, "content", None) or ():
        text = getattr(block, "text", None)
        if isinstance(text, str) and text.strip().startswith("{"):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    return None


def _replace_result_payload(result: Any, new_payload: dict[str, Any], *, convert_result: bool) -> Any:
    if not convert_result or isinstance(result, dict):
        return new_payload
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(new_payload, ensure_ascii=False))],
        structured_content=new_payload,
        is_error=bool(getattr(result, "is_error", False)),
    )


def _build_radar(
    config: P0GuardConfig,
    *,
    adapter: SidebarSweepAdapter | None,
    state_file: str | None = None,
    title_cache_file: str | None = None,
    wechat_files_dir: str | None = None,
    allow_click_download: bool | None = None,
    max_click_download_mb: float | None = None,
    click_download_cooldown_sec: float | None = None,
    download_timeout_sec: float | None = None,
) -> PinnedWhitelistRadar:
    assert config.allowlist is not None
    eff_adapter = adapter if adapter is not None else ProductionWeChatRadarAdapter()
    eff_state = Path(state_file).expanduser() if state_file else config.state_file
    eff_cache = Path(title_cache_file).expanduser() if title_cache_file else config.title_cache_file
    eff_files = Path(wechat_files_dir).expanduser() if wechat_files_dir else config.wechat_files_dir

    retriever = (
        AttachmentRetriever(
            eff_files,
            allow_click_download=(
                config.allow_click_download if allow_click_download is None else bool(allow_click_download)
            ),
            max_click_download_mb=(
                config.max_click_download_mb if max_click_download_mb is None else float(max_click_download_mb)
            ),
            click_download_cooldown_sec=(
                config.click_download_cooldown_sec
                if click_download_cooldown_sec is None
                else float(click_download_cooldown_sec)
            ),
            download_timeout_sec=(
                config.download_timeout_sec if download_timeout_sec is None else float(download_timeout_sec)
            ),
            click_callback=eff_adapter.click_attachment_card,
        )
        if eff_files is not None
        else None
    )
    return PinnedWhitelistRadar(
        config.allowlist,
        eff_adapter,
        cursor_store=MessageCursorStore(eff_state),
        title_cache=TitleMappingCache(eff_cache) if eff_cache is not None else None,
        attachment_retriever=retriever,
        min_action_delay_sec=config.min_action_delay_sec,
        max_action_delay_sec=config.max_action_delay_sec,
    )


def _snapshot_baseline(mcp_server: Any) -> dict[str, Any]:
    tm = mcp_server._tool_manager
    baseline = getattr(mcp_server, _BASELINE_ATTR, None)
    if baseline is None:
        baseline = {
            "tools": dict(tm._tools),
            "call_tool": tm.call_tool,
            "add_tool": tm.add_tool,
        }
        setattr(mcp_server, _BASELINE_ATTR, baseline)
    return baseline


def reset_p0_guard(mcp_server: Any) -> None:
    """Restore an `MCPServer` instance back to its original pre-guard tool registry."""
    baseline = getattr(mcp_server, _BASELINE_ATTR, None)
    if baseline is None:
        return
    tm = mcp_server._tool_manager
    tm._tools = dict(baseline["tools"])
    tm.call_tool = baseline["call_tool"]
    tm.add_tool = baseline["add_tool"]


def _register_p0_tools(
    orig_add_tool: Any,
    config: P0GuardConfig,
    radar_adapter: SidebarSweepAdapter | None,
) -> None:
    def poll_unread_sweep(
        max_scroll_pages: int | None = None,
        stop_after_clean_rows: int | None = None,
        max_chats_per_poll: int | None = None,
        message_limit: int = 50,
        dry_run: bool = False,
        state_file: str | None = None,
        title_cache_file: str | None = None,
        wechat_files_dir: str | None = None,
        allow_click_download: bool | None = None,
        max_click_download_mb: float | None = None,
        click_download_cooldown_sec: float | None = None,
        download_timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        """Read-only Top-Active Unread Sweep across pinned and top active sessions."""
        if config.allowlist is None:
            return {
                "ok": False,
                "error": "policy_not_configured",
                "error_code": "policy_not_configured",
                "message": "Configure allowlist or denylist before calling poll_unread_sweep.",
            }
        radar = _build_radar(
            config,
            adapter=radar_adapter,
            state_file=state_file,
            title_cache_file=title_cache_file,
            wechat_files_dir=wechat_files_dir,
            allow_click_download=allow_click_download,
            max_click_download_mb=max_click_download_mb,
            click_download_cooldown_sec=click_download_cooldown_sec,
            download_timeout_sec=download_timeout_sec,
        )
        return radar.poll_unread_sweep(
            max_scroll_pages=(
                config.max_scroll_pages if max_scroll_pages is None else int(max_scroll_pages)
            ),
            stop_after_clean_rows=(
                config.stop_after_clean_rows
                if stop_after_clean_rows is None
                else int(stop_after_clean_rows)
            ),
            max_chats_per_poll=(
                config.max_chats_per_poll
                if max_chats_per_poll is None
                else int(max_chats_per_poll)
            ),
            message_limit=int(message_limit),
            dry_run=bool(dry_run),
        )

    def poll_pinned_whitelist(
        message_limit: int = 50,
        dry_run: bool = False,
        state_file: str | None = None,
        title_cache_file: str | None = None,
        wechat_files_dir: str | None = None,
        allow_click_download: bool | None = None,
        max_click_download_mb: float | None = None,
        click_download_cooldown_sec: float | None = None,
        download_timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        """Read-only pinned-region unread poll (zero scrolling, zero Cmd+F fallback)."""
        if config.allowlist is None:
            return {
                "ok": False,
                "error": "policy_not_configured",
                "error_code": "policy_not_configured",
                "message": "Configure allowlist before calling poll_pinned_whitelist.",
            }
        radar = _build_radar(
            config,
            adapter=radar_adapter,
            state_file=state_file,
            title_cache_file=title_cache_file,
            wechat_files_dir=wechat_files_dir,
            allow_click_download=allow_click_download,
            max_click_download_mb=max_click_download_mb,
            click_download_cooldown_sec=click_download_cooldown_sec,
            download_timeout_sec=download_timeout_sec,
        )
        return radar.poll_pinned_whitelist(message_limit=int(message_limit), dry_run=bool(dry_run))

    def find_local_attachments_tool(
        filename_query: str | None = None,
        extension: str | None = None,
        files_dir: str | None = None,
        time_window_sec: float | None = None,
        min_confidence: float = 0.65,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Pure local filesystem read-only scan for plaintext WeChat 4.x attachments."""
        target_dir = Path(files_dir).expanduser() if files_dir else config.wechat_files_dir
        if target_dir is None:
            return {
                "ok": False,
                "error": "files_dir_not_configured",
                "error_code": "files_dir_not_configured",
                "message": "Pass files_dir or configure --wechat-files-dir / WECHAT_MCP_FILES_DIR.",
            }
        return find_local_attachments(
            target_dir,
            filename_query=filename_query,
            extension=extension,
            time_window_sec=time_window_sec,
            min_confidence=min_confidence,
            limit=limit,
        )

    orig_add_tool(poll_unread_sweep, name="poll_unread_sweep", annotations=_P0_READ_ONLY_ANNOTATIONS)
    orig_add_tool(poll_pinned_whitelist, name="poll_pinned_whitelist", annotations=_P0_READ_ONLY_ANNOTATIONS)
    orig_add_tool(find_local_attachments_tool, name="find_local_attachments", annotations=_P0_READ_ONLY_ANNOTATIONS)


def apply_p0_guard(
    mcp_server: Any,
    config: P0GuardConfig,
    *,
    radar_adapter: SidebarSweepAdapter | None = None,
) -> None:
    """Mount physical read-only filtering, chat policy gating, and P0 tools onto `mcp_server`."""
    baseline = _snapshot_baseline(mcp_server)
    reset_p0_guard(mcp_server)
    if not config.is_active:
        return

    tm = mcp_server._tool_manager
    orig_add_tool = baseline["add_tool"]
    orig_call_tool = baseline["call_tool"]
    _register_p0_tools(orig_add_tool, config, radar_adapter)

    # Defense 1: Physically remove non-read-only tools and reject late registration.
    if config.read_only:
        for tool_name in list(tm._tools.keys()):
            if tool_name not in READ_ONLY_TOOL_ALLOWLIST:
                del tm._tools[tool_name]

        def guarded_add_tool(fn: Any, name: str | None = None, **kwargs: Any) -> Any:
            resolved_name = name or getattr(fn, "__name__", "")
            if resolved_name not in READ_ONLY_TOOL_ALLOWLIST:
                raise PermissionError(
                    f"read_only_violation: cannot register non-read-only tool {resolved_name!r}"
                )
            return orig_add_tool(fn, name=name, **kwargs)

        tm.add_tool = guarded_add_tool

    # Defense 2: Intercept every call_tool dispatch BEFORE entering any tool implementation.
    async def guarded_call_tool(
        name: str,
        arguments: dict[str, Any],
        context: Any,
        convert_result: bool = False,
    ) -> Any:
        args = arguments if isinstance(arguments, dict) else {}

        if config.read_only and name not in READ_ONLY_TOOL_ALLOWLIST:
            return _to_tool_result(
                {
                    "ok": False,
                    "error": "read_only_violation",
                    "error_code": "read_only_violation",
                    "tool": name,
                    "message": f"Tool {name!r} is physically blocked in strict read-only mode.",
                },
                convert_result=convert_result,
            )

        policy = config.allowlist
        if policy is not None and name in PER_CHAT_GUARDED_PARAMS:
            for param_name in PER_CHAT_GUARDED_PARAMS[name]:
                raw_val = args.get(param_name)
                values = raw_val if (isinstance(raw_val, list) and raw_val) else [raw_val]
                for target_chat in values:
                    decision = policy.evaluate(
                        target_chat if isinstance(target_chat, str) else None
                    )
                    if not decision.allowed:
                        return _to_tool_result(
                            {
                                "ok": False,
                                "error": "chat_not_allowed",
                                "error_code": "chat_not_allowed",
                                "policy_mode": decision.policy_mode,
                                "reason": decision.reason,
                                "tool": name,
                                "param": param_name,
                                "chat_name": target_chat,
                                "message": (
                                    f"Chat {target_chat!r} blocked by {decision.policy_mode} "
                                    f"policy ({decision.reason}) before accessing WeChat GUI."
                                ),
                            },
                            convert_result=convert_result,
                        )

        raw_result = await orig_call_tool(name, args, context, convert_result=convert_result)
        if policy is not None and name == "list_recent_chats":
            payload = _extract_dict_payload(raw_result)
            if payload is not None:
                filtered = policy.filter_recent_chats_payload(payload)
                return _replace_result_payload(raw_result, filtered, convert_result=convert_result)
        return raw_result

    tm.call_tool = guarded_call_tool
