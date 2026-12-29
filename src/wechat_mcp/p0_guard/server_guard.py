"""
[INPUT]: 依赖 Python 标准库 contextlib、json、time、typing；依赖 mcp.types 的 CallToolResult、TextContent、ToolAnnotations；依赖 allowlist.py、attachments.py、config.py、gui_lock.py、pinned_radar.py、title_cache.py
[OUTPUT]: 导出 STRICT_READ_ONLY_BASE_TOOLS、COMPAT_READ_ONLY_EXTRA_TOOLS、READ_ONLY_TOOL_ALLOWLIST、PER_CHAT_GUARDED_PARAMS、effective_readonly_tools、apply_p0_guard、reset_p0_guard
[POS]: p0_guard 的 MCPServer 双重防线挂载层，执行 strict/compat 画像裁剪、compat 零 Cmd+F 读前鉴权、唯一 GUI 锁 fail-closed 串行、客户端防提权与会话绑定本地文件扫描
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import time
from typing import Any, Callable, ContextManager, Iterator

from mcp.types import CallToolResult, TextContent, ToolAnnotations

from .attachments import AttachmentRetriever, SharedCooldownTracker, find_local_attachments
from .compat_executor import (
    execute_compat_visible_chat_tool as _execute_compat_visible_chat_tool,
    validate_client_tightening as _validate_client_tightening,
)
from .config import P0GuardConfig
from .gui_lock import (
    GuiLockUnavailableError,
    get_gui_lock_context_factory,
    process_gui_mutex,
    register_gui_lock_context,
)
from .pinned_radar import (
    PinnedWhitelistRadar,
    ProductionWeChatRadarAdapter,
    SidebarSweepAdapter,
)
from .title_cache import CorruptStateError

STRICT_READ_ONLY_BASE_TOOLS: frozenset[str] = frozenset(
    {"list_recent_chats", "poll_unread_sweep", "poll_pinned_whitelist"}
)
COMPAT_READ_ONLY_EXTRA_TOOLS: frozenset[str] = frozenset(
    {"fetch_messages_by_chat", "get_chat_info"}
)
READ_ONLY_TOOL_ALLOWLIST: frozenset[str] = STRICT_READ_ONLY_BASE_TOOLS

PER_CHAT_GUARDED_PARAMS: dict[str, tuple[str, ...]] = {
    "fetch_messages_by_chat": ("chat_name",),
    "search_chat_messages": ("chat_name",),
    "search_chat_history": ("chat_name",),
    "get_chat_info": ("chat_name",),
    "download_chat_media": ("chat_name",),
    "read_chat_link": ("chat_name",),
    "read_moments": ("chat_name",),
    "find_local_attachments": ("chat_name",),
    "reply_to_messages_by_chat": ("chat_name",),
    "forward_message_by_chat": ("from_chat_name", "to_chat_name"),
    "edit_contact_info": ("chat_name",),
    "edit_group_chat_info": ("chat_name",),
    "interact_moment": ("chat_name",),
}

_RADAR_TOOL_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=False,
    open_world_hint=False,
)
_FILES_TOOL_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)
_BASELINE_ATTR = "_p0_guard_baseline"
_MAX_ATTACHMENT_TIME_WINDOW_SEC = 86400.0


def effective_readonly_tools(config: P0GuardConfig) -> frozenset[str]:
    """Compute exact allowed tool set for `--read-only` under strict or compat profile."""
    allowed = set(STRICT_READ_ONLY_BASE_TOOLS)
    if config.read_only_profile == "compat":
        allowed.update(COMPAT_READ_ONLY_EXTRA_TOOLS)
    if config.wechat_files_dir is not None:
        allowed.add("find_local_attachments")
    return frozenset(allowed)


def _to_tool_result(
    payload: dict[str, Any], *, convert_result: bool, is_error: bool = False
) -> Any:
    if not convert_result:
        return payload
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
        structured_content=payload,
        is_error=is_error,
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


def _replace_result_payload(
    result: Any, new_payload: dict[str, Any], *, convert_result: bool, is_error: bool | None = None
) -> Any:
    if not convert_result or isinstance(result, dict):
        return new_payload
    err_flag = bool(getattr(result, "is_error", False)) if is_error is None else is_error
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(new_payload, ensure_ascii=False))],
        structured_content=new_payload,
        is_error=err_flag,
    )


def _resolve_check_cancelled() -> Callable[[], None]:
    try:
        from ..operation_monitor import check_cancelled as _chk

        return _chk
    except Exception:  # noqa: BLE001
        return lambda: None


def _make_combined_gui_lock(
    gui_lock_factory: Callable[[], ContextManager[Any]],
    state_file: Any,
) -> Callable[[], ContextManager[Any]]:
    @contextmanager
    def _combined() -> Iterator[None]:
        with process_gui_mutex(state_file):
            with gui_lock_factory():
                yield

    return _combined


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
    *,
    gui_lock_factory: Callable[[], ContextManager[Any]],
    check_cancelled_fn: Callable[[], None],
    shared_cooldown: SharedCooldownTracker,
) -> None:
    combined_lock = _make_combined_gui_lock(gui_lock_factory, config.state_file)

    def _make_radar(
        *,
        allow_click_download: bool | None = None,
        max_click_download_mb: float | None = None,
        click_download_cooldown_sec: float | None = None,
        download_timeout_sec: float | None = None,
    ) -> PinnedWhitelistRadar:
        assert config.allowlist is not None
        eff_adapter = radar_adapter if radar_adapter is not None else ProductionWeChatRadarAdapter()
        eff_allow_click = (
            config.allow_click_download
            if allow_click_download is None
            else (bool(allow_click_download) and config.allow_click_download)
        )
        retriever = AttachmentRetriever(
            config.wechat_files_dir,
            allow_click_download=eff_allow_click,
            supports_click_download=bool(getattr(eff_adapter, "supports_click_download", False)),
            max_click_download_mb=(
                config.max_click_download_mb
                if max_click_download_mb is None
                else min(float(max_click_download_mb), config.max_click_download_mb)
            ),
            click_download_cooldown_sec=(
                config.click_download_cooldown_sec
                if click_download_cooldown_sec is None
                else max(float(click_download_cooldown_sec), config.click_download_cooldown_sec)
            ),
            download_timeout_sec=(
                config.download_timeout_sec
                if download_timeout_sec is None
                else min(float(download_timeout_sec), config.download_timeout_sec)
            ),
            time_window_sec=config.attachment_time_window_sec,
            click_callback=eff_adapter.click_attachment_card,
            cooldown_tracker=shared_cooldown,
            check_cancelled_fn=check_cancelled_fn,
        )
        # P1-5: Pass file paths (NOT preloaded stores) so state loads strictly INSIDE the GUI lock!
        return PinnedWhitelistRadar(
            config.allowlist,
            eff_adapter,
            state_file=config.state_file,
            title_cache_file=config.title_cache_file,
            attachment_retriever=retriever,
            min_action_delay_sec=config.min_action_delay_sec,
            max_action_delay_sec=config.max_action_delay_sec,
            gui_lock_factory=combined_lock,
            check_cancelled_fn=check_cancelled_fn,
        )

    def poll_unread_sweep(
        max_scroll_pages: int | None = None,
        stop_after_clean_rows: int | None = None,
        max_chats_per_poll: int | None = None,
        message_limit: int | None = None,
        dry_run: bool = False,
        allow_click_download: bool | None = None,
        max_click_download_mb: float | None = None,
        click_download_cooldown_sec: float | None = None,
        download_timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        """Read-only Top-Active Unread Sweep (server-locked paths & caps; zero Cmd+F)."""
        if config.allowlist is None:
            return {
                "ok": False,
                "error": "policy_not_configured",
                "error_code": "policy_not_configured",
                "detail": "Configure allowlist or denylist at server startup.",
            }
        esc = _validate_client_tightening(
            config,
            max_scroll_pages=max_scroll_pages,
            stop_after_clean_rows=stop_after_clean_rows,
            max_chats_per_poll=max_chats_per_poll,
            message_limit=message_limit,
            allow_click_download=allow_click_download,
            max_click_download_mb=max_click_download_mb,
            click_download_cooldown_sec=click_download_cooldown_sec,
            download_timeout_sec=download_timeout_sec,
        )
        if esc is not None:
            return esc
        try:
            radar = _make_radar(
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
                message_limit=(
                    config.max_messages_per_chat if message_limit is None else int(message_limit)
                ),
                dry_run=bool(dry_run),
            )
        except CorruptStateError as exc:
            return {
                "ok": False,
                "error": "corrupt_state",
                "error_code": "corrupt_state",
                "detail": str(exc),
                "quarantine_path": str(exc.quarantine_path) if exc.quarantine_path else None,
            }

    def poll_pinned_whitelist(
        max_chats_per_poll: int | None = None,
        message_limit: int | None = None,
        dry_run: bool = False,
        allow_click_download: bool | None = None,
        max_click_download_mb: float | None = None,
        click_download_cooldown_sec: float | None = None,
        download_timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        """Read-only pinned-region unread poll obeying server caps (zero Cmd+F)."""
        if config.allowlist is None:
            return {
                "ok": False,
                "error": "policy_not_configured",
                "error_code": "policy_not_configured",
                "detail": "Configure allowlist at server startup.",
            }
        esc = _validate_client_tightening(
            config,
            max_chats_per_poll=max_chats_per_poll,
            message_limit=message_limit,
            allow_click_download=allow_click_download,
            max_click_download_mb=max_click_download_mb,
            click_download_cooldown_sec=click_download_cooldown_sec,
            download_timeout_sec=download_timeout_sec,
        )
        if esc is not None:
            return esc
        try:
            radar = _make_radar(
                allow_click_download=allow_click_download,
                max_click_download_mb=max_click_download_mb,
                click_download_cooldown_sec=click_download_cooldown_sec,
                download_timeout_sec=download_timeout_sec,
            )
            return radar.poll_pinned_whitelist(
                max_chats_per_poll=(
                    config.max_chats_per_poll
                    if max_chats_per_poll is None
                    else int(max_chats_per_poll)
                ),
                message_limit=(
                    config.max_messages_per_chat if message_limit is None else int(message_limit)
                ),
                dry_run=bool(dry_run),
            )
        except CorruptStateError as exc:
            return {
                "ok": False,
                "error": "corrupt_state",
                "error_code": "corrupt_state",
                "detail": str(exc),
                "quarantine_path": str(exc.quarantine_path) if exc.quarantine_path else None,
            }

    orig_add_tool(poll_unread_sweep, name="poll_unread_sweep", annotations=_RADAR_TOOL_ANNOTATIONS)
    orig_add_tool(poll_pinned_whitelist, name="poll_pinned_whitelist", annotations=_RADAR_TOOL_ANNOTATIONS)

    if config.wechat_files_dir is not None:
        locked_files_dir = config.wechat_files_dir

        def find_local_attachments_tool(
            chat_name: str | None = None,
            filename_query: str | None = None,
            extension: str | None = None,
            time_window_sec: float | None = None,
            min_confidence: float = 0.65,
            limit: int = 20,
        ) -> dict[str, Any]:
            """
            Read-only scan inside server-configured plaintext WeChat files directory.
            Requires an authorized `chat_name` whenever chat policy is active (P0-6) and
            enforces a bounded `time_window_sec`.
            """
            eff_window = (
                config.attachment_time_window_sec
                if time_window_sec is None
                else float(time_window_sec)
            )
            if eff_window <= 0 or eff_window > _MAX_ATTACHMENT_TIME_WINDOW_SEC:
                return {
                    "ok": False,
                    "error": "privilege_escalation_denied",
                    "error_code": "privilege_escalation_denied",
                    "detail": f"time_window_sec must be in (0, {_MAX_ATTACHMENT_TIME_WINDOW_SEC}]",
                }
            res = find_local_attachments(
                locked_files_dir,
                filename_query=filename_query,
                extension=extension,
                time_window_sec=eff_window,
                min_confidence=min_confidence,
                limit=min(max(1, int(limit)), 100),
                check_cancelled=check_cancelled_fn,
            )
            if chat_name:
                res["chat_name"] = chat_name
            return res

        orig_add_tool(
            find_local_attachments_tool,
            name="find_local_attachments",
            annotations=_FILES_TOOL_ANNOTATIONS,
        )


def apply_p0_guard(
    mcp_server: Any,
    config: P0GuardConfig,
    *,
    radar_adapter: SidebarSweepAdapter | None = None,
    gui_lock_factory: Callable[[], ContextManager[Any]] | None = None,
    check_cancelled_fn: Callable[[], None] | None = None,
    deferred_config_error: str | None = None,
) -> None:
    """Mount physical read-only filtering, policy gating, singleton GUI lock, and P0 tools."""
    baseline = _snapshot_baseline(mcp_server)
    reset_p0_guard(mcp_server)
    if not config.is_active and deferred_config_error is None:
        return

    if gui_lock_factory is not None:
        register_gui_lock_context(gui_lock_factory)
        eff_lock = gui_lock_factory
    else:
        # P0-8: Fail-closed — NEVER degrade to a no-op lock!
        eff_lock = get_gui_lock_context_factory()

    eff_cancel = check_cancelled_fn if check_cancelled_fn is not None else _resolve_check_cancelled()
    shared_cooldown = SharedCooldownTracker()

    tm = mcp_server._tool_manager
    orig_add_tool = baseline["add_tool"]
    orig_call_tool = baseline["call_tool"]
    _register_p0_tools(
        orig_add_tool,
        config,
        radar_adapter,
        gui_lock_factory=eff_lock,
        check_cancelled_fn=eff_cancel,
        shared_cooldown=shared_cooldown,
    )

    allowed_readonly = effective_readonly_tools(config)

    if config.read_only:
        for tool_name in list(tm._tools.keys()):
            if tool_name not in allowed_readonly:
                del tm._tools[tool_name]

        def guarded_add_tool(fn: Any, name: str | None = None, **kwargs: Any) -> Any:
            resolved_name = name or getattr(fn, "__name__", "")
            if resolved_name not in allowed_readonly:
                raise PermissionError(
                    f"read_only_violation: cannot register disallowed tool {resolved_name!r}"
                )
            return orig_add_tool(fn, name=name, **kwargs)

        tm.add_tool = guarded_add_tool

    async def guarded_call_tool(
        name: str,
        arguments: dict[str, Any],
        context: Any,
        convert_result: bool = False,
    ) -> Any:
        args = dict(arguments) if isinstance(arguments, dict) else {}

        if config.read_only and name not in allowed_readonly:
            return _to_tool_result(
                {
                    "ok": False,
                    "error": "read_only_violation",
                    "error_code": "read_only_violation",
                    "detail": f"Tool {name!r} is physically blocked in --read-only ({config.read_only_profile}) mode.",
                },
                convert_result=convert_result,
                is_error=True,
            )

        # P1-7: Fail-closed at call time if direct import had incomplete env policy (never reached main()).
        if deferred_config_error is not None:
            return _to_tool_result(
                {
                    "ok": False,
                    "error": "invalid_config",
                    "error_code": "invalid_config",
                    "detail": deferred_config_error,
                },
                convert_result=convert_result,
                is_error=True,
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
                                "detail": f"Chat blocked by {decision.policy_mode} policy ({decision.reason}).",
                            },
                            convert_result=convert_result,
                            is_error=True,
                        )

        # P0-4 & P0-5: Compat mode intercepts fetch_messages_by_chat / get_chat_info inside the
        # singleton GUI lock with ZERO Cmd+F fallback and fresh Header auth BEFORE reading body!
        if config.read_only and config.read_only_profile == "compat" and name in COMPAT_READ_ONLY_EXTRA_TOOLS:
            payload, is_err = _execute_compat_visible_chat_tool(
                name,
                args,
                config=config,
                gui_lock_factory=_make_combined_gui_lock(eff_lock, config.state_file),
                check_cancelled=eff_cancel,
            )
            return _to_tool_result(payload, convert_result=convert_result, is_error=is_err)

        raw_result = await orig_call_tool(name, args, context, convert_result=convert_result)
        payload = _extract_dict_payload(raw_result)
        if payload is None:
            if policy is not None and (name in PER_CHAT_GUARDED_PARAMS or name == "list_recent_chats"):
                return _to_tool_result(
                    {
                        "ok": False,
                        "error": "chat_not_allowed",
                        "error_code": "chat_not_allowed",
                        "policy_mode": policy.mode,
                        "reason": "unverified_tool_response",
                    },
                    convert_result=convert_result,
                    is_error=True,
                )
            return raw_result

        if policy is not None:
            if name == "list_recent_chats":
                filtered = policy.filter_recent_chats_payload(payload)
                return _replace_result_payload(
                    raw_result, filtered, convert_result=convert_result, is_error=(not filtered.get("ok", True))
                )
            if name in PER_CHAT_GUARDED_PARAMS and name != "find_local_attachments":
                if payload.get("ok"):
                    actual_chat = payload.get("chat_name")
                    if not isinstance(actual_chat, str) or not policy.evaluate_header(actual_chat).allowed:
                        return _to_tool_result(
                            {
                                "ok": False,
                                "error": "chat_not_allowed",
                                "error_code": "chat_not_allowed",
                                "policy_mode": policy.mode,
                                "reason": "post_navigation_header_mismatch",
                            },
                            convert_result=convert_result,
                            is_error=True,
                        )
                else:
                    sanitized = policy.sanitize_error_payload(payload)
                    return _replace_result_payload(
                        raw_result, sanitized, convert_result=convert_result, is_error=True
                    )

        if payload.get("ok") is False:
            return _replace_result_payload(
                raw_result, payload, convert_result=convert_result, is_error=True
            )
        return raw_result

    tm.call_tool = guarded_call_tool
    tm._p0_gui_lock_factory = eff_lock  # exposed for introspection & lock-identity tests
