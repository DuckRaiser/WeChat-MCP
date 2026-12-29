"""
[INPUT]: 依赖 Python 标准库 argparse、json、os、sys、typing；依赖 attachments.py、config.py、gui_lock.py、pinned_radar.py、server_guard.py、title_cache.py
[OUTPUT]: 导出 add_p0_cli_arguments、config_from_cli_args、configure_mcp_server_from_args、configure_mcp_server_from_env、maybe_run_p0_cli_command、main
[POS]: p0_guard 的命令行入口、延迟校验环境变量自动挂载工厂与跨进程 GUI 互斥锁保护的一次性 CLI 入口
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Callable, ContextManager, Mapping, Sequence

from .attachments import AttachmentRetriever, guarded_find_local_attachments
from .config import (
    ENV_READ_ONLY,
    ENV_READ_ONLY_PROFILE,
    P0GuardConfig,
    build_p0_config,
    parse_bool_flag,
)
from .gui_lock import get_default_gui_lock_factory
from .pinned_radar import (
    PinnedWhitelistRadar,
    ProductionWeChatRadarAdapter,
    SidebarSweepAdapter,
)
from .server_guard import apply_p0_guard
from .title_cache import CorruptStateError


def add_p0_cli_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach P0 read-only guard, chat policy, radar sweep, and local attachment flags."""
    group = parser.add_argument_group("P0 Read-Only Guard & Unread Radar")
    group.add_argument("--read-only", action="store_true", default=None, help="Physically disable write and high-side-effect tools")
    group.add_argument("--read-only-profile", choices=["strict", "compat"], default=None, help="Read-only tool surface: strict (default) or compat")
    group.add_argument("--enable-p0-tools", action="store_true", default=None, help="Register P0 read-only radar and attachment tools")
    group.add_argument("--policy-mode", choices=["allowlist", "denylist"], default=None, help="Chat access policy mode: allowlist or denylist")
    group.add_argument("--allow-chats", action="append", default=None, help="Comma-separated or repeated allowed chat names")
    group.add_argument("--allow-chats-file", default=None, help="Path to JSON/YAML chat allowlist config file")
    group.add_argument("--deny-chats", action="append", default=None, help="Comma-separated or repeated excluded chat names")
    group.add_argument("--deny-chats-file", default=None, help="Path to JSON/YAML chat denylist config file")
    group.add_argument("--allow-empty-denylist", action="store_true", default=None, help="Explicitly permit an empty denylist")
    group.add_argument("--state-file", default=None, help="Path to atomic JSON cursor & embedded title cache state file")
    group.add_argument("--title-cache-file", default=None, help="Optional separate JSON file for truncated-name <-> full Header cache")
    group.add_argument("--wechat-files-dir", default=None, help="Path to local WeChat 4.x plaintext files root")
    group.add_argument("--attachment-layout", choices=["shared", "per-chat"], default=None, help="Local files layout: shared (WeChat 4.x default) or per-chat")
    group.add_argument("--allow-click-download", action="store_true", default=None, help="Opt-in L2 single-left-click auto-download (default OFF)")
    group.add_argument("--max-click-download-mb", type=float, default=None, help="L2 file size safety cap in MB (default: 50.0)")
    group.add_argument("--click-download-cooldown-sec", type=float, default=None, help="Cooldown seconds between L2 clicks (default: 2.0)")
    group.add_argument("--download-timeout-sec", type=float, default=None, help="L2 disk-watch timeout in seconds (default: 15.0)")
    group.add_argument("--attachment-time-window-sec", type=float, default=None, help="Default bounded L1 attachment time window in seconds (default: 1800.0)")
    group.add_argument("--max-scroll-pages", type=int, default=None, help="Top-Active Unread Sweep max sidebar pages (default: 3)")
    group.add_argument("--stop-after-clean-rows", type=int, default=None, help="Early stop after N consecutive non-unread non-pinned rows (default: 4)")
    group.add_argument("--max-chats-per-poll", type=int, default=None, help="Max chat switches per poll cycle (default: 10)")
    group.add_argument("--max-messages-per-chat", type=int, default=None, help="Hard server cap on messages read per chat (default: 50)")
    group.add_argument("--max-message-offset", type=int, default=None, help="Hard server cap on compat message offset (default: 200)")
    group.add_argument("--min-action-delay-sec", type=float, default=None, help="Minimum humanized delay between chat switches/scrolls")
    group.add_argument("--max-action-delay-sec", type=float, default=None, help="Maximum humanized delay between chat switches/scrolls")
    group.add_argument("--poll-unread-sweep", action="store_true", help="Run a one-shot Top-Active Unread Sweep and print JSON")
    group.add_argument("--poll-pinned", action="store_true", help="Run a one-shot pinned-only whitelist poll and print JSON")
    group.add_argument("--find-attachments", nargs="?", const="", default=None, help="Run a one-shot local plaintext attachment scan")
    group.add_argument("--chat-name", default=None, help="Authorized chat name for --find-attachments")
    group.add_argument("--verified-card-id", default=None, help="Radar verified_card_id required under shared attachment layout")
    group.add_argument("--dry-run", action="store_true", help="Compute incremental results without disk writes or L2 clicks")
    group.add_argument("--message-limit", type=int, default=None, help="Max messages fetched per unread chat (capped by --max-messages-per-chat)")


def config_from_cli_args(
    args: argparse.Namespace, *, env: Mapping[str, str] | None = None
) -> P0GuardConfig:
    """Build `P0GuardConfig` from parsed `argparse.Namespace` + environment variables."""
    return build_p0_config(
        read_only=getattr(args, "read_only", None),
        read_only_profile=getattr(args, "read_only_profile", None),
        policy_mode=getattr(args, "policy_mode", None),
        allow_chats=getattr(args, "allow_chats", None),
        allow_chats_file=getattr(args, "allow_chats_file", None),
        deny_chats=getattr(args, "deny_chats", None),
        deny_chats_file=getattr(args, "deny_chats_file", None),
        allow_empty_denylist=getattr(args, "allow_empty_denylist", None),
        state_file=getattr(args, "state_file", None),
        title_cache_file=getattr(args, "title_cache_file", None),
        wechat_files_dir=getattr(args, "wechat_files_dir", None),
        attachment_layout=getattr(args, "attachment_layout", None),
        allow_click_download=getattr(args, "allow_click_download", None),
        max_click_download_mb=getattr(args, "max_click_download_mb", None),
        click_download_cooldown_sec=getattr(args, "click_download_cooldown_sec", None),
        download_timeout_sec=getattr(args, "download_timeout_sec", None),
        attachment_time_window_sec=getattr(args, "attachment_time_window_sec", None),
        max_scroll_pages=getattr(args, "max_scroll_pages", None),
        stop_after_clean_rows=getattr(args, "stop_after_clean_rows", None),
        max_chats_per_poll=getattr(args, "max_chats_per_poll", None),
        max_messages_per_chat=getattr(args, "max_messages_per_chat", None),
        max_message_offset=getattr(args, "max_message_offset", None),
        min_action_delay_sec=getattr(args, "min_action_delay_sec", None),
        max_action_delay_sec=getattr(args, "max_action_delay_sec", None),
        enable_p0_tools=getattr(args, "enable_p0_tools", None),
        env=env,
    )


def configure_mcp_server_from_env(
    mcp_server: Any,
    *,
    env: Mapping[str, str] | None = None,
    radar_adapter: SidebarSweepAdapter | None = None,
    gui_lock_factory: Callable[[], ContextManager[Any]] | None = None,
) -> P0GuardConfig | None:
    """
    Auto-mount P0 guard from `WECHAT_MCP_*` environment variables at import time (P1-7):
    - If env alone is complete & valid -> mounts immediately.
    - If env is partial/incomplete (e.g. `WECHAT_MCP_POLICY_MODE=denylist` awaiting CLI
      `--deny-chats-file`) -> still strips write tools when `WECHAT_MCP_READ_ONLY=1` and
      defers full validation error to call-time so `main()` can merge CLI cleanly while
      direct-import calls fail closed!
    """
    environ = os.environ if env is None else env
    try:
        config = build_p0_config(env=environ)
    except ValueError as exc:
        ro = False
        try:
            ro = parse_bool_flag(environ.get(ENV_READ_ONLY), default=False)
        except ValueError:
            ro = True
        prof_raw = (environ.get(ENV_READ_ONLY_PROFILE) or "strict").strip().casefold()
        prof = prof_raw if prof_raw in ("strict", "compat") else "strict"
        fallback_cfg = P0GuardConfig(read_only=ro, read_only_profile=prof)  # type: ignore[arg-type]
        apply_p0_guard(
            mcp_server,
            fallback_cfg,
            radar_adapter=radar_adapter,
            gui_lock_factory=gui_lock_factory,
            deferred_config_error=str(exc),
        )
        return None

    if config.is_active:
        apply_p0_guard(
            mcp_server,
            config,
            radar_adapter=radar_adapter,
            gui_lock_factory=gui_lock_factory,
        )
    return config


def configure_mcp_server_from_args(
    mcp_server: Any,
    args: argparse.Namespace,
    *,
    env: Mapping[str, str] | None = None,
    radar_adapter: SidebarSweepAdapter | None = None,
    gui_lock_factory: Callable[[], ContextManager[Any]] | None = None,
) -> P0GuardConfig:
    """Merge CLI + env once and apply P0 guard layer to `mcp_server`."""
    config = config_from_cli_args(args, env=env)
    if config.is_active:
        apply_p0_guard(
            mcp_server,
            config,
            radar_adapter=radar_adapter,
            gui_lock_factory=gui_lock_factory,
        )
    return config


def maybe_run_p0_cli_command(
    args: argparse.Namespace,
    *,
    env: Mapping[str, str] | None = None,
    radar_adapter: SidebarSweepAdapter | None = None,
    stdout: Any = None,
) -> int | None:
    """Execute one-shot CLI modes with process-level GUI mutex and strict non-zero exit codes."""
    poll_sweep = bool(getattr(args, "poll_unread_sweep", False))
    poll_pinned = bool(getattr(args, "poll_pinned", False))
    find_query = getattr(args, "find_attachments", None)
    if not (poll_sweep or poll_pinned or find_query is not None):
        return None

    out = sys.stdout if stdout is None else stdout
    try:
        config = config_from_cli_args(args, env=env)
    except ValueError as exc:
        out.write(
            json.dumps(
                {"ok": False, "error": "invalid_config", "detail": str(exc)},
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
        return 2

    if find_query is not None:
        try:
            payload, is_err = guarded_find_local_attachments(
                config,
                chat_name=getattr(args, "chat_name", None),
                verified_card_id=getattr(args, "verified_card_id", None),
                filename_query=find_query or None,
            )
        except CorruptStateError as exc:
            payload, is_err = (
                {
                    "ok": False,
                    "error": "corrupt_state",
                    "error_code": "corrupt_state",
                    "detail": str(exc),
                },
                True,
            )
        out.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        return 1 if is_err or not payload.get("ok") else 0

    if config.allowlist is None:
        payload = {
            "ok": False,
            "error": "policy_not_configured",
            "detail": "Provide --allow-chats/--allow-chats-file or --deny-chats/--deny-chats-file.",
        }
        out.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        return 1

    adapter = radar_adapter if radar_adapter is not None else ProductionWeChatRadarAdapter()
    req_msg_limit = getattr(args, "message_limit", None)
    eff_msg_limit = (
        config.max_messages_per_chat
        if req_msg_limit is None
        else min(int(req_msg_limit), config.max_messages_per_chat)
    )
    dry_run = bool(getattr(args, "dry_run", False))

    try:
        retriever = AttachmentRetriever(
            config.wechat_files_dir,
            attachment_layout=config.attachment_layout,
            policy=config.allowlist,
            allow_click_download=config.allow_click_download,
            supports_click_download=bool(getattr(adapter, "supports_click_download", False)),
            max_click_download_mb=config.max_click_download_mb,
            click_download_cooldown_sec=config.click_download_cooldown_sec,
            download_timeout_sec=config.download_timeout_sec,
            time_window_sec=config.attachment_time_window_sec,
            click_callback=adapter.click_attachment_card,
        )
        radar = PinnedWhitelistRadar(
            config.allowlist,
            adapter,
            state_file=config.state_file,
            title_cache_file=config.title_cache_file,
            attachment_retriever=retriever,
            min_action_delay_sec=config.min_action_delay_sec,
            max_action_delay_sec=config.max_action_delay_sec,
            gui_lock_factory=get_default_gui_lock_factory(),
        )
        payload = (
            radar.poll_pinned_whitelist(
                max_chats_per_poll=config.max_chats_per_poll,
                message_limit=eff_msg_limit,
                dry_run=dry_run,
            )
            if poll_pinned
            else radar.poll_unread_sweep(
                max_scroll_pages=config.max_scroll_pages,
                stop_after_clean_rows=config.stop_after_clean_rows,
                max_chats_per_poll=config.max_chats_per_poll,
                message_limit=eff_msg_limit,
                dry_run=dry_run,
            )
        )
    except CorruptStateError as exc:
        payload = {
            "ok": False,
            "error": "corrupt_state",
            "error_code": "corrupt_state",
            "detail": str(exc),
            "quarantine_path": str(exc.quarantine_path) if exc.quarantine_path else None,
        }

    out.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return 0 if payload.get("ok") else 1


def main(
    argv: Sequence[str] | None = None,
    *,
    radar_adapter: SidebarSweepAdapter | None = None,
    stdout: Any = None,
) -> int:
    """Standalone CLI entrypoint (`python -m wechat_mcp.p0_guard`)."""
    parser = argparse.ArgumentParser(
        description="WeChat-MCP P0 Read-Only Guard, Unread Sweep Radar & Local Attachment CLI"
    )
    add_p0_cli_arguments(parser)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rc = maybe_run_p0_cli_command(args, radar_adapter=radar_adapter, stdout=stdout)
    if rc is None:
        parser.print_help()
        return 2
    return rc
