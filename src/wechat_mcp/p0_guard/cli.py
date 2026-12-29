"""
[INPUT]: 依赖 Python 标准库 argparse、json、sys、typing；依赖 attachments.py、config.py、cursor_store.py、pinned_radar.py、server_guard.py、title_cache.py
[OUTPUT]: 导出 add_p0_cli_arguments、config_from_cli_args、configure_mcp_server_from_args、configure_mcp_server_from_env、maybe_run_p0_cli_command、main
[POS]: p0_guard 的命令行入口、环境变量自动挂载工厂与独立 CLI 巡检模式（错误路径严格返回非 0 退出码）
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Mapping, Sequence

from .attachments import AttachmentRetriever, find_local_attachments
from .config import P0GuardConfig, build_p0_config
from .cursor_store import MessageCursorStore
from .pinned_radar import (
    PinnedWhitelistRadar,
    ProductionWeChatRadarAdapter,
    SidebarSweepAdapter,
)
from .server_guard import apply_p0_guard
from .title_cache import CorruptStateError, TitleMappingCache


def add_p0_cli_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach P0 read-only guard, chat policy, radar sweep, and local attachment flags."""
    group = parser.add_argument_group("P0 Read-Only Guard & Unread Radar")
    group.add_argument(
        "--read-only",
        action="store_true",
        default=None,
        help="Physically disable write and high-side-effect tools (default-deny)",
    )
    group.add_argument(
        "--read-only-profile",
        choices=["strict", "compat"],
        default=None,
        help="Read-only tool surface: strict (default patrol-only) or compat (adds bounded fetch/info)",
    )
    group.add_argument(
        "--enable-p0-tools",
        action="store_true",
        default=None,
        help="Register P0 read-only radar and local attachment MCP tools",
    )
    group.add_argument(
        "--policy-mode",
        choices=["allowlist", "denylist"],
        default=None,
        help="Chat access policy mode: allowlist (default) or denylist",
    )
    group.add_argument(
        "--allow-chats",
        action="append",
        default=None,
        help="Comma-separated or repeated allowed chat names (or JSON list)",
    )
    group.add_argument(
        "--allow-chats-file",
        default=None,
        help="Path to JSON/YAML chat allowlist (or dual-mode policy) config file",
    )
    group.add_argument(
        "--deny-chats",
        action="append",
        default=None,
        help="Comma-separated or repeated excluded chat names for denylist mode",
    )
    group.add_argument(
        "--deny-chats-file",
        default=None,
        help="Path to JSON/YAML chat denylist config file",
    )
    group.add_argument(
        "--allow-empty-denylist",
        action="store_true",
        default=None,
        help="Explicitly permit an empty denylist (otherwise rejected to prevent silent config drop)",
    )
    group.add_argument(
        "--state-file",
        default=None,
        help="Path to atomic JSON cursor & embedded title cache state file",
    )
    group.add_argument(
        "--title-cache-file",
        default=None,
        help="Optional separate JSON file for truncated-name <-> full Header cache",
    )
    group.add_argument(
        "--wechat-files-dir",
        default=None,
        help="Path to local WeChat 4.x plaintext files root (e.g. msg/file/)",
    )
    group.add_argument(
        "--allow-click-download",
        action="store_true",
        default=None,
        help="Opt-in L2 single-left-click auto-download + disk watch (default OFF)",
    )
    group.add_argument(
        "--max-click-download-mb",
        type=float,
        default=None,
        help="L2 file size safety cap in MB (default: 50.0)",
    )
    group.add_argument(
        "--click-download-cooldown-sec",
        type=float,
        default=None,
        help="Cooldown seconds between L2 single-click downloads (default: 2.0)",
    )
    group.add_argument(
        "--download-timeout-sec",
        type=float,
        default=None,
        help="L2 disk-watch timeout in seconds before L3 fallback (default: 15.0)",
    )
    group.add_argument(
        "--max-scroll-pages",
        type=int,
        default=None,
        help="Top-Active Unread Sweep max sidebar pages (default: 3)",
    )
    group.add_argument(
        "--stop-after-clean-rows",
        type=int,
        default=None,
        help="Early stop after N consecutive non-unread non-pinned rows (default: 4)",
    )
    group.add_argument(
        "--max-chats-per-poll",
        type=int,
        default=None,
        help="Max chat switches per poll cycle (default: 10)",
    )
    group.add_argument(
        "--min-action-delay-sec",
        type=float,
        default=None,
        help="Minimum humanized delay between chat switches/scrolls (default: 0.0)",
    )
    group.add_argument(
        "--max-action-delay-sec",
        type=float,
        default=None,
        help="Maximum humanized delay between chat switches/scrolls (default: 0.0)",
    )
    group.add_argument(
        "--poll-unread-sweep",
        action="store_true",
        help="Run a one-shot Top-Active Unread Sweep and print JSON to stdout",
    )
    group.add_argument(
        "--poll-pinned",
        action="store_true",
        help="Run a one-shot pinned-only whitelist poll and print JSON to stdout",
    )
    group.add_argument(
        "--find-attachments",
        nargs="?",
        const="",
        default=None,
        help="Run a one-shot local plaintext attachment scan (optional filename query)",
    )
    group.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute incremental results without advancing persisted cursor/cache files or L2 clicks",
    )
    group.add_argument(
        "--message-limit",
        type=int,
        default=50,
        help="Max messages fetched per unread chat during one-shot poll (default: 50)",
    )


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
        allow_click_download=getattr(args, "allow_click_download", None),
        max_click_download_mb=getattr(args, "max_click_download_mb", None),
        click_download_cooldown_sec=getattr(args, "click_download_cooldown_sec", None),
        download_timeout_sec=getattr(args, "download_timeout_sec", None),
        max_scroll_pages=getattr(args, "max_scroll_pages", None),
        stop_after_clean_rows=getattr(args, "stop_after_clean_rows", None),
        max_chats_per_poll=getattr(args, "max_chats_per_poll", None),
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
) -> P0GuardConfig:
    """
    Auto-mount P0 guard from `WECHAT_MCP_*` environment variables at module import time
    so hosts importing `mcp_server.mcp` directly cannot bypass env-configured read-only protection.
    No-op when no P0 environment variables are set.
    """
    config = build_p0_config(env=env)
    if config.is_active:
        apply_p0_guard(mcp_server, config, radar_adapter=radar_adapter)
    return config


def configure_mcp_server_from_args(
    mcp_server: Any,
    args: argparse.Namespace,
    *,
    env: Mapping[str, str] | None = None,
    radar_adapter: SidebarSweepAdapter | None = None,
) -> P0GuardConfig:
    """Apply P0 guard layer to `mcp_server` when any P0 flag or env var is active."""
    config = config_from_cli_args(args, env=env)
    if config.is_active:
        apply_p0_guard(mcp_server, config, radar_adapter=radar_adapter)
    return config


def maybe_run_p0_cli_command(
    args: argparse.Namespace,
    *,
    env: Mapping[str, str] | None = None,
    radar_adapter: SidebarSweepAdapter | None = None,
    stdout: Any = None,
) -> int | None:
    """
    Execute one-shot CLI modes (`--poll-unread-sweep`, `--poll-pinned`,
    `--find-attachments`) if requested, returning an integer exit code (`0` on ok,
    `1` on failure, `2` on invalid config) or `None` if no one-shot mode was requested.
    """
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
                {"ok": False, "error": "invalid_config", "message": str(exc)},
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
        return 2

    if find_query is not None:
        if config.wechat_files_dir is None:
            payload: dict[str, Any] = {
                "ok": False,
                "error": "files_dir_not_configured",
                "message": "Provide --wechat-files-dir or WECHAT_MCP_FILES_DIR.",
            }
            out.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
            return 1
        payload = find_local_attachments(
            config.wechat_files_dir,
            filename_query=find_query or None,
        )
        out.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        return 0 if payload.get("ok") else 1

    if config.allowlist is None:
        payload = {
            "ok": False,
            "error": "policy_not_configured",
            "message": "Provide --allow-chats/--allow-chats-file or --deny-chats/--deny-chats-file.",
        }
        out.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        return 1

    adapter = radar_adapter if radar_adapter is not None else ProductionWeChatRadarAdapter()
    try:
        cursor_store = MessageCursorStore(config.state_file)
        title_cache = (
            TitleMappingCache(config.title_cache_file)
            if config.title_cache_file is not None
            else None
        )
        retriever = AttachmentRetriever(
            config.wechat_files_dir,
            allow_click_download=config.allow_click_download,
            supports_click_download=bool(getattr(adapter, "supports_click_download", False)),
            max_click_download_mb=config.max_click_download_mb,
            click_download_cooldown_sec=config.click_download_cooldown_sec,
            download_timeout_sec=config.download_timeout_sec,
            click_callback=adapter.click_attachment_card,
        )
        radar = PinnedWhitelistRadar(
            config.allowlist,
            adapter,
            cursor_store=cursor_store,
            title_cache=title_cache,
            attachment_retriever=retriever,
            min_action_delay_sec=config.min_action_delay_sec,
            max_action_delay_sec=config.max_action_delay_sec,
        )
        dry_run = bool(getattr(args, "dry_run", False))
        msg_limit = int(getattr(args, "message_limit", 50))
        payload = (
            radar.poll_pinned_whitelist(message_limit=msg_limit, dry_run=dry_run)
            if poll_pinned
            else radar.poll_unread_sweep(
                max_scroll_pages=config.max_scroll_pages,
                stop_after_clean_rows=config.stop_after_clean_rows,
                max_chats_per_poll=config.max_chats_per_poll,
                message_limit=msg_limit,
                dry_run=dry_run,
            )
        )
    except CorruptStateError as exc:
        payload = {
            "ok": False,
            "error": "corrupt_state",
            "error_code": "corrupt_state",
            "message": str(exc),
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
