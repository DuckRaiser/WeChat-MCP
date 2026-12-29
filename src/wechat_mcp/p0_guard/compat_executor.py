"""
[INPUT]: 依赖 Python 标准库 math、time、typing；依赖 allowlist.py 的 ChatAllowlist、are_builtin_equivalent_names、normalize_chat_name；依赖 config.py 的 P0GuardConfig
[OUTPUT]: 导出 execute_compat_visible_chat_tool、validate_client_tightening
[POS]: p0_guard 的 compat 只读模式执行器与客户端限额校验器，严禁 Cmd+F 全局搜与截断请求，锁内先验新鲜完整 Header 再读正文/资料并在 get_chat_info 后二次复核身份
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable, ContextManager

from .allowlist import ChatAllowlist, are_builtin_equivalent_names, normalize_chat_name
from .config import P0GuardConfig


def _check_finite_opt(name: str, val: Any, violations: list[str]) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        violations.append(f"{name}={val!r} must be a finite number")
        return None
    return float(val)


def validate_client_tightening(
    config: P0GuardConfig,
    *,
    max_scroll_pages: int | None = None,
    stop_after_clean_rows: int | None = None,
    max_chats_per_poll: int | None = None,
    message_limit: int | None = None,
    allow_click_download: bool | None = None,
    max_click_download_mb: float | None = None,
    click_download_cooldown_sec: float | None = None,
    download_timeout_sec: float | None = None,
) -> dict[str, Any] | None:
    """Reject any client attempt to widen server-configured caps, pass NaN/inf, or enable disabled L2."""
    violations: list[str] = []
    if max_scroll_pages is not None and (isinstance(max_scroll_pages, bool) or int(max_scroll_pages) > config.max_scroll_pages):
        violations.append(f"max_scroll_pages={max_scroll_pages} exceeds cap {config.max_scroll_pages}")
    if stop_after_clean_rows is not None and (isinstance(stop_after_clean_rows, bool) or int(stop_after_clean_rows) > config.stop_after_clean_rows):
        violations.append(
            f"stop_after_clean_rows={stop_after_clean_rows} exceeds cap {config.stop_after_clean_rows}"
        )
    if max_chats_per_poll is not None and (isinstance(max_chats_per_poll, bool) or int(max_chats_per_poll) > config.max_chats_per_poll):
        violations.append(
            f"max_chats_per_poll={max_chats_per_poll} exceeds cap {config.max_chats_per_poll}"
        )
    if message_limit is not None and (isinstance(message_limit, bool) or int(message_limit) > config.max_messages_per_chat):
        violations.append(
            f"message_limit={message_limit} exceeds server cap {config.max_messages_per_chat}"
        )
    if allow_click_download is True and not config.allow_click_download:
        violations.append("allow_click_download=True denied because server disabled L2 click download")

    f_mb = _check_finite_opt("max_click_download_mb", max_click_download_mb, violations)
    if f_mb is not None and (f_mb <= 0 or f_mb > config.max_click_download_mb):
        violations.append(f"max_click_download_mb={f_mb} exceeds cap {config.max_click_download_mb}")

    f_cd = _check_finite_opt("click_download_cooldown_sec", click_download_cooldown_sec, violations)
    if f_cd is not None and f_cd < config.click_download_cooldown_sec:
        violations.append(
            f"click_download_cooldown_sec={f_cd} below floor {config.click_download_cooldown_sec}"
        )

    f_to = _check_finite_opt("download_timeout_sec", download_timeout_sec, violations)
    if f_to is not None and (f_to <= 0 or f_to > config.download_timeout_sec):
        violations.append(f"download_timeout_sec={f_to} exceeds cap {config.download_timeout_sec}")

    if not violations:
        return None
    return {
        "ok": False,
        "error": "privilege_escalation_denied",
        "error_code": "privilege_escalation_denied",
        "detail": "; ".join(violations),
        "message": "; ".join(violations),
    }


def _header_matches_requested(
    policy: ChatAllowlist | None, requested_chat: str, actual_header: str
) -> bool:
    """
    P1-3 strict identity check:
    - Rejects truncated requests (`...`/`…`) AND truncated headers in ALL modes.
    - Never accepts prefix-only matching; only exact full match, builtin bilingual
      equivalence, or allowlist canonical/alias equivalence.
    """
    norm_req, req_trunc = normalize_chat_name(requested_chat)
    norm_hdr, hdr_trunc = normalize_chat_name(actual_header)
    if not norm_req or not norm_hdr or req_trunc or hdr_trunc:
        return False
    if policy is not None:
        req_dec = policy.evaluate_header(requested_chat)
        hdr_dec = policy.evaluate_header(actual_header)
        if not req_dec.allowed or not hdr_dec.allowed:
            return False
        if policy.mode == "allowlist":
            return bool(req_dec.canonical_name and req_dec.canonical_name == hdr_dec.canonical_name)
    return norm_req == norm_hdr or are_builtin_equivalent_names(requested_chat, actual_header)


def execute_compat_visible_chat_tool(
    tool_name: str,
    args: dict[str, Any],
    *,
    config: P0GuardConfig,
    gui_lock_factory: Callable[[], ContextManager[Any]],
    check_cancelled: Callable[[], None],
) -> tuple[dict[str, Any], bool]:
    """
    Execute `fetch_messages_by_chat` or `get_chat_info` in `--read-only-profile compat`
    strictly inside the unified GUI lock (invoked on a worker thread, never on the event loop):
    - Rejects truncated request names in all modes.
    - ZERO `Cmd+F` global search fallback (visible sidebar or currently open chat only).
    - Reads fresh full Header and verifies BOTH policy AND request-identity match
      BEFORE calling `fetch_messages_page` or `get_chat_info_for_open_chat`.
    - Enforces `max_messages_per_chat`, `max_message_offset`, and bounded `max_scrolls`.
    - Re-verifies `get_chat_info` returned `chat_name` matches pre-check Header (fail-closed).
    """
    from .. import mcp_server as _ms
    from ..list_recent_chats_utils import extract_sidebar_chat_rows
    from .. import wechat_accessibility as _wx_ax

    raw_chat = args.get("chat_name")
    if not isinstance(raw_chat, str) or not raw_chat.strip():
        return (
            {
                "ok": False,
                "error": "chat_not_allowed",
                "error_code": "chat_not_allowed",
                "reason": "missing_chat_name",
                "detail": "compat mode requires an explicit non-empty chat_name.",
            },
            True,
        )

    policy = config.allowlist
    requested_chat = raw_chat.strip()
    norm_req, req_trunc = normalize_chat_name(requested_chat)
    if not norm_req or req_trunc:
        return (
            {
                "ok": False,
                "error": "chat_not_allowed",
                "error_code": "chat_not_allowed",
                "reason": "truncated_chat_name_rejected" if req_trunc else "invalid_chat_name",
                "detail": "compat mode requires a complete, non-truncated chat_name.",
            },
            True,
        )
    if policy is not None:
        req_hdr_dec = policy.evaluate_header(requested_chat)
        if not req_hdr_dec.allowed:
            return (
                {
                    "ok": False,
                    "error": "chat_not_allowed",
                    "error_code": "chat_not_allowed",
                    "policy_mode": policy.mode,
                    "reason": req_hdr_dec.reason,
                },
                True,
            )

    req_limit = config.max_messages_per_chat
    req_offset = 0
    if tool_name == "fetch_messages_by_chat":
        req_limit = args.get("limit", config.max_messages_per_chat)
        if not isinstance(req_limit, int) or isinstance(req_limit, bool) or req_limit < 1:
            return ({"ok": False, "error": "invalid_argument", "detail": "limit must be >= 1"}, True)
        if req_limit > config.max_messages_per_chat:
            return (
                {
                    "ok": False,
                    "error": "privilege_escalation_denied",
                    "error_code": "privilege_escalation_denied",
                    "detail": f"limit={req_limit} exceeds server cap {config.max_messages_per_chat}",
                },
                True,
            )
        req_offset = args.get("offset", 0)
        if not isinstance(req_offset, int) or isinstance(req_offset, bool) or req_offset < 0:
            return ({"ok": False, "error": "invalid_argument", "detail": "offset must be >= 0"}, True)
        if req_offset > config.max_message_offset:
            return (
                {
                    "ok": False,
                    "error": "privilege_escalation_denied",
                    "error_code": "privilege_escalation_denied",
                    "detail": f"offset={req_offset} exceeds server cap {config.max_message_offset}",
                },
                True,
            )

    with gui_lock_factory():
        check_cancelled()
        fresh_header = (_ms.get_current_chat_name() or "").strip()

        if not (fresh_header and _header_matches_requested(policy, requested_chat, fresh_header)):
            _wx_ax.invalidate_main_window_cache()
            _, snap, layout = _wx_ax.get_or_capture_main_window()
            if layout.sidebar_list.width < 110.0:
                return (
                    {
                        "ok": False,
                        "error": "chat_not_visible_in_sidebar",
                        "error_code": "chat_not_visible_in_sidebar",
                        "reason": "sidebar_collapsed",
                    },
                    True,
                )
            rows = extract_sidebar_chat_rows(snap, layout.sidebar_list, detect_badges=False)
            req_canon = (
                policy.evaluate_header(requested_chat).canonical_name
                if (policy is not None and policy.mode == "allowlist")
                else None
            )
            matched_rows = []
            for r in rows:
                r_norm, _ = normalize_chat_name(r.chat_name)
                if r_norm == norm_req or are_builtin_equivalent_names(requested_chat, r.chat_name):
                    matched_rows.append(r)
                elif req_canon is not None and policy is not None:
                    r_dec = policy.evaluate(r.chat_name)
                    if r_dec.allowed and r_dec.canonical_name == req_canon:
                        matched_rows.append(r)
            if len(matched_rows) == 0:
                return (
                    {
                        "ok": False,
                        "error": "chat_not_visible_in_sidebar",
                        "error_code": "chat_not_visible_in_sidebar",
                        "reason": "global_search_forbidden_in_compat",
                    },
                    True,
                )
            if len(matched_rows) > 1:
                return (
                    {
                        "ok": False,
                        "error": "ambiguous_sidebar_match",
                        "error_code": "ambiguous_sidebar_match",
                        "reason": "multiple_visible_rows_matched",
                    },
                    True,
                )
            st = matched_rows[0].screen_target
            _wx_ax.click_screen_point(float(st.screen_x), float(st.screen_y))
            time.sleep(0.15)
            _wx_ax.invalidate_main_window_cache()
            fresh_header = (_ms.get_current_chat_name() or "").strip()

        if not fresh_header:
            return (
                {
                    "ok": False,
                    "error": "chat_not_allowed",
                    "error_code": "chat_not_allowed",
                    "reason": "missing_or_invalid_header",
                },
                True,
            )
        if policy is not None:
            hdr_dec = policy.evaluate_header(fresh_header)
            if not hdr_dec.allowed:
                return (
                    {
                        "ok": False,
                        "error": "chat_not_allowed",
                        "error_code": "chat_not_allowed",
                        "policy_mode": policy.mode,
                        "reason": hdr_dec.reason,
                    },
                    True,
                )
        if not _header_matches_requested(policy, requested_chat, fresh_header):
            return (
                {
                    "ok": False,
                    "error": "chat_not_allowed",
                    "error_code": "chat_not_allowed",
                    "reason": "header_request_mismatch",
                },
                True,
            )

        check_cancelled()
        if tool_name == "fetch_messages_by_chat":
            bounded_scrolls = max(2, min(40, ((int(req_offset) + int(req_limit)) // 5) + 4))
            page = _ms.fetch_messages_page(
                limit=int(req_limit),
                offset=int(req_offset),
                max_scrolls=bounded_scrolls,
                expand_forwarded=False,
                transcribe_voice=False,
            )
            return ({"ok": True, "chat_name": fresh_header, **page}, False)

        info = _ms.get_chat_info_for_open_chat(resolved_chat=fresh_header)
        if not isinstance(info, dict):
            return ({"ok": False, "error": "unverified_tool_response"}, True)
        if not info.get("ok"):
            safe = policy.sanitize_error_payload(info) if policy is not None else {
                "ok": False,
                "error": str(info.get("error") or "chat_info_failed"),
                "error_code": str(info.get("error_code") or "chat_info_failed"),
            }
            return (safe, True)

        # P1-3: Re-verify secondary observed identity returned by get_chat_info_for_open_chat!
        obs_chat = info.get("chat_name")
        if not isinstance(obs_chat, str) or not obs_chat.strip():
            return (
                {
                    "ok": False,
                    "error": "chat_identity_changed",
                    "error_code": "chat_identity_changed",
                    "reason": "missing_chat_info_identity",
                },
                True,
            )
        if not _header_matches_requested(policy, fresh_header, obs_chat) or not _header_matches_requested(
            policy, requested_chat, obs_chat
        ):
            return (
                {
                    "ok": False,
                    "error": "chat_identity_changed",
                    "error_code": "chat_identity_changed",
                    "reason": "chat_info_header_mismatch",
                },
                True,
            )
        return (info, False)
