"""
[INPUT]: 依赖 Python 标准库 math、typing；依赖 attachment_scanner.py、config.py、cursor_store.py
[OUTPUT]: 导出 guarded_find_local_attachments
[POS]: p0_guard 的 MCP 与 CLI 统一本地附件会话归属守卫，在 shared 共享根强制核验 verified_card_id、在 per-chat 布局隔离按群相对子目录并锁死服务端时间窗上限
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

import math
from typing import Any, Callable

from .attachment_scanner import find_local_attachments, resolve_chat_subdir_parts
from .config import P0GuardConfig
from .cursor_store import MessageCursorStore
from .title_cache import CorruptStateError


def guarded_find_local_attachments(
    config: P0GuardConfig,
    *,
    chat_name: str | None = None,
    verified_card_id: str | None = None,
    filename_query: str | None = None,
    extension: str | None = None,
    time_window_sec: float | None = None,
    min_confidence: float = 0.65,
    limit: int = 20,
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[dict[str, Any], bool]:
    """
    P0-2 & P1-4 unified MCP + CLI guarded local attachment lookup:
    - Enforces server `config.attachment_time_window_sec` upper bound & finite floats.
    - When policy or read-only is active:
      * Requires an authorized non-truncated `chat_name`.
      * Under `per-chat` layout: scans ONLY that chat's isolated relative subdir.
      * Under `shared` layout: FORBIDS blind scanning by caller-supplied `chat_name`+`filename`;
        requires a `verified_card_id` recorded by radar bound to the authorized chat!
    Returns `(payload, is_error)`.
    """
    if config.wechat_files_dir is None:
        return (
            {
                "ok": False,
                "error": "files_dir_not_configured",
                "error_code": "files_dir_not_configured",
                "detail": "Provide --wechat-files-dir or WECHAT_MCP_FILES_DIR.",
            },
            True,
        )

    eff_window = (
        config.attachment_time_window_sec
        if time_window_sec is None
        else float(time_window_sec)
    )
    if (
        isinstance(time_window_sec, bool)
        or not math.isfinite(eff_window)
        or eff_window <= 0
        or eff_window > config.attachment_time_window_sec
    ):
        return (
            {
                "ok": False,
                "error": "privilege_escalation_denied",
                "error_code": "privilege_escalation_denied",
                "detail": f"time_window_sec must be finite and in (0, {config.attachment_time_window_sec}]",
            },
            True,
        )
    if (
        isinstance(min_confidence, bool)
        or not math.isfinite(float(min_confidence))
        or not (0.0 <= float(min_confidence) <= 1.0)
    ):
        return (
            {
                "ok": False,
                "error": "invalid_argument",
                "error_code": "invalid_argument",
                "detail": "min_confidence must be finite and in [0.0, 1.0]",
            },
            True,
        )

    policy = config.allowlist
    scoped = policy is not None or config.read_only
    canonical_chat: str | None = None
    if policy is not None:
        decision = policy.evaluate_header(chat_name)
        if not decision.allowed:
            return (
                {
                    "ok": False,
                    "error": "chat_not_allowed",
                    "error_code": "chat_not_allowed",
                    "policy_mode": decision.policy_mode,
                    "reason": decision.reason,
                    "detail": f"Chat blocked by {decision.policy_mode} policy ({decision.reason}).",
                },
                True,
            )
        canonical_chat = decision.canonical_name or (chat_name or "").strip()
    elif scoped:
        if not isinstance(chat_name, str) or not chat_name.strip():
            return (
                {
                    "ok": False,
                    "error": "chat_not_allowed",
                    "error_code": "chat_not_allowed",
                    "reason": "missing_chat_name",
                },
                True,
            )
        canonical_chat = chat_name.strip()

    if scoped and config.attachment_layout == "per-chat":
        assert canonical_chat is not None
        sub_parts = resolve_chat_subdir_parts(canonical_chat, policy)
        if sub_parts is None:
            return (
                {
                    "ok": False,
                    "error": "chat_subdir_unavailable",
                    "error_code": "chat_subdir_unavailable",
                    "download_pending": True,
                    "pending_reason": "chat_subdir_unavailable",
                    "matches": [],
                    "returned_count": 0,
                },
                True,
            )
        res = find_local_attachments(
            config.wechat_files_dir,
            start_rel_parts=sub_parts,
            filename_query=filename_query,
            extension=extension,
            time_window_sec=eff_window,
            min_confidence=float(min_confidence),
            limit=min(max(1, int(limit)), 100),
            check_cancelled=check_cancelled,
        )
        res["chat_name"] = canonical_chat
        res["attachment_layout"] = "per-chat"
        return (res, not res.get("ok", True))

    if config.attachment_layout == "shared":
        def _unverified(detail: str) -> tuple[dict[str, Any], bool]:
            return (
                {
                    "ok": False,
                    "error": "unverified_chat_attribution",
                    "error_code": "unverified_chat_attribution",
                    "download_pending": True,
                    "pending_reason": "unverified_chat_attribution",
                    "matches": [],
                    "returned_count": 0,
                    "detail": detail,
                },
                True,
            )

        cid = verified_card_id.strip() if isinstance(verified_card_id, str) else ""
        if not cid:
            return _unverified(
                "Shared WeChat attachment root requires a verified_card_id bound to an authorized chat."
            )
        if config.state_file is None or not config.state_file.exists():
            return _unverified("Radar state_file is required to verify verified_card_id provenance.")
        try:
            store = MessageCursorStore(config.state_file, dry_run=True)
            card = store.get_verified_card(cid, reload_disk=False)
        except CorruptStateError as exc:
            return (
                {
                    "ok": False,
                    "error": "corrupt_state",
                    "error_code": "corrupt_state",
                    "detail": str(exc),
                },
                True,
            )
        if card is None:
            return _unverified(f"Unknown verified_card_id: {cid!r}")

        expected_chat = canonical_chat or (
            chat_name.strip() if isinstance(chat_name, str) and chat_name.strip() else None
        )
        card_chat = str(card.get("canonical_chat") or "").strip()
        if not card_chat or (expected_chat is not None and card_chat != expected_chat):
            return _unverified("verified_card_id belongs to a different chat than requested.")
        resolved_chat = expected_chat or card_chat

        card_filename = str(card.get("filename") or "").strip()
        card_size = card.get("declared_size_bytes")
        card_ts = card.get("timestamp_epoch")
        if (
            not card_filename
            or not isinstance(card_size, int)
            or card_size <= 0
            or not isinstance(card_ts, (int, float))
            or not math.isfinite(float(card_ts))
        ):
            return _unverified("Stored verified card lacks complete size/time provenance.")
        if filename_query and filename_query.strip():
            if filename_query.strip().casefold() != card_filename.casefold():
                return _unverified("filename_query does not match verified_card_id filename.")

        res = find_local_attachments(
            config.wechat_files_dir,
            filename_query=card_filename,
            extension=extension or card.get("expected_ext"),
            declared_size_bytes=card_size,
            reference_epoch=float(card_ts),
            time_window_sec=eff_window,
            min_confidence=max(float(min_confidence), 0.80),
            limit=2,
            check_cancelled=check_cancelled,
        )
        res["chat_name"] = resolved_chat
        res["verified_card_id"] = cid
        res["attachment_layout"] = "shared"
        if res.get("scan_truncated"):
            res["matches"] = []
            res["returned_count"] = 0
            res["download_pending"] = True
            res["pending_reason"] = "scan_truncated_unverified"
            return (res, False)
        matches = res.get("matches") or []
        if len(matches) >= 2 and (matches[0]["match_confidence"] - matches[1]["match_confidence"]) < 0.06:
            res["matches"] = []
            res["returned_count"] = 0
            res["download_pending"] = True
            res["pending_reason"] = "ambiguous_match"
            return (res, False)
        if matches:
            res["matches"] = [matches[0]]
            res["returned_count"] = 1
        return (res, not res.get("ok", True))

    # per-chat layout without policy still requires an explicit chat subdir (no root-wide blind scan)
    target_chat = canonical_chat or (
        chat_name.strip() if isinstance(chat_name, str) and chat_name.strip() else None
    )
    if not target_chat:
        return (
            {
                "ok": False,
                "error": "chat_not_allowed",
                "error_code": "chat_not_allowed",
                "reason": "missing_chat_name",
                "matches": [],
                "returned_count": 0,
            },
            True,
        )
    sub_parts = resolve_chat_subdir_parts(target_chat, policy)
    if sub_parts is None:
        return (
            {
                "ok": False,
                "error": "chat_subdir_unavailable",
                "error_code": "chat_subdir_unavailable",
                "download_pending": True,
                "pending_reason": "chat_subdir_unavailable",
                "matches": [],
                "returned_count": 0,
            },
            True,
        )
    res = find_local_attachments(
        config.wechat_files_dir,
        start_rel_parts=sub_parts,
        filename_query=filename_query,
        extension=extension,
        time_window_sec=eff_window,
        min_confidence=float(min_confidence),
        limit=min(max(1, int(limit)), 100),
        check_cancelled=check_cancelled,
    )
    res["chat_name"] = target_chat
    res["attachment_layout"] = "per-chat"
    return (res, not res.get("ok", True))
