"""
[INPUT]: 依赖 Python 标准库 random、time、typing；依赖 allowlist.py、attachments.py、cursor_store.py、radar_adapter.py、red_dot_detector.py、title_cache.py
[OUTPUT]: 导出 PinnedWhitelistRadar 并重导出 SidebarRowObservation、SidebarFrame、OpenedChatSnapshot、SidebarSweepAdapter、ProductionWeChatRadarAdapter
[POS]: p0_guard 的红点驱动顶部活跃区多屏巡检（poll_unread_sweep）与置顶单屏巡检（poll_pinned_whitelist）编排引擎
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

import random
import time
from typing import Any, Callable

from .allowlist import ChatAllowlist, normalize_chat_name
from .attachments import AttachmentRetriever
from .cursor_store import MessageCursorStore
from .radar_adapter import (
    OpenedChatSnapshot,
    ProductionWeChatRadarAdapter,
    SidebarFrame,
    SidebarRowObservation,
    SidebarSweepAdapter,
)
from .red_dot_detector import (
    RedBadgeDetection,
    detect_row_red_badge,
    is_screen_locked_or_black,
)
from .title_cache import TitleMappingCache


def _row_dedup_key(row: SidebarRowObservation) -> str:
    norm_title, _ = normalize_chat_name(row.raw_title)
    preview_part = (row.preview or "").strip()[:24]
    time_part = (row.time_text or "").strip()
    return f"{int(row.is_pinned)}|{norm_title}|{time_part}|{preview_part}"


class PinnedWhitelistRadar:
    """
    Read-only unread radar engine supporting:
    - `poll_unread_sweep`: multi-page Top-Active Unread Sweep (pinned + top non-pinned
      active region) with cross-page overlap dedup, non-pinned clean-row early stop,
      `max_scroll_pages` / `max_chats_per_poll` caps, humanized action delays, persistent
      truncated-name<->Header mapping cache, post-header double policy verification,
      deterministic cursor dedup, and 3-tier L1/L2/L3 local attachment retrieval.
    - `poll_pinned_whitelist`: single-page pinned-only preset reporting
      `pinned_chat_missing` without ever falling back to `Cmd+F`.
    """

    def __init__(
        self,
        policy: ChatAllowlist,
        adapter: SidebarSweepAdapter,
        *,
        cursor_store: MessageCursorStore | None = None,
        title_cache: TitleMappingCache | None = None,
        attachment_retriever: AttachmentRetriever | None = None,
        min_action_delay_sec: float = 0.0,
        max_action_delay_sec: float = 0.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self._policy = policy
        self._adapter = adapter
        self._cursor = cursor_store if cursor_store is not None else MessageCursorStore()
        self._title_cache = title_cache if title_cache is not None else TitleMappingCache()
        self._embed_title_cache = title_cache is None and self._cursor.path is not None
        if self._embed_title_cache:
            embedded = self._cursor.get_embedded_title_cache()
            if embedded:
                self._title_cache.load_from_dict(embedded)
        self._attachments = attachment_retriever
        self._min_delay = float(min_action_delay_sec)
        self._max_delay = float(max_action_delay_sec)
        self._sleep = sleep_fn
        self._rng = rng if rng is not None else random.Random()

    def _maybe_delay(self) -> None:
        if self._max_delay <= 0.0:
            return
        delay = (
            self._min_delay
            if self._max_delay <= self._min_delay
            else self._rng.uniform(self._min_delay, self._max_delay)
        )
        if delay > 0:
            self._sleep(delay)

    def _persist_embedded_title_cache(self, *, dry_run: bool) -> None:
        if not dry_run and self._embed_title_cache:
            self._cursor.set_embedded_title_cache(self._title_cache.to_dict(), save=True)

    def _screen_locked_response(self, reason: str, *, dry_run: bool) -> dict[str, Any]:
        return {
            "ok": True,
            "status": "screen_locked",
            "policy_mode": self._policy.mode,
            "reason": reason,
            "pages_scanned": 0,
            "scroll_count": 0,
            "clicked_chats": [],
            "chats": {},
            "missing_pinned_chats": [],
            "blocked_after_header": [],
            "truncated_by_chat_limit": False,
            "early_stop_reason": "screen_locked",
            "dry_run": dry_run,
        }

    def poll_unread_sweep(
        self,
        *,
        max_scroll_pages: int = 3,
        stop_after_clean_rows: int = 4,
        max_chats_per_poll: int = 10,
        message_limit: int = 50,
        dry_run: bool = False,
        pinned_only: bool = False,
    ) -> dict[str, Any]:
        """Execute a red-dot-driven Top-Active Unread Sweep (or pinned-only preset)."""
        if max_scroll_pages < 1 or stop_after_clean_rows < 1 or max_chats_per_poll < 1:
            raise ValueError("Sweep limits must be >= 1")

        effective_max_pages = 1 if pinned_only else int(max_scroll_pages)
        chats_result: dict[str, dict[str, Any]] = {}
        clicked_chats: list[str] = []
        blocked_after_header: list[dict[str, Any]] = []
        skipped_non_unread: list[str] = []
        skipped_out_of_scope: list[str] = []
        seen_row_keys: set[str] = set()
        seen_canonical_visible: set[str] = set()

        pages_scanned = 0
        scroll_count = 0
        physical_clicks = 0
        consecutive_clean_non_pinned = 0
        entered_non_pinned = False
        early_stop_reason: str | None = None
        truncated_by_chat_limit = False

        for page_index in range(effective_max_pages):
            frame = self._adapter.capture_sidebar_page(page_index)
            if (
                frame is None
                or frame.window_unavailable_reason
                or is_screen_locked_or_black(frame.image)
            ):
                if page_index == 0:
                    reason = (
                        frame.window_unavailable_reason
                        if frame is not None and frame.window_unavailable_reason
                        else "screen_locked_or_black"
                    )
                    return self._screen_locked_response(reason, dry_run=dry_run)
                early_stop_reason = "page_unavailable"
                break

            pages_scanned += 1
            assert frame.image is not None
            page_new_rows = 0
            page_new_unread_rows = 0

            for row in frame.rows:
                if pinned_only and not row.is_pinned:
                    continue

                dedup_key = _row_dedup_key(row)
                if dedup_key in seen_row_keys:
                    continue
                seen_row_keys.add(dedup_key)
                page_new_rows += 1

                badge: RedBadgeDetection = detect_row_red_badge(
                    frame.image, row.row_rect, row.avatar_rect
                )
                cached_entry = self._title_cache.lookup(row.raw_title)
                cached_header = cached_entry.full_header if cached_entry else None
                pre_decision = self._policy.evaluate(
                    row.raw_title, resolved_header=cached_header
                )

                if not row.is_pinned:
                    entered_non_pinned = True

                if badge.has_unread:
                    page_new_unread_rows += 1
                    if not row.is_pinned:
                        consecutive_clean_non_pinned = 0
                else:
                    if not row.is_pinned:
                        consecutive_clean_non_pinned += 1
                    if pre_decision.allowed and pre_decision.canonical_name:
                        seen_canonical_visible.add(pre_decision.canonical_name)
                        skipped_non_unread.append(pre_decision.canonical_name)
                        chats_result.setdefault(
                            pre_decision.canonical_name,
                            {
                                "status": "no_unread",
                                "clicked": False,
                                "is_pinned": row.is_pinned,
                                "sidebar_title": row.raw_title,
                                "badge": badge.to_dict(),
                                "new_messages": [],
                                "attachments": [],
                            },
                        )
                    if (
                        not pinned_only
                        and not row.is_pinned
                        and consecutive_clean_non_pinned >= stop_after_clean_rows
                    ):
                        early_stop_reason = "clean_rows_threshold"
                        break
                    continue

                if not pre_decision.allowed:
                    skipped_out_of_scope.append(row.raw_title)
                    continue

                if pre_decision.canonical_name:
                    seen_canonical_visible.add(pre_decision.canonical_name)

                if physical_clicks >= max_chats_per_poll:
                    truncated_by_chat_limit = True
                    early_stop_reason = "max_chats_per_poll"
                    break

                self._maybe_delay()
                physical_clicks += 1
                opened = self._adapter.click_and_read_chat(row, limit=message_limit)
                full_header = (opened.full_header or "").strip() or None

                # Post-click double verification with full Header title (falling back to cached header if OCR missed).
                effective_header = full_header or cached_header
                post_decision = self._policy.evaluate(
                    row.raw_title, resolved_header=effective_header
                )
                if not post_decision.allowed:
                    if full_header:
                        self._title_cache.record(
                            row.raw_title,
                            full_header,
                            canonical_name=post_decision.canonical_name or full_header,
                            dry_run=dry_run,
                        )
                        self._persist_embedded_title_cache(dry_run=dry_run)
                    blocked_after_header.append(
                        {
                            "sidebar_title": row.raw_title,
                            "full_header": full_header,
                            "policy_mode": post_decision.policy_mode,
                            "reason": post_decision.reason,
                            "matched_excluded": post_decision.canonical_name,
                        }
                    )
                    continue

                canonical_key = (
                    post_decision.canonical_name
                    or (cached_entry.canonical_name if cached_entry else None)
                    or full_header
                    or row.raw_title.strip()
                )
                seen_canonical_visible.add(canonical_key)
                clicked_chats.append(canonical_key)

                cache_event = None
                if full_header:
                    cache_event = self._title_cache.record(
                        row.raw_title,
                        full_header,
                        canonical_name=canonical_key,
                        dry_run=dry_run,
                    )
                    self._persist_embedded_title_cache(dry_run=dry_run)

                diff = self._cursor.diff_and_advance(
                    canonical_key, opened.messages, dry_run=dry_run
                )
                attachments = (
                    self._attachments.retrieve_for_messages(diff.new_messages)
                    if self._attachments is not None and diff.new_messages
                    else []
                )
                chats_result[canonical_key] = {
                    "status": "polled",
                    "clicked": True,
                    "is_pinned": row.is_pinned,
                    "sidebar_title": row.raw_title,
                    "full_header": full_header,
                    "badge": badge.to_dict(),
                    "title_cache_event": cache_event,
                    "new_messages": diff.new_messages,
                    "new_message_count": len(diff.new_messages),
                    "skipped_duplicate_count": diff.skipped_duplicate_count,
                    "attachments": attachments,
                }

            if early_stop_reason is not None or truncated_by_chat_limit or pinned_only:
                break
            if page_new_rows == 0:
                early_stop_reason = "no_new_rows"
                break
            if entered_non_pinned and page_new_unread_rows == 0:
                early_stop_reason = "no_unread_on_page"
                break
            if page_index + 1 >= effective_max_pages or not frame.has_more_pages:
                if page_index + 1 >= effective_max_pages:
                    early_stop_reason = "max_scroll_pages"
                break

            self._maybe_delay()
            if not self._adapter.scroll_sidebar_next_page(page_index):
                early_stop_reason = "scroll_end"
                break
            scroll_count += 1

        missing_pinned_chats: list[str] = []
        if pinned_only and self._policy.mode == "allowlist":
            for canonical in self._policy.canonical_names:
                if canonical not in seen_canonical_visible:
                    missing_pinned_chats.append(canonical)
                    chats_result[canonical] = {
                        "status": "pinned_chat_missing",
                        "clicked": False,
                        "new_messages": [],
                        "attachments": [],
                    }

        if clicked_chats:
            top_status = "polled"
        elif pinned_only and missing_pinned_chats and not seen_canonical_visible:
            top_status = "pinned_chat_missing"
        else:
            top_status = "no_unread"

        return {
            "ok": True,
            "status": top_status,
            "policy_mode": self._policy.mode,
            "pages_scanned": pages_scanned,
            "scroll_count": scroll_count,
            "clicked_chats": clicked_chats,
            "chats": chats_result,
            "missing_pinned_chats": missing_pinned_chats,
            "blocked_after_header": blocked_after_header,
            "skipped_non_unread_count": len(skipped_non_unread),
            "skipped_out_of_scope_count": len(skipped_out_of_scope),
            "truncated_by_chat_limit": truncated_by_chat_limit,
            "early_stop_reason": early_stop_reason,
            "dry_run": dry_run,
        }

    def poll_pinned_whitelist(
        self, *, message_limit: int = 50, dry_run: bool = False
    ) -> dict[str, Any]:
        """Backward-compatible single-page pinned-only preset (zero scrolling, zero Cmd+F)."""
        return self.poll_unread_sweep(
            max_scroll_pages=1,
            stop_after_clean_rows=1,
            max_chats_per_poll=max(1, len(self._policy.canonical_names) or 20),
            message_limit=message_limit,
            dry_run=dry_run,
            pinned_only=True,
        )


__all__ = [
    "OpenedChatSnapshot",
    "PinnedWhitelistRadar",
    "ProductionWeChatRadarAdapter",
    "SidebarFrame",
    "SidebarRowObservation",
    "SidebarSweepAdapter",
]
