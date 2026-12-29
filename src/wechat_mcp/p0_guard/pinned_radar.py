"""
[INPUT]: 依赖 Python 标准库 contextlib、random、time、typing；依赖 allowlist.py、attachments.py、cursor_store.py、radar_adapter.py、red_dot_detector.py、title_cache.py
[OUTPUT]: 导出 PinnedWhitelistRadar 并重导出 radar_adapter 的全部契约类型
[POS]: p0_guard 的两阶段红点巡检编排引擎，严格串行化「选行→读 Header→Header 绝对鉴权→读正文→安全附件→后置原子提交」
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from contextlib import nullcontext
import random
import time
from typing import Any, Callable, ContextManager, Sequence

from .allowlist import ChatAllowlist, normalize_chat_name
from .attachments import AttachmentRetriever
from .cursor_store import MessageCursorStore, StagedCursorUpdate
from .radar_adapter import (
    FrameErrorKind,
    MessagePageSnapshot,
    ProductionWeChatRadarAdapter,
    SelectedChatHeader,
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


def _row_order_signature(row: SidebarRowObservation) -> tuple[bool, str, str]:
    norm_title, _ = normalize_chat_name(row.raw_title)
    return (bool(row.is_pinned), norm_title, (row.time_text or "").strip())


def _ordered_page_overlap(
    prev_sigs: Sequence[tuple[bool, str, str]],
    curr_sigs: Sequence[tuple[bool, str, str]],
) -> int:
    """Compute ordered suffix-prefix overlap across adjacent sidebar pages."""
    max_k = min(len(prev_sigs), len(curr_sigs))
    for k in range(max_k, 0, -1):
        if list(prev_sigs[-k:]) == list(curr_sigs[:k]):
            return k
    return 0


def _detect_effective_badge(
    frame: SidebarFrame, row: SidebarRowObservation
) -> RedBadgeDetection:
    assert frame.image is not None
    visual = detect_row_red_badge(frame.image, row.row_rect, row.avatar_rect)
    if visual.has_unread:
        return visual
    if row.upstream_unread:
        return RedBadgeDetection(
            has_unread=True,
            badge_type=row.upstream_badge_type or "dot",
            confidence=0.9,
        )
    return visual


class PinnedWhitelistRadar:
    """
    Two-step hardened read-only unread radar engine:
    1. Serializes all GUI steps under `gui_lock_factory` and checks cancellation.
    2. Never reads message bodies before verifying the opened chat's full Header.
    3. On post-header denial: 0 message reads, 0 attachments, 0 title_cache writes,
       0 cursor writes, and 0 denied chat names echoed in the response.
    4. Commits staged cursors and title cache atomically ONLY after the sweep succeeds.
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
        gui_lock_factory: Callable[[], ContextManager[Any]] | None = None,
        check_cancelled_fn: Callable[[], None] | None = None,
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
        self._gui_lock_factory = gui_lock_factory or nullcontext
        self._check_cancelled = check_cancelled_fn or (lambda: None)

    def _maybe_delay(self) -> None:
        self._check_cancelled()
        if self._max_delay <= 0.0:
            return
        delay = (
            self._min_delay
            if self._max_delay <= self._min_delay
            else self._rng.uniform(self._min_delay, self._max_delay)
        )
        if delay > 0:
            self._sleep(delay)
            self._check_cancelled()

    def _error_frame_response(
        self, kind: FrameErrorKind, reason: str, *, dry_run: bool
    ) -> dict[str, Any]:
        is_lock = kind == "screen_locked"
        payload: dict[str, Any] = {
            "ok": is_lock,
            "status": kind,
            "policy_mode": self._policy.mode,
            "reason": reason,
            "pages_scanned": 0,
            "scroll_count": 0,
            "clicked_chats": [],
            "chats": {},
            "missing_pinned_chats": [],
            "denied_after_header_count": 0,
            "ambiguous_skipped_count": 0,
            "truncated_by_chat_limit": False,
            "early_stop_reason": kind,
            "dry_run": dry_run,
        }
        if not is_lock:
            payload["error_code"] = kind
            payload["error"] = reason
        return payload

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
        if message_limit < 1:
            raise ValueError("message_limit must be >= 1")

        with self._gui_lock_factory():
            return self._run_sweep_locked(
                max_scroll_pages=max_scroll_pages,
                stop_after_clean_rows=stop_after_clean_rows,
                max_chats_per_poll=max_chats_per_poll,
                message_limit=message_limit,
                dry_run=dry_run,
                pinned_only=pinned_only,
            )

    def _run_sweep_locked(
        self,
        *,
        max_scroll_pages: int,
        stop_after_clean_rows: int,
        max_chats_per_poll: int,
        message_limit: int,
        dry_run: bool,
        pinned_only: bool,
    ) -> dict[str, Any]:
        effective_max_pages = 1 if pinned_only else int(max_scroll_pages)
        chats_result: dict[str, dict[str, Any]] = {}
        clicked_chats: list[str] = []
        staged_cursor_updates: list[StagedCursorUpdate] = []
        title_cache_dirty = False

        denied_after_header_count = 0
        ambiguous_skipped_count = 0
        skipped_non_unread_count = 0
        skipped_out_of_scope_count = 0

        prev_page_sigs: list[tuple[bool, str, str]] = []
        processed_identities: set[tuple[bool, str]] = set()
        seen_canonical_visible: set[str] = set()

        pages_scanned = 0
        scroll_count = 0
        physical_clicks = 0
        consecutive_clean_non_pinned = 0
        entered_non_pinned = False
        early_stop_reason: str | None = None
        truncated_by_chat_limit = False

        for page_index in range(effective_max_pages):
            self._check_cancelled()
            frame = self._adapter.capture_sidebar_page(page_index)
            if frame is None:
                if page_index == 0:
                    return self._error_frame_response(
                        "window_unavailable", "capture_returned_none", dry_run=dry_run
                    )
                early_stop_reason = "page_unavailable"
                break
            if frame.error_kind is not None:
                if page_index == 0:
                    return self._error_frame_response(
                        frame.error_kind,
                        frame.window_unavailable_reason or frame.error_kind,
                        dry_run=dry_run,
                    )
                early_stop_reason = frame.error_kind
                break
            if frame.window_unavailable_reason:
                if page_index == 0:
                    return self._error_frame_response(
                        "window_unavailable", frame.window_unavailable_reason, dry_run=dry_run
                    )
                early_stop_reason = "page_unavailable"
                break
            if is_screen_locked_or_black(frame.image):
                if page_index == 0:
                    return self._error_frame_response(
                        "screen_locked", "screen_locked_or_black", dry_run=dry_run
                    )
                early_stop_reason = "screen_locked"
                break

            if pinned_only and page_index == 0 and frame.pinned_zone_detected is False:
                return {
                    "ok": True,
                    "status": "pinned_zone_unrecognized",
                    "policy_mode": self._policy.mode,
                    "pages_scanned": 1,
                    "scroll_count": 0,
                    "clicked_chats": [],
                    "chats": {},
                    "missing_pinned_chats": [],
                    "denied_after_header_count": 0,
                    "ambiguous_skipped_count": 0,
                    "truncated_by_chat_limit": False,
                    "early_stop_reason": "pinned_zone_unrecognized",
                    "dry_run": dry_run,
                }

            pages_scanned += 1
            curr_sigs = [_row_order_signature(r) for r in frame.rows]
            overlap_k = _ordered_page_overlap(prev_page_sigs, curr_sigs) if page_index > 0 else 0
            prev_page_sigs = curr_sigs

            page_new_rows = 0
            page_new_unread_rows = 0

            for row in frame.rows[overlap_k:]:
                self._check_cancelled()
                if pinned_only and not row.is_pinned:
                    continue

                norm_title, _ = normalize_chat_name(row.raw_title)
                row_identity = (bool(row.is_pinned), norm_title)
                if norm_title and row_identity in processed_identities:
                    continue
                if norm_title:
                    processed_identities.add(row_identity)
                page_new_rows += 1

                badge = _detect_effective_badge(frame, row)
                cached_entry = self._title_cache.lookup(row.raw_title)
                raw_cache_entry = self._title_cache.get_raw_entry(row.raw_title)
                # Cached entry only provides a pre-click candidate hint; full Header always vetoes.
                pre_decision = self._policy.evaluate(
                    row.raw_title,
                    resolved_header=(cached_entry.full_header if cached_entry else None),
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
                        skipped_non_unread_count += 1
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
                    skipped_out_of_scope_count += 1
                    continue

                if physical_clicks >= max_chats_per_poll:
                    truncated_by_chat_limit = True
                    early_stop_reason = "max_chats_per_poll"
                    break

                # STEP 1 (P0-2): Click row and read ONLY the chat Header (NO message body yet!).
                self._maybe_delay()
                physical_clicks += 1
                selected = self._adapter.select_row_and_read_header(row)
                full_header = (selected.full_header or "").strip() if selected.click_succeeded else ""

                # STEP 2 (P0-2 & P0-3): Strict full-Header-only authorization (absolute veto!).
                post_decision = self._policy.evaluate_header(full_header)
                if not post_decision.allowed:
                    # FOUR ZEROS: 0 message reads, 0 attachments, 0 title_cache writes, 0 cursor writes,
                    # and 0 denied chat names echoed in the response!
                    denied_after_header_count += 1
                    continue

                # Check title-cache ambiguity / misclick mismatch BEFORE reading body.
                is_conflict, conflict_reason = self._title_cache.check_conflict(
                    row.raw_title, full_header
                )
                if raw_cache_entry is not None and raw_cache_entry.ambiguous:
                    ambiguous_skipped_count += 1
                    continue
                if is_conflict:
                    if conflict_reason == "distinct_full_header_collision" and not dry_run:
                        self._title_cache.record(
                            row.raw_title,
                            full_header,
                            canonical_name=post_decision.canonical_name or full_header,
                            dry_run=False,
                            persist=False,
                        )
                        title_cache_dirty = True
                    ambiguous_skipped_count += 1
                    continue

                canonical_key = post_decision.canonical_name or full_header
                if canonical_key in chats_result and chats_result[canonical_key].get("clicked"):
                    continue

                # STEP 3: Authorized & unambiguous -> NOW read messages!
                page = self._adapter.read_current_chat_messages(limit=message_limit)
                seen_canonical_visible.add(canonical_key)
                clicked_chats.append(canonical_key)

                cache_event = self._title_cache.record(
                    row.raw_title,
                    full_header,
                    canonical_name=canonical_key,
                    dry_run=dry_run,
                    persist=False,
                )
                if not dry_run and cache_event.get("status") in ("learned", "confirmed"):
                    title_cache_dirty = True

                diff, staged = self._cursor.stage_diff(
                    canonical_key,
                    page.messages,
                    dry_run=dry_run,
                    upstream_has_more=page.has_more,
                    next_offset=page.next_offset,
                )
                if staged is not None:
                    staged_cursor_updates.append(staged)

                attachments = (
                    self._attachments.retrieve_for_messages(
                        diff.new_messages, dry_run=dry_run
                    )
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
                    "overlap_status": diff.overlap_status,
                    "possible_gap": diff.possible_gap,
                    "has_more": diff.upstream_has_more,
                    "next_offset": diff.next_offset,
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

        response: dict[str, Any] = {
            "ok": True,
            "status": top_status,
            "policy_mode": self._policy.mode,
            "pages_scanned": pages_scanned,
            "scroll_count": scroll_count,
            "clicked_chats": clicked_chats,
            "chats": chats_result,
            "missing_pinned_chats": missing_pinned_chats,
            "denied_after_header_count": denied_after_header_count,
            "ambiguous_skipped_count": ambiguous_skipped_count,
            "skipped_non_unread_count": skipped_non_unread_count,
            "skipped_out_of_scope_count": skipped_out_of_scope_count,
            "truncated_by_chat_limit": truncated_by_chat_limit,
            "early_stop_reason": early_stop_reason,
            "dry_run": dry_run,
        }

        # Deferred atomic commit (P1-5): persist cursors & title cache ONLY once response is built!
        if not dry_run:
            if self._embed_title_cache:
                self._cursor.commit_staged(
                    staged_cursor_updates,
                    embedded_title_cache=(self._title_cache.to_dict() if title_cache_dirty else None),
                )
            else:
                if staged_cursor_updates:
                    self._cursor.commit_staged(staged_cursor_updates)
                if title_cache_dirty:
                    self._title_cache.save()

        return response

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
    "FrameErrorKind",
    "MessagePageSnapshot",
    "PinnedWhitelistRadar",
    "ProductionWeChatRadarAdapter",
    "SelectedChatHeader",
    "SidebarFrame",
    "SidebarRowObservation",
    "SidebarSweepAdapter",
]
