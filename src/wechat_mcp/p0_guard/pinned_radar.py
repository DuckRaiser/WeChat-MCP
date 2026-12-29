"""
[INPUT]: 依赖 Python 标准库 pathlib、random、time、typing；依赖 allowlist.py、attachments.py、cursor_store.py、gui_lock.py、radar_adapter.py、red_dot_detector.py、title_cache.py
[OUTPUT]: 导出 PinnedWhitelistRadar 并重导出 radar_adapter 全部契约类型
[POS]: p0_guard 的两阶段红点巡检编排引擎，默认挂载全局跨进程 GUI 互斥锁、锁内加载状态、登记已核验文件卡凭证、页>=2 异常显式报错不提交与后置原子提交
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from pathlib import Path
import random
import time
from typing import Any, Callable, ContextManager, Sequence

from .allowlist import ChatAllowlist, normalize_chat_name
from .attachments import AttachmentRetriever
from .cursor_store import MessageCursorStore, StagedCursorUpdate
from .gui_lock import get_default_gui_lock_factory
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


def _row_order_signature(row: SidebarRowObservation) -> tuple[bool | None, str, str]:
    norm_title, _ = normalize_chat_name(row.raw_title)
    return (row.is_pinned, norm_title, (row.time_text or "").strip())


def _ordered_page_overlap(
    prev_sigs: Sequence[tuple[bool | None, str, str]],
    curr_sigs: Sequence[tuple[bool | None, str, str]],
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
    # P1-9: Only trust upstream unread fallback when no avatar_rect was available for
    # exterior-protrusion pixel verification (prevents embedded red circles passing).
    if row.avatar_rect is None and row.upstream_unread:
        return RedBadgeDetection(
            has_unread=True,
            badge_type=row.upstream_badge_type or "dot",
            confidence=0.85,
        )
    return visual


class PinnedWhitelistRadar:
    """
    Two-step hardened read-only unread radar engine:
    1. Serializes GUI + state load + commit under `gui_lock_factory` with cancellation checks.
    2. Never reads message bodies before verifying a complete, non-truncated Header.
    3. Zero-write & zero-echo on BOTH policy denial AND ambiguity/conflict skips.
    4. Fails explicitly (`ok=False, status='partial_error'`) on page >= 2 capture failures
       without advancing cursors.
    """

    def __init__(
        self,
        policy: ChatAllowlist,
        adapter: SidebarSweepAdapter,
        *,
        cursor_store: MessageCursorStore | None = None,
        title_cache: TitleMappingCache | None = None,
        state_file: Path | str | None = None,
        title_cache_file: Path | str | None = None,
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
        self._cursor_supplied = cursor_store
        self._title_cache_supplied = title_cache
        self._state_file = Path(state_file).expanduser() if state_file else None
        self._title_cache_file = Path(title_cache_file).expanduser() if title_cache_file else None
        self._attachments = attachment_retriever
        self._min_delay = float(min_action_delay_sec)
        self._max_delay = float(max_action_delay_sec)
        self._sleep = sleep_fn
        self._rng = rng if rng is not None else random.Random()
        self._check_cancelled = check_cancelled_fn or (lambda: None)
        # P0-1: Always default to the real combined in-process + cross-process GUI mutex (never nullcontext!).
        self._gui_lock_factory = (
            gui_lock_factory
            if gui_lock_factory is not None
            else get_default_gui_lock_factory(check_cancelled=self._check_cancelled)
        )

    def _open_stores_locked(
        self, *, dry_run: bool
    ) -> tuple[MessageCursorStore, TitleMappingCache, bool]:
        """Load/refresh cursor & title cache strictly INSIDE the GUI lock (P1-5)."""
        if self._cursor_supplied is not None:
            cursor = self._cursor_supplied
            if cursor.path is not None and cursor.path.exists():
                cursor.load(dry_run=dry_run)
        else:
            cursor = MessageCursorStore(self._state_file, dry_run=dry_run)

        if self._title_cache_supplied is not None:
            tcache = self._title_cache_supplied
            if tcache.path is not None and tcache.path.exists():
                tcache.load(dry_run=dry_run)
            embed = False
        elif self._title_cache_file is not None:
            tcache = TitleMappingCache(self._title_cache_file, dry_run=dry_run)
            embed = False
        else:
            tcache = TitleMappingCache()
            embed = cursor.path is not None
            if embed:
                embedded = cursor.get_embedded_title_cache()
                if embedded:
                    tcache.load_from_dict(embedded)
        return cursor, tcache, embed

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
            "relocation_skipped_count": 0,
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
        cursor, title_cache, embed_title_cache = self._open_stores_locked(dry_run=dry_run)

        effective_max_pages = 1 if pinned_only else int(max_scroll_pages)
        chats_result: dict[str, dict[str, Any]] = {}
        clicked_chats: list[str] = []
        staged_cursor_updates: list[StagedCursorUpdate] = []
        staged_title_updates: dict[str, dict[str, Any]] = {}
        staged_verified_cards: dict[str, dict[str, Any]] = {}

        denied_after_header_count = 0
        ambiguous_skipped_count = 0
        relocation_skipped_count = 0
        skipped_non_unread_count = 0
        skipped_out_of_scope_count = 0

        prev_page_sigs: list[tuple[bool | None, str, str]] = []
        processed_canonical_headers: set[str] = set()
        seen_canonical_visible: set[str] = set()

        pages_scanned = 0
        scroll_count = 0
        physical_clicks = 0
        consecutive_clean_non_pinned = 0
        entered_non_pinned = False
        early_stop_reason: str | None = None
        truncated_by_chat_limit = False
        partial_error_kind: FrameErrorKind | None = None
        partial_error_reason: str | None = None

        for page_index in range(effective_max_pages):
            self._check_cancelled()
            frame = self._adapter.capture_sidebar_page(page_index)

            frame_err_kind: FrameErrorKind | None = None
            frame_err_reason: str | None = None
            if frame is None:
                frame_err_kind, frame_err_reason = "window_unavailable", "capture_returned_none"
            elif frame.error_kind is not None:
                frame_err_kind = frame.error_kind
                frame_err_reason = frame.window_unavailable_reason or frame.error_kind
            elif frame.window_unavailable_reason:
                frame_err_kind, frame_err_reason = (
                    "window_unavailable",
                    frame.window_unavailable_reason,
                )
            elif is_screen_locked_or_black(frame.image):
                # P1-9: Distinguish blank/black captured image from confirmed OS screen lock.
                frame_err_kind, frame_err_reason = (
                    "blank_or_unusable_frame",
                    "blank_or_black_frame",
                )

            if frame_err_kind is not None:
                if page_index == 0:
                    return self._error_frame_response(
                        frame_err_kind, frame_err_reason or frame_err_kind, dry_run=dry_run
                    )
                # P0-1: Page >= 2 capture failure MUST return ok=False and NEVER commit partial cursors!
                partial_error_kind = frame_err_kind
                partial_error_reason = frame_err_reason or frame_err_kind
                early_stop_reason = frame_err_kind
                break

            assert frame is not None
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
                    "relocation_skipped_count": 0,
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
                if pinned_only and row.is_pinned is not True:
                    continue

                page_new_rows += 1
                badge = _detect_effective_badge(frame, row)
                cached_entry = title_cache.lookup(row.raw_title)
                raw_cache_entry = title_cache.get_raw_entry(row.raw_title)
                pre_decision = self._policy.evaluate(
                    row.raw_title,
                    resolved_header=(cached_entry.full_header if cached_entry else None),
                )

                # P1-1: Unknown-zone rows (`is_pinned is None`) never count toward non-pinned early stop!
                if row.is_pinned is False:
                    entered_non_pinned = True

                if badge.has_unread:
                    page_new_unread_rows += 1
                    if row.is_pinned is False:
                        consecutive_clean_non_pinned = 0
                else:
                    if row.is_pinned is False:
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
                        and row.is_pinned is False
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

                # STEP 1 (P0-2 & P1-2): Relocate & click row, reading ONLY the chat Header.
                self._maybe_delay()
                physical_clicks += 1
                selected = self._adapter.select_row_and_read_header(row)
                if not selected.click_succeeded:
                    relocation_skipped_count += 1
                    continue
                full_header = (selected.full_header or "").strip()

                # STEP 2 (P0-2 & P0-3): Strict non-truncated exact Header authorization!
                post_decision = self._policy.evaluate_header(full_header)
                if not post_decision.allowed:
                    denied_after_header_count += 1
                    continue

                # STEP 2b (P0-2 & P0-3): Zero-write ambiguity/conflict guard!
                is_conflict, _ = title_cache.check_conflict(row.raw_title, full_header)
                if (raw_cache_entry is not None and raw_cache_entry.ambiguous) or is_conflict:
                    ambiguous_skipped_count += 1
                    continue

                canonical_key = post_decision.canonical_name or full_header
                if canonical_key in processed_canonical_headers:
                    continue
                processed_canonical_headers.add(canonical_key)

                # STEP 3: Authorized & unambiguous -> NOW read messages!
                page = self._adapter.read_current_chat_messages(limit=message_limit)
                seen_canonical_visible.add(canonical_key)
                clicked_chats.append(canonical_key)

                cache_event = title_cache.record(
                    row.raw_title,
                    full_header,
                    canonical_name=canonical_key,
                    dry_run=dry_run,
                    persist=False,
                )
                if not dry_run and cache_event.get("status") in ("learned", "confirmed"):
                    entry_dict = cache_event.get("entry")
                    if isinstance(entry_dict, dict) and entry_dict.get("sidebar_key"):
                        staged_title_updates[str(entry_dict["sidebar_key"])] = entry_dict

                diff, staged = cursor.stage_diff(
                    canonical_key,
                    page.messages,
                    dry_run=dry_run,
                    upstream_has_more=page.has_more,
                    next_offset=page.next_offset,
                )
                if staged is not None:
                    staged_cursor_updates.append(staged)

                if self._attachments is not None and diff.new_messages:
                    attachments, chat_cards = self._attachments.retrieve_for_messages_with_cards(
                        diff.new_messages,
                        canonical_chat=canonical_key,
                        dry_run=dry_run,
                    )
                    if chat_cards:
                        staged_verified_cards.update(chat_cards)
                else:
                    attachments = []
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

        if partial_error_kind is not None:
            return {
                "ok": False,
                "status": "partial_error",
                "error_code": partial_error_kind,
                "error": partial_error_reason or partial_error_kind,
                "policy_mode": self._policy.mode,
                "pages_scanned": pages_scanned,
                "scroll_count": scroll_count,
                "clicked_chats": clicked_chats,
                "chats": chats_result,
                "missing_pinned_chats": [],
                "denied_after_header_count": denied_after_header_count,
                "ambiguous_skipped_count": ambiguous_skipped_count,
                "relocation_skipped_count": relocation_skipped_count,
                "truncated_by_chat_limit": truncated_by_chat_limit,
                "early_stop_reason": early_stop_reason,
                "committed": False,
                "dry_run": dry_run,
            }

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
            "relocation_skipped_count": relocation_skipped_count,
            "skipped_non_unread_count": skipped_non_unread_count,
            "skipped_out_of_scope_count": skipped_out_of_scope_count,
            "truncated_by_chat_limit": truncated_by_chat_limit,
            "early_stop_reason": early_stop_reason,
            "dry_run": dry_run,
        }

        # Check cancellation right before atomic commit (P0-8 & P1-5).
        self._check_cancelled()
        if not dry_run:
            if embed_title_cache:
                cursor.commit_staged(
                    staged_cursor_updates,
                    embedded_title_cache=(staged_title_updates or None),
                    verified_cards=(staged_verified_cards or None),
                )
            else:
                if staged_title_updates:
                    title_cache.commit_entries(staged_title_updates)
                if staged_cursor_updates or staged_verified_cards:
                    cursor.commit_staged(
                        staged_cursor_updates,
                        verified_cards=(staged_verified_cards or None),
                    )

        return response

    def poll_pinned_whitelist(
        self,
        *,
        max_chats_per_poll: int = 10,
        message_limit: int = 50,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Backward-compatible single-page pinned-only preset obeying server `max_chats_per_poll` (P0-6)."""
        return self.poll_unread_sweep(
            max_scroll_pages=1,
            stop_after_clean_rows=1,
            max_chats_per_poll=int(max_chats_per_poll),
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
