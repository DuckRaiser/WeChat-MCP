"""
[INPUT]: 依赖 Python 标准库 dataclasses、time、typing；依赖 Pillow Image；依赖 attachment_scanner.py 的 AttachmentClue；依赖 red_dot_detector.py 的 BoxRect、BadgeKind；依赖 allowlist.py 的 normalize_chat_name
[OUTPUT]: 导出 FrameErrorKind、SidebarRowObservation、SidebarFrame、SelectedChatHeader、MessagePageSnapshot、SidebarSweepAdapter、ProductionWeChatRadarAdapter
[POS]: p0_guard 巡检雷达的可注入两阶段 GUI 边界协议与严格对齐上游真实 `_RowAvatarGeometry(present/av_top/av_right)` 及唯一重定位契约的生产适配层
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Literal, Protocol

from PIL import Image

from .allowlist import normalize_chat_name
from .attachment_scanner import AttachmentClue
from .red_dot_detector import BadgeKind, BoxRect

FrameErrorKind = Literal[
    "screen_locked",
    "blank_or_unusable_frame",
    "permission_denied",
    "window_unavailable",
    "layout_unrecognized",
    "adapter_error",
]

_PERMISSION_ERROR_CODES = frozenset(
    {"screen_recording_denied", "accessibility_denied", "window_sharing_disabled"}
)
_WINDOW_ERROR_CODES = frozenset(
    {"window_minimized", "wechat_not_running", "window_not_found", "window_off_space"}
)


@dataclass(frozen=True)
class SidebarRowObservation:
    """One visible session row on a captured sidebar page (`is_pinned=None` means unknown zone)."""

    raw_title: str
    row_rect: BoxRect
    avatar_rect: BoxRect | None = None
    is_pinned: bool | None = False
    preview: str | None = None
    time_text: str | None = None
    screen_click_point: tuple[float, float] | None = None
    upstream_unread: bool | None = None
    upstream_badge_type: BadgeKind | None = None


@dataclass(frozen=True)
class SidebarFrame:
    """Captured sidebar page passed from adapter into the radar engine."""

    image: Image.Image | None
    rows: tuple[SidebarRowObservation, ...]
    sidebar_rect: BoxRect | None = None
    has_more_pages: bool = False
    pinned_zone_detected: bool | None = None
    error_kind: FrameErrorKind | None = None
    window_unavailable_reason: str | None = None


@dataclass(frozen=True)
class SelectedChatHeader:
    """Step-1 result after clicking a sidebar row and reading ONLY the chat Header."""

    full_header: str | None
    relocated: bool = True
    click_succeeded: bool = True


@dataclass(frozen=True)
class MessagePageSnapshot:
    """Step-2 result reading messages ONLY after full Header passes policy verification."""

    messages: tuple[dict[str, Any], ...]
    has_more: bool = False
    next_offset: int | None = None


class SidebarSweepAdapter(Protocol):
    """Injectable two-step GUI boundary for multi-page sidebar scanning (never uses Cmd+F)."""

    @property
    def supports_click_download(self) -> bool: ...

    def capture_sidebar_page(self, page_index: int) -> SidebarFrame | None: ...

    def scroll_sidebar_next_page(self, page_index: int) -> bool: ...

    def select_row_and_read_header(self, row: SidebarRowObservation) -> SelectedChatHeader: ...

    def read_current_chat_messages(self, *, limit: int) -> MessagePageSnapshot: ...

    def click_attachment_card(self, clue: AttachmentClue) -> bool: ...


def _is_macos_session_screen_locked() -> bool:
    try:
        import Quartz

        info = Quartz.CGSessionCopyCurrentDictionary()
        if isinstance(info, dict) and info.get("CGSSessionScreenIsLocked"):
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _classify_upstream_error(exc: Exception) -> tuple[FrameErrorKind, str]:
    from ..wechat_errors import find_wechat_operation_error

    op_err = find_wechat_operation_error(exc)
    if op_err is not None:
        code = str(op_err.error_code)
        if code in _PERMISSION_ERROR_CODES:
            return ("permission_denied", op_err.message)
        if code == "screen_locked":
            return ("screen_locked", op_err.message)
        if code in _WINDOW_ERROR_CODES:
            return ("window_unavailable", op_err.message)
        return ("window_unavailable", f"{code}: {op_err.message}")
    if isinstance(exc, RuntimeError) and "detect WeChat" in str(exc):
        return ("layout_unrecognized", str(exc))
    return ("adapter_error", f"{type(exc).__name__}: {exc}")


def _rgb_diff(a: tuple[int, int, int], b: tuple[int, int, int]) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2]))


def _infer_pinned_flags_from_gutter(
    image_1x: Image.Image,
    sb: Any,
    rows_raw: list[Any],
    estimate_row_bg_fn: Callable[..., tuple[int, int, int]],
) -> tuple[list[bool | None], bool]:
    """
    Distinguish top pinned rows from regular rows using background clustering so
    a selected bottom row or all-pinned single frame cannot corrupt the baseline.
    When no clear pinned/regular transition exists, returns `(is_pinned=None, False)`.
    """
    if len(rows_raw) < 2:
        return ([None] * len(rows_raw), False)
    rgb = image_1x if image_1x.mode == "RGB" else image_1x.convert("RGB")
    px = rgb.load()
    img_w, img_h = rgb.size
    if px is None or img_w <= 0 or img_h <= 0:
        return ([None] * len(rows_raw), False)

    bgs = [
        estimate_row_bg_fn(px, img_w, img_h, sb, r.title_rect.y, r.title_rect.height)
        for r in rows_raw
    ]

    # Cluster background colors within +/- 2 RGB tolerance; pick the lower-region baseline
    # preferring a cluster with >= 2 rows (or the final non-outlier row when len==2).
    clusters: list[list[int]] = []
    for idx, bg in enumerate(bgs):
        placed = False
        for cl in clusters:
            if _rgb_diff(bg, bgs[cl[0]]) <= 2:
                cl.append(idx)
                placed = True
                break
        if not placed:
            clusters.append([idx])

    if len(clusters) < 2:
        return ([None] * len(rows_raw), False)

    # Identify top contiguous prefix sharing a uniform background.
    top_bg = bgs[0]
    pinned_prefix = 0
    for bg in bgs:
        if _rgb_diff(bg, top_bg) <= 2:
            pinned_prefix += 1
        else:
            break

    if pinned_prefix <= 0 or pinned_prefix >= len(rows_raw):
        return ([None] * len(rows_raw), False)

    # Regular baseline is the largest cluster strictly below `pinned_prefix`.
    tail_indices = list(range(pinned_prefix, len(rows_raw)))
    tail_clusters: list[list[int]] = []
    for idx in tail_indices:
        bg = bgs[idx]
        placed = False
        for cl in tail_clusters:
            if _rgb_diff(bg, bgs[cl[0]]) <= 2:
                cl.append(idx)
                placed = True
                break
        if not placed:
            tail_clusters.append([idx])
    tail_clusters.sort(key=lambda cl: (len(cl), cl[-1]), reverse=True)
    regular_bg = bgs[tail_clusters[0][0]]
    delta = _rgb_diff(top_bg, regular_bg)

    # WeChat pinned tint differs moderately (4..28 RGB levels) from regular rows;
    # avoid mistaking a bright macOS blue selection highlight for a pinned zone.
    if 4 <= delta <= 28:
        flags: list[bool | None] = [idx < pinned_prefix for idx in range(len(rows_raw))]
        return (flags, True)
    return ([None] * len(rows_raw), False)


def _avatar_rect_from_upstream_geom(ag: Any, sb: Any) -> BoxRect | None:
    """
    Build a 1x window-local `BoxRect` from upstream `_RowAvatarGeometry(present, av_top, av_right)`.
    """
    if not bool(getattr(ag, "present", False)):
        return None
    av_top_raw = getattr(ag, "av_top", None)
    av_right_raw = getattr(ag, "av_right", None)
    if av_top_raw is None or av_right_raw is None:
        return None
    av_x = float(sb.x) + 12.0
    av_top = float(av_top_raw)
    av_right = float(av_right_raw)
    av_w = max(24.0, av_right - av_x)
    return BoxRect(av_x, av_top, av_w, av_w)


class ProductionWeChatRadarAdapter:
    """
    Production adapter strictly aligned to upstream `wechat_accessibility`, `wechat_vision`,
    `list_recent_chats_utils`, and `fetch_messages_by_chat_utils` contracts.
    Never invokes `Cmd+F` global search; enforces unique pre-click relocation.
    """

    def __init__(self, *, scroll_step_units: int = 45, click_settle_sec: float = 0.25) -> None:
        self._scroll_step_units = max(10, int(scroll_step_units))
        self._click_settle_sec = float(click_settle_sec)
        self._last_pid: int | None = None
        self._last_layout: Any = None
        self._last_snapshot: Any = None
        self._last_sig: bytes | None = None
        self._upward_sign: int | None = None

    @property
    def supports_click_download(self) -> bool:
        return False

    def capture_sidebar_page(self, page_index: int) -> SidebarFrame | None:
        from ..list_recent_chats_utils import (
            _estimate_row_bg_rgb,
            _is_sidebar_bottom_visible,
            _measure_frame_avatars,
            _sidebar_signature,
            extract_sidebar_chat_rows,
        )
        from ..wechat_accessibility import (
            get_or_capture_main_window,
            invalidate_main_window_cache,
        )

        if _is_macos_session_screen_locked():
            return SidebarFrame(
                image=None,
                rows=(),
                error_kind="screen_locked",
                window_unavailable_reason="CGSSessionScreenIsLocked",
            )

        try:
            if page_index > 0:
                invalidate_main_window_cache()
            pid, snapshot, layout = get_or_capture_main_window()
        except Exception as exc:  # noqa: BLE001
            kind, msg = _classify_upstream_error(exc)
            return SidebarFrame(
                image=None, rows=(), error_kind=kind, window_unavailable_reason=msg
            )

        if snapshot is None or snapshot.image_1x is None:
            return SidebarFrame(
                image=None,
                rows=(),
                error_kind="window_unavailable",
                window_unavailable_reason="window_capture_empty",
            )

        sb = layout.sidebar_list
        if sb.width < 110.0:
            return SidebarFrame(
                image=snapshot.image_1x,
                rows=(),
                sidebar_rect=BoxRect(sb.x, sb.y, sb.width, sb.height),
                error_kind="layout_unrecognized",
                window_unavailable_reason="sidebar_collapsed",
            )

        self._last_pid = pid
        self._last_layout = layout
        self._last_snapshot = snapshot
        self._last_sig = _sidebar_signature(snapshot.image_1x, sb)

        try:
            rows_raw = extract_sidebar_chat_rows(snapshot, sb, detect_badges=True)
        except Exception as exc:  # noqa: BLE001
            kind, msg = _classify_upstream_error(exc)
            return SidebarFrame(
                image=snapshot.image_1x,
                rows=(),
                sidebar_rect=BoxRect(sb.x, sb.y, sb.width, sb.height),
                error_kind=kind,
                window_unavailable_reason=msg,
            )

        pinned_flags, pinned_detected = _infer_pinned_flags_from_gutter(
            snapshot.image_1x, sb, rows_raw, _estimate_row_bg_rgb
        )

        rgb = (
            snapshot.image_1x
            if snapshot.image_1x.mode == "RGB"
            else snapshot.image_1x.convert("RGB")
        )
        px = rgb.load()
        av_geoms = (
            _measure_frame_avatars(px, rgb.size[0], rgb.size[1], sb, rows_raw)
            if (px is not None and rows_raw)
            else []
        )

        pitches = [
            rows_raw[i + 1].title_rect.y - rows_raw[i].title_rect.y
            for i in range(len(rows_raw) - 1)
            if 44.0 <= (rows_raw[i + 1].title_rect.y - rows_raw[i].title_rect.y) <= 92.0
        ]
        row_pitch = (sum(pitches) / len(pitches)) if pitches else 64.0

        obs: list[SidebarRowObservation] = []
        for idx, row in enumerate(rows_raw):
            t_rect = row.title_rect
            row_y = max(sb.y, t_rect.y - 12.0)
            row_rect = BoxRect(sb.x, row_y, sb.width, min(row_pitch, sb.bottom - row_y))
            av_rect = (
                _avatar_rect_from_upstream_geom(av_geoms[idx], sb)
                if idx < len(av_geoms)
                else None
            )
            st = row.screen_target
            click_pt = (float(st.screen_x), float(st.screen_y))
            obs.append(
                SidebarRowObservation(
                    raw_title=str(row.chat_name),
                    row_rect=row_rect,
                    avatar_rect=av_rect,
                    is_pinned=pinned_flags[idx],
                    preview=row.preview,
                    time_text=row.time,
                    screen_click_point=click_pt,
                    upstream_unread=bool(row.unread),
                    upstream_badge_type=row.unread_badge,
                )
            )

        at_bottom = _is_sidebar_bottom_visible(snapshot.image_1x, sb, rows_raw)
        return SidebarFrame(
            image=snapshot.image_1x,
            rows=tuple(obs),
            sidebar_rect=BoxRect(sb.x, sb.y, sb.width, sb.height),
            has_more_pages=(len(obs) > 0 and not at_bottom),
            pinned_zone_detected=pinned_detected,
        )

    def scroll_sidebar_next_page(self, page_index: int) -> bool:
        _ = page_index
        if self._last_layout is None or self._last_snapshot is None:
            return False
        from ..list_recent_chats_utils import _sidebar_signature
        from ..wechat_accessibility import (
            get_or_capture_main_window,
            get_upward_scroll_sign,
            invalidate_main_window_cache,
            post_scroll,
        )
        from ..wechat_vision import signatures_match

        sb = self._last_layout.sidebar_list
        main_win = {
            "window_id": self._last_snapshot.window_id,
            "title": self._last_snapshot.title,
            "bounds": self._last_snapshot.bounds,
        }
        if self._upward_sign is None:
            self._upward_sign = get_upward_scroll_sign(main_win, sb)
        down_sign = -int(self._upward_sign)
        center = self._last_snapshot.rect_to_screen_center(sb)
        post_scroll(center, down_sign * self._scroll_step_units)
        time.sleep(0.12)

        invalidate_main_window_cache()
        _, new_snap, new_layout = get_or_capture_main_window()
        new_sig = _sidebar_signature(new_snap.image_1x, new_layout.sidebar_list)
        moved = self._last_sig is None or not signatures_match(new_sig, self._last_sig)
        self._last_snapshot = new_snap
        self._last_layout = new_layout
        self._last_sig = new_sig
        return moved

    def select_row_and_read_header(self, row: SidebarRowObservation) -> SelectedChatHeader:
        """
        Strictly re-locate `row` on a fresh sidebar frame right before clicking (P1-2).
        If the target disappeared or multiple identical titles appear in the live frame,
        refuses to click stale coordinates and returns `click_succeeded=False`.
        """
        from ..list_recent_chats_utils import extract_sidebar_chat_rows
        from ..wechat_accessibility import (
            click_screen_point,
            get_current_chat_name,
            get_or_capture_main_window,
            invalidate_main_window_cache,
        )

        invalidate_main_window_cache()
        _, live_snap, live_layout = get_or_capture_main_window()
        live_rows = extract_sidebar_chat_rows(
            live_snap, live_layout.sidebar_list, detect_badges=False
        )
        target_norm, _ = normalize_chat_name(row.raw_title)
        matches = [
            lr
            for lr in live_rows
            if normalize_chat_name(lr.chat_name)[0] == target_norm
        ]
        # P1-2: Require unique live match — NEVER click stale coordinates!
        if len(matches) != 1:
            return SelectedChatHeader(full_header=None, relocated=False, click_succeeded=False)

        live_target = matches[0].screen_target
        click_screen_point(float(live_target.screen_x), float(live_target.screen_y))
        if self._click_settle_sec > 0:
            time.sleep(self._click_settle_sec)
        invalidate_main_window_cache()
        header = get_current_chat_name()
        return SelectedChatHeader(full_header=header, relocated=True, click_succeeded=True)

    def read_current_chat_messages(self, *, limit: int) -> MessagePageSnapshot:
        """Read messages from the already-selected and verified chat (no forwarded/voice side effects)."""
        from ..fetch_messages_by_chat_utils import fetch_messages_page

        page = fetch_messages_page(
            limit=limit,
            offset=0,
            expand_forwarded=False,
            transcribe_voice=False,
        )
        msgs = tuple(page.get("messages", [])) if isinstance(page, dict) else ()
        return MessagePageSnapshot(
            messages=msgs,
            has_more=bool(page.get("has_more", False)) if isinstance(page, dict) else False,
            next_offset=page.get("next_offset") if isinstance(page, dict) else None,
        )

    def click_attachment_card(self, clue: AttachmentClue) -> bool:
        _ = clue
        return False
