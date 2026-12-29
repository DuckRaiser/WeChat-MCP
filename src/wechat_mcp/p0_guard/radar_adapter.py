"""
[INPUT]: 依赖 Python 标准库 dataclasses、time、typing；依赖 Pillow Image；依赖 attachment_scanner.py 的 AttachmentClue；依赖 red_dot_detector.py 的 BoxRect
[OUTPUT]: 导出 SidebarRowObservation、SidebarFrame、OpenedChatSnapshot、SidebarSweepAdapter、ProductionWeChatRadarAdapter
[POS]: p0_guard 巡检雷达的可注入 GUI 边界协议与生产环境惰性适配层（绝不调用 Cmd+F 全局搜索）
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Protocol

from PIL import Image

from .attachment_scanner import AttachmentClue
from .red_dot_detector import BoxRect


@dataclass(frozen=True)
class SidebarRowObservation:
    """One visible session row on a captured sidebar page."""

    raw_title: str
    row_rect: BoxRect
    avatar_rect: BoxRect | None = None
    is_pinned: bool = False
    preview: str | None = None
    time_text: str | None = None
    row_uid: str | None = None
    screen_click_point: tuple[float, float] | None = None


@dataclass(frozen=True)
class SidebarFrame:
    """Captured sidebar page passed from adapter into the radar engine."""

    image: Image.Image | None
    rows: tuple[SidebarRowObservation, ...]
    sidebar_rect: BoxRect | None = None
    has_more_pages: bool = False
    window_unavailable_reason: str | None = None


@dataclass(frozen=True)
class OpenedChatSnapshot:
    """Result of clicking a sidebar row and reading its header + chronological messages."""

    full_header: str | None
    messages: tuple[dict[str, Any], ...]


class SidebarSweepAdapter(Protocol):
    """Injectable GUI boundary for multi-page sidebar scanning (never uses Cmd+F)."""

    def capture_sidebar_page(self, page_index: int) -> SidebarFrame | None: ...

    def scroll_sidebar_next_page(self, page_index: int) -> bool: ...

    def click_and_read_chat(
        self, row: SidebarRowObservation, *, limit: int
    ) -> OpenedChatSnapshot: ...

    def click_attachment_card(self, clue: AttachmentClue) -> bool: ...


class ProductionWeChatRadarAdapter:
    """
    Lazy production adapter delegating sidebar capture, routed click, and message
    reading to upstream WeChat-MCP primitives. Never calls `Cmd+F` global search.
    Upstream GUI symbols are imported lazily only at live invocation time.
    """

    def __init__(self, *, scroll_units: int = -180) -> None:
        self._scroll_units = int(scroll_units)
        self._last_layout: Any = None
        self._last_snapshot: Any = None

    def capture_sidebar_page(self, page_index: int) -> SidebarFrame | None:
        from ..list_recent_chats_utils import extract_sidebar_chat_rows
        from ..wechat_accessibility import get_or_capture_main_window
        from ..wechat_vision import detect_main_window_layout

        try:
            _, snapshot = get_or_capture_main_window(force_refresh=(page_index > 0))
        except Exception as exc:  # noqa: BLE001
            return SidebarFrame(image=None, rows=(), window_unavailable_reason=str(exc))

        if snapshot is None or snapshot.image_1x is None:
            return SidebarFrame(
                image=None, rows=(), window_unavailable_reason="window_capture_empty"
            )

        layout = detect_main_window_layout(snapshot.image_1x)
        self._last_layout = layout
        self._last_snapshot = snapshot
        sb = layout.sidebar_rect
        rows_raw = extract_sidebar_chat_rows(snapshot, layout)

        obs: list[SidebarRowObservation] = []
        for idx, row in enumerate(rows_raw):
            rect = row.title_rect
            row_rect = BoxRect(sb.x, max(sb.y, rect.y - 12.0), sb.width, 64.0)
            st = getattr(row, "screen_target", None)
            click_pt = (
                (float(st.x), float(st.y))
                if st is not None and hasattr(st, "x") and hasattr(st, "y")
                else None
            )
            obs.append(
                SidebarRowObservation(
                    raw_title=str(row.chat_name),
                    row_rect=row_rect,
                    is_pinned=False,
                    preview=getattr(row, "preview", None),
                    time_text=getattr(row, "time", None),
                    row_uid=f"p{page_index}_r{idx}_{row.chat_name}",
                    screen_click_point=click_pt,
                )
            )

        return SidebarFrame(
            image=snapshot.image_1x,
            rows=tuple(obs),
            sidebar_rect=BoxRect(sb.x, sb.y, sb.width, sb.height),
            has_more_pages=len(obs) > 0,
        )

    def scroll_sidebar_next_page(self, page_index: int) -> bool:
        _ = page_index
        if self._last_layout is None or self._last_snapshot is None:
            return False
        from ..wechat_accessibility import post_scroll

        sb = self._last_layout.sidebar_rect
        bounds = self._last_snapshot.bounds
        pt = (bounds.x + sb.x + sb.width * 0.5, bounds.y + sb.y + sb.height * 0.5)
        post_scroll(pt, self._scroll_units)
        return True

    def click_and_read_chat(
        self, row: SidebarRowObservation, *, limit: int
    ) -> OpenedChatSnapshot:
        from ..fetch_messages_by_chat_utils import fetch_messages_page
        from ..wechat_accessibility import click_screen_point, get_current_chat_name

        if row.screen_click_point is None:
            return OpenedChatSnapshot(full_header=None, messages=())
        click_screen_point(row.screen_click_point[0], row.screen_click_point[1])
        time.sleep(0.25)
        header = get_current_chat_name()
        page = fetch_messages_page(
            limit=limit,
            offset=0,
            expand_forwarded=False,
            transcribe_voice=False,
        )
        msgs = tuple(page.get("messages", [])) if isinstance(page, dict) else ()
        return OpenedChatSnapshot(full_header=header, messages=msgs)

    def click_attachment_card(self, clue: AttachmentClue) -> bool:
        _ = clue
        return False
