from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import random
import threading
import time
from typing import Any

from PIL import Image, ImageDraw
import pytest

from wechat_mcp.p0_guard import (
    BoxRect,
    ChatAllowlist,
    ChatRule,
    CorruptStateError,
    MessageCursorStore,
    MessagePageSnapshot,
    PinnedWhitelistRadar,
    SelectedChatHeader,
    SidebarFrame,
    SidebarRowObservation,
    TitleMappingCache,
    detect_row_red_badge,
    is_screen_locked_or_black,
)


@dataclass
class _SyntheticRowSpec:
    raw_title: str
    is_pinned: bool
    badge: str | None = None  # None | "number" | "dot"
    red_avatar: bool = False
    embedded_red_circle: bool = False
    preview: str = "preview"
    time_text: str = "14:20"


def _render_sidebar_page(
    specs: list[_SyntheticRowSpec],
    *,
    width: int = 320,
    row_height: int = 68,
    dark_mode: bool = True,
    scale: int = 1,
) -> tuple[Image.Image, tuple[SidebarRowObservation, ...]]:
    s = int(scale)
    w = width * s
    rh = row_height * s
    height = max(240 * s, (20 + len(specs) * row_height + 20) * s)
    bg = (45, 45, 46) if dark_mode else (245, 245, 246)
    pinned_bg = (56, 56, 58) if dark_mode else (235, 235, 237)
    img = Image.new("RGB", (w, height), bg)
    draw = ImageDraw.Draw(img)

    rows: list[SidebarRowObservation] = []
    for idx, spec in enumerate(specs):
        y0 = (12 + idx * row_height) * s
        row_rect = BoxRect(0, y0, w, rh)
        if spec.is_pinned:
            draw.rectangle((0, y0, w - 1, y0 + rh - 1), fill=pinned_bg)
        draw.line((12 * s, y0 + rh - 1, w - 12 * s, y0 + rh - 1), fill=(70, 70, 72))

        av_rect = BoxRect(14 * s, y0 + 12 * s, 44 * s, 44 * s)
        av_color = (238, 66, 66) if spec.red_avatar else (140, 140, 145)
        draw.rectangle(
            (int(av_rect.x), int(av_rect.y), int(av_rect.right), int(av_rect.bottom)),
            fill=av_color,
        )
        if spec.embedded_red_circle:
            # P1-9 regression: 8x8 red circle STRICTLY INSIDE gray avatar's top-right quadrant!
            draw.ellipse(
                (
                    int(av_rect.right - 11 * s),
                    int(av_rect.y + 3 * s),
                    int(av_rect.right - 3 * s),
                    int(av_rect.y + 11 * s),
                ),
                fill=(250, 81, 81),
            )

        draw.rectangle(
            (70 * s, y0 + 16 * s, 220 * s, y0 + 28 * s),
            fill=(225, 225, 228) if dark_mode else (32, 32, 34),
        )

        if spec.badge == "number":
            bx0, by0 = int(av_rect.right - 10 * s), int(av_rect.y - 6 * s)
            bx1, by1 = int(av_rect.right + 10 * s), int(av_rect.y + 12 * s)
            draw.ellipse((bx0, by0, bx1, by1), fill=(250, 81, 81))
            draw.rectangle((bx0 + 8 * s, by0 + 4 * s, bx0 + 11 * s, by1 - 4 * s), fill=(255, 255, 255))
            draw.rectangle((bx0 + 6 * s, by0 + 4 * s, bx0 + 11 * s, by0 + 6 * s), fill=(255, 255, 255))
        elif spec.badge == "dot":
            bx0, by0 = int(av_rect.right - 5 * s), int(av_rect.y - 4 * s)
            bx1, by1 = int(av_rect.right + 5 * s), int(av_rect.y + 6 * s)
            draw.ellipse((bx0, by0, bx1, by1), fill=(250, 81, 81))

        rows.append(
            SidebarRowObservation(
                raw_title=spec.raw_title,
                row_rect=row_rect,
                avatar_rect=av_rect,
                is_pinned=spec.is_pinned,
                preview=spec.preview,
                time_text=spec.time_text,
                screen_click_point=(120.0, (y0 + rh / 2.0) / s),
            )
        )

    return img, tuple(rows)


class _TwoStepFakeAdapter:
    def __init__(
        self,
        pages: list[SidebarFrame],
        header_map: dict[str, str | None],
        messages_map: dict[str, MessagePageSnapshot],
        *,
        on_read_error_for: str | None = None,
    ) -> None:
        self.pages = pages
        self.header_map = header_map
        self.messages_map = messages_map
        self.on_read_error_for = on_read_error_for
        self.captured_pages: list[int] = []
        self.scroll_calls: list[int] = []
        self.selected_rows: list[str] = []
        self.read_chats: list[str] = []
        self._current_selected: str | None = None

    @property
    def supports_click_download(self) -> bool:
        return False

    def capture_sidebar_page(self, page_index: int) -> SidebarFrame | None:
        self.captured_pages.append(page_index)
        return self.pages[page_index] if page_index < len(self.pages) else None

    def scroll_sidebar_next_page(self, page_index: int) -> bool:
        self.scroll_calls.append(page_index)
        return (page_index + 1) < len(self.pages)

    def select_row_and_read_header(self, row: SidebarRowObservation) -> SelectedChatHeader:
        self.selected_rows.append(row.raw_title)
        self._current_selected = row.raw_title
        return SelectedChatHeader(full_header=self.header_map.get(row.raw_title, row.raw_title))

    def read_current_chat_messages(self, *, limit: int) -> MessagePageSnapshot:
        _ = limit
        assert self._current_selected is not None
        self.read_chats.append(self._current_selected)
        if self.on_read_error_for == self._current_selected:
            raise RuntimeError("simulated crash during message read")
        return self.messages_map.get(self._current_selected, MessagePageSnapshot(messages=()))

    def click_attachment_card(self, clue: Any) -> bool:
        _ = clue
        return False


def test_red_badge_detector_light_dark_2x_and_rejects_embedded_red_circle_in_gray_avatar() -> None:
    for dark in (True, False):
        for scale in (1, 2):
            img, rows = _render_sidebar_page(
                [
                    _SyntheticRowSpec("数字角标群", is_pinned=True, badge="number"),
                    _SyntheticRowSpec("免打扰红点群", is_pinned=True, badge="dot"),
                    _SyntheticRowSpec("干净群", is_pinned=False, badge=None),
                    _SyntheticRowSpec("纯红头像群", is_pinned=False, badge=None, red_avatar=True),
                    _SyntheticRowSpec("灰底内嵌红圆头像群", is_pinned=False, badge=None, embedded_red_circle=True),
                ],
                dark_mode=dark,
                scale=scale,
            )
            assert is_screen_locked_or_black(img) is False
            assert detect_row_red_badge(img, rows[0].row_rect, rows[0].avatar_rect).badge_type == "number"
            assert detect_row_red_badge(img, rows[1].row_rect, rows[1].avatar_rect).badge_type == "dot"
            assert detect_row_red_badge(img, rows[2].row_rect, rows[2].avatar_rect).has_unread is False
            assert detect_row_red_badge(img, rows[3].row_rect, rows[3].avatar_rect).has_unread is False
            # P1-9: 8x8 red circle strictly inside gray avatar MUST NOT false-positive!
            assert detect_row_red_badge(img, rows[4].row_rect, rows[4].avatar_rect).has_unread is False

    assert is_screen_locked_or_black(Image.new("RGB", (320, 480), (0, 0, 0))) is True


def test_p0_2_four_zeros_on_denylist_header_denial_no_body_no_cache_no_cursor_no_echo(
    tmp_path: Path,
) -> None:
    img, rows = _render_sidebar_page(
        [
            _SyntheticRowSpec("私入财务...", is_pinned=False, badge="number"),
            _SyntheticRowSpec("正常项目群", is_pinned=False, badge="dot"),
        ]
    )
    state_file = tmp_path / "deny_state.json"
    policy = ChatAllowlist(mode="denylist", excluded_rules=[ChatRule("私人财务敏感群")])
    adapter = _TwoStepFakeAdapter(
        pages=[SidebarFrame(image=img, rows=rows, has_more_pages=False)],
        header_map={
            "私入财务...": "私人财务敏感群",
            "正常项目群": "正常项目群",
        },
        messages_map={
            "私入财务...": MessagePageSnapshot(
                messages=({"sender": "OTHER", "time": "15:00", "text": "机密密码"},)
            ),
            "正常项目群": MessagePageSnapshot(
                messages=({"sender": "OTHER", "time": "15:01", "text": "正常业务进展"},)
            ),
        },
    )

    res = PinnedWhitelistRadar(
        policy, adapter, cursor_store=MessageCursorStore(state_file)
    ).poll_unread_sweep()

    # FOUR ZEROS verified:
    # 1. Zero message body reads for denied chat!
    assert "私入财务..." not in adapter.read_chats
    assert adapter.read_chats == ["正常项目群"]
    # 2. Zero sensitive chat names echoed in response JSON!
    dumped_res = json.dumps(res, ensure_ascii=False)
    assert "私人财务敏感群" not in dumped_res
    assert "机密密码" not in dumped_res
    assert res["denied_after_header_count"] == 1
    assert res["clicked_chats"] == ["正常项目群"]
    # 3 & 4. Zero title_cache writes and zero cursor writes for denied chat!
    persisted = json.loads(state_file.read_text(encoding="utf-8"))
    dumped_state = json.dumps(persisted, ensure_ascii=False)
    assert "私人财务敏感群" not in dumped_state
    assert "私入财务" not in dumped_state
    assert "正常项目群" in persisted["chats"]


def test_p0_3_header_veto_blocks_missing_mismatched_and_ambiguous_headers(tmp_path: Path) -> None:
    img, rows = _render_sidebar_page(
        [
            _SyntheticRowSpec("苏州铜盟&昆山...", is_pinned=False, badge="number"),
            _SyntheticRowSpec("佰润--顺天...", is_pinned=False, badge="dot"),
        ]
    )
    state_file = tmp_path / "hdr_veto.json"
    cache_file = tmp_path / "hdr_cache.json"
    # Pre-seed cache with a cached mapping for "苏州铜盟&昆山..." -> "苏州铜盟&昆山顺天A群"
    tc = TitleMappingCache(cache_file)
    tc.record("苏州铜盟&昆山...", "苏州铜盟&昆山顺天A群", canonical_name="苏州铜盟&昆山顺天A群")

    policy = ChatAllowlist(
        [
            ChatRule("苏州铜盟&昆山顺天A群", prefix_matches=("苏州铜盟&昆山",)),
            ChatRule("苏州铜盟&昆山顺天B群"),
            ChatRule("佰润--顺天沟通群", prefix_matches=("佰润--顺天",)),
        ],
        mode="allowlist",
    )
    # Row 1 opens colliding distinct full header B群 -> conflict/ambiguous -> skipped!
    # Row 2 fails Header OCR (None) -> MUST NOT fall back to sidebar/cache -> denied!
    adapter = _TwoStepFakeAdapter(
        pages=[SidebarFrame(image=img, rows=rows, has_more_pages=False)],
        header_map={
            "苏州铜盟&昆山...": "苏州铜盟&昆山顺天B群",
            "佰润--顺天...": None,
        },
        messages_map={
            "苏州铜盟&昆山...": MessagePageSnapshot(messages=({"sender": "OTHER", "text": "B群消息"},)),
            "佰润--顺天...": MessagePageSnapshot(messages=({"sender": "OTHER", "text": "未知消息"},)),
        },
    )
    res = PinnedWhitelistRadar(
        policy,
        adapter,
        cursor_store=MessageCursorStore(state_file),
        title_cache=TitleMappingCache(cache_file),
    ).poll_unread_sweep()
    assert adapter.read_chats == []
    assert res["clicked_chats"] == []
    assert res["ambiguous_skipped_count"] == 1
    assert res["denied_after_header_count"] == 1


def test_multipage_sweep_ordered_overlap_early_stop_deferred_commit_and_pinned_zone(
    tmp_path: Path,
) -> None:
    img0, rows0 = _render_sidebar_page(
        [
            _SyntheticRowSpec("置顶干净1", is_pinned=True, badge=None),
            _SyntheticRowSpec("置顶干净2", is_pinned=True, badge=None),
            _SyntheticRowSpec("置顶干净3", is_pinned=True, badge=None),
            _SyntheticRowSpec("苏州铜盟&昆山顺天", is_pinned=True, badge="number"),
            _SyntheticRowSpec("佰润—顺天沟通群", is_pinned=False, badge="dot", time_text="14:18"),
        ]
    )
    # Page 1 starts with overlapping "佰润—顺天沟通群" (must NOT double-click!), then 1 unread + 3 clean -> early stop!
    img1, rows1 = _render_sidebar_page(
        [
            _SyntheticRowSpec("佰润—顺天沟通群", is_pinned=False, badge="dot", time_text="14:18", preview="changed preview"),
            _SyntheticRowSpec("伊顿项目群", is_pinned=False, badge="number", time_text="14:15"),
            _SyntheticRowSpec("死群1", is_pinned=False, badge=None),
            _SyntheticRowSpec("死群2", is_pinned=False, badge=None),
            _SyntheticRowSpec("死群3", is_pinned=False, badge=None),
        ]
    )
    img2, rows2 = _render_sidebar_page([_SyntheticRowSpec("第三屏", is_pinned=False, badge="number")])

    policy = ChatAllowlist(
        [
            ChatRule("置顶干净1"),
            ChatRule("置顶干净2"),
            ChatRule("置顶干净3"),
            ChatRule("苏州铜盟&昆山顺天"),
            ChatRule("佰润--顺天沟通群"),
            ChatRule("伊顿项目群"),
        ],
        mode="allowlist",
    )
    state_file = tmp_path / "sweep_state.json"
    adapter = _TwoStepFakeAdapter(
        pages=[
            SidebarFrame(image=img0, rows=rows0, has_more_pages=True, pinned_zone_detected=True),
            SidebarFrame(image=img1, rows=rows1, has_more_pages=True, pinned_zone_detected=True),
            SidebarFrame(image=img2, rows=rows2, has_more_pages=False, pinned_zone_detected=True),
        ],
        header_map={
            "苏州铜盟&昆山顺天": "苏州铜盟&昆山顺天",
            "佰润—顺天沟通群": "佰润--顺天沟通群",
            "伊顿项目群": "伊顿项目群",
        },
        messages_map={
            "苏州铜盟&昆山顺天": MessagePageSnapshot(
                messages=({"sender": "OTHER", "time": "14:20", "text": "铜价"},), has_more=True, next_offset=1
            ),
            "佰润—顺天沟通群": MessagePageSnapshot(
                messages=({"sender": "OTHER", "time": "14:18", "text": "图纸"},)
            ),
            "伊顿项目群": MessagePageSnapshot(
                messages=({"sender": "OTHER", "time": "14:15", "text": "排产"},)
            ),
        },
    )

    sleeps: list[float] = []
    res = PinnedWhitelistRadar(
        policy,
        adapter,
        cursor_store=MessageCursorStore(state_file),
        min_action_delay_sec=0.05,
        max_action_delay_sec=0.1,
        sleep_fn=sleeps.append,
        rng=random.Random(7),
    ).poll_unread_sweep(max_scroll_pages=3, stop_after_clean_rows=3, max_chats_per_poll=10)

    assert res["status"] == "polled"
    assert res["pages_scanned"] == 2
    assert res["scroll_count"] == 1
    assert res["early_stop_reason"] == "clean_rows_threshold"
    assert 2 not in adapter.captured_pages
    assert adapter.selected_rows == ["苏州铜盟&昆山顺天", "佰润—顺天沟通群", "伊顿项目群"]
    assert res["chats"]["苏州铜盟&昆山顺天"]["has_more"] is True
    assert res["chats"]["苏州铜盟&昆山顺天"]["possible_gap"] is True

    # P1-5: Deferred commit — crash on 2nd chat leaves state file UNCHANGED (zero partial commit)!
    crash_state = tmp_path / "crash_state.json"
    crash_adapter = _TwoStepFakeAdapter(
        pages=[SidebarFrame(image=img0, rows=rows0, has_more_pages=False, pinned_zone_detected=True)],
        header_map=adapter.header_map,
        messages_map=adapter.messages_map,
        on_read_error_for="佰润—顺天沟通群",
    )
    with pytest.raises(RuntimeError, match="simulated crash"):
        PinnedWhitelistRadar(
            policy, crash_adapter, cursor_store=MessageCursorStore(crash_state)
        ).poll_unread_sweep()
    assert not crash_state.exists()

    # P1-1: Unrecognized pinned zone in poll_pinned_whitelist reports explicit status!
    unrec_adapter = _TwoStepFakeAdapter(
        pages=[SidebarFrame(image=img0, rows=rows0, has_more_pages=False, pinned_zone_detected=False)],
        header_map={},
        messages_map={},
    )
    r_unrec = PinnedWhitelistRadar(policy, unrec_adapter).poll_pinned_whitelist()
    assert r_unrec["status"] == "pinned_zone_unrecognized"


def test_cursor_gap_reporting_corrupt_state_quarantine_and_gui_lock_serialization(
    tmp_path: Path,
) -> None:
    # 1. P1-6 Gap & identical-window ambiguity reporting
    sf = tmp_path / "gap_state.json"
    store = MessageCursorStore(sf, max_window_size=5)
    d1 = store.diff_and_advance(
        "群A",
        [
            {"sender": "OTHER", "time": "10:00", "text": "收到"},
            {"sender": "OTHER", "text": "收到"},
        ],
    )
    assert d1.overlap_status == "initial"
    assert d1.possible_gap is False

    # Same 2x "收到" window with has_more=True flags ambiguous_identical_window!
    d2 = store.diff_and_advance(
        "群A",
        [
            {"sender": "OTHER", "time": "10:00", "text": "收到"},
            {"sender": "OTHER", "text": "收到"},
        ],
        upstream_has_more=True,
    )
    assert d2.overlap_status == "ambiguous_identical_window"
    assert d2.possible_gap is True

    # Complete jump with zero overlap flags no_overlap_gap!
    d3 = store.diff_and_advance(
        "群A",
        [{"sender": "OTHER", "time": "11:30", "text": "全新消息"}],
    )
    assert d3.overlap_status == "no_overlap_gap"
    assert d3.possible_gap is True

    # 2. P1-8 Corrupt state file quarantine (never silently wiped!)
    corrupt_path = tmp_path / "corrupt_state.json"
    corrupt_path.write_text("{broken-json", encoding="utf-8")
    with pytest.raises(CorruptStateError) as exc_info:
        MessageCursorStore(corrupt_path)
    assert exc_info.value.quarantine_path is not None
    assert exc_info.value.quarantine_path.exists()

    # 3. P0-8 GUI lock serialization + cancellation
    lock = threading.Lock()
    in_flight = {"cur": 0, "max": 0}

    @contextmanager
    def tracked_lock():
        with lock:
            in_flight["cur"] += 1
            in_flight["max"] = max(in_flight["max"], in_flight["cur"])
            time.sleep(0.03)
            try:
                yield
            finally:
                in_flight["cur"] -= 1

    img, rows = _render_sidebar_page([_SyntheticRowSpec("群A", is_pinned=True, badge="dot")])
    pol = ChatAllowlist([ChatRule("群A")], mode="allowlist")

    def worker():
        ad = _TwoStepFakeAdapter(
            pages=[SidebarFrame(image=img, rows=rows, has_more_pages=False, pinned_zone_detected=True)],
            header_map={"群A": "群A"},
            messages_map={"群A": MessagePageSnapshot(messages=({"sender": "OTHER", "text": "hi"},))},
        )
        PinnedWhitelistRadar(pol, ad, gui_lock_factory=tracked_lock).poll_unread_sweep()

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert in_flight["max"] == 1

    # Cancellation raises cleanly before clicking!
    class _Cancelled(BaseException):
        pass

    ad_cancel = _TwoStepFakeAdapter(
        pages=[SidebarFrame(image=img, rows=rows, has_more_pages=False, pinned_zone_detected=True)],
        header_map={"群A": "群A"},
        messages_map={},
    )
    with pytest.raises(_Cancelled):
        PinnedWhitelistRadar(
            pol, ad_cancel, check_cancelled_fn=lambda: (_ for _ in ()).throw(_Cancelled())
        ).poll_unread_sweep()
    assert ad_cancel.selected_rows == []
