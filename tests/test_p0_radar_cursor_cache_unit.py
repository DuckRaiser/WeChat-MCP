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
    is_pinned: bool | None
    badge: str | None = None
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
        if spec.is_pinned is True:
            draw.rectangle((0, y0, w - 1, y0 + rh - 1), fill=pinned_bg)
        draw.line((12 * s, y0 + rh - 1, w - 12 * s, y0 + rh - 1), fill=(70, 70, 72))

        av_rect = BoxRect(14 * s, y0 + 12 * s, 44 * s, 44 * s)
        av_color = (238, 66, 66) if spec.red_avatar else (140, 140, 145)
        draw.rectangle(
            (int(av_rect.x), int(av_rect.y), int(av_rect.right), int(av_rect.bottom)),
            fill=av_color,
        )
        if spec.embedded_red_circle:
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
            assert detect_row_red_badge(img, rows[4].row_rect, rows[4].avatar_rect).has_unread is False

    assert is_screen_locked_or_black(Image.new("RGB", (320, 480), (0, 0, 0))) is True


def test_p0_2_four_zeros_on_denylist_header_denial_and_zero_write_on_conflict(
    tmp_path: Path,
) -> None:
    img, rows = _render_sidebar_page(
        [
            _SyntheticRowSpec("私入财务...", is_pinned=False, badge="number"),
            _SyntheticRowSpec("苏州铜盟&昆山...", is_pinned=False, badge="dot"),
            _SyntheticRowSpec("正常项目群", is_pinned=False, badge="dot"),
        ]
    )
    state_file = tmp_path / "deny_state.json"
    cache_file = tmp_path / "deny_cache.json"

    # Pre-seed title_cache with 苏州铜盟&昆山... -> 苏州铜盟&昆山顺天A群
    tc = TitleMappingCache(cache_file)
    tc.record("苏州铜盟&昆山...", "苏州铜盟&昆山顺天A群", canonical_name="苏州铜盟&昆山顺天A群")
    cache_bytes_before = cache_file.read_bytes()

    policy = ChatAllowlist(mode="denylist", excluded_rules=[ChatRule("私人财务敏感群")])
    adapter = _TwoStepFakeAdapter(
        pages=[SidebarFrame(image=img, rows=rows, has_more_pages=False)],
        header_map={
            "私入财务...": "私人财务敏感群",
            "苏州铜盟&昆山...": "苏州铜盟&昆山顺天B群",  # collides with cached A群!
            "正常项目群": "正常项目群",
        },
        messages_map={
            "私入财务...": MessagePageSnapshot(messages=({"sender": "OTHER", "text": "机密密码"},)),
            "苏州铜盟&昆山...": MessagePageSnapshot(messages=({"sender": "OTHER", "text": "碰撞消息"},)),
            "正常项目群": MessagePageSnapshot(messages=({"sender": "OTHER", "text": "正常业务进展"},)),
        },
    )

    res = PinnedWhitelistRadar(
        policy,
        adapter,
        state_file=state_file,
        title_cache_file=cache_file,
    ).poll_unread_sweep()

    # Denied & conflicted chats BOTH have 0 body reads!
    assert adapter.read_chats == ["正常项目群"]
    assert res["denied_after_header_count"] == 1
    assert res["ambiguous_skipped_count"] == 1
    assert "私人财务敏感群" not in json.dumps(res, ensure_ascii=False)

    # P0-2 conflict zero-write: conflicted B群 MUST NOT be written to title_cache!
    cache_after = json.loads(cache_file.read_text(encoding="utf-8"))
    assert "苏州铜盟&昆山顺天B群" not in json.dumps(cache_after, ensure_ascii=False)
    assert cache_after["mappings"]["苏州铜盟&昆山"]["full_header"] == "苏州铜盟&昆山顺天A群"
    assert cache_after["mappings"]["苏州铜盟&昆山"]["ambiguous"] is False
    assert "私人财务敏感群" not in json.dumps(cache_after, ensure_ascii=False)
    assert cache_bytes_before != cache_file.read_bytes()  # only 正常项目群 was learned


def test_p0_1_page2_capture_error_returns_ok_false_and_commits_nothing(tmp_path: Path) -> None:
    img0, rows0 = _render_sidebar_page(
        [_SyntheticRowSpec("苏州铜盟&昆山顺天", is_pinned=True, badge="number")]
    )
    state_file = tmp_path / "page2_err.json"
    policy = ChatAllowlist([ChatRule("苏州铜盟&昆山顺天")], mode="allowlist")
    adapter = _TwoStepFakeAdapter(
        pages=[
            SidebarFrame(image=img0, rows=rows0, has_more_pages=True, pinned_zone_detected=True),
            SidebarFrame(
                image=None,
                rows=(),
                error_kind="window_unavailable",
                window_unavailable_reason="window_minimized",
            ),
        ],
        header_map={"苏州铜盟&昆山顺天": "苏州铜盟&昆山顺天"},
        messages_map={"苏州铜盟&昆山顺天": MessagePageSnapshot(messages=({"sender": "OTHER", "text": "消息"},))},
    )

    res = PinnedWhitelistRadar(policy, adapter, state_file=state_file).poll_unread_sweep(
        max_scroll_pages=2
    )
    assert res["ok"] is False
    assert res["status"] == "partial_error"
    assert res["error_code"] == "window_unavailable"
    assert res["committed"] is False
    assert not state_file.exists()


def test_p1_6_periodic_repeat_window_and_p1_8_utf8_quarantine_and_per_key_merge(
    tmp_path: Path,
) -> None:
    # 1. P1-6: Two alternating distinct messages [A, B] repeating with has_more=True & no unique timestamps!
    sf = tmp_path / "periodic.json"
    store = MessageCursorStore(sf, max_window_size=10)
    batch = [
        {"sender": "OTHER", "text": "收到"},
        {"sender": "ME", "text": "好的"},
    ]
    d1 = store.diff_and_advance("群A", batch)
    assert d1.overlap_status == "initial"
    d2 = store.diff_and_advance("群A", batch, upstream_has_more=True)
    assert d2.overlap_status == "ambiguous_periodic_window"
    assert d2.possible_gap is True

    # 2. P1-8: Corrupt UTF-8 bytes quarantined once by content hash, and dry_run writes ZERO backups!
    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x80\x81")
    with pytest.raises(CorruptStateError) as e_dry:
        MessageCursorStore(bad_utf8, dry_run=True)
    assert e_dry.value.quarantine_path is None
    assert not list(tmp_path.glob("bad_utf8.json.corrupt.*"))

    with pytest.raises(CorruptStateError) as e1:
        MessageCursorStore(bad_utf8, dry_run=False)
    with pytest.raises(CorruptStateError) as e2:
        MessageCursorStore(bad_utf8, dry_run=False)
    backups = list(tmp_path.glob("bad_utf8.json.corrupt.*"))
    assert len(backups) == 1  # content-hash deduplicated!
    assert e1.value.quarantine_path == e2.value.quarantine_path == backups[0]

    # 3. P1-8: Concurrent two-writer TitleMappingCache preserves BOTH keys & monotone ambiguous!
    tc_path = tmp_path / "shared_tc.json"
    w1 = TitleMappingCache(tc_path)
    w2 = TitleMappingCache(tc_path)
    w1.record("群甲...", "群甲完整名", canonical_name="群甲完整名")
    w2.record("群乙...", "群乙完整名", canonical_name="群乙完整名")
    final_tc = TitleMappingCache(tc_path)
    assert final_tc.lookup("群甲...") is not None
    assert final_tc.lookup("群乙...") is not None

    # Monotone ambiguous: once flagged on disk, stale writer cannot clear ambiguous=True!
    w_stale = TitleMappingCache(tc_path)
    w_conflict = TitleMappingCache(tc_path)
    w_conflict.record("群甲...", "群甲另一个完整名")
    assert TitleMappingCache(tc_path).get_raw_entry("群甲...").ambiguous is True
    w_stale.record("群甲...", "群甲完整名", canonical_name="群甲完整名")
    assert TitleMappingCache(tc_path).get_raw_entry("群甲...").ambiguous is True


def test_p0_6_pinned_preset_obeys_max_chats_cap_and_p1_1_unknown_zone_no_false_early_stop() -> None:
    # P0-6: poll_pinned_whitelist strictly obeys max_chats_per_poll=1 even with 5 allowlisted chats!
    img, rows = _render_sidebar_page(
        [
            _SyntheticRowSpec("群1", is_pinned=True, badge="number"),
            _SyntheticRowSpec("群2", is_pinned=True, badge="number"),
        ]
    )
    pol = ChatAllowlist([ChatRule(f"群{i}") for i in range(1, 6)], mode="allowlist")
    ad = _TwoStepFakeAdapter(
        pages=[SidebarFrame(image=img, rows=rows, has_more_pages=False, pinned_zone_detected=True)],
        header_map={"群1": "群1", "群2": "群2"},
        messages_map={"群1": MessagePageSnapshot(messages=({"sender": "OTHER", "text": "m1"},))},
    )
    res = PinnedWhitelistRadar(pol, ad).poll_pinned_whitelist(max_chats_per_poll=1)
    assert res["truncated_by_chat_limit"] is True
    assert len(ad.selected_rows) == 1

    # P1-1: Unknown-zone clean rows (`is_pinned=None`) MUST NOT trigger non-pinned early stop!
    img_u, rows_u = _render_sidebar_page(
        [
            _SyntheticRowSpec("未知区干净1", is_pinned=None, badge=None),
            _SyntheticRowSpec("未知区干净2", is_pinned=None, badge=None),
            _SyntheticRowSpec("群1", is_pinned=None, badge="dot"),
        ]
    )
    pol_u = ChatAllowlist([ChatRule("未知区干净1"), ChatRule("未知区干净2"), ChatRule("群1")], mode="allowlist")
    ad_u = _TwoStepFakeAdapter(
        pages=[SidebarFrame(image=img_u, rows=rows_u, has_more_pages=False, pinned_zone_detected=False)],
        header_map={"群1": "群1"},
        messages_map={"群1": MessagePageSnapshot(messages=({"sender": "OTHER", "text": "hit"},))},
    )
    res_u = PinnedWhitelistRadar(pol_u, ad_u).poll_unread_sweep(stop_after_clean_rows=1)
    assert res_u["clicked_chats"] == ["群1"]
    assert res_u["early_stop_reason"] != "clean_rows_threshold"
