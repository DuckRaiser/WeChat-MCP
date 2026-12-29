from __future__ import annotations

from PIL import Image, ImageDraw
import pytest
import Quartz

from conftest import make_dark_wechat_window, make_snapshot, paint_text_box
import wechat_mcp.fetch_messages_by_chat_utils as fetch_mod
import wechat_mcp.wechat_accessibility as wx_ax
from wechat_mcp.wechat_errors import WeChatOperationError
from wechat_mcp.wechat_vision import OCRTextBox, Rect, detect_main_window_layout
from wechat_mcp.p0_guard import (
    ChatAllowlist,
    ChatRule,
    PinnedWhitelistRadar,
    ProductionWeChatRadarAdapter,
)


def _build_realistic_wechat_window(
    *, embedded_red_circle_on_row1: bool = False
) -> tuple[Image.Image, list[OCRTextBox]]:
    img = make_dark_wechat_window(960, 720, nav_x=60, sidebar_x=300, header_y=51, composer_y=580)
    draw = ImageDraw.Draw(img)

    # Row 0: Pinned row with elevated Dark Mode gutter bg (58, 58, 60) + protruding muted red dot!
    draw.rectangle((60, 52, 299, 118), fill=(58, 58, 60))
    draw.rectangle((72, 64, 112, 104), fill=(90, 125, 175))
    draw.ellipse((107, 60, 117, 70), fill=(250, 81, 81))

    # Row 1: Regular non-pinned row with standard bg (47, 47, 48).
    draw.rectangle((60, 119, 299, 184), fill=(47, 47, 48))
    draw.rectangle((72, 131, 112, 171), fill=(138, 138, 142))
    if embedded_red_circle_on_row1:
        # 8x8 red circle strictly inside the gray avatar's top-right quadrant!
        draw.ellipse((101, 134, 109, 142), fill=(250, 81, 81))

    # Row 2: Another regular row so lower-row majority cluster has size >= 2.
    draw.rectangle((60, 185, 299, 250), fill=(47, 47, 48))
    draw.rectangle((72, 197, 112, 237), fill=(100, 140, 110))

    boxes = [
        OCRTextBox("苏州铜盟&昆山顺天", Rect(122, 67, 116, 16), 0.99),
        OCRTextBox("14:20", Rect(254, 67, 36, 14), 0.99),
        OCRTextBox("最新报价已发", Rect(122, 92, 92, 14), 0.99),
        OCRTextBox("灰底红圆头像群", Rect(122, 134, 96, 16), 0.99),
        OCRTextBox("13:10", Rect(254, 134, 36, 14), 0.99),
        OCRTextBox("普通消息", Rect(122, 159, 64, 14), 0.99),
        OCRTextBox("普通干净群", Rect(122, 200, 84, 16), 0.99),
        OCRTextBox("12:00", Rect(254, 200, 36, 14), 0.99),
        OCRTextBox("好的收到", Rect(122, 225, 64, 14), 0.99),
    ]
    for box in boxes:
        paint_text_box(img, box.rect, (225, 225, 228))
    return img, boxes


def test_production_adapter_extracts_real_upstream_avatar_rects_and_rejects_embedded_red_circle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    P0-1 & P1-9 end-to-end real upstream contract test:
    Verifies `_RowAvatarGeometry(present, av_top, av_right)` populates non-None `avatar_rect`
    on every row, and an embedded 8x8 red circle inside a gray avatar is NOT clicked!
    """
    img, ocr_boxes = _build_realistic_wechat_window(embedded_red_circle_on_row1=True)
    snap = make_snapshot(img, bounds=Rect(100.0, 50.0, 960.0, 720.0), window_id=777)
    layout = detect_main_window_layout(snap.image_1x)

    clicks: list[tuple[float, float]] = []
    fetch_calls: list[dict] = []

    monkeypatch.setattr(wx_ax, "get_or_capture_main_window", lambda: (4321, snap, layout))
    monkeypatch.setattr(wx_ax, "invalidate_main_window_cache", lambda: None)
    monkeypatch.setattr(wx_ax, "ocr_region", lambda _sn, _rect, **_kw: list(ocr_boxes))
    monkeypatch.setattr(wx_ax, "click_screen_point", lambda x, y: clicks.append((x, y)))
    monkeypatch.setattr(wx_ax, "get_current_chat_name", lambda: "苏州铜盟&昆山顺天")
    monkeypatch.setattr(
        fetch_mod,
        "fetch_messages_page",
        lambda **kw: (
            fetch_calls.append(dict(kw))
            or {
                "messages": [{"sender": "OTHER", "time": "14:20", "text": "最新报价已发"}],
                "returned_count": 1,
                "offset": 0,
                "limit": kw["limit"],
                "has_more": False,
                "next_offset": None,
            }
        ),
    )

    adapter = ProductionWeChatRadarAdapter(click_settle_sec=0.0)
    frame = adapter.capture_sidebar_page(0)
    assert frame is not None
    assert frame.pinned_zone_detected is True
    assert len(frame.rows) == 3
    # P0-1 fix: every row has a REAL non-None avatar_rect from upstream present/av_top/av_right!
    for r in frame.rows:
        assert r.avatar_rect is not None
        assert 70.0 <= r.avatar_rect.x <= 75.0
        assert r.avatar_rect.width >= 35.0
    assert frame.rows[0].is_pinned is True
    assert frame.rows[1].is_pinned is False
    assert frame.rows[2].is_pinned is False
    assert frame.has_more_pages is False

    # End-to-end sweep: Row 0 clicked (protruding red dot), Row 1 (embedded red circle in gray avatar) NOT clicked!
    policy = ChatAllowlist(
        [ChatRule("苏州铜盟&昆山顺天"), ChatRule("灰底红圆头像群"), ChatRule("普通干净群")],
        mode="allowlist",
    )
    res = PinnedWhitelistRadar(policy, adapter).poll_unread_sweep(max_scroll_pages=1)
    assert res["ok"] is True
    assert res["clicked_chats"] == ["苏州铜盟&昆山顺天"]
    assert len(clicks) == 1
    assert fetch_calls == [
        {"limit": 50, "offset": 0, "expand_forwarded": False, "transcribe_voice": False}
    ]


def test_production_adapter_relocation_refuses_stale_click_on_missing_or_duplicate_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-2: If target row disappeared or appears twice on live re-capture, NEVER click stale coordinates!"""
    img, ocr_boxes = _build_realistic_wechat_window()
    snap = make_snapshot(img, bounds=Rect(0, 0, 960, 720), window_id=777)
    layout = detect_main_window_layout(snap.image_1x)
    clicks: list[tuple[float, float]] = []

    monkeypatch.setattr(wx_ax, "get_or_capture_main_window", lambda: (4321, snap, layout))
    monkeypatch.setattr(wx_ax, "invalidate_main_window_cache", lambda: None)
    monkeypatch.setattr(wx_ax, "click_screen_point", lambda x, y: clicks.append((x, y)))

    adapter = ProductionWeChatRadarAdapter(click_settle_sec=0.0)
    monkeypatch.setattr(wx_ax, "ocr_region", lambda _sn, _rect, **_kw: list(ocr_boxes))
    frame = adapter.capture_sidebar_page(0)
    assert frame is not None
    row0 = frame.rows[0]

    # Live re-capture returns empty -> disappeared -> 0 clicks!
    monkeypatch.setattr(wx_ax, "ocr_region", lambda _sn, _rect, **_kw: [])
    sel_miss = adapter.select_row_and_read_header(row0)
    assert sel_miss.click_succeeded is False
    assert clicks == []

    # Live re-capture returns TWO rows with the exact same truncated title -> ambiguous -> 0 clicks!
    dup_boxes = [
        OCRTextBox("苏州铜盟&昆山顺天", Rect(122, 67, 116, 16), 0.99),
        OCRTextBox("苏州铜盟&昆山顺天", Rect(122, 134, 116, 16), 0.99),
    ]
    monkeypatch.setattr(wx_ax, "ocr_region", lambda _sn, _rect, **_kw: list(dup_boxes))
    sel_dup = adapter.select_row_and_read_header(row0)
    assert sel_dup.click_succeeded is False
    assert clicks == []


def test_production_adapter_distinguishes_os_screen_locked_blank_frame_and_upstream_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = ChatAllowlist([ChatRule("群A")], mode="allowlist")
    adapter = ProductionWeChatRadarAdapter(click_settle_sec=0.0)
    monkeypatch.setattr(wx_ax, "invalidate_main_window_cache", lambda: None)

    # 1. Explicit OS screen lock -> status="screen_locked"
    monkeypatch.setattr(
        Quartz, "CGSessionCopyCurrentDictionary", lambda: {"CGSSessionScreenIsLocked": True}
    )
    r_os_lock = PinnedWhitelistRadar(policy, adapter).poll_unread_sweep()
    assert r_os_lock["status"] == "screen_locked"
    assert r_os_lock["ok"] is True

    # Reset OS lock -> unlocked
    monkeypatch.setattr(Quartz, "CGSessionCopyCurrentDictionary", lambda: {})

    # 2. Pure black image without OS lock -> distinct status="blank_or_unusable_frame", ok=False!
    black_img = Image.new("RGB", (960, 720), (0, 0, 0))
    from wechat_mcp.p0_guard import SidebarFrame

    class _BlackAdapter:
        supports_click_download = False

        def capture_sidebar_page(self, _p: int):
            return SidebarFrame(image=black_img, rows=())

        def scroll_sidebar_next_page(self, _p: int):
            return False

        def select_row_and_read_header(self, _r):
            raise AssertionError("must not click blank frame")

        def read_current_chat_messages(self, *, limit: int):
            raise AssertionError("must not read blank frame")

        def click_attachment_card(self, _c):
            return False

    r_blank = PinnedWhitelistRadar(policy, _BlackAdapter()).poll_unread_sweep()
    assert r_blank["ok"] is False
    assert r_blank["status"] == "blank_or_unusable_frame"

    # 3. Permission denied vs Window unavailable vs Adapter TypeError
    monkeypatch.setattr(
        wx_ax,
        "get_or_capture_main_window",
        lambda: (_ for _ in ()).throw(WeChatOperationError("window_sharing_disabled", "Denied")),
    )
    assert PinnedWhitelistRadar(policy, adapter).poll_unread_sweep()["error_code"] == "permission_denied"

    monkeypatch.setattr(
        wx_ax,
        "get_or_capture_main_window",
        lambda: (_ for _ in ()).throw(TypeError("unexpected signature bug")),
    )
    r_bug = PinnedWhitelistRadar(policy, adapter).poll_unread_sweep()
    assert r_bug["ok"] is False
    assert r_bug["error_code"] == "adapter_error"
