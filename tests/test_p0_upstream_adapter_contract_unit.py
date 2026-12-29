from __future__ import annotations

from PIL import Image, ImageDraw
import pytest

from conftest import make_dark_wechat_window, make_snapshot, paint_text_box
import wechat_mcp.fetch_messages_by_chat_utils as fetch_mod
import wechat_mcp.list_recent_chats_utils as lrc_mod
import wechat_mcp.wechat_accessibility as wx_ax
from wechat_mcp.wechat_errors import WeChatOperationError
from wechat_mcp.wechat_vision import OCRTextBox, Rect, detect_main_window_layout
from wechat_mcp.p0_guard import (
    ChatAllowlist,
    ChatRule,
    PinnedWhitelistRadar,
    ProductionWeChatRadarAdapter,
)


def _build_realistic_wechat_window_with_pinned_and_regular_rows() -> tuple[
    Image.Image, list[OCRTextBox]
]:
    img = make_dark_wechat_window(960, 720, nav_x=60, sidebar_x=300, header_y=51, composer_y=580)
    draw = ImageDraw.Draw(img)

    # Row 0 (y=56..120): Pinned row with elevated Dark Mode gutter bg (58, 58, 60) + red dot!
    draw.rectangle((60, 52, 299, 118), fill=(58, 58, 60))
    draw.rectangle((72, 64, 112, 104), fill=(90, 125, 175))
    draw.ellipse((107, 60, 117, 70), fill=(250, 81, 81))  # protruding muted red dot

    # Row 1 (y=120..184): Regular non-pinned row with standard bg (47, 47, 48), no red dot!
    draw.rectangle((60, 119, 299, 184), fill=(47, 47, 48))
    draw.rectangle((72, 131, 112, 171), fill=(100, 140, 110))

    boxes = [
        OCRTextBox("苏州铜盟&昆山顺天", Rect(122, 67, 116, 16), 0.99),
        OCRTextBox("14:20", Rect(254, 67, 36, 14), 0.99),
        OCRTextBox("最新报价已发", Rect(122, 92, 92, 14), 0.99),
        OCRTextBox("普通干净群", Rect(122, 134, 84, 16), 0.99),
        OCRTextBox("13:10", Rect(254, 134, 36, 14), 0.99),
        OCRTextBox("好的收到", Rect(122, 159, 64, 14), 0.99),
    ]
    for box in boxes:
        paint_text_box(img, box.rect, (225, 225, 228))
    return img, boxes


def test_production_adapter_matches_real_upstream_contracts_and_two_step_flow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    P0-1 / P0-2 / P1-1 / P1-2 real upstream contract test:
    Uses REAL `WindowSnapshot`, `MainWindowLayout`, `detect_main_window_layout`,
    `extract_sidebar_chat_rows`, `SidebarChatRow`, and `ScreenTarget`, mocking ONLY
    leaf OS/OCR/click calls.
    """
    img, ocr_boxes = _build_realistic_wechat_window_with_pinned_and_regular_rows()
    snap = make_snapshot(img, bounds=Rect(100.0, 50.0, 960.0, 720.0), window_id=777)
    layout = detect_main_window_layout(snap.image_1x)

    capture_calls: list[dict] = []
    clicks: list[tuple[float, float]] = []
    fetch_calls: list[dict] = []

    def fake_get_or_capture(**kwargs):
        # Must NEVER receive invalid `force_refresh` keyword!
        assert "force_refresh" not in kwargs
        capture_calls.append(dict(kwargs))
        return (4321, snap, layout)

    monkeypatch.setattr(wx_ax, "get_or_capture_main_window", fake_get_or_capture)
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
    assert adapter.supports_click_download is False

    frame = adapter.capture_sidebar_page(0)
    assert frame is not None
    assert frame.error_kind is None
    assert frame.pinned_zone_detected is True
    assert len(frame.rows) == 2
    assert frame.rows[0].raw_title == "苏州铜盟&昆山顺天"
    assert frame.rows[0].is_pinned is True
    assert frame.rows[1].raw_title == "普通干净群"
    assert frame.rows[1].is_pinned is False
    # Global logical screen coordinates from ScreenTarget.screen_x / screen_y (bounds origin 100,50 + local rect)!
    assert frame.rows[0].screen_click_point is not None
    sx, sy = frame.rows[0].screen_click_point
    assert 200.0 <= sx <= 380.0
    assert 100.0 <= sy <= 160.0

    # Full radar run using real ProductionWeChatRadarAdapter!
    policy = ChatAllowlist([ChatRule("苏州铜盟&昆山顺天"), ChatRule("普通干净群")], mode="allowlist")
    res = PinnedWhitelistRadar(policy, adapter).poll_unread_sweep(max_scroll_pages=1)
    assert res["ok"] is True
    assert res["status"] == "polled"
    assert res["clicked_chats"] == ["苏州铜盟&昆山顺天"]
    assert len(clicks) == 1
    assert fetch_calls == [
        {"limit": 50, "offset": 0, "expand_forwarded": False, "transcribe_voice": False}
    ]
    # Because only 2 rows exist above empty sidebar background, upstream bottom detector marks has_more_pages=False!
    assert frame.has_more_pages is False


def test_production_adapter_scroll_calibration_and_stationary_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img, ocr_boxes = _build_realistic_wechat_window_with_pinned_and_regular_rows()
    snap = make_snapshot(img, bounds=Rect(100.0, 50.0, 960.0, 720.0), window_id=777)
    layout = detect_main_window_layout(snap.image_1x)
    scroll_events: list[tuple[tuple[float, float], int]] = []

    monkeypatch.setattr(wx_ax, "get_or_capture_main_window", lambda: (4321, snap, layout))
    monkeypatch.setattr(wx_ax, "invalidate_main_window_cache", lambda: None)
    monkeypatch.setattr(wx_ax, "ocr_region", lambda _sn, _rect, **_kw: list(ocr_boxes))
    monkeypatch.setattr(wx_ax, "get_upward_scroll_sign", lambda _win, _sb: 1)
    monkeypatch.setattr(wx_ax, "post_scroll", lambda pt, units: scroll_events.append((pt, units)))
    monkeypatch.setattr("wechat_mcp.p0_guard.radar_adapter.time.sleep", lambda _s: None)

    adapter = ProductionWeChatRadarAdapter(scroll_step_units=40, click_settle_sec=0.0)
    adapter.capture_sidebar_page(0)
    moved = adapter.scroll_sidebar_next_page(0)
    # Identical frame signature after scroll -> detects stationary end cleanly and returns False!
    assert moved is False
    assert len(scroll_events) == 1
    assert scroll_events[0][1] == -40


def test_production_adapter_classifies_errors_distinctly_never_hiding_bugs_as_screen_locked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = ChatAllowlist([ChatRule("群A")], mode="allowlist")
    adapter = ProductionWeChatRadarAdapter(click_settle_sec=0.0)
    monkeypatch.setattr(wx_ax, "invalidate_main_window_cache", lambda: None)

    # 1. Permission denied -> ok=False, error_code="permission_denied"
    monkeypatch.setattr(
        wx_ax,
        "get_or_capture_main_window",
        lambda: (_ for _ in ()).throw(
            WeChatOperationError("window_sharing_disabled", "Sharing disabled")
        ),
    )
    r_perm = PinnedWhitelistRadar(policy, adapter).poll_unread_sweep()
    assert r_perm["ok"] is False
    assert r_perm["error_code"] == "permission_denied"
    assert r_perm["status"] == "permission_denied"

    # 2. Window minimized -> ok=False, error_code="window_unavailable"
    monkeypatch.setattr(
        wx_ax,
        "get_or_capture_main_window",
        lambda: (_ for _ in ()).throw(WeChatOperationError("window_minimized", "Minimized")),
    )
    r_win = PinnedWhitelistRadar(policy, adapter).poll_unread_sweep()
    assert r_win["ok"] is False
    assert r_win["error_code"] == "window_unavailable"

    # 3. Programming TypeError -> ok=False, error_code="adapter_error" (NEVER screen_locked!)
    monkeypatch.setattr(
        wx_ax,
        "get_or_capture_main_window",
        lambda: (_ for _ in ()).throw(TypeError("bad upstream arg")),
    )
    r_bug = PinnedWhitelistRadar(policy, adapter).poll_unread_sweep()
    assert r_bug["ok"] is False
    assert r_bug["error_code"] == "adapter_error"
    assert r_bug["status"] == "adapter_error"
