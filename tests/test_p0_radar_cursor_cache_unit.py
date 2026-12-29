from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any

from PIL import Image, ImageDraw
import pytest

from wechat_mcp.p0_guard import (
    BoxRect,
    ChatAllowlist,
    ChatRule,
    MessageCursorStore,
    OpenedChatSnapshot,
    PinnedWhitelistRadar,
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
    preview: str = "preview"
    time_text: str = "14:20"


def _render_sidebar_page(
    specs: list[_SyntheticRowSpec],
    *,
    width: int = 320,
    row_height: int = 68,
    dark_mode: bool = True,
) -> tuple[Image.Image, tuple[SidebarRowObservation, ...]]:
    height = max(240, 20 + len(specs) * row_height + 20)
    bg = (45, 45, 46) if dark_mode else (245, 245, 246)
    pinned_bg = (56, 56, 58) if dark_mode else (235, 235, 237)
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    rows: list[SidebarRowObservation] = []
    for idx, spec in enumerate(specs):
        y0 = 12 + idx * row_height
        row_rect = BoxRect(0, y0, width, row_height)
        if spec.is_pinned:
            draw.rectangle((0, y0, width - 1, y0 + row_height - 1), fill=pinned_bg)
        # Subtle divider line
        draw.line((12, y0 + row_height - 1, width - 12, y0 + row_height - 1), fill=(70, 70, 72))

        av_rect = BoxRect(14, y0 + 12, 44, 44)
        av_color = (238, 66, 66) if spec.red_avatar else (88, 128, 178)
        draw.rectangle(
            (int(av_rect.x), int(av_rect.y), int(av_rect.right), int(av_rect.bottom)),
            fill=av_color,
        )

        # Simulated title bar strokes so frame has normal UI contrast
        draw.rectangle((70, y0 + 16, 220, y0 + 28), fill=(225, 225, 228) if dark_mode else (32, 32, 34))

        if spec.badge == "number":
            # Red numeric badge at avatar top-right corner with enclosed white digit stroke
            bx0, by0, bx1, by1 = int(av_rect.right - 10), int(av_rect.y - 6), int(av_rect.right + 10), int(av_rect.y + 12)
            draw.ellipse((bx0, by0, bx1, by1), fill=(250, 81, 81))
            draw.rectangle((bx0 + 8, by0 + 4, bx0 + 11, by1 - 4), fill=(255, 255, 255))
            draw.rectangle((bx0 + 6, by0 + 4, bx0 + 11, by0 + 6), fill=(255, 255, 255))
        elif spec.badge == "dot":
            # Muted small red dot at avatar top-right corner (no white interior)
            bx0, by0, bx1, by1 = int(av_rect.right - 5), int(av_rect.y - 4), int(av_rect.right + 5), int(av_rect.y + 6)
            draw.ellipse((bx0, by0, bx1, by1), fill=(250, 81, 81))

        rows.append(
            SidebarRowObservation(
                raw_title=spec.raw_title,
                row_rect=row_rect,
                avatar_rect=av_rect,
                is_pinned=spec.is_pinned,
                preview=spec.preview,
                time_text=spec.time_text,
                screen_click_point=(120.0, y0 + row_height / 2.0),
            )
        )

    return img, tuple(rows)


class _FakeSweepAdapter:
    def __init__(
        self,
        pages: list[SidebarFrame],
        chat_data: dict[str, OpenedChatSnapshot],
    ) -> None:
        self.pages = pages
        self.chat_data = chat_data
        self.captured_pages: list[int] = []
        self.scroll_calls: list[int] = []
        self.clicked_rows: list[str] = []
        self.cmd_f_calls: int = 0

    def capture_sidebar_page(self, page_index: int) -> SidebarFrame | None:
        self.captured_pages.append(page_index)
        if page_index < len(self.pages):
            return self.pages[page_index]
        return None

    def scroll_sidebar_next_page(self, page_index: int) -> bool:
        self.scroll_calls.append(page_index)
        return (page_index + 1) < len(self.pages)

    def click_and_read_chat(
        self, row: SidebarRowObservation, *, limit: int
    ) -> OpenedChatSnapshot:
        _ = limit
        self.clicked_rows.append(row.raw_title)
        return self.chat_data.get(
            row.raw_title,
            OpenedChatSnapshot(full_header=row.raw_title, messages=()),
        )

    def click_attachment_card(self, clue: Any) -> bool:
        _ = clue
        return False


def test_red_badge_detector_distinguishes_number_dot_red_avatar_and_lock_screen() -> None:
    img, rows = _render_sidebar_page(
        [
            _SyntheticRowSpec("数字角标群", is_pinned=True, badge="number"),
            _SyntheticRowSpec("免打扰红点群", is_pinned=True, badge="dot"),
            _SyntheticRowSpec("无红点干净群", is_pinned=False, badge=None),
            _SyntheticRowSpec("纯红头像噪声群", is_pinned=False, badge=None, red_avatar=True),
        ]
    )
    assert is_screen_locked_or_black(img) is False
    assert is_screen_locked_or_black(Image.new("RGB", (320, 480), (0, 0, 0))) is True
    assert is_screen_locked_or_black(Image.new("RGB", (320, 480), (20, 20, 20))) is True

    d_num = detect_row_red_badge(img, rows[0].row_rect, rows[0].avatar_rect)
    assert d_num.has_unread is True
    assert d_num.badge_type == "number"

    d_dot = detect_row_red_badge(img, rows[1].row_rect, rows[1].avatar_rect)
    assert d_dot.has_unread is True
    assert d_dot.badge_type == "dot"

    d_clean = detect_row_red_badge(img, rows[2].row_rect, rows[2].avatar_rect)
    assert d_clean.has_unread is False

    d_red_av = detect_row_red_badge(img, rows[3].row_rect, rows[3].avatar_rect)
    assert d_red_av.has_unread is False


def test_cursor_store_dedup_repeated_short_msgs_dry_run_and_window_pruning(
    tmp_path: Path,
) -> None:
    state_file = tmp_path / "radar_state.json"
    store = MessageCursorStore(state_file, max_window_size=5)

    batch1 = [
        {"sender": "OTHER", "sender_name": "张三", "time": "14:20", "text": "收到"},
        {"sender": "OTHER", "sender_name": "张三", "text": "收到"},  # same minute identical short msg!
        {"sender": "OTHER", "sender_name": "李四", "text": "报价单已发"},
    ]
    # Dry-run computes diff without creating or mutating state file!
    dry = store.diff_and_advance("苏州铜盟&昆山顺天", batch1, dry_run=True)
    assert len(dry.new_messages) == 3
    assert not state_file.exists()

    # Real advance persists atomically.
    r1 = store.diff_and_advance("苏州铜盟&昆山顺天", batch1, dry_run=False)
    assert len(r1.new_messages) == 3
    assert state_file.exists()
    assert not list(tmp_path.glob("*.tmp"))

    # Re-reading exact same batch emits 0 new messages.
    reloaded = MessageCursorStore(state_file, max_window_size=5)
    r2 = reloaded.diff_and_advance("苏州铜盟&昆山顺天", batch1)
    assert r2.new_messages == []
    assert r2.overlap_aligned_count == 3

    # Overlapping sliding window with a 3rd identical "收到" in the same minute!
    batch2 = [
        {"sender": "OTHER", "sender_name": "张三", "time": "14:20", "text": "收到"},
        {"sender": "OTHER", "sender_name": "李四", "text": "报价单已发"},
        {"sender": "OTHER", "sender_name": "张三", "text": "收到"},
        {"sender": "OTHER", "sender_name": "王五", "text": "确认排产"},
    ]
    r3 = reloaded.diff_and_advance("苏州铜盟&昆山顺天", batch2)
    assert [m["text"] for m in r3.new_messages] == ["收到", "确认排产"]
    assert r3.overlap_aligned_count == 2

    # Window size strictly bounded to max_window_size=5.
    many = [{"sender": "OTHER", "time": f"14:{21+i}", "text": f"msg-{i}"} for i in range(8)]
    r4 = reloaded.diff_and_advance("苏州铜盟&昆山顺天", many)
    assert len(r4.new_messages) == 8
    assert r4.window_size == 5
    assert len(reloaded.get_chat_window("苏州铜盟&昆山顺天")) == 5


def test_title_mapping_cache_learning_persistence_and_conflict_protection(
    tmp_path: Path,
) -> None:
    cache_path = tmp_path / "title_cache.json"
    cache = TitleMappingCache(cache_path)

    ev1 = cache.record("铜盟-伊顿1.5MW铝排...", "铜盟-伊顿1.5MW铝排项目沟通群", canonical_name="铜盟-伊顿1.5MW铝排项目沟通群")
    assert ev1["status"] == "learned"
    assert cache_path.exists()

    # Reload from disk and resolve truncated title accurately.
    cache2 = TitleMappingCache(cache_path)
    hit = cache2.lookup("铜盟—伊顿1.5MW铝排…")
    assert hit is not None
    assert hit.full_header == "铜盟-伊顿1.5MW铝排项目沟通群"

    # Unrelated accidental misclick header is rejected.
    ev_bad = cache2.record("铜盟-伊顿1.5MW铝排...", "完全无关的群聊名称")
    assert ev_bad["status"] == "rejected_mismatch"

    # Colliding distinct full header under the same truncated prefix marks ambiguous without blind overwrite.
    ev_conflict = cache2.record("铜盟-伊顿1.5MW铝排...", "铜盟-伊顿1.5MW铝排二期报价群")
    assert ev_conflict["status"] == "conflict_ambiguous"
    assert cache2.lookup("铜盟-伊顿1.5MW铝排...") is None
    raw_entry = cache2.get_raw_entry("铜盟-伊顿1.5MW铝排...")
    assert raw_entry is not None
    assert raw_entry.ambiguous is True
    assert raw_entry.full_header == "铜盟-伊顿1.5MW铝排项目沟通群"


def test_top_active_unread_sweep_multipage_early_stop_overlap_dedup_and_caps(
    tmp_path: Path,
) -> None:
    # Page 0: 3 clean pinned rows (must NOT trigger non-pinned early stop!),
    # 1 pinned unread (whitelisted), 1 pinned unread (out-of-scope -> 0 click),
    # 1 non-pinned active unread (muted red dot).
    img0, rows0 = _render_sidebar_page(
        [
            _SyntheticRowSpec("置顶干净群1", is_pinned=True, badge=None),
            _SyntheticRowSpec("置顶干净群2", is_pinned=True, badge=None),
            _SyntheticRowSpec("置顶干净群3", is_pinned=True, badge=None),
            _SyntheticRowSpec("苏州铜盟&昆山顺天...", is_pinned=True, badge="number"),
            _SyntheticRowSpec("非白名单置顶群", is_pinned=True, badge="number"),
            _SyntheticRowSpec("佰润—顺天沟通群", is_pinned=False, badge="dot", preview="新图纸"),
        ]
    )
    # Page 1: overlapping row ("佰润—顺天沟通群" must NOT be clicked twice!),
    # 1 new active non-pinned unread, then 3 consecutive clean non-pinned rows -> triggers early stop!
    img1, rows1 = _render_sidebar_page(
        [
            _SyntheticRowSpec("佰润—顺天沟通群", is_pinned=False, badge="dot", preview="新图纸"),
            _SyntheticRowSpec("铜盟-伊顿1.5MW铝排...", is_pinned=False, badge="number", preview="请确认"),
            _SyntheticRowSpec("沉底死群A", is_pinned=False, badge=None),
            _SyntheticRowSpec("沉底死群B", is_pinned=False, badge=None),
            _SyntheticRowSpec("沉底死群C", is_pinned=False, badge=None),
        ]
    )
    # Page 2: should NEVER be scanned or scrolled to!
    img2, rows2 = _render_sidebar_page(
        [
            _SyntheticRowSpec("不应触及的第三屏群", is_pinned=False, badge="number"),
        ]
    )

    adapter = _FakeSweepAdapter(
        pages=[
            SidebarFrame(image=img0, rows=rows0, has_more_pages=True),
            SidebarFrame(image=img1, rows=rows1, has_more_pages=True),
            SidebarFrame(image=img2, rows=rows2, has_more_pages=False),
        ],
        chat_data={
            "苏州铜盟&昆山顺天...": OpenedChatSnapshot(
                full_header="苏州铜盟&昆山顺天",
                messages=({"sender": "OTHER", "time": "14:20", "text": "铜价更新"},),
            ),
            "佰润—顺天沟通群": OpenedChatSnapshot(
                full_header="佰润--顺天沟通群",
                messages=({"sender": "OTHER", "time": "14:21", "text": "图纸已发"},),
            ),
            "铜盟-伊顿1.5MW铝排...": OpenedChatSnapshot(
                full_header="铜盟-伊顿1.5MW铝排项目群",
                messages=({"sender": "OTHER", "time": "14:22", "text": "明天打样"},),
            ),
        },
    )
    policy = ChatAllowlist(
        [
            ChatRule("置顶干净群1"),
            ChatRule("置顶干净群2"),
            ChatRule("置顶干净群3"),
            ChatRule("苏州铜盟&昆山顺天"),
            ChatRule("佰润--顺天沟通群"),
            ChatRule("铜盟-伊顿1.5MW铝排项目群", prefix_matches=("铜盟-伊顿1.5MW铝排",)),
        ],
        mode="allowlist",
    )
    state_file = tmp_path / "sweep_state.json"
    sleeps: list[float] = []
    radar = PinnedWhitelistRadar(
        policy,
        adapter,
        cursor_store=MessageCursorStore(state_file),
        min_action_delay_sec=0.1,
        max_action_delay_sec=0.2,
        sleep_fn=sleeps.append,
        rng=random.Random(42),
    )

    res = radar.poll_unread_sweep(max_scroll_pages=3, stop_after_clean_rows=3, max_chats_per_poll=10)
    assert res["ok"] is True
    assert res["status"] == "polled"
    assert res["pages_scanned"] == 2
    assert res["scroll_count"] == 1
    assert res["early_stop_reason"] == "clean_rows_threshold"
    assert 2 not in adapter.captured_pages  # Page 2 never touched!
    # Overlap row clicked only once; non-whitelisted unread row NEVER clicked; clean pinned rows NEVER clicked.
    assert adapter.clicked_rows == [
        "苏州铜盟&昆山顺天...",
        "佰润—顺天沟通群",
        "铜盟-伊顿1.5MW铝排...",
    ]
    assert res["clicked_chats"] == [
        "苏州铜盟&昆山顺天",
        "佰润--顺天沟通群",
        "铜盟-伊顿1.5MW铝排项目群",
    ]
    assert all(0.1 <= s <= 0.2 for s in sleeps)
    assert len(sleeps) >= 3

    # Embedded title cache learned truncated -> full header atomically in state_file!
    raw_state = json.loads(state_file.read_text(encoding="utf-8"))
    assert "title_cache" in raw_state
    assert "铜盟-伊顿1.5mw铝排" in raw_state["title_cache"]

    # Second run with max_chats_per_poll=1 stops safely and marks truncated_by_chat_limit=True.
    adapter2 = _FakeSweepAdapter(
        pages=[SidebarFrame(image=img0, rows=rows0, has_more_pages=True)],
        chat_data=adapter.chat_data,
    )
    radar2 = PinnedWhitelistRadar(policy, adapter2, cursor_store=MessageCursorStore(state_file))
    res_cap = radar2.poll_unread_sweep(max_scroll_pages=3, stop_after_clean_rows=3, max_chats_per_poll=1)
    assert res_cap["truncated_by_chat_limit"] is True
    assert res_cap["early_stop_reason"] == "max_chats_per_poll"
    assert len(adapter2.clicked_rows) == 1
    assert adapter2.scroll_calls == []


def test_denylist_post_header_double_check_aborts_and_caches_for_zero_click_next_poll(
    tmp_path: Path,
) -> None:
    # Sidebar OCR misreads one character ("私入财务...") so pre-click does not match
    # "私人财务敏感群"; post-click full Header catches it, aborts without storing messages,
    # and caches the mapping so Poll 2 blocks BEFORE clicking (0 clicks).
    img, rows = _render_sidebar_page(
        [
            _SyntheticRowSpec("私入财务...", is_pinned=False, badge="number"),
            _SyntheticRowSpec("正常项目群", is_pinned=False, badge="dot"),
        ]
    )
    state_file = tmp_path / "deny_sweep.json"
    policy = ChatAllowlist(
        mode="denylist",
        excluded_rules=[ChatRule("私人财务敏感群")],
    )

    adapter1 = _FakeSweepAdapter(
        pages=[SidebarFrame(image=img, rows=rows, has_more_pages=False)],
        chat_data={
            "私入财务...": OpenedChatSnapshot(
                full_header="私人财务敏感群",
                messages=({"sender": "OTHER", "time": "15:00", "text": "机密转账密码"},),
            ),
            "正常项目群": OpenedChatSnapshot(
                full_header="正常项目群",
                messages=({"sender": "OTHER", "time": "15:01", "text": "正常业务进展"},),
            ),
        },
    )
    radar1 = PinnedWhitelistRadar(policy, adapter1, cursor_store=MessageCursorStore(state_file))
    r1 = radar1.poll_unread_sweep()
    assert r1["clicked_chats"] == ["正常项目群"]
    assert "私人财务敏感群" not in r1["chats"]
    assert len(r1["blocked_after_header"]) == 1
    assert r1["blocked_after_header"][0]["reason"] == "chat_excluded"
    # Zero sensitive messages stored in cursor!
    persisted = json.loads(state_file.read_text(encoding="utf-8"))
    assert "私人财务敏感群" not in persisted["chats"]
    assert "机密转账密码" not in json.dumps(persisted, ensure_ascii=False)

    # Poll 2: truncated/noisy sidebar title resolves via persisted title cache -> BLOCKED BEFORE CLICK!
    adapter2 = _FakeSweepAdapter(
        pages=[SidebarFrame(image=img, rows=rows, has_more_pages=False)],
        chat_data=adapter1.chat_data,
    )
    radar2 = PinnedWhitelistRadar(policy, adapter2, cursor_store=MessageCursorStore(state_file))
    r2 = radar2.poll_unread_sweep()
    assert "私入财务..." not in adapter2.clicked_rows
    assert adapter2.clicked_rows == ["正常项目群"]
    assert r2["blocked_after_header"] == []


def test_truncated_title_cache_unifies_cursor_key_and_max_scroll_pages_cap(
    tmp_path: Path,
) -> None:
    img_p0, rows_p0 = _render_sidebar_page(
        [_SyntheticRowSpec("苏州铜盟&昆山顺天...", is_pinned=False, badge="number")]
    )
    img_p1, rows_p1 = _render_sidebar_page(
        [_SyntheticRowSpec("伊顿项目二组", is_pinned=False, badge="dot")]
    )
    img_p2, rows_p2 = _render_sidebar_page(
        [_SyntheticRowSpec("第三屏超出上限群", is_pinned=False, badge="number")]
    )
    state_file = tmp_path / "unified_state.json"
    policy = ChatAllowlist(mode="denylist", excluded_rules=[])

    adapter1 = _FakeSweepAdapter(
        pages=[
            SidebarFrame(image=img_p0, rows=rows_p0, has_more_pages=True),
            SidebarFrame(image=img_p1, rows=rows_p1, has_more_pages=True),
            SidebarFrame(image=img_p2, rows=rows_p2, has_more_pages=False),
        ],
        chat_data={
            "苏州铜盟&昆山顺天...": OpenedChatSnapshot(
                full_header="苏州铜盟&昆山顺天商务群",
                messages=({"sender": "OTHER", "time": "10:00", "text": "首条消息"},),
            ),
            "伊顿项目二组": OpenedChatSnapshot(
                full_header="伊顿项目二组",
                messages=({"sender": "OTHER", "time": "10:05", "text": "图纸确认"},),
            ),
        },
    )
    r1 = PinnedWhitelistRadar(
        policy, adapter1, cursor_store=MessageCursorStore(state_file)
    ).poll_unread_sweep(max_scroll_pages=2, stop_after_clean_rows=4)
    assert r1["pages_scanned"] == 2
    assert r1["scroll_count"] == 1
    assert r1["early_stop_reason"] == "max_scroll_pages"
    assert 2 not in adapter1.captured_pages
    assert "苏州铜盟&昆山顺天商务群" in r1["chats"]

    # Poll 2: sidebar still truncated, even if Header momentarily fails to OCR (None),
    # cached canonical key keeps cursor unified and emits only the brand-new message!
    adapter2 = _FakeSweepAdapter(
        pages=[SidebarFrame(image=img_p0, rows=rows_p0, has_more_pages=False)],
        chat_data={
            "苏州铜盟&昆山顺天...": OpenedChatSnapshot(
                full_header=None,
                messages=(
                    {"sender": "OTHER", "time": "10:00", "text": "首条消息"},
                    {"sender": "OTHER", "time": "10:10", "text": "第二条增量消息"},
                ),
            )
        },
    )
    r2 = PinnedWhitelistRadar(
        policy, adapter2, cursor_store=MessageCursorStore(state_file)
    ).poll_unread_sweep(max_scroll_pages=1)
    assert "苏州铜盟&昆山顺天商务群" in r2["chats"]
    assert [m["text"] for m in r2["chats"]["苏州铜盟&昆山顺天商务群"]["new_messages"]] == [
        "第二条增量消息"
    ]


def test_pinned_whitelist_missing_chat_no_unread_and_screen_locked() -> None:
    policy = ChatAllowlist(
        [ChatRule("苏州铜盟&昆山顺天"), ChatRule("未置顶的关注群")],
        mode="allowlist",
    )

    # 1. Lock/black screen -> 0 clicks, status="screen_locked".
    black_img = Image.new("RGB", (320, 480), (0, 0, 0))
    adapter_locked = _FakeSweepAdapter(
        pages=[SidebarFrame(image=black_img, rows=(), has_more_pages=False)],
        chat_data={},
    )
    r_locked = PinnedWhitelistRadar(policy, adapter_locked).poll_pinned_whitelist()
    assert r_locked["status"] == "screen_locked"
    assert adapter_locked.clicked_rows == []

    # 2. Visible pinned whitelisted chat has no red dot; second configured chat is missing ->
    #    0 clicks, status="no_unread", missing chat marked "pinned_chat_missing", ZERO Cmd+F!
    img, rows = _render_sidebar_page(
        [
            _SyntheticRowSpec("苏州铜盟&昆山顺天", is_pinned=True, badge=None),
            _SyntheticRowSpec("非白名单置顶群", is_pinned=True, badge="number"),
        ]
    )
    adapter_clean = _FakeSweepAdapter(
        pages=[SidebarFrame(image=img, rows=rows, has_more_pages=False)],
        chat_data={},
    )
    r_clean = PinnedWhitelistRadar(policy, adapter_clean).poll_pinned_whitelist()
    assert r_clean["status"] == "no_unread"
    assert adapter_clean.clicked_rows == []
    assert r_clean["missing_pinned_chats"] == ["未置顶的关注群"]
    assert r_clean["chats"]["未置顶的关注群"]["status"] == "pinned_chat_missing"
    assert r_clean["chats"]["苏州铜盟&昆山顺天"]["status"] == "no_unread"
