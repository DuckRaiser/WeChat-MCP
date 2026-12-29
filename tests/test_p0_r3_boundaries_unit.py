from __future__ import annotations

import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import threading
import time

import anyio
from mcp import Client
from PIL import Image, ImageDraw
import pytest

import wechat_mcp.mcp_server as server_mod
import wechat_mcp.wechat_accessibility as wx_ax
from wechat_mcp.operation_monitor import OperationCancelledError
from wechat_mcp.p0_guard import (
    AnchoredRoot,
    AttachmentClue,
    AttachmentRetriever,
    BoxRect,
    ChatAllowlist,
    ChatRule,
    GuiLockUnavailableError,
    MessageCursorStore,
    MessagePageSnapshot,
    P0GuardConfig,
    PinnedWhitelistRadar,
    SelectedChatHeader,
    SidebarFrame,
    SidebarRowObservation,
    apply_p0_guard,
    build_p0_config,
    find_local_attachments,
    get_default_gui_lock_factory,
    process_gui_mutex,
    reset_p0_guard,
)
from wechat_mcp.p0_guard.cli import main as p0_cli_main


def _spawn_lock_holder(
    mode: str,
    acquired_evt: Any,
    release_evt: Any,
    result_queue: Any,
) -> None:
    """Top-level spawn worker testing default cross-process GUI mutex without state_file or env override."""
    os.environ.pop("WECHAT_MCP_GUI_LOCK_FILE", None)
    if mode == "radar_default":
        policy = ChatAllowlist([ChatRule("群A")], mode="allowlist")

        class _NoopAdapter:
            supports_click_download = False

            def capture_sidebar_page(self, _p: int):
                t0 = time.monotonic()
                acquired_evt.set()
                release_evt.wait(timeout=5.0)
                t1 = time.monotonic()
                result_queue.put((mode, t0, t1))
                return SidebarFrame(image=Image.new("RGB", (200, 200), (45, 45, 46)), rows=())

            def scroll_sidebar_next_page(self, _p: int) -> bool:
                return False

            def select_row_and_read_header(self, _r: SidebarRowObservation) -> SelectedChatHeader:
                return SelectedChatHeader(full_header=None)

            def read_current_chat_messages(self, *, limit: int) -> MessagePageSnapshot:
                _ = limit
                return MessagePageSnapshot(messages=())

            def click_attachment_card(self, _c: AttachmentClue) -> bool:
                return False

        # Deliberately pass NO state_file and NO gui_lock_factory -> MUST use global default mutex!
        PinnedWhitelistRadar(policy, _NoopAdapter()).poll_unread_sweep(max_scroll_pages=1)
    elif mode == "mcp_serialized":
        import wechat_mcp.mcp_server as ms

        with ms._run_serialized():
            t0 = time.monotonic()
            acquired_evt.set()
            release_evt.wait(timeout=5.0)
            t1 = time.monotonic()
            result_queue.put((mode, t0, t1))
    else:
        with get_default_gui_lock_factory()():
            t0 = time.monotonic()
            acquired_evt.set()
            release_evt.wait(timeout=5.0)
            t1 = time.monotonic()
            result_queue.put((mode, t0, t1))


def _spawn_hold_until_release(ready_evt: Any, stop_evt: Any) -> None:
    os.environ.pop("WECHAT_MCP_GUI_LOCK_FILE", None)
    with process_gui_mutex():
        ready_evt.set()
        stop_evt.wait(timeout=5.0)


@pytest.fixture(autouse=True)
def _restore_mcp_after_test():
    yield
    reset_p0_guard(server_mod.mcp)


def test_p0_1_default_cross_process_gui_mutex_reentrant_and_cancellable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    P0-1: Two spawned processes with NO state_file and NO WECHAT_MCP_GUI_LOCK_FILE
    strictly serialize across `PinnedWhitelistRadar` default lock and `mcp_server._run_serialized`;
    same-thread nesting is reentrant and blocked waits honor cancellation & timeout.
    """
    monkeypatch.delenv("WECHAT_MCP_GUI_LOCK_FILE", raising=False)

    # 1. Reentrant same-thread nesting never deadlocks!
    with process_gui_mutex():
        with process_gui_mutex():
            with server_mod._run_serialized():
                pass

    # 2. Spawned cross-process mutual exclusion between Radar default & mcp_server._run_serialized!
    ctx = multiprocessing.get_context("spawn")
    a_acq, a_rel = ctx.Event(), ctx.Event()
    b_acq, b_rel = ctx.Event(), ctx.Event()
    q = ctx.Queue()

    p1 = ctx.Process(target=_spawn_lock_holder, args=("radar_default", a_acq, a_rel, q))
    p2 = ctx.Process(target=_spawn_lock_holder, args=("mcp_serialized", b_acq, b_rel, q))
    p1.start()
    assert a_acq.wait(timeout=10.0)
    p2.start()
    # While p1 holds the default user-wide lock, p2 MUST NOT enter!
    assert b_acq.wait(timeout=0.35) is False
    a_rel.set()
    assert b_acq.wait(timeout=10.0)
    b_rel.set()
    p1.join(timeout=10.0)
    p2.join(timeout=10.0)
    assert p1.exitcode == 0 and p2.exitcode == 0

    r1 = q.get(timeout=2.0)
    r2 = q.get(timeout=2.0)
    by_mode = {r[0]: (r[1], r[2]) for r in (r1, r2)}
    assert by_mode["radar_default"][1] <= by_mode["mcp_serialized"][0] + 0.05

    # 3. Blocked cross-process wait honors `check_cancelled` and fails closed on timeout!
    ready_evt, stop_evt = ctx.Event(), ctx.Event()
    holder = ctx.Process(target=_spawn_hold_until_release, args=(ready_evt, stop_evt))
    holder.start()
    try:
        assert ready_evt.wait(timeout=10.0)
        with pytest.raises(GuiLockUnavailableError):
            with process_gui_mutex(timeout_sec=0.06, poll_interval_sec=0.01):
                pass

        checks = [0]

        def _cancel_after_2() -> None:
            checks[0] += 1
            if checks[0] >= 2:
                raise OperationCancelledError("cancelled while waiting on GUI lock")

        with pytest.raises(OperationCancelledError):
            with process_gui_mutex(
                timeout_sec=5.0, poll_interval_sec=0.01, check_cancelled=_cancel_after_2
            ):
                pass
    finally:
        stop_evt.set()
        holder.join(timeout=10.0)


def test_p0_2_and_p0_3_shared_vs_per_chat_attribution_and_anchored_root_symlink_rejection(
    tmp_path: Path,
) -> None:
    """
    P0-2 & P0-3:
    - Shared root rejects blind MCP & CLI queries without `verified_card_id` (0 files leaked).
    - Missing size or time on a file card in shared root degrades to L3 `unverified_chat_attribution`.
    - Cross-chat reuse of a `verified_card_id` is rejected; matching chat succeeds in both MCP & CLI.
    - `per-chat` layout isolates each chat strictly inside its own subdirectory.
    - Symlinked root itself is rejected by `AnchoredRoot` (`O_NOFOLLOW`).
    """
    shared_root = tmp_path / "shared_msg"
    ym = shared_root / "file" / "2026-12"
    ym.mkdir(parents=True)
    secret_bytes = b"%PDF-1.7\nsecret-chat-b-file"
    (ym / "报价.pdf").write_bytes(secret_bytes)
    state_file = tmp_path / "radar_state.json"

    # P0-3: Symlinked root itself is rejected!
    sym_root = tmp_path / "sym_root"
    sym_root.symlink_to(shared_root)
    with pytest.raises(OSError):
        AnchoredRoot(sym_root)
    assert find_local_attachments(sym_root, filename_query="报价.pdf")["returned_count"] == 0

    # P0-2 (c): Missing size OR missing time credential in shared root -> L3 unverified_chat_attribution!
    ret_shared = AttachmentRetriever(shared_root, attachment_layout="shared")
    r_no_size = ret_shared.retrieve_for_messages(
        [{"sender": "OTHER", "time": "15:00", "media_type": "file", "filename": "报价.pdf"}],
        canonical_chat="群A",
    )
    assert r_no_size[0]["retrieval_tier"] == "L3"
    assert r_no_size[0]["pending_reason"] == "unverified_chat_attribution"

    r_no_time = ret_shared.retrieve_for_messages(
        [{"sender": "OTHER", "media_type": "file", "filename": "报价.pdf", "size_bytes": len(secret_bytes)}],
        canonical_chat="群A",
    )
    assert r_no_time[0]["retrieval_tier"] == "L3"
    assert r_no_time[0]["pending_reason"] == "unverified_chat_attribution"

    # P0-2 (a): CLI --find-attachments with allowlist on shared root without verified_card_id -> exit 1!
    buf_cli_blind = io.StringIO()
    rc_blind = p0_cli_main(
        [
            "--allow-chats",
            "群A,群B",
            "--wechat-files-dir",
            str(shared_root),
            "--state-file",
            str(state_file),
            "--chat-name",
            "群A",
            "--find-attachments",
            "报价.pdf",
        ],
        stdout=buf_cli_blind,
    )
    assert rc_blind == 1
    assert json.loads(buf_cli_blind.getvalue())["error"] == "unverified_chat_attribution"

    # Radar polls 群A with a complete verified card -> registers verified_card_id in state_file!
    img = Image.new("RGB", (320, 160), (45, 45, 46))
    draw = ImageDraw.Draw(img)
    draw.rectangle((14, 24, 58, 68), fill=(88, 128, 178))
    draw.ellipse((53, 20, 63, 30), fill=(250, 81, 81))
    row_a = SidebarRowObservation(
        raw_title="群A", row_rect=BoxRect(0, 12, 320, 68), avatar_rect=BoxRect(14, 24, 44, 44), is_pinned=True
    )

    class _CardAdapter:
        supports_click_download = False

        def capture_sidebar_page(self, p: int):
            return SidebarFrame(image=img, rows=(row_a,), has_more_pages=False, pinned_zone_detected=True) if p == 0 else None

        def scroll_sidebar_next_page(self, p: int) -> bool:
            return False

        def select_row_and_read_header(self, _r):
            return SelectedChatHeader(full_header="群A")

        def read_current_chat_messages(self, *, limit: int):
            _ = limit
            return MessagePageSnapshot(
                messages=(
                    {
                        "sender": "OTHER",
                        "timestamp_epoch": time.time(),
                        "media_type": "file",
                        "filename": "报价.pdf",
                        "size_bytes": len(secret_bytes),
                    },
                )
            )

        def click_attachment_card(self, _c) -> bool:
            return False

    cfg = P0GuardConfig(
        read_only=True,
        allowlist=ChatAllowlist([ChatRule("群A"), ChatRule("群B")], mode="allowlist"),
        state_file=state_file,
        wechat_files_dir=shared_root,
        attachment_layout="shared",
    )
    apply_p0_guard(server_mod.mcp, cfg, radar_adapter=_CardAdapter())

    card_id_box: list[str] = []

    async def _run_mcp() -> None:
        async with Client(server_mod.mcp) as client:
            poll_res = await client.call_tool("poll_unread_sweep", {"dry_run": False})
            assert poll_res.is_error is False
            cid = poll_res.structured_content["chats"]["群A"]["attachments"][0]["verified_card_id"]
            card_id_box.append(cid)

            # Reusing 群A's verified_card_id under 群B MUST be rejected!
            cross = await client.call_tool(
                "find_local_attachments",
                {"chat_name": "群B", "verified_card_id": cid, "filename_query": "报价.pdf"},
            )
            assert cross.is_error is True
            assert cross.structured_content["error"] == "unverified_chat_attribution"

            # Matching 群A + cid succeeds!
            ok_res = await client.call_tool(
                "find_local_attachments",
                {"chat_name": "群A", "verified_card_id": cid, "filename_query": "报价.pdf"},
            )
            assert ok_res.is_error is False
            assert ok_res.structured_content["matches"][0]["sha256"] == hashlib.sha256(secret_bytes).hexdigest()

    anyio.run(_run_mcp)

    # Same verified_card_id succeeds via CLI too!
    buf_cli_ok = io.StringIO()
    rc_ok = p0_cli_main(
        [
            "--allow-chats",
            "群A,群B",
            "--wechat-files-dir",
            str(shared_root),
            "--state-file",
            str(state_file),
            "--chat-name",
            "群A",
            "--verified-card-id",
            card_id_box[0],
            "--find-attachments",
            "报价.pdf",
        ],
        stdout=buf_cli_ok,
    )
    assert rc_ok == 0
    assert json.loads(buf_cli_ok.getvalue())["returned_count"] == 1

    # P0-2 (d): `per-chat` layout isolates 群A and 群B subdirectories!
    per_root = tmp_path / "per_chat_root"
    (per_root / "群A").mkdir(parents=True)
    (per_root / "群B").mkdir(parents=True)
    a_bytes = b"%PDF-1.7\nonly-group-A"
    b_bytes = b"%PDF-1.7\nonly-group-B"
    (per_root / "群A" / "合同.pdf").write_bytes(a_bytes)
    (per_root / "群B" / "合同.pdf").write_bytes(b_bytes)
    buf_per = io.StringIO()
    rc_per = p0_cli_main(
        [
            "--allow-chats",
            "群A,群B",
            "--wechat-files-dir",
            str(per_root),
            "--attachment-layout",
            "per-chat",
            "--chat-name",
            "群A",
            "--find-attachments",
            "合同.pdf",
        ],
        stdout=buf_per,
    )
    assert rc_per == 0
    per_out = json.loads(buf_per.getvalue())
    assert per_out["returned_count"] == 1
    assert per_out["matches"][0]["sha256"] == hashlib.sha256(a_bytes).hexdigest()


def test_p1_1_and_p1_3_and_p1_4_compat_off_event_loop_identity_reverify_and_offset_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    P1-1, P1-3, P1-4:
    - Compat tool runs on a worker thread (tid != event loop tid).
    - Truncated request rejected in denylist & no-policy compat modes.
    - `get_chat_info` returning mismatched/missing chat_name fails closed with `chat_identity_changed`.
    - Unexpected exception from compat executor returns whitelisted error payload (`is_error=True`).
    - `offset > max_message_offset` and `time_window_sec > server_cap` rejected with `privilege_escalation_denied`.
    """
    loop_tid: list[int] = []
    worker_tids: list[int] = []
    info_return: dict[str, object] = {"ok": True, "chat_name": "其他非法群", "chat_type": "group"}

    monkeypatch.setattr(server_mod, "get_current_chat_name", lambda: "目标群")
    monkeypatch.setattr(
        server_mod,
        "fetch_messages_page",
        lambda **kw: (
            worker_tids.append(threading.get_ident())
            or {"messages": [], "returned_count": 0, "offset": kw["offset"], "limit": kw["limit"], "has_more": False, "next_offset": None}
        ),
    )
    monkeypatch.setattr(
        server_mod,
        "get_chat_info_for_open_chat",
        lambda resolved_chat=None: (
            worker_tids.append(threading.get_ident()) or dict(info_return)
        ),
    )

    cfg = P0GuardConfig(
        read_only=True,
        read_only_profile="compat",
        allowlist=ChatAllowlist(mode="denylist", excluded_rules=[ChatRule("敏感私聊")]),
        wechat_files_dir=tmp_path,
        attachment_time_window_sec=60.0,
        max_messages_per_chat=20,
        max_message_offset=50,
    )
    apply_p0_guard(server_mod.mcp, cfg)

    async def _run() -> None:
        loop_tid.append(threading.get_ident())
        async with Client(server_mod.mcp) as client:
            # P1-1: Runs off the event loop thread!
            r_ok = await client.call_tool("fetch_messages_by_chat", {"chat_name": "目标群", "limit": 5, "offset": 10})
            assert r_ok.is_error is False
            assert worker_tids[-1] != loop_tid[0]

            # P1-4: offset > max_message_offset rejected!
            r_off = await client.call_tool("fetch_messages_by_chat", {"chat_name": "目标群", "offset": 100})
            assert r_off.is_error is True
            assert r_off.structured_content["error"] == "privilege_escalation_denied"

            # P1-4: time_window_sec=120 > server cap 60.0 rejected (even though < 86400)!
            r_win = await client.call_tool("find_local_attachments", {"chat_name": "目标群", "time_window_sec": 120.0})
            assert r_win.is_error is True
            assert r_win.structured_content["error"] == "privilege_escalation_denied"

            # P1-3: Truncated request rejected in denylist compat mode!
            r_trunc = await client.call_tool("fetch_messages_by_chat", {"chat_name": "目标..."})
            assert r_trunc.is_error is True
            assert r_trunc.structured_content["error"] == "chat_not_allowed"

            # P1-3: get_chat_info returning mismatched chat_name fails closed!
            r_mismatch = await client.call_tool("get_chat_info", {"chat_name": "目标群"})
            assert r_mismatch.is_error is True
            assert r_mismatch.structured_content["error"] == "chat_identity_changed"

            # P1-3: Compat exception converted to whitelisted error payload!
            monkeypatch.setattr(
                server_mod,
                "get_chat_info_for_open_chat",
                lambda resolved_chat=None: (_ for _ in ()).throw(RuntimeError("boom secret_group")),
            )
            r_exc = await client.call_tool("get_chat_info", {"chat_name": "目标群"})
            assert r_exc.is_error is True
            assert r_exc.structured_content["error"] == "compat_execution_error"
            assert "secret_group" not in json.dumps(r_exc.structured_content)

    anyio.run(_run)


def test_p1_2_message_id_cursor_alignment_and_p1_4_p1_5_hard_filters_and_cross_index(
    tmp_path: Path,
) -> None:
    """
    P1-2, P1-4 & P1-5:
    - Same text with brand-new message IDs (`A,B(id1,id2) -> A,B(id3,id4)`) yields 2 new messages + possible_gap=True.
    - Finite float validation rejects NaN/inf.
    - Out-of-window files are hard-filtered even at `min_confidence=0.0`.
    - Hash timeout marks `scan_truncated=True`, truncated L1 & incomplete L2 baseline degrade to L3 with 0 clicks.
    - Cross-index canonical/alias conflict raises `ValueError`.
    """
    # P1-2: message_id persistence & alignment!
    store = MessageCursorStore(tmp_path / "id_cursor.json")
    d1 = store.diff_and_advance(
        "群A",
        [
            {"message_id": "id1", "sender": "OTHER", "text": "收到"},
            {"message_id": "id2", "sender": "ME", "text": "好的"},
        ],
    )
    assert len(d1.new_messages) == 2

    d2 = store.diff_and_advance(
        "群A",
        [
            {"message_id": "id3", "sender": "OTHER", "text": "收到"},
            {"message_id": "id4", "sender": "ME", "text": "好的"},
        ],
        upstream_has_more=True,
    )
    assert len(d2.new_messages) == 2
    assert [m["message_id"] for m in d2.new_messages] == ["id3", "id4"]
    assert d2.overlap_status == "no_overlap_gap"
    assert d2.possible_gap is True

    d3 = store.diff_and_advance(
        "群A",
        [
            {"message_id": "id4", "sender": "ME", "text": "好的"},
            {"message_id": "id5", "sender": "OTHER", "text": "收到"},
        ],
        upstream_has_more=True,
    )
    assert [m["message_id"] for m in d3.new_messages] == ["id5"]
    assert d3.overlap_status == "aligned"
    assert d3.possible_gap is False

    # P1-4: NaN / inf rejected in config!
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            build_p0_config(attachment_time_window_sec=bad_val, env={})
        with pytest.raises(ValueError):
            P0GuardConfig(max_click_download_mb=bad_val)

    # P1-4: Out-of-window file hard-filtered even with min_confidence=0.0!
    fdir = tmp_path / "win_files"
    fdir.mkdir()
    old_f = fdir / "旧文件.pdf"
    old_f.write_bytes(b"%PDF-1.7\nold")
    os.utime(old_f, (978307200.0, 978307200.0))
    r_zero = find_local_attachments(
        fdir, filename_query="旧文件.pdf", time_window_sec=60.0, min_confidence=0.0
    )
    assert r_zero["returned_count"] == 0

    # P1-5: Hash timeout marks scan_truncated=True & truncation_reason="hash_timeout"!
    big_f = fdir / "大文件.pdf"
    big_f.write_bytes(b"A" * (128 * 1024))
    ticks = [0.0, 0.0, 0.0, 999.0]  # passes scan, expires inside SHA-256 loop!
    idx = [0]

    def _fast_expire_clock() -> float:
        i = idx[0]
        idx[0] = min(i + 1, len(ticks) - 1)
        return ticks[i]

    r_hto = find_local_attachments(
        fdir,
        filename_query="大文件.pdf",
        time_window_sec=3600.0,
        scan_timeout_sec=1.0,
        clock=_fast_expire_clock,
    )
    assert r_hto["scan_truncated"] is True
    assert r_hto.get("truncation_reason") == "hash_timeout"
    assert r_hto["returned_count"] == 0

    # P1-5: Truncated L1 scan degrades to L3 `scan_truncated_unverified`; incomplete L2 baseline -> 0 clicks!
    for n in range(4):
        (fdir / f"extra_{n}.pdf").write_bytes(b"%PDF-1.7\ncontent")
    clicks: list[str] = []
    ret_trunc = AttachmentRetriever(
        fdir,
        allow_click_download=True,
        supports_click_download=True,
        max_entries_visited=2,
        click_callback=lambda c: (clicks.append(c.filename), True)[-1],
    )
    r_l1_trunc = ret_trunc.retrieve(
        AttachmentClue(filename="extra_0.pdf", declared_size_bytes=16, reference_epoch=time.time())
    )
    assert r_l1_trunc["retrieval_tier"] == "L3"
    assert r_l1_trunc["pending_reason"] == "scan_truncated_unverified"
    assert r_l1_trunc["scan_truncated"] is True
    assert clicks == []

    # Incomplete L2 baseline when L1 completes empty:
    # Call 1: l1_deadline = 0.0 + 1.0 = 1.0
    # Call 2: L1 loop check = 0.0 (< 1.0) -> completes empty (0 matches for missing.pdf)
    # Call 3: base_deadline = 0.0 + 1.0 = 1.0
    # Call 4+: baseline loop check = 5.0 (>= 1.0) -> baseline_truncated=True -> L3 baseline_incomplete (0 clicks)!
    b_ticks = [0.0, 0.0, 0.0, 5.0]
    b_idx = [0]

    def _baseline_timeout_clock() -> float:
        i = b_idx[0]
        b_idx[0] = min(i + 1, len(b_ticks) - 1)
        return b_ticks[i]

    ret_base = AttachmentRetriever(
        fdir,
        allow_click_download=True,
        supports_click_download=True,
        download_timeout_sec=1.0,
        click_callback=lambda c: (clicks.append(c.filename), True)[-1],
        clock=_baseline_timeout_clock,
    )
    r_base = ret_base.retrieve(
        AttachmentClue(filename="missing.pdf", declared_size_bytes=100, reference_epoch=time.time())
    )
    assert r_base["retrieval_tier"] == "L3"
    assert r_base["pending_reason"] == "baseline_incomplete"
    assert r_base["scan_truncated"] is True
    assert clicks == []

    # P1-5: Cross-index conflict between canonical_name and alias raises ValueError at load time!
    with pytest.raises(ValueError, match="Conflicting chat rule"):
        ChatAllowlist(
            [
                ChatRule("核心群"),
                ChatRule("其他群", aliases=("核心群",)),
            ],
            mode="allowlist",
        )


def test_r4_clock_only_rejected_unscoped_shared_blocked_corrupt_state_tmpdir_and_neg_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    R4 final hardening regressions:
    - P0-2 main: Bare clock / relative / year-less strings NEVER substitute poll time,
      mint 0 verified_cards, and degrade to L3 `unverified_chat_attribution`; full
      date+time parses in local tz (naive) or explicit tz (Z/offset).
    - P0-2 secondary: Unscoped (no policy, no read_only) `shared` layout blocks blind
      scans in BOTH MCP guard and CLI (`unverified_chat_attribution`, exit code 1, 0 files).
    - P2-A: `CorruptStateError` caught cleanly in `guarded_find_local_attachments` and CLI
      (`error="corrupt_state"`, exit code 1, 0 backups created).
    - P2-B: POSIX default GUI lock path stays fixed at `/tmp/wechat-mcp-gui-<uid>.lock`
      regardless of `TMPDIR`.
    - P2-C: Negative / non-positive integer caps explicitly rejected by `validate_client_tightening`.
    """
    from datetime import datetime, timezone
    from wechat_mcp.p0_guard import (
        default_gui_lock_path,
        extract_attachment_clues,
        guarded_find_local_attachments,
    )
    from wechat_mcp.p0_guard.compat_executor import validate_client_tightening

    shared_root = tmp_path / "r4_shared"
    ym = shared_root / "file" / "2026-12"
    ym.mkdir(parents=True)
    payload = b"%PDF-1.7\nr4-clock-test"
    (ym / "报价.pdf").write_bytes(payload)
    poll_epoch = time.time()

    # 1. P0-2 main: clock-only / relative / year-less strings MUST return (None, False)
    for bad_time in ("09:15", "14:20", "今天 14:20", "昨天 14:20", "12月29日 14:20"):
        (clue,) = extract_attachment_clues(
            [{"sender": "OTHER", "time": bad_time, "filename": "报价.pdf", "size_bytes": len(payload)}],
            reference_epoch=poll_epoch,
        )
        assert clue.has_time_credential is False
        assert clue.reference_epoch is None

    ret = AttachmentRetriever(shared_root, attachment_layout="shared")
    res_list, cards = ret.retrieve_for_messages_with_cards(
        [{"sender": "OTHER", "time": "14:20", "media_type": "file", "filename": "报价.pdf", "size_bytes": len(payload)}],
        canonical_chat="群A",
        reference_epoch=poll_epoch,
        dry_run=False,
    )
    assert cards == {}
    assert res_list[0]["retrieval_tier"] == "L3"
    assert res_list[0]["pending_reason"] == "unverified_chat_attribution"
    assert "verified_card_id" not in res_list[0]

    # Full date+time strings: naive -> local tz; Z -> UTC
    local_tz = datetime.now().astimezone().tzinfo
    (clue_iso_naive,) = extract_attachment_clues(
        [{"filename": "报价.pdf", "size_bytes": 10, "time": "2026-12-29 14:20"}],
        reference_epoch=poll_epoch,
    )
    assert clue_iso_naive.has_time_credential is True
    assert clue_iso_naive.reference_epoch == datetime(2026, 12, 29, 14, 20, tzinfo=local_tz).timestamp()

    (clue_cn,) = extract_attachment_clues(
        [{"filename": "报价.pdf", "size_bytes": 10, "time": "2026年12月29日 14:20"}],
        reference_epoch=poll_epoch,
    )
    assert clue_cn.has_time_credential is True
    assert clue_cn.reference_epoch == datetime(2026, 12, 29, 14, 20, tzinfo=local_tz).timestamp()

    (clue_utc,) = extract_attachment_clues(
        [{"filename": "报价.pdf", "size_bytes": 10, "time": "2026-12-29T09:15:00Z"}],
        reference_epoch=poll_epoch,
    )
    assert clue_utc.has_time_credential is True
    assert clue_utc.reference_epoch == datetime(2026, 12, 29, 9, 15, tzinfo=timezone.utc).timestamp()

    # 2. P0-2 secondary: Unscoped shared blind scan rejected in BOTH guard & CLI (0 files!)
    cfg_unscoped = P0GuardConfig(wechat_files_dir=shared_root, attachment_layout="shared")
    g_res, g_err = guarded_find_local_attachments(
        cfg_unscoped, chat_name="群A", filename_query="报价.pdf"
    )
    assert g_err is True
    assert g_res["ok"] is False
    assert g_res["error"] == "unverified_chat_attribution"
    assert g_res["returned_count"] == 0
    assert "chat_name" not in g_res

    buf_unscoped = io.StringIO()
    rc_unscoped = p0_cli_main(
        ["--wechat-files-dir", str(shared_root), "--chat-name", "群A", "--find-attachments", "报价.pdf"],
        stdout=buf_unscoped,
    )
    assert rc_unscoped == 1
    out_unscoped = json.loads(buf_unscoped.getvalue())
    assert out_unscoped["error"] == "unverified_chat_attribution"
    assert out_unscoped["returned_count"] == 0

    # 3. P2-A: CorruptStateError caught cleanly in guard & CLI without creating backups!
    corrupt_state = tmp_path / "corrupt_state.json"
    corrupt_state.write_bytes(b"\xff\xfe{not-utf8")
    cfg_corrupt = P0GuardConfig(
        read_only=True,
        allowlist=ChatAllowlist([ChatRule("群A")], mode="allowlist"),
        state_file=corrupt_state,
        wechat_files_dir=shared_root,
        attachment_layout="shared",
    )
    c_res, c_err = guarded_find_local_attachments(
        cfg_corrupt, chat_name="群A", verified_card_id="card_1234"
    )
    assert c_err is True
    assert c_res["ok"] is False
    assert c_res["error"] == "corrupt_state"
    assert not list(tmp_path.glob("corrupt_state.json.corrupt.*"))

    buf_corrupt = io.StringIO()
    rc_corrupt = p0_cli_main(
        [
            "--allow-chats",
            "群A",
            "--wechat-files-dir",
            str(shared_root),
            "--state-file",
            str(corrupt_state),
            "--chat-name",
            "群A",
            "--verified-card-id",
            "card_1234",
            "--find-attachments",
            "报价.pdf",
        ],
        stdout=buf_corrupt,
    )
    assert rc_corrupt == 1
    assert json.loads(buf_corrupt.getvalue())["error"] == "corrupt_state"
    assert not list(tmp_path.glob("corrupt_state.json.corrupt.*"))

    # 4. P2-B: Default POSIX lock path stays at /tmp/wechat-mcp-gui-<uid>.lock across TMPDIR changes
    monkeypatch.delenv("WECHAT_MCP_GUI_LOCK_FILE", raising=False)
    monkeypatch.setenv("TMPDIR", str(tmp_path / "alt_tmp_a"))
    p_a = default_gui_lock_path()
    monkeypatch.setenv("TMPDIR", str(tmp_path / "alt_tmp_b"))
    p_b = default_gui_lock_path()
    assert p_a == p_b == Path("/tmp") / f"wechat-mcp-gui-{os.getuid()}.lock"

    # 5. P2-C: Negative / zero integer caps explicitly rejected
    base_cfg = P0GuardConfig(max_scroll_pages=3, stop_after_clean_rows=4, max_chats_per_poll=10, max_messages_per_chat=50)
    for bad_kw in (
        {"max_scroll_pages": -1},
        {"max_scroll_pages": 0},
        {"stop_after_clean_rows": -2},
        {"max_chats_per_poll": 0},
        {"message_limit": -5},
    ):
        err = validate_client_tightening(base_cfg, **bad_kw)
        assert err is not None
        assert err["error"] == "privilege_escalation_denied"
