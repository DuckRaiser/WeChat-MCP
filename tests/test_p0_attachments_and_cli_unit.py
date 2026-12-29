from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import time

import anyio
from mcp import Client
from PIL import Image, ImageDraw
import pytest

import wechat_mcp.mcp_server as server_mod
from wechat_mcp.p0_guard import (
    AttachmentClue,
    AttachmentRetriever,
    BoxRect,
    ChatAllowlist,
    ChatRule,
    MessagePageSnapshot,
    P0GuardConfig,
    SelectedChatHeader,
    SharedCooldownTracker,
    SidebarFrame,
    SidebarRowObservation,
    apply_p0_guard,
    extract_attachment_clues,
    find_local_attachments,
    open_file_safely_under_root,
    reset_p0_guard,
)
from wechat_mcp.p0_guard.cli import main as p0_cli_main


@pytest.fixture(autouse=True)
def _restore_mcp_after_test():
    yield
    reset_p0_guard(server_mod.mcp)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_p1_4_default_time_window_rejects_2001_stale_file_and_p0_6_dir_fd_blocks_symlink(
    tmp_path: Path,
) -> None:
    files_dir = tmp_path / "msg" / "file" / "2026-12"
    files_dir.mkdir(parents=True)

    # P1-4: A file from year 2001 with identical filename AND identical size MUST NOT match L1!
    stale_payload = b"%PDF-1.7\narchive-from-2001"
    stale_file = files_dir / "对账单.pdf"
    stale_file.write_bytes(stale_payload)
    y2001 = 978307200.0  # 2001-01-01T00:00:00Z
    os.utime(stale_file, (y2001, y2001))

    ret = AttachmentRetriever(files_dir, allow_click_download=False)
    r_stale = ret.retrieve(
        AttachmentClue(filename="对账单.pdf", declared_size_bytes=len(stale_payload))
    )
    assert r_stale["retrieval_tier"] == "L3"
    assert r_stale["download_pending"] is True

    # P0-6: Symlink inside root pointing outside root is rejected by dir_fd + O_NOFOLLOW!
    outside_secret = tmp_path / "outside_secret.pdf"
    outside_secret.write_bytes(b"%PDF-1.7\noutside-secret")
    sym_link = files_dir / "逃逸合同.pdf"
    sym_link.symlink_to(outside_secret)
    assert open_file_safely_under_root(tmp_path / "msg", sym_link) is None
    res_sym = find_local_attachments(tmp_path / "msg", filename_query="逃逸合同.pdf")
    assert res_sym["returned_count"] == 0

    # P2-1: Entry budget truncation propagates `scan_truncated=True` to caller!
    for i in range(5):
        (files_dir / f"doc_{i}.pdf").write_bytes(b"%PDF-1.7\ncontent")
    ret_trunc = AttachmentRetriever(files_dir, max_entries_visited=2)
    r_trunc = ret_trunc.retrieve(AttachmentClue(filename="不存在.pdf", declared_size_bytes=100))
    assert r_trunc["scan_truncated"] is True


def test_structured_file_card_clues_only_and_fuzzy_duplicate_matching(tmp_path: Path) -> None:
    clues = extract_attachment_clues(
        [
            {"sender": "OTHER", "text": "帮我看下报价单.xlsx什么时候发给我"},
            {"sender": "OTHER", "text": "[File] 报价单.xlsx (26 B)"},
            {"sender": "OTHER", "media_type": "file", "filename": "2026顺天...终版.pdf", "size_bytes": 42},
        ]
    )
    assert [c.filename for c in clues] == ["报价单.xlsx", "2026顺天...终版.pdf"]

    file_dir = tmp_path / "msg" / "file" / "2026-12"
    file_dir.mkdir(parents=True)
    xlsx_bytes = b"PK\x03\x04dummy-excel-payload-v1"
    f_xlsx = file_dir / "报价单(1).xlsx"
    f_xlsx.write_bytes(xlsx_bytes)
    (file_dir / "报价单.xlsx.tmp").write_bytes(b"partial")
    (file_dir / "~$报价单.xlsx").write_bytes(b"lock")
    (file_dir / "空文件.pdf").write_bytes(b"")

    res_xlsx = find_local_attachments(tmp_path / "msg", filename_query="报价单.xlsx")
    assert res_xlsx["returned_count"] == 1
    assert res_xlsx["matches"][0]["sha256"] == _sha256_bytes(xlsx_bytes)
    assert res_xlsx["matches"][0]["match_reason"] == "duplicate_suffix_match"


def test_l2_baseline_delta_staged_stability_shared_cooldown_and_dry_run_guards(
    tmp_path: Path,
) -> None:
    files_dir = tmp_path / "msg" / "file" / "2026-12"
    files_dir.mkdir(parents=True)

    now = [100.0]
    sleeps: list[float] = []
    clicks: list[str] = []
    staged: dict[str, int] = {}

    final_1 = b"chunk-1|" + b"chunk-2-final-excel-bytes"
    final_2 = b"second-pdf-final-complete"

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt
        for fname, data in (("铝排报价.xlsx", final_1), ("交期表.pdf", final_2)):
            if fname in staged:
                staged[fname] += 1
                step = staged[fname]
                real_p = files_dir / fname
                if step == 1:
                    (files_dir / f"{fname}.part").write_bytes(data[:5])
                elif step == 2:
                    p_tmp = files_dir / f"{fname}.part"
                    if p_tmp.exists():
                        p_tmp.unlink()
                    real_p.write_bytes(data[:10])
                elif step == 3:
                    real_p.write_bytes(data)

    shared_cd = SharedCooldownTracker()

    def make_ret() -> AttachmentRetriever:
        return AttachmentRetriever(
            files_dir,
            allow_click_download=True,
            supports_click_download=True,
            max_click_download_mb=20.0,
            click_download_cooldown_sec=3.0,
            download_timeout_sec=10.0,
            poll_interval_sec=0.25,
            stability_checks=2,
            click_callback=lambda clue: (clicks.append(clue.filename), staged.__setitem__(clue.filename, 0), True)[-1],
            cooldown_tracker=shared_cd,
            clock=lambda: now[0],
            sleep_fn=fake_sleep,
        )

    # dry_run=True & unknown size skip L2 clicks cleanly!
    r_dry = make_ret().retrieve(
        AttachmentClue(filename="铝排报价.xlsx", declared_size_bytes=len(final_1)), dry_run=True
    )
    assert r_dry["pending_reason"] == "dry_run_no_click"
    r_unk = make_ret().retrieve(AttachmentClue(filename="未知大小.zip", declared_size_bytes=None))
    assert r_unk["pending_reason"] == "unknown_file_size"
    assert clicks == []

    # Real L2 download with stability + shared cooldown across two retriever instances!
    r1 = make_ret().retrieve(AttachmentClue(filename="铝排报价.xlsx", declared_size_bytes=len(final_1)))
    assert r1["retrieval_tier"] == "L2"
    assert r1["sha256"] == _sha256_bytes(final_1)

    shared_cd.last_click_ts = now[0] - 0.5
    sleeps.clear()
    r2 = make_ret().retrieve(AttachmentClue(filename="交期表.pdf", declared_size_bytes=len(final_2)))
    assert r2["retrieval_tier"] == "L2"
    assert r2["sha256"] == _sha256_bytes(final_2)
    assert sleeps[0] == pytest.approx(2.5)
    assert clicks == ["铝排报价.xlsx", "交期表.pdf"]


def test_cli_exit_codes_and_mcp_session_scoped_attachments_integration(tmp_path: Path) -> None:
    files_dir = tmp_path / "msg" / "file" / "2026-12"
    files_dir.mkdir(parents=True)
    doc_bytes = b"%PDF-1.7\ncontract-2026"
    (files_dir / "年度框架合同.pdf").write_bytes(doc_bytes)
    state_file = tmp_path / "state.json"

    buf_err = io.StringIO()
    assert p0_cli_main(["--find-attachments", "a.pdf"], stdout=buf_err) == 1
    buf_bad = io.StringIO()
    assert p0_cli_main(["--policy-mode", "denylist", "--poll-unread-sweep"], stdout=buf_bad) == 2

    img = Image.new("RGB", (320, 200), (45, 45, 46))
    draw = ImageDraw.Draw(img)
    draw.rectangle((14, 24, 58, 68), fill=(88, 128, 178))
    draw.rectangle((70, 28, 220, 40), fill=(225, 225, 228))
    draw.ellipse((53, 20, 63, 30), fill=(250, 81, 81))
    row = SidebarRowObservation(
        raw_title="苏州铜盟&昆山顺天",
        row_rect=BoxRect(0, 12, 320, 68),
        avatar_rect=BoxRect(14, 24, 44, 44),
        is_pinned=True,
    )

    class _MiniAdapter:
        supports_click_download = False

        def capture_sidebar_page(self, page_index: int) -> SidebarFrame | None:
            return SidebarFrame(image=img, rows=(row,), has_more_pages=False, pinned_zone_detected=True) if page_index == 0 else None

        def scroll_sidebar_next_page(self, page_index: int) -> bool:
            return False

        def select_row_and_read_header(self, _row: SidebarRowObservation) -> SelectedChatHeader:
            return SelectedChatHeader(full_header="苏州铜盟&昆山顺天")

        def read_current_chat_messages(self, *, limit: int) -> MessagePageSnapshot:
            _ = limit
            return MessagePageSnapshot(
                messages=(
                    {
                        "sender": "OTHER",
                        "timestamp_epoch": time.time(),
                        "text": "[File] 年度框架合同.pdf (22 B)",
                    },
                )
            )

        def click_attachment_card(self, _clue: AttachmentClue) -> bool:
            return False

    cfg = P0GuardConfig(
        read_only=True,
        allowlist=ChatAllowlist([ChatRule("苏州铜盟&昆山顺天")], mode="allowlist"),
        state_file=state_file,
        wechat_files_dir=tmp_path / "msg",
    )
    apply_p0_guard(server_mod.mcp, cfg, radar_adapter=_MiniAdapter())

    async def _run() -> None:
        async with Client(server_mod.mcp) as client:
            res_poll = await client.call_tool("poll_unread_sweep", {"dry_run": False})
            assert res_poll.is_error is False
            att0 = res_poll.structured_content["chats"]["苏州铜盟&昆山顺天"]["attachments"][0]
            assert att0["sha256"] == _sha256_bytes(doc_bytes)
            card_id = att0["verified_card_id"]
            assert card_id.startswith("card_")

            # P0-2: Blind find_local_attachments without verified_card_id in shared root is REJECTED!
            res_blind = await client.call_tool(
                "find_local_attachments",
                {"chat_name": "苏州铜盟&昆山顺天", "filename_query": "年度框架合同.pdf"},
            )
            assert res_blind.is_error is True
            assert res_blind.structured_content["error"] == "unverified_chat_attribution"
            assert res_blind.structured_content["returned_count"] == 0

            # With radar-issued verified_card_id bound to the authorized chat, lookup succeeds!
            res_find = await client.call_tool(
                "find_local_attachments",
                {
                    "chat_name": "苏州铜盟&昆山顺天",
                    "verified_card_id": card_id,
                    "filename_query": "年度框架合同.pdf",
                },
            )
            assert res_find.is_error is False
            assert res_find.structured_content["returned_count"] == 1
            assert res_find.structured_content["matches"][0]["sha256"] == _sha256_bytes(doc_bytes)

    anyio.run(_run)
    assert state_file.exists()
