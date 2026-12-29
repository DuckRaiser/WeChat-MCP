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
    reset_p0_guard,
)
from wechat_mcp.p0_guard.cli import main as p0_cli_main


@pytest.fixture(autouse=True)
def _restore_mcp_after_test():
    yield
    reset_p0_guard(server_mod.mcp)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_structured_file_card_clues_only_and_wechat4x_fuzzy_time_window_and_budget(
    tmp_path: Path,
) -> None:
    # P1-4: Plain conversational text mentioning a filename MUST NOT become an attachment clue!
    clues = extract_attachment_clues(
        [
            {"sender": "OTHER", "text": "帮我看下报价单.xlsx什么时候发给我"},
            {"sender": "OTHER", "text": "[File] 报价单.xlsx (26 B)"},
            {"sender": "OTHER", "media_type": "file", "filename": "2026顺天...终版.pdf", "size_bytes": 42},
        ]
    )
    assert [c.filename for c in clues] == ["报价单.xlsx", "2026顺天...终版.pdf"]

    file_dir = tmp_path / "msg" / "file" / "2026-12"
    old_dir = tmp_path / "msg" / "file" / "2025-01"
    file_dir.mkdir(parents=True)
    old_dir.mkdir(parents=True)

    xlsx_bytes = b"PK\x03\x04dummy-excel-payload-v1"
    pdf_bytes = b"%PDF-1.7\ndummy-reconciliation-report\n%%EOF"
    f_xlsx = file_dir / "报价单(1).xlsx"
    f_pdf = file_dir / "2026顺天对账单终版.pdf"
    f_old = old_dir / "旧对账单.pdf"
    f_xlsx.write_bytes(xlsx_bytes)
    f_pdf.write_bytes(pdf_bytes)
    f_old.write_bytes(b"%PDF-1.7\nvery-old-file")
    old_ts = time.time() - 86400 * 30
    os.utime(f_old, (old_ts, old_ts))

    # Temp, lock, and 0-byte files ignored.
    (file_dir / "报价单.xlsx.tmp").write_bytes(b"partial")
    (file_dir / "~$报价单.xlsx").write_bytes(b"lock")
    (file_dir / "空文件.pdf").write_bytes(b"")

    res_xlsx = find_local_attachments(tmp_path / "msg", filename_query="报价单.xlsx")
    assert res_xlsx["returned_count"] == 1
    assert res_xlsx["matches"][0]["sha256"] == _sha256_bytes(xlsx_bytes)
    assert res_xlsx["matches"][0]["match_reason"] == "duplicate_suffix_match"

    # P1-4: time_window_sec actually filters old files even when reference_epoch is omitted!
    res_recent = find_local_attachments(tmp_path / "msg", extension=".pdf", time_window_sec=3600)
    assert [m["filename"] for m in res_recent["matches"]] == ["2026顺天对账单终版.pdf"]

    # P2-1: Entry budget truncation surfaces `scan_truncated=True`!
    res_trunc = find_local_attachments(tmp_path / "msg", max_entries_visited=2)
    assert res_trunc["scan_truncated"] is True


def test_l1_stale_size_mismatch_ambiguity_and_dry_run_unknown_size_guards(
    tmp_path: Path,
) -> None:
    d1 = tmp_path / "msg" / "file" / "2026-11"
    d2 = tmp_path / "msg" / "file" / "2026-12"
    d1.mkdir(parents=True)
    d2.mkdir(parents=True)

    # 1. Stale same-named file whose size differs >25% from declared size is REJECTED by L1!
    (d1 / "对账单.pdf").write_bytes(b"short-old")
    clicks: list[str] = []
    ret = AttachmentRetriever(
        tmp_path / "msg",
        allow_click_download=False,
        click_callback=lambda c: (clicks.append(c.filename), True)[1],
    )
    r_stale = ret.retrieve(AttachmentClue(filename="对账单.pdf", declared_size_bytes=5000))
    assert r_stale["retrieval_tier"] == "L3"
    assert r_stale["download_pending"] is True

    # 2. Ambiguous twin matches across folders degrade to L3 `ambiguous_match`!
    (d1 / "重复合同.pdf").write_bytes(b"A" * 200)
    (d2 / "重复合同.pdf").write_bytes(b"B" * 200)
    r_amb = ret.retrieve(AttachmentClue(filename="重复合同.pdf", declared_size_bytes=200))
    assert r_amb["retrieval_tier"] == "L3"
    assert r_amb["pending_reason"] == "ambiguous_match"

    # 3. dry_run=True forces L1-only (0 L2 clicks even when allow_click_download=True)!
    ret_l2 = AttachmentRetriever(
        tmp_path / "msg",
        allow_click_download=True,
        supports_click_download=True,
        click_callback=lambda c: (clicks.append(c.filename), True)[1],
    )
    r_dry = ret_l2.retrieve(
        AttachmentClue(filename="新报价.xlsx", declared_size_bytes=1024), dry_run=True
    )
    assert r_dry["retrieval_tier"] == "L3"
    assert r_dry["pending_reason"] == "dry_run_no_click"
    assert clicks == []

    # 4. Unknown declared size skips L2 click!
    r_unk = ret_l2.retrieve(AttachmentClue(filename="未知大小.zip", declared_size_bytes=None))
    assert r_unk["retrieval_tier"] == "L3"
    assert r_unk["pending_reason"] == "unknown_file_size"
    assert clicks == []

    # 5. Production adapter supports_click_download=False surfaces `click_callback_unavailable`!
    ret_unavail = AttachmentRetriever(
        tmp_path / "msg",
        allow_click_download=True,
        supports_click_download=False,
        click_callback=lambda c: (clicks.append(c.filename), True)[1],
    )
    r_unavail = ret_unavail.retrieve(AttachmentClue(filename="新报价.xlsx", declared_size_bytes=1024))
    assert r_unavail["pending_reason"] == "click_callback_unavailable"
    assert clicks == []


def test_l2_baseline_delta_staged_stability_and_shared_server_cooldown(tmp_path: Path) -> None:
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

    r1 = make_ret().retrieve(AttachmentClue(filename="铝排报价.xlsx", declared_size_bytes=len(final_1)))
    assert r1["retrieval_tier"] == "L2"
    assert r1["sha256"] == _sha256_bytes(final_1)

    # New retriever instance sharing `shared_cd` MUST still enforce remaining cooldown!
    shared_cd.last_click_ts = now[0] - 0.5
    sleeps.clear()
    r2 = make_ret().retrieve(AttachmentClue(filename="交期表.pdf", declared_size_bytes=len(final_2)))
    assert r2["retrieval_tier"] == "L2"
    assert r2["sha256"] == _sha256_bytes(final_2)
    assert sleeps[0] == pytest.approx(2.5)
    assert clicks == ["铝排报价.xlsx", "交期表.pdf"]


def test_l2_timeout_oversize_and_cli_exit_codes_and_mcp_integration(tmp_path: Path) -> None:
    files_dir = tmp_path / "msg" / "file" / "2026-12"
    files_dir.mkdir(parents=True)
    doc_bytes = b"%PDF-1.7\ncontract-2026"
    (files_dir / "年度框架合同.pdf").write_bytes(doc_bytes)
    state_file = tmp_path / "state.json"

    # Timeout & oversize non-blocking L3 degradation
    now = [0.0]
    clicks: list[str] = []
    ret = AttachmentRetriever(
        files_dir,
        allow_click_download=True,
        supports_click_download=True,
        max_click_download_mb=10.0,
        click_download_cooldown_sec=0.0,
        download_timeout_sec=1.0,
        poll_interval_sec=0.25,
        click_callback=lambda c: (clicks.append(c.filename), True)[1],
        clock=lambda: now[0],
        sleep_fn=lambda dt: now.__setitem__(0, now[0] + dt),
    )
    batch_res = ret.retrieve_for_messages(
        [
            {"sender": "OTHER", "text": "[File] 超大包.zip (85.0 MB)"},
            {"sender": "OTHER", "text": "[File] 不落盘.xlsx (1.2 MB)"},
            {"sender": "OTHER", "text": "[File] 年度框架合同.pdf (22 B)"},
        ]
    )
    assert batch_res[0]["pending_reason"] == "exceeds_max_click_download_mb"
    assert batch_res[1]["pending_reason"] == "download_timeout"
    assert batch_res[2]["retrieval_tier"] == "L1"
    assert clicks == ["不落盘.xlsx"]

    # P2-2: CLI returns non-zero exit codes on missing config / invalid config!
    buf_err = io.StringIO()
    assert p0_cli_main(["--find-attachments", "a.pdf"], stdout=buf_err) == 1
    assert json.loads(buf_err.getvalue())["ok"] is False

    buf_bad = io.StringIO()
    assert p0_cli_main(["--policy-mode", "denylist", "--poll-unread-sweep"], stdout=buf_bad) == 2
    assert json.loads(buf_bad.getvalue())["error"] == "invalid_config"

    # Valid CLI + MCP read-only integration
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
        @property
        def supports_click_download(self) -> bool:
            return False

        def capture_sidebar_page(self, page_index: int) -> SidebarFrame | None:
            return SidebarFrame(image=img, rows=(row,), has_more_pages=False, pinned_zone_detected=True) if page_index == 0 else None

        def scroll_sidebar_next_page(self, page_index: int) -> bool:
            return False

        def select_row_and_read_header(self, _row: SidebarRowObservation) -> SelectedChatHeader:
            return SelectedChatHeader(full_header="苏州铜盟&昆山顺天")

        def read_current_chat_messages(self, *, limit: int) -> MessagePageSnapshot:
            _ = limit
            return MessagePageSnapshot(
                messages=({"sender": "OTHER", "time": "16:00", "text": "[File] 年度框架合同.pdf (22 B)"},)
            )

        def click_attachment_card(self, _clue: AttachmentClue) -> bool:
            return False

    out_ok = io.StringIO()
    rc_ok = p0_cli_main(
        [
            "--allow-chats",
            "苏州铜盟&昆山顺天",
            "--state-file",
            str(state_file),
            "--wechat-files-dir",
            str(tmp_path / "msg"),
            "--poll-unread-sweep",
            "--dry-run",
        ],
        radar_adapter=_MiniAdapter(),
        stdout=out_ok,
    )
    assert rc_ok == 0
    assert json.loads(out_ok.getvalue())["status"] == "polled"
    assert not state_file.exists()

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
            assert res_poll.structured_content["chats"]["苏州铜盟&昆山顺天"]["attachments"][0]["sha256"] == _sha256_bytes(doc_bytes)

            res_find = await client.call_tool("find_local_attachments", {"filename_query": "年度框架合同.pdf"})
            assert res_find.is_error is False
            assert res_find.structured_content["returned_count"] == 1

    anyio.run(_run)
    assert state_file.exists()
