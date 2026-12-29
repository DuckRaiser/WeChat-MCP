from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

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
    OpenedChatSnapshot,
    P0GuardConfig,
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


def test_find_local_attachments_wechat4x_layout_fuzzy_duplicate_and_temp_skip(
    tmp_path: Path,
) -> None:
    file_dir = tmp_path / "msg" / "file" / "2026-12"
    attach_dir = tmp_path / "msg" / "attach"
    file_dir.mkdir(parents=True)
    attach_dir.mkdir(parents=True)

    xlsx_bytes = b"PK\x03\x04dummy-excel-payload-v1"
    pdf_bytes = b"%PDF-1.7\ndummy-reconciliation-report\n%%EOF"
    docx_bytes = b"PK\x03\x04dummy-word-contract"
    csv_bytes = b"sku,qty,price\nAL-1500,12,48.5\n"

    f_xlsx = file_dir / "报价单(1).xlsx"
    f_pdf = file_dir / "2026顺天对账单终版.pdf"
    f_docx = attach_dir / "供货协议.docx"
    f_csv = file_dir / "排产清单.csv"
    f_xlsx.write_bytes(xlsx_bytes)
    f_pdf.write_bytes(pdf_bytes)
    f_docx.write_bytes(docx_bytes)
    f_csv.write_bytes(csv_bytes)

    # Temp, hidden, lock, and 0-byte files must NEVER be returned!
    (file_dir / "报价单.xlsx.tmp").write_bytes(b"partial")
    (file_dir / "报价单.xlsx.part").write_bytes(b"partial")
    (file_dir / "~$报价单.xlsx").write_bytes(b"office-lock")
    (file_dir / "空文件.pdf").write_bytes(b"")

    # Duplicate suffix match: 报价单.xlsx -> 报价单(1).xlsx
    res_xlsx = find_local_attachments(tmp_path / "msg", filename_query="报价单.xlsx")
    assert res_xlsx["ok"] is True
    assert res_xlsx["download_pending"] is False
    assert res_xlsx["returned_count"] == 1
    hit = res_xlsx["matches"][0]
    assert hit["path"] == str(f_xlsx.resolve())
    assert hit["size_bytes"] == len(xlsx_bytes)
    assert hit["sha256"] == _sha256_bytes(xlsx_bytes)
    assert hit["match_reason"] == "duplicate_suffix_match"
    assert hit["retrieval_tier"] == "L1"
    assert hit["download_pending"] is False

    # OCR ellipsis truncation match
    res_pdf = find_local_attachments(tmp_path / "msg", filename_query="2026顺天...终版.pdf")
    assert res_pdf["returned_count"] == 1
    assert res_pdf["matches"][0]["filename"] == "2026顺天对账单终版.pdf"
    assert res_pdf["matches"][0]["sha256"] == _sha256_bytes(pdf_bytes)

    # Word & CSV exact matches
    assert find_local_attachments(tmp_path / "msg", filename_query="供货协议.docx")["returned_count"] == 1
    assert find_local_attachments(tmp_path / "msg", filename_query="排产清单.csv")["returned_count"] == 1

    # Missing file -> download_pending=True
    res_miss = find_local_attachments(tmp_path / "msg", filename_query="未下载的大图纸.pdf")
    assert res_miss["returned_count"] == 0
    assert res_miss["download_pending"] is True


def test_three_tier_attachments_l1_hit_and_default_switch_off_l3(tmp_path: Path) -> None:
    files_dir = tmp_path / "msg" / "file" / "2026-12"
    files_dir.mkdir(parents=True)
    payload = b"%PDF-1.7\nready-on-disk"
    target = files_dir / "对账单.pdf"
    target.write_bytes(payload)

    clicks: list[str] = []

    def click_cb(clue: AttachmentClue) -> bool:
        clicks.append(clue.filename)
        return True

    # Default allow_click_download=False
    retriever = AttachmentRetriever(files_dir, click_callback=click_cb)

    # 1. L1 direct hit -> click callback called 0 times.
    r_l1 = retriever.retrieve(AttachmentClue(filename="对账单.pdf"))
    assert r_l1["retrieval_tier"] == "L1"
    assert r_l1["download_pending"] is False
    assert r_l1["sha256"] == _sha256_bytes(payload)
    assert clicks == []

    # 2. Default allow_click_download=False + L1 miss -> L3 with 0 clicks!
    r_l3 = retriever.retrieve(AttachmentClue(filename="未落盘方案.pptx", declared_size_bytes=500_000))
    assert r_l3["retrieval_tier"] == "L3"
    assert r_l3["download_pending"] is True
    assert r_l3["path"] is None
    assert r_l3["pending_reason"] == "click_download_disabled"
    assert clicks == []


def test_three_tier_attachments_l2_staged_write_stability_and_cooldown(tmp_path: Path) -> None:
    files_dir = tmp_path / "msg" / "file" / "2026-12"
    files_dir.mkdir(parents=True)

    now = [100.0]
    sleeps: list[float] = []
    clicks: list[str] = []
    staged_polls: dict[str, int] = {}

    final_bytes_1 = b"chunk-1-header|" + b"chunk-2-body-complete"
    final_bytes_2 = b"second-file-complete-payload"

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt
        # Simulate staged async disk writes while retriever polls!
        for fname, final_data in (("铝排报价.xlsx", final_bytes_1), ("交期表.pdf", final_bytes_2)):
            if fname in staged_polls:
                staged_polls[fname] += 1
                step = staged_polls[fname]
                tmp_part = files_dir / f"{fname}.part"
                real_path = files_dir / fname
                if step == 1:
                    tmp_part.write_bytes(final_data[:6])  # .part must be ignored
                elif step == 2:
                    if tmp_part.exists():
                        tmp_part.unlink()
                    real_path.write_bytes(final_data[:10])  # still growing!
                elif step == 3:
                    real_path.write_bytes(final_data)  # final size reached
                # step >= 4: size unchanged -> stability confirmed!

    def click_cb(clue: AttachmentClue) -> bool:
        clicks.append(clue.filename)
        staged_polls[clue.filename] = 0
        return True

    retriever = AttachmentRetriever(
        files_dir,
        allow_click_download=True,
        max_click_download_mb=20.0,
        click_download_cooldown_sec=2.0,
        download_timeout_sec=10.0,
        poll_interval_sec=0.25,
        stability_checks=2,
        click_callback=click_cb,
        clock=fake_clock,
        sleep_fn=fake_sleep,
    )

    r1 = retriever.retrieve(AttachmentClue(filename="铝排报价.xlsx", declared_size_bytes=len(final_bytes_1)))
    assert r1["retrieval_tier"] == "L2"
    assert r1["download_pending"] is False
    assert r1["sha256"] == _sha256_bytes(final_bytes_1)
    assert r1["size_bytes"] == len(final_bytes_1)

    # Trigger second file immediately after first click timestamp reset to test cooldown enforcement.
    # Back-date now slightly relative to last_click_ts so cooldown gap triggers cleanly.
    retriever._last_click_ts = now[0] - 0.5
    sleeps.clear()
    r2 = retriever.retrieve(AttachmentClue(filename="交期表.pdf", declared_size_bytes=len(final_bytes_2)))
    assert r2["retrieval_tier"] == "L2"
    assert r2["download_pending"] is False
    assert r2["sha256"] == _sha256_bytes(final_bytes_2)
    assert clicks == ["铝排报价.xlsx", "交期表.pdf"]
    assert sleeps[0] == pytest.approx(1.5)


def test_three_tier_attachments_l2_timeout_and_size_cap_degrade_to_l3_nonblocking(
    tmp_path: Path,
) -> None:
    files_dir = tmp_path / "msg" / "file" / "2026-12"
    files_dir.mkdir(parents=True)
    (files_dir / "后续正常文件.pdf").write_bytes(b"%PDF-1.7\nok")

    now = [0.0]
    clicks: list[str] = []

    def fake_sleep(dt: float) -> None:
        now[0] += dt

    retriever = AttachmentRetriever(
        files_dir,
        allow_click_download=True,
        max_click_download_mb=10.0,
        click_download_cooldown_sec=0.0,
        download_timeout_sec=1.0,
        poll_interval_sec=0.25,
        click_callback=lambda clue: (clicks.append(clue.filename), True)[1],
        clock=lambda: now[0],
        sleep_fn=fake_sleep,
    )

    messages = [
        {"sender": "OTHER", "text": "[File] 超大视频包.zip (85.0 MB)"},
        {"sender": "OTHER", "text": "[File] 永不落盘.xlsx (1.2 MB)"},
        {"sender": "OTHER", "text": "[File] 后续正常文件.pdf (12 KB)"},
    ]
    clues = extract_attachment_clues(messages)
    assert len(clues) == 3

    results = retriever.retrieve_for_messages(messages)
    assert len(results) == 3

    # 1. Exceeds max_click_download_mb -> L3 directly, 0 click!
    assert results[0]["retrieval_tier"] == "L3"
    assert results[0]["download_pending"] is True
    assert results[0]["pending_reason"] == "exceeds_max_click_download_mb"
    assert "超大视频包.zip" not in clicks

    # 2. Click triggered but timed out -> L3 cleanly, non-blocking!
    assert results[1]["retrieval_tier"] == "L3"
    assert results[1]["download_pending"] is True
    assert results[1]["pending_reason"] == "download_timeout"
    assert clicks == ["永不落盘.xlsx"]

    # 3. Subsequent message in same batch still succeeds at L1!
    assert results[2]["retrieval_tier"] == "L1"
    assert results[2]["download_pending"] is False


def test_cli_and_mcp_p0_tools_offline_integration(tmp_path: Path) -> None:
    files_dir = tmp_path / "msg" / "file" / "2026-12"
    files_dir.mkdir(parents=True)
    doc_bytes = b"%PDF-1.7\ncontract-2026"
    (files_dir / "年度框架合同.pdf").write_bytes(doc_bytes)
    state_file = tmp_path / "state.json"

    # Build a synthetic unread page with 1 whitelisted unread row containing a file message.
    img = Image.new("RGB", (320, 200), (45, 45, 46))
    draw = ImageDraw.Draw(img)
    draw.rectangle((14, 24, 58, 68), fill=(88, 128, 178))
    draw.rectangle((70, 28, 220, 40), fill=(225, 225, 228))
    draw.ellipse((53, 20, 63, 30), fill=(250, 81, 81))  # muted red dot

    row = SidebarRowObservation(
        raw_title="苏州铜盟&昆山顺天",
        row_rect=BoxRect(0, 12, 320, 68),
        avatar_rect=BoxRect(14, 24, 44, 44),
        is_pinned=True,
    )

    class _MiniAdapter:
        def capture_sidebar_page(self, page_index: int) -> SidebarFrame | None:
            return SidebarFrame(image=img, rows=(row,), has_more_pages=False) if page_index == 0 else None

        def scroll_sidebar_next_page(self, page_index: int) -> bool:
            return False

        def click_and_read_chat(self, _row: SidebarRowObservation, *, limit: int) -> OpenedChatSnapshot:
            _ = limit
            return OpenedChatSnapshot(
                full_header="苏州铜盟&昆山顺天",
                messages=({"sender": "OTHER", "time": "16:00", "text": "[File] 年度框架合同.pdf (2 KB)"},),
            )

        def click_attachment_card(self, _clue: AttachmentClue) -> bool:
            return False

    # 1. Standalone CLI --find-attachments
    out_buf = io.StringIO()
    rc = p0_cli_main(
        ["--wechat-files-dir", str(tmp_path / "msg"), "--find-attachments", "年度框架合同.pdf"],
        stdout=out_buf,
    )
    assert rc == 0
    cli_found = json.loads(out_buf.getvalue())
    assert cli_found["returned_count"] == 1
    assert cli_found["matches"][0]["sha256"] == _sha256_bytes(doc_bytes)

    # 2. Standalone CLI --poll-unread-sweep --dry-run
    out_sweep = io.StringIO()
    rc2 = p0_cli_main(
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
        stdout=out_sweep,
    )
    assert rc2 == 0
    sweep_res = json.loads(out_sweep.getvalue())
    assert sweep_res["status"] == "polled"
    assert sweep_res["chats"]["苏州铜盟&昆山顺天"]["attachments"][0]["retrieval_tier"] == "L1"
    assert not state_file.exists()

    # 3. MCP Client calls to poll_unread_sweep & find_local_attachments in --read-only mode!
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
            poll_payload = dict(res_poll.structured_content)
            assert poll_payload["status"] == "polled"
            assert poll_payload["chats"]["苏州铜盟&昆山顺天"]["attachments"][0]["sha256"] == _sha256_bytes(doc_bytes)

            res_find = await client.call_tool("find_local_attachments", {"filename_query": "年度框架合同.pdf"})
            find_payload = dict(res_find.structured_content)
            assert find_payload["returned_count"] == 1

    anyio.run(_run)
    assert state_file.exists()
