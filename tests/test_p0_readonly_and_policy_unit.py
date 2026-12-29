from __future__ import annotations

import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

import anyio
from mcp import Client, StdioServerParameters
import pytest
import Quartz

import wechat_mcp.mcp_server as server_mod
import wechat_mcp.wechat_accessibility as wx_ax
from wechat_mcp.p0_guard import (
    ChatAllowlist,
    ChatRule,
    GuiLockUnavailableError,
    P0GuardConfig,
    STRICT_READ_ONLY_BASE_TOOLS,
    apply_p0_guard,
    build_p0_config,
    configure_mcp_server_from_args,
    configure_mcp_server_from_env,
    effective_readonly_tools,
    load_allowlist_file,
    normalize_chat_name,
    reset_p0_guard,
)
import wechat_mcp.p0_guard.gui_lock as gui_lock_mod


def _extract_payload(call_result) -> dict:
    if getattr(call_result, "structured_content", None):
        return dict(call_result.structured_content)
    blocks = [c.text for c in call_result.content if hasattr(c, "text")]
    assert blocks
    return json.loads(blocks[0])


@pytest.fixture(autouse=True)
def _restore_mcp_server_after_test():
    yield
    reset_p0_guard(server_mod.mcp)


def test_global_offline_guard_blocks_real_wechat_and_container_access() -> None:
    with pytest.raises(RuntimeError, match="BLOCKED BY OFFLINE TEST GUARD"):
        Quartz.CGWindowListCreateImage(None, 0, 0, 0)
    with pytest.raises(RuntimeError, match="BLOCKED BY OFFLINE TEST GUARD"):
        Quartz.CGEventPost(0, None)
    with pytest.raises(RuntimeError, match="BLOCKED BY OFFLINE TEST GUARD"):
        Quartz.CGEventPostToPid(123, None)
    with pytest.raises(RuntimeError, match="BLOCKED BY OFFLINE TEST GUARD"):
        subprocess.run(["/usr/sbin/screencapture", "-x", "/tmp/x.png"], check=False)
    with pytest.raises(RuntimeError, match="BLOCKED BY OFFLINE TEST GUARD"):
        subprocess.run(["osascript", "-e", "return 1"], check=False)
    with pytest.raises(RuntimeError, match="BLOCKED BY OFFLINE TEST GUARD"):
        os.listdir(os.path.expanduser("~/Library/Containers/com.tencent.xinWeChat"))


def test_strict_readonly_profile_strips_write_and_high_side_effect_tools_with_is_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_hits: list[str] = []
    monkeypatch.setattr(server_mod, "send_messages", lambda msgs: write_hits.append("send") or msgs)
    monkeypatch.setattr(server_mod, "_publish_moment", lambda **_kw: write_hits.append("pub") or {})

    cfg = build_p0_config(read_only=True, env={})
    apply_p0_guard(server_mod.mcp, cfg)

    with pytest.raises(PermissionError, match="read_only_violation"):
        server_mod.mcp._tool_manager.add_tool(lambda: {"ok": True}, name="sneaky_write_tool")

    async def _run() -> None:
        async with Client(server_mod.mcp) as client:
            by_name = {t.name: t for t in (await client.list_tools()).tools}
            assert set(by_name.keys()) == STRICT_READ_ONLY_BASE_TOOLS
            assert by_name["poll_unread_sweep"].annotations.idempotent_hint is False
            assert by_name["poll_pinned_whitelist"].annotations.idempotent_hint is False

            for blocked in (
                "reply_to_messages_by_chat",
                "forward_message_by_chat",
                "edit_contact_info",
                "edit_group_chat_info",
                "add_contact_by_wechat_id",
                "interact_moment",
                "publish_moment",
                "download_chat_media",
                "read_chat_link",
                "search_chat_messages",
                "search_chat_history",
                "read_moments",
                "fetch_messages_by_chat",
                "get_chat_info",
                "find_local_attachments",
                "future_unknown_tool",
            ):
                res = await client.call_tool(blocked, {"chat_name": "x"})
                assert res.is_error is True
                assert _extract_payload(res)["error"] == "read_only_violation"

    anyio.run(_run)
    assert write_hits == []


def test_compat_readonly_forbids_cmd_f_and_verifies_fresh_header_before_body_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-4 & P0-5: compat mode NEVER invokes Cmd+F and NEVER reads body before fresh Header auth."""
    from conftest import make_dark_wechat_window, make_snapshot, paint_text_box
    from wechat_mcp.wechat_vision import OCRTextBox, Rect, detect_main_window_layout

    cmd_f_calls: list[str] = []
    body_reads: list[dict] = []
    clicks: list[tuple[float, float]] = []

    img = make_dark_wechat_window(960, 720, nav_x=60, sidebar_x=300, header_y=51, composer_y=580)
    box = OCRTextBox("苏州铜盟&昆山顺天", Rect(122, 67, 116, 16), 0.99)
    paint_text_box(img, box.rect, (225, 225, 228))
    snap = make_snapshot(img, bounds=Rect(0, 0, 960, 720), window_id=101)
    layout = detect_main_window_layout(snap.image_1x)

    state = {"active_header": "其他群"}
    monkeypatch.setattr(server_mod, "open_chat_for_contact", lambda name: cmd_f_calls.append(name))
    monkeypatch.setattr(server_mod, "get_current_chat_name", lambda: state["active_header"])
    monkeypatch.setattr(wx_ax, "invalidate_main_window_cache", lambda: None)
    monkeypatch.setattr(wx_ax, "get_or_capture_main_window", lambda: (101, snap, layout))
    monkeypatch.setattr(wx_ax, "ocr_region", lambda _sn, _rect, **_kw: [box])
    monkeypatch.setattr(wx_ax, "click_screen_point", lambda x, y: clicks.append((x, y)))
    monkeypatch.setattr(
        server_mod,
        "fetch_messages_page",
        lambda **kw: (
            body_reads.append(dict(kw))
            or {"messages": [{"sender": "OTHER", "text": "报价"}], "returned_count": 1, "offset": 0, "limit": kw["limit"], "has_more": False, "next_offset": None}
        ),
    )

    cfg = P0GuardConfig(
        read_only=True,
        read_only_profile="compat",
        allowlist=ChatAllowlist(
            [ChatRule("苏州铜盟&昆山顺天"), ChatRule("未在侧栏的允许群")], mode="allowlist"
        ),
        wechat_files_dir=tmp_path,
        max_messages_per_chat=25,
    )
    apply_p0_guard(server_mod.mcp, cfg)

    async def _run() -> None:
        async with Client(server_mod.mcp) as client:
            assert set(t.name for t in (await client.list_tools()).tools) == effective_readonly_tools(cfg)

            # 1. Allowed chat NOT visible in sidebar -> fails cleanly with 0 Cmd+F & 0 body reads!
            r_not_vis = await client.call_tool(
                "fetch_messages_by_chat", {"chat_name": "未在侧栏的允许群"}
            )
            assert r_not_vis.is_error is True
            assert _extract_payload(r_not_vis)["error"] == "chat_not_visible_in_sidebar"
            assert cmd_f_calls == []
            assert body_reads == []

            # 2. Visible row clicked, but opened Header is a DIFFERENT chat (even another allowed or unauthorized one) ->
            #    rejected BEFORE fetch_messages_page (0 body reads)!
            state["active_header"] = "未在侧栏的允许群"
            r_wrong = await client.call_tool(
                "fetch_messages_by_chat", {"chat_name": "苏州铜盟&昆山顺天"}
            )
            assert r_wrong.is_error is True
            assert _extract_payload(r_wrong)["error"] == "chat_not_allowed"
            assert body_reads == []

            # 3. Exceeding server cap `max_messages_per_chat=25` -> privilege_escalation_denied!
            r_cap = await client.call_tool(
                "fetch_messages_by_chat", {"chat_name": "苏州铜盟&昆山顺天", "limit": 50}
            )
            assert r_cap.is_error is True
            assert _extract_payload(r_cap)["error"] == "privilege_escalation_denied"

            # 4. Matching fresh Header -> reads body with expand_forwarded=False, transcribe_voice=False & bounded max_scrolls!
            state["active_header"] = "苏州铜盟&昆山顺天"
            r_ok = await client.call_tool(
                "fetch_messages_by_chat",
                {"chat_name": "苏州铜盟&昆山顺天", "limit": 10, "expand_forwarded": True, "transcribe_voice": True},
            )
            assert r_ok.is_error is False
            assert len(body_reads) == 1
            assert body_reads[0]["limit"] == 10
            assert body_reads[0]["offset"] == 0
            assert body_reads[0]["expand_forwarded"] is False
            assert body_reads[0]["transcribe_voice"] is False
            assert isinstance(body_reads[0]["max_scrolls"], int) and 2 <= body_reads[0]["max_scrolls"] <= 40
            assert cmd_f_calls == []

    anyio.run(_run)


def test_p0_6_client_escalation_session_scoped_attachments_and_pinned_cap(tmp_path: Path) -> None:
    cfg = P0GuardConfig(
        read_only=True,
        allowlist=ChatAllowlist([ChatRule(f"允许群{i}") for i in range(12)], mode="allowlist"),
        wechat_files_dir=tmp_path,
        allow_click_download=False,
        max_scroll_pages=2,
        stop_after_clean_rows=3,
        max_chats_per_poll=2,
        max_messages_per_chat=20,
        max_click_download_mb=10.0,
        click_download_cooldown_sec=3.0,
        download_timeout_sec=10.0,
    )
    apply_p0_guard(server_mod.mcp, cfg)

    async def _run() -> None:
        async with Client(server_mod.mcp) as client:
            by_name = {t.name: t for t in (await client.list_tools()).tools}
            for tool_name in ("poll_unread_sweep", "poll_pinned_whitelist", "find_local_attachments"):
                props = set(by_name[tool_name].input_schema.get("properties", {}).keys())
                assert not (props & {"state_file", "title_cache_file", "wechat_files_dir", "files_dir"})

            # P0-6: find_local_attachments requires authorized chat_name when policy active!
            r_no_chat = await client.call_tool("find_local_attachments", {"filename_query": "a.pdf"})
            assert r_no_chat.is_error is True
            assert _extract_payload(r_no_chat)["error"] == "chat_not_allowed"

            r_bad_chat = await client.call_tool(
                "find_local_attachments", {"chat_name": "未授权群", "filename_query": "a.pdf"}
            )
            assert r_bad_chat.is_error is True
            assert _extract_payload(r_bad_chat)["error"] == "chat_not_allowed"

            # Escalating time_window_sec beyond server bound -> privilege_escalation_denied!
            r_big_win = await client.call_tool(
                "find_local_attachments",
                {"chat_name": "允许群0", "time_window_sec": 999999.0},
            )
            assert r_big_win.is_error is True
            assert _extract_payload(r_big_win)["error"] == "privilege_escalation_denied"

            # Escalating message_limit / max_chats_per_poll / L2 -> privilege_escalation_denied!
            for bad_args in (
                {"max_scroll_pages": 5},
                {"max_chats_per_poll": 5},
                {"message_limit": 50},
                {"allow_click_download": True},
                {"max_click_download_mb": 100.0},
                {"click_download_cooldown_sec": 0.5},
                {"download_timeout_sec": 60.0},
            ):
                res = await client.call_tool("poll_unread_sweep", bad_args)
                assert res.is_error is True
                assert _extract_payload(res)["error"] == "privilege_escalation_denied"

    anyio.run(_run)


def test_p0_8_main_module_entry_shares_exact_same_singleton_gui_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-8: `python -m wechat_mcp.mcp_server` (__main__) and p0_guard share ONE lock object!"""
    monkeypatch.setattr(sys, "argv", ["wechat-mcp", "--transport", "stdio", "--read-only"])
    import mcp.server.mcpserver as mcp_srv_mod

    monkeypatch.setattr(mcp_srv_mod.MCPServer, "run", lambda self, **_kw: None)
    main_ns = runpy.run_module("wechat_mcp.mcp_server", run_name="__main__")
    assert main_ns["_WECHAT_GUI_LOCK"] is server_mod._WECHAT_GUI_LOCK
    assert main_ns["mcp"]._tool_manager._p0_gui_lock_factory is main_ns["_run_serialized"]

    # Fail-closed when no GUI lock is registered!
    orig_reg = gui_lock_mod._REGISTERED_GUI_LOCK_CM
    try:
        gui_lock_mod._REGISTERED_GUI_LOCK_CM = None
        with pytest.raises(GuiLockUnavailableError):
            apply_p0_guard(server_mod.mcp, P0GuardConfig(read_only=True))
    finally:
        gui_lock_mod._REGISTERED_GUI_LOCK_CM = orig_reg


def test_p1_7_hybrid_env_plus_cli_startup_and_direct_import_fail_closed(tmp_path: Path) -> None:
    deny_file = tmp_path / "deny.yaml"
    deny_file.write_text("mode: denylist\nexcluded_chats: [私人财务群]\n", encoding="utf-8")

    # Partial env: WECHAT_MCP_READ_ONLY=1 + WECHAT_MCP_POLICY_MODE=denylist (no file yet).
    partial_env = {"WECHAT_MCP_READ_ONLY": "1", "WECHAT_MCP_POLICY_MODE": "denylist"}
    # Does NOT crash at import time, immediately strips write tools, and fails closed if called directly!
    assert configure_mcp_server_from_env(server_mod.mcp, env=partial_env) is None

    async def _check_fail_closed() -> None:
        async with Client(server_mod.mcp) as client:
            listed = {t.name for t in (await client.list_tools()).tools}
            assert listed == STRICT_READ_ONLY_BASE_TOOLS
            r = await client.call_tool("list_recent_chats", {})
            assert r.is_error is True
            assert _extract_payload(r)["error"] == "invalid_config"

    anyio.run(_check_fail_closed)

    # Merging CLI --deny-chats-file completes the config cleanly!
    import argparse
    from wechat_mcp.p0_guard.cli import add_p0_cli_arguments

    parser = argparse.ArgumentParser()
    add_p0_cli_arguments(parser)
    args = parser.parse_args(["--deny-chats-file", str(deny_file)])
    merged_cfg = configure_mcp_server_from_args(server_mod.mcp, args, env=partial_env)
    assert merged_cfg.read_only is True
    assert merged_cfg.allowlist is not None
    assert merged_cfg.allowlist.mode == "denylist"


def test_p0_7_strict_yaml_single_quote_empty_inline_allow_empty_denylist_and_mode_check(
    tmp_path: Path,
) -> None:
    # 1. Invalid single-quoted trailing junk & empty inline list items -> ValueError!
    for bad_yaml in (
        "mode: allowlist\nchats: ['a'junk]\n",
        "mode: allowlist\nchats: [a, , b]\n",
        "mode: allowlist\nchats: [, a]\n",
        "mode: allowlist\nchats: [a,]\n",
    ):
        p = tmp_path / "bad.yaml"
        p.write_text(bad_yaml, encoding="utf-8")
        with pytest.raises(ValueError):
            load_allowlist_file(p)

    # 2. Explicit `allow_empty_denylist: true` in file MUST survive build_p0_config!
    empty_ok = tmp_path / "empty_ok.yaml"
    empty_ok.write_text(
        "mode: denylist\nallow_empty_denylist: true\nexcluded_chats: []\n", encoding="utf-8"
    )
    cfg = build_p0_config(deny_chats_file=empty_ok, env={})
    assert cfg.allowlist is not None
    assert cfg.allowlist.mode == "denylist"
    assert cfg.allowlist.allow_empty_denylist is True

    # 3. Passing an allowlist file to --deny-chats-file MUST raise ValueError (never silently drop)!
    allow_file = tmp_path / "allow.yaml"
    allow_file.write_text("mode: allowlist\nchats: [苏州铜盟&昆山顺天]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected 'denylist'"):
        build_p0_config(deny_chats_file=allow_file, env={})


def test_p0_3_and_p0_5_exact_header_rejects_truncation_and_whitelists_uncertain_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # P0-3: With a single exact allowlist rule, truncated Header MUST be rejected by evaluate_header!
    pol = ChatAllowlist(
        [ChatRule("苏州铜盟&昆山顺天", prefix_matches=("苏州铜盟&昆山",))],
        mode="allowlist",
    )
    assert pol.evaluate("苏州铜盟&昆山...").allowed is True  # sidebar candidate ok
    assert pol.evaluate_header("苏州铜盟&昆山...").allowed is False
    assert pol.evaluate_header("苏州铜盟&昆山...").reason == "truncated_header_rejected"
    assert pol.evaluate_header("苏州铜盟&昆山二期").allowed is False  # prefix cannot pass exact Header!
    assert pol.evaluate_header("苏州铜盟&昆山顺天").allowed is True

    # P0-5: Uncertain/truncated sidebar rows & error payloads use strict field whitelists!
    filtered = pol.filter_recent_chats_payload(
        {
            "ok": True,
            "current_chat": "苏州铜盟&昆山...",
            "recent_chats": [
                {
                    "chat_name": "苏州铜盟&昆山...",
                    "time": "14:20",
                    "preview": "可能属于碰撞群的敏感预览",
                    "unread": True,
                    "mentioned_me": True,
                    "extra_secret": "leak",
                },
                {
                    "chat_name": "苏州铜盟&昆山顺天",
                    "time": "14:15",
                    "preview": "正常预览",
                    "unread": False,
                    "extra_secret": "stripped",
                },
            ],
            "returned_count": 2,
            "scanned_count": 30,
            "has_more": True,
        }
    )
    assert filtered["current_chat"] is None
    r_uncertain = filtered["recent_chats"][0]
    assert set(r_uncertain.keys()) == {"chat_name", "canonical_name", "unread", "preview", "preview_redacted"}
    assert r_uncertain["preview"] is None
    assert "extra_secret" not in filtered["recent_chats"][1]

    err_clean = pol.sanitize_error_payload(
        {
            "ok": False,
            "error": "chat_not_found",
            "leaked_field": "secret_group",
            "candidates": {"group_chats": ["苏州铜盟&昆山顺天", "机密群"]},
        }
    )
    assert "leaked_field" not in err_clean
    assert err_clean["candidates"] == {"group_chats": ["苏州铜盟&昆山顺天"]}
    assert normalize_chat_name("佰润 — 顺天...") == ("佰润-顺天", True)
