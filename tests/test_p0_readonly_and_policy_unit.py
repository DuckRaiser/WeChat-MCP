from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import anyio
from mcp import Client, StdioServerParameters
import pytest
import Quartz

import wechat_mcp.mcp_server as server_mod
from wechat_mcp.p0_guard import (
    ChatAllowlist,
    ChatRule,
    P0GuardConfig,
    STRICT_READ_ONLY_BASE_TOOLS,
    apply_p0_guard,
    build_p0_config,
    effective_readonly_tools,
    load_allowlist_file,
    normalize_chat_name,
    reset_p0_guard,
)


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
    monkeypatch.setattr(server_mod, "download_chat_media_from_open_chat", lambda **_kw: write_hits.append("dl") or {})
    monkeypatch.setattr(server_mod, "read_chat_link_from_open_chat", lambda *_a, **_kw: write_hits.append("link") or {})
    monkeypatch.setattr(server_mod, "search_chat_messages_workflow", lambda **_kw: write_hits.append("search") or {})

    # Strict profile without --wechat-files-dir: find_local_attachments is NOT registered (P0-6)!
    cfg = build_p0_config(read_only=True, env={})
    apply_p0_guard(server_mod.mcp, cfg)

    with pytest.raises(PermissionError, match="read_only_violation"):
        server_mod.mcp._tool_manager.add_tool(lambda: {"ok": True}, name="sneaky_write_tool")

    async def _run() -> None:
        async with Client(server_mod.mcp) as client:
            tools = await client.list_tools()
            by_name = {t.name: t for t in tools.tools}
            assert set(by_name.keys()) == STRICT_READ_ONLY_BASE_TOOLS
            assert "find_local_attachments" not in by_name
            # P1-3: radar tools are NOT marked idempotent.
            assert by_name["poll_unread_sweep"].annotations.idempotent_hint is False
            assert by_name["poll_pinned_whitelist"].annotations.idempotent_hint is False

            # All write AND high-side-effect upstream tools are physically blocked with isError=True!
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
                payload = _extract_payload(res)
                assert payload["ok"] is False
                assert payload["error"] == "read_only_violation"

    anyio.run(_run)
    assert write_hits == []


def test_compat_readonly_profile_forces_zero_side_effects_and_verifies_post_nav_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetch_args: list[tuple[bool, bool]] = []
    nav_target = {"actual": "苏州铜盟&昆山顺天"}

    monkeypatch.setattr(server_mod, "_resolve_or_open_chat", lambda _name: (nav_target["actual"], None))
    monkeypatch.setattr(
        server_mod,
        "fetch_messages_page",
        lambda limit=50, offset=0, expand_forwarded=True, transcribe_voice=True: (
            fetch_args.append((expand_forwarded, transcribe_voice))
            or {"messages": [{"sender": "OTHER", "text": "报价单"}], "returned_count": 1, "offset": 0, "limit": limit, "has_more": False, "next_offset": None}
        ),
    )

    cfg = P0GuardConfig(
        read_only=True,
        read_only_profile="compat",
        allowlist=ChatAllowlist([ChatRule("苏州铜盟&昆山顺天")], mode="allowlist"),
        wechat_files_dir=tmp_path,
    )
    apply_p0_guard(server_mod.mcp, cfg)

    async def _run() -> None:
        async with Client(server_mod.mcp) as client:
            by_name = {t.name: t for t in (await client.list_tools()).tools}
            assert set(by_name.keys()) == effective_readonly_tools(cfg)
            assert "fetch_messages_by_chat" in by_name
            assert "get_chat_info" in by_name
            assert "find_local_attachments" in by_name
            assert by_name["find_local_attachments"].annotations.idempotent_hint is True
            assert "download_chat_media" not in by_name
            assert "read_chat_link" not in by_name
            assert "search_chat_messages" not in by_name

            # Compat forces expand_forwarded=False and transcribe_voice=False even if caller asks True!
            res = await client.call_tool(
                "fetch_messages_by_chat",
                {"chat_name": "苏州铜盟&昆山顺天", "expand_forwarded": True, "transcribe_voice": True},
            )
            assert res.is_error is False
            assert fetch_args == [(False, False)]

            # P0-5: If navigation landed on a non-whitelisted chat, post-navigation check rejects it!
            nav_target["actual"] = "私人敏感群"
            res_mismatch = await client.call_tool(
                "fetch_messages_by_chat", {"chat_name": "苏州铜盟&昆山顺天"}
            )
            assert res_mismatch.is_error is True
            p_mis = _extract_payload(res_mismatch)
            assert p_mis["error"] == "chat_not_allowed"
            assert p_mis["reason"] == "post_navigation_header_mismatch"

    anyio.run(_run)


def test_p0_client_privilege_escalation_is_blocked(tmp_path: Path) -> None:
    cfg = P0GuardConfig(
        read_only=True,
        allowlist=ChatAllowlist([ChatRule("苏州铜盟&昆山顺天")], mode="allowlist"),
        wechat_files_dir=tmp_path,
        allow_click_download=False,
        max_scroll_pages=2,
        stop_after_clean_rows=3,
        max_chats_per_poll=5,
        max_click_download_mb=10.0,
        click_download_cooldown_sec=3.0,
        download_timeout_sec=10.0,
    )
    apply_p0_guard(server_mod.mcp, cfg)

    async def _run() -> None:
        async with Client(server_mod.mcp) as client:
            by_name = {t.name: t for t in (await client.list_tools()).tools}
            # P0-6: No file-path override parameters exposed on any P0 MCP tool!
            for tool_name in ("poll_unread_sweep", "poll_pinned_whitelist", "find_local_attachments"):
                props = set(by_name[tool_name].input_schema.get("properties", {}).keys())
                assert not (props & {"state_file", "title_cache_file", "wechat_files_dir", "files_dir"})

            # Attempting to widen server caps or turn on disabled L2 is rejected with is_error=True!
            for bad_args in (
                {"max_scroll_pages": 5},
                {"max_chats_per_poll": 20},
                {"allow_click_download": True},
                {"max_click_download_mb": 100.0},
                {"click_download_cooldown_sec": 0.5},
                {"download_timeout_sec": 60.0},
            ):
                res = await client.call_tool("poll_unread_sweep", bad_args)
                assert res.is_error is True
                payload = _extract_payload(res)
                assert payload["error"] == "privilege_escalation_denied"

    anyio.run(_run)


def test_env_auto_mount_protects_direct_import_and_stdio_process() -> None:
    # P1-7: Importing wechat_mcp.mcp_server directly (without calling main()) still enforces WECHAT_MCP_READ_ONLY!
    env = {**os.environ, "WECHAT_MCP_READ_ONLY": "1"}
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import anyio, json, wechat_mcp.mcp_server as m; "
            "names = sorted(t.name for t in anyio.run(m.mcp.list_tools)); "
            "print(json.dumps(names))",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    imported_names = set(json.loads(proc.stdout.strip()))
    assert imported_names == STRICT_READ_ONLY_BASE_TOOLS

    # Stdio process handshake with --read-only
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "wechat_mcp.mcp_server", "--transport", "stdio", "--read-only"],
    )

    async def _run() -> None:
        async with Client(params) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            assert names == STRICT_READ_ONLY_BASE_TOOLS

    anyio.run(_run)


def test_strict_yaml_json_parser_and_schema_reject_silent_drops(tmp_path: Path) -> None:
    # 1. Same-indent sequence under deny_chats parses properly (P0-7 fix!)
    same_indent = tmp_path / "same_indent.yaml"
    same_indent.write_text(
        'mode: denylist\ndeny_chats:\n- canonical_name: "私人财务群"\n  aliases: ["财务\\"A,B\\"", A:B]\n',
        encoding="utf-8",
    )
    pol = load_allowlist_file(same_indent)
    assert pol.mode == "denylist"
    assert pol.evaluate("私人财务群").allowed is False
    assert pol.evaluate('财务"A,B"').allowed is False
    assert pol.evaluate("A:B").allowed is False

    # 2. Tab indentation -> ValueError
    bad_tab = tmp_path / "tab.yaml"
    bad_tab.write_text("mode: allowlist\nchats:\n\t- 群A\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Tabs"):
        load_allowlist_file(bad_tab)

    # 3. Duplicate YAML key -> ValueError
    dup_yaml = tmp_path / "dup.yaml"
    dup_yaml.write_text("mode: allowlist\nchats: [群A]\nchats: [群B]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_allowlist_file(dup_yaml)

    # 4. Duplicate JSON key -> ValueError
    dup_json = tmp_path / "dup.json"
    dup_json.write_text('{"mode": "allowlist", "chats": ["A"], "chats": ["B"]}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_allowlist_file(dup_json)

    # 5. Conflicting synonym keys (deny_chats + excluded_chats) -> ValueError
    both_deny = tmp_path / "both_deny.yaml"
    both_deny.write_text("mode: denylist\ndeny_chats: [A]\nexcluded_chats: [B]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting"):
        load_allowlist_file(both_deny)

    # 6. Unknown top-level key -> ValueError
    unknown_key = tmp_path / "unknown.yaml"
    unknown_key.write_text("mode: allowlist\nchats: [群A]\ntypo_key: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown"):
        load_allowlist_file(unknown_key)

    # 7. Empty denylist without explicit allow_empty_denylist -> ValueError
    empty_deny = tmp_path / "empty_deny.yaml"
    empty_deny.write_text("mode: denylist\nexcluded_chats: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="allow_empty_denylist"):
        load_allowlist_file(empty_deny)

    # 8. Overly short prefix & punctuation-only names rejected cleanly!
    with pytest.raises(ValueError, match="too short"):
        ChatRule("苏州铜盟&昆山顺天", prefix_matches=("a",))
    with pytest.raises(ValueError, match="non-empty"):
        ChatRule("...")

    # 9. state_file == title_cache_file rejected (P0-6)
    with pytest.raises(ValueError, match="same path"):
        P0GuardConfig(state_file=tmp_path / "shared.json", title_cache_file=tmp_path / "shared.json")


def test_bilingual_builtin_aliases_header_veto_error_sanitization_and_safe_recent_chats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # P0-5: Excluding "File Transfer" also excludes "文件传输助手" and vice versa!
    deny_policy = ChatAllowlist(
        mode="denylist",
        excluded_rules=[ChatRule("File Transfer"), ChatRule("私人财务沟通")],
    )
    assert deny_policy.evaluate("文件传输助手").allowed is False
    assert deny_policy.evaluate("…").allowed is False
    assert deny_policy.evaluate("---").allowed is False

    # P0-3: resolved_header has absolute veto (never falls back to sidebar name)!
    allow_policy = ChatAllowlist([ChatRule("苏州铜盟&昆山顺天")], mode="allowlist")
    assert allow_policy.evaluate("苏州铜盟&昆山顺天", resolved_header="完全无关的群").allowed is False
    assert allow_policy.evaluate("苏州铜盟&昆山顺天", resolved_header="").allowed is False

    # P0-5: list_recent_chats redacts short-truncated previews in denylist mode & masks global counts!
    monkeypatch.setattr(
        server_mod,
        "inspect_recent_chats",
        lambda **_kw: {
            "current_chat": "文件传输助手",
            "sidebar_collapsed": False,
            "recent_chats": [
                {"chat_name": "文件传输助手", "time": "14:20", "preview": "secret", "unread": True},
                {"chat_name": "苏...", "time": "14:19", "preview": "ambiguous short preview", "unread": True},
                {"chat_name": "铜盟-伊顿项目群", "time": "14:10", "preview": "图纸OK", "unread": False},
            ],
            "returned_count": 3,
            "scanned_count": 42,
            "has_more": True,
        },
    )
    apply_p0_guard(server_mod.mcp, P0GuardConfig(read_only=True, allowlist=deny_policy))

    async def _run() -> None:
        async with Client(server_mod.mcp) as client:
            recent = _extract_payload(await client.call_tool("list_recent_chats", {}))
            assert recent["current_chat"] is None
            assert recent["current_chat_filtered"] is True
            assert recent["returned_count"] == 2
            assert recent["scanned_count"] == 2
            assert recent["has_more"] is False
            by_title = {r["chat_name"]: r for r in recent["recent_chats"]}
            assert "文件传输助手" not in by_title
            assert by_title["苏..."]["preview"] is None
            assert by_title["苏..."]["preview_redacted"] is True
            assert by_title["铜盟-伊顿项目群"]["preview"] == "图纸OK"

    anyio.run(_run)

    # P0-5: Error payload candidate sanitization strips unauthorized names!
    sanitized = allow_policy.sanitize_error_payload(
        {
            "ok": False,
            "error_code": "chat_not_found",
            "current_chat": "私人敏感群",
            "candidates": {
                "contacts": ["私人A"],
                "group_chats": ["苏州铜盟&昆山顺天", "机密财务群"],
            },
        }
    )
    assert sanitized["current_chat"] is None
    assert sanitized["candidates"] == {"contacts": [], "group_chats": ["苏州铜盟&昆山顺天"]}
    assert normalize_chat_name("佰润 — 顺天...") == ("佰润-顺天", True)
