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
    READ_ONLY_TOOL_ALLOWLIST,
    apply_p0_guard,
    build_p0_config,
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


def test_read_only_mode_physically_removes_write_tools_and_blocks_direct_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_hits: list[str] = []
    monkeypatch.setattr(server_mod, "send_messages", lambda msgs: write_hits.append("send") or msgs)
    monkeypatch.setattr(server_mod, "_publish_moment", lambda **_kw: write_hits.append("pub") or {})
    monkeypatch.setattr(server_mod, "_add_contact_by_wechat_id", lambda **_kw: write_hits.append("add") or {})
    monkeypatch.setattr(server_mod, "interact_moment_workflow", lambda _r: write_hits.append("mom") or {})
    monkeypatch.setattr(server_mod, "_edit_contact_info", lambda **_kw: write_hits.append("edit_c") or {})
    monkeypatch.setattr(server_mod, "_edit_group_chat_info", lambda **_kw: write_hits.append("edit_g") or {})

    cfg = build_p0_config(read_only=True)
    apply_p0_guard(server_mod.mcp, cfg)

    # Late registration of a non-read-only tool is physically blocked too.
    with pytest.raises(PermissionError, match="read_only_violation"):
        server_mod.mcp._tool_manager.add_tool(lambda: {"ok": True}, name="sneaky_write_tool")

    async def _run() -> None:
        async with Client(server_mod.mcp) as client:
            listed = {t.name for t in (await client.list_tools()).tools}
            assert listed == READ_ONLY_TOOL_ALLOWLIST
            for forbidden in (
                "reply_to_messages_by_chat",
                "forward_message_by_chat",
                "edit_contact_info",
                "edit_group_chat_info",
                "add_contact_by_wechat_id",
                "interact_moment",
                "publish_moment",
            ):
                assert forbidden not in listed
                res = await client.call_tool(forbidden, {"chat_name": "x"})
                payload = _extract_payload(res)
                assert payload["ok"] is False
                assert payload["error"] == "read_only_violation"

            # Unknown future tool is default-denied too.
            res_unknown = await client.call_tool("future_upstream_write_tool", {})
            payload_unknown = _extract_payload(res_unknown)
            assert payload_unknown["ok"] is False
            assert payload_unknown["error"] == "read_only_violation"

    anyio.run(_run)
    assert write_hits == []


def test_read_only_mode_over_real_stdio_process() -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "wechat_mcp.mcp_server", "--transport", "stdio", "--read-only"],
    )

    async def _run() -> None:
        async with Client(params) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            assert names == READ_ONLY_TOOL_ALLOWLIST
            assert "reply_to_messages_by_chat" not in names
            assert "poll_unread_sweep" in names
            assert "poll_pinned_whitelist" in names
            assert "find_local_attachments" in names

    anyio.run(_run)


def test_non_read_only_mode_preserves_exact_15_upstream_tools() -> None:
    cfg = build_p0_config(env={})
    assert cfg.is_active is False
    apply_p0_guard(server_mod.mcp, cfg)

    async def _run() -> None:
        async with Client(server_mod.mcp) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            assert len(names) == 15
            assert "reply_to_messages_by_chat" in names
            assert "poll_unread_sweep" not in names

    anyio.run(_run)


def test_policy_json_yaml_loading_and_ocr_normalization(tmp_path: Path) -> None:
    json_cfg = tmp_path / "allow.json"
    json_cfg.write_text(
        json.dumps(
            {
                "mode": "allowlist",
                "chats": [
                    {
                        "canonical_name": "苏州铜盟&昆山顺天",
                        "aliases": ["苏州铜盟和昆山顺天"],
                        "prefix_matches": ["苏州铜盟&昆山"],
                    },
                    {
                        "canonical_name": "佰润--顺天沟通群",
                        "aliases": ["佰润顺天群"],
                        "prefix_matches": ["佰润-顺天"],
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    yaml_cfg = tmp_path / "deny.yaml"
    yaml_cfg.write_text(
        """
# Denylist config with comments and aliases
mode: denylist
excluded_chats:
  - canonical_name: "私人财务沟通"
    aliases:
      - "财务私聊"
      - "家里账本"
    prefix_matches: ["私人财务"]
  - canonical_name: "家庭群"
    aliases: ["相亲相爱一家人"]
""".strip(),
        encoding="utf-8",
    )

    allow_policy = load_allowlist_file(json_cfg)
    assert allow_policy.mode == "allowlist"
    assert allow_policy.evaluate("苏州铜盟 ＆ 昆山顺天").canonical_name == "苏州铜盟&昆山顺天"
    assert allow_policy.evaluate("苏州铜盟&昆山顺天...").canonical_name == "苏州铜盟&昆山顺天"
    assert allow_policy.evaluate("佰润—顺天沟通群").canonical_name == "佰润--顺天沟通群"
    assert allow_policy.evaluate("佰润 – 顺天沟通群").canonical_name == "佰润--顺天沟通群"
    assert allow_policy.evaluate("佰润顺天群").match_type == "alias"
    assert allow_policy.evaluate("苏州铜盟&昆山项目二组").match_type == "prefix"
    assert allow_policy.evaluate("无关闲聊群").allowed is False
    # Overly short truncated stem must not falsely match.
    assert allow_policy.evaluate("苏...").allowed is False
    assert normalize_chat_name("佰润 — 顺天...") == ("佰润-顺天", True)

    deny_policy = load_allowlist_file(yaml_cfg)
    assert deny_policy.mode == "denylist"
    d_block = deny_policy.evaluate("财务私聊")
    assert d_block.allowed is False
    assert d_block.policy_mode == "denylist"
    assert d_block.reason == "chat_excluded"
    assert deny_policy.evaluate("私人财务...").allowed is False
    d_ok = deny_policy.evaluate("铜盟-伊顿1.5MW铝排项目群")
    assert d_ok.allowed is True
    assert d_ok.reason == "denylist_pass"


def test_allowlist_blocks_all_per_chat_readonly_tools_before_gui_and_filters_recent_chats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend_calls: list[str] = []
    monkeypatch.setattr(server_mod, "_resolve_or_open_chat", lambda name: (backend_calls.append(f"open:{name}"), (name, None))[1])
    monkeypatch.setattr(server_mod, "get_current_chat_name", lambda: (backend_calls.append("current"), "其他群")[1])
    monkeypatch.setattr(server_mod, "fetch_messages_page", lambda **_kw: (backend_calls.append("fetch"), {"messages": []})[1])
    monkeypatch.setattr(server_mod, "search_chat_messages_workflow", lambda **_kw: (backend_calls.append("search_msg"), {"ok": True})[1])
    monkeypatch.setattr(server_mod, "search_chat_history_workflow", lambda **_kw: (backend_calls.append("search_hist"), {"ok": True})[1])
    monkeypatch.setattr(server_mod, "get_chat_info_for_open_chat", lambda **_kw: (backend_calls.append("info"), {"ok": True})[1])
    monkeypatch.setattr(server_mod, "download_chat_media_from_open_chat", lambda **_kw: (backend_calls.append("dl"), {"ok": True})[1])
    monkeypatch.setattr(server_mod, "read_chat_link_from_open_chat", lambda *_a, **_kw: (backend_calls.append("link"), {"ok": True})[1])
    monkeypatch.setattr(server_mod, "read_moments_workflow", lambda _req: (backend_calls.append("moments"), {"ok": True})[1])
    monkeypatch.setattr(
        server_mod,
        "inspect_recent_chats",
        lambda **_kw: {
            "current_chat": "私人敏感群",
            "sidebar_collapsed": False,
            "recent_chats": [
                {"chat_name": "苏州铜盟 ＆ 昆山顺天", "time": "14:20", "preview": "报价单", "unread": True},
                {"chat_name": "私人敏感群", "time": "14:18", "preview": "私事", "unread": True},
                {"chat_name": "佰润—顺天沟通群", "time": "13:50", "preview": "确认", "unread": False},
            ],
            "returned_count": 3,
            "scanned_count": 3,
            "has_more": False,
        },
    )

    policy = ChatAllowlist(
        [
            ChatRule("苏州铜盟&昆山顺天"),
            ChatRule("佰润--顺天沟通群"),
        ],
        mode="allowlist",
    )
    apply_p0_guard(server_mod.mcp, P0GuardConfig(read_only=True, allowlist=policy))

    async def _run() -> None:
        async with Client(server_mod.mcp) as client:
            blocked_cases = [
                ("fetch_messages_by_chat", {"chat_name": "非白名单群"}),
                ("fetch_messages_by_chat", {}),
                ("search_chat_messages", {"query": "价格", "chat_name": "非白名单群"}),
                ("search_chat_messages", {"query": "价格"}),  # global search blocked!
                ("search_chat_history", {"chat_name": "非白名单群"}),
                ("get_chat_info", {"chat_name": "非白名单群"}),
                ("download_chat_media", {"chat_name": "非白名单群"}),
                ("read_chat_link", {"chat_name": "非白名单群"}),
                ("read_moments", {"scope": "timeline"}),
                ("read_moments", {"chat_name": "非白名单联系人"}),
            ]
            for tool_name, args in blocked_cases:
                payload = _extract_payload(await client.call_tool(tool_name, args))
                assert payload["ok"] is False, (tool_name, args, payload)
                assert payload["error"] == "chat_not_allowed"
                assert payload["policy_mode"] == "allowlist"

            assert backend_calls == []

            # Allowed chat passes through cleanly.
            ok_payload = _extract_payload(
                await client.call_tool("fetch_messages_by_chat", {"chat_name": "苏州铜盟 ＆ 昆山顺天"})
            )
            assert ok_payload["ok"] is True
            assert len(backend_calls) > 0

            # list_recent_chats filters out non-whitelisted chats & masks non-whitelisted current_chat.
            recent = _extract_payload(await client.call_tool("list_recent_chats", {}))
            assert recent["ok"] is True
            assert recent["policy_mode"] == "allowlist"
            assert recent["current_chat"] is None
            assert recent["current_chat_filtered"] is True
            assert recent["returned_count"] == 2
            assert [r["canonical_name"] for r in recent["recent_chats"]] == [
                "苏州铜盟&昆山顺天",
                "佰润--顺天沟通群",
            ]

    anyio.run(_run)


def test_denylist_mode_blocks_excluded_chats_pre_gui_and_filters_recent_chats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend_calls: list[str] = []
    monkeypatch.setattr(server_mod, "_resolve_or_open_chat", lambda name: (backend_calls.append(name), (name, None))[1])
    monkeypatch.setattr(server_mod, "fetch_messages_page", lambda **_kw: {"messages": [{"sender": "OTHER", "text": "hi"}]})
    monkeypatch.setattr(
        server_mod,
        "inspect_recent_chats",
        lambda **_kw: {
            "current_chat": "财务私聊",
            "sidebar_collapsed": False,
            "recent_chats": [
                {"chat_name": "铜盟-伊顿1.5MW铝排群", "time": "14:20", "preview": "图纸", "unread": True},
                {"chat_name": "财务私聊", "time": "14:15", "preview": "敏感", "unread": True},
                {"chat_name": "私人财务--2026...", "time": "14:10", "preview": "敏感", "unread": False},
                {"chat_name": "顺天质量沟通群", "time": "13:30", "preview": "OK", "unread": False},
            ],
            "returned_count": 4,
            "scanned_count": 4,
            "has_more": False,
        },
    )

    policy = ChatAllowlist(
        mode="denylist",
        excluded_rules=[
            ChatRule("私人财务沟通", aliases=("财务私聊",), prefix_matches=("私人财务",)),
        ],
    )
    apply_p0_guard(server_mod.mcp, P0GuardConfig(read_only=True, allowlist=policy))

    async def _run() -> None:
        async with Client(server_mod.mcp) as client:
            for bad_name in ("私人财务沟通", "财务私聊", "私人财务--2026..."):
                res = _extract_payload(
                    await client.call_tool("fetch_messages_by_chat", {"chat_name": bad_name})
                )
                assert res["ok"] is False
                assert res["error"] == "chat_not_allowed"
                assert res["policy_mode"] == "denylist"
                assert res["reason"] == "chat_excluded"
            assert backend_calls == []

            # Unlisted work group passes through in denylist mode!
            ok_res = _extract_payload(
                await client.call_tool("fetch_messages_by_chat", {"chat_name": "铜盟-伊顿1.5MW铝排群"})
            )
            assert ok_res["ok"] is True
            assert backend_calls == ["铜盟-伊顿1.5MW铝排群"]

            # list_recent_chats strips excluded rows & masks excluded current_chat.
            recent = _extract_payload(await client.call_tool("list_recent_chats", {}))
            assert recent["ok"] is True
            assert recent["policy_mode"] == "denylist"
            assert recent["current_chat"] is None
            assert recent["current_chat_filtered"] is True
            assert [r["chat_name"] for r in recent["recent_chats"]] == [
                "铜盟-伊顿1.5MW铝排群",
                "顺天质量沟通群",
            ]

    anyio.run(_run)
