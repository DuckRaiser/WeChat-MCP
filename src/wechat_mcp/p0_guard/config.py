"""
[INPUT]: 依赖 Python 标准库 dataclasses、json、os、pathlib、typing；依赖 allowlist.py 的 ChatAllowlist、ChatRule、PolicyMode；依赖 yaml_loader.py 的 parse_simple_yaml
[OUTPUT]: 导出 P0GuardConfig、parse_bool_flag、load_allowlist_file、parse_inline_allow_chats、build_p0_config
[POS]: p0_guard 的配置加载层，统一解析 CLI 参数、环境变量及 JSON/YAML 白名单/黑名单双模式配置
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from .allowlist import ChatAllowlist, ChatRule, PolicyMode
from .yaml_loader import parse_simple_yaml

ENV_READ_ONLY = "WECHAT_MCP_READ_ONLY"
ENV_POLICY_MODE = "WECHAT_MCP_POLICY_MODE"
ENV_ALLOW_CHATS = "WECHAT_MCP_ALLOW_CHATS"
ENV_ALLOW_CHATS_FILE = "WECHAT_MCP_ALLOW_CHATS_FILE"
ENV_DENY_CHATS = "WECHAT_MCP_DENY_CHATS"
ENV_DENY_CHATS_FILE = "WECHAT_MCP_DENY_CHATS_FILE"
ENV_RADAR_STATE_FILE = "WECHAT_MCP_RADAR_STATE_FILE"
ENV_TITLE_CACHE_FILE = "WECHAT_MCP_TITLE_CACHE_FILE"
ENV_FILES_DIR = "WECHAT_MCP_FILES_DIR"
ENV_ALLOW_CLICK_DOWNLOAD = "WECHAT_MCP_ALLOW_CLICK_DOWNLOAD"
ENV_MAX_CLICK_DOWNLOAD_MB = "WECHAT_MCP_MAX_CLICK_DOWNLOAD_MB"
ENV_CLICK_DOWNLOAD_COOLDOWN_SEC = "WECHAT_MCP_CLICK_DOWNLOAD_COOLDOWN_SEC"
ENV_DOWNLOAD_TIMEOUT_SEC = "WECHAT_MCP_DOWNLOAD_TIMEOUT_SEC"
ENV_MAX_SCROLL_PAGES = "WECHAT_MCP_MAX_SCROLL_PAGES"
ENV_STOP_AFTER_CLEAN_ROWS = "WECHAT_MCP_STOP_AFTER_CLEAN_ROWS"
ENV_MAX_CHATS_PER_POLL = "WECHAT_MCP_MAX_CHATS_PER_POLL"
ENV_MIN_ACTION_DELAY_SEC = "WECHAT_MCP_MIN_ACTION_DELAY_SEC"
ENV_MAX_ACTION_DELAY_SEC = "WECHAT_MCP_MAX_ACTION_DELAY_SEC"
ENV_P0_TOOLS = "WECHAT_MCP_P0_TOOLS"

_TRUE_TOKENS = frozenset({"1", "true", "yes", "on"})
_FALSE_TOKENS = frozenset({"0", "false", "no", "off", ""})


def parse_bool_flag(raw: Any, *, default: bool = False) -> bool:
    """Parse common CLI/env boolean strings (`1|true|yes|on` vs `0|false|no|off`)."""
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    token = str(raw).strip().casefold()
    if token in _TRUE_TOKENS:
        return True
    if token in _FALSE_TOKENS:
        return False
    raise ValueError(f"Invalid boolean flag value: {raw!r}")


def _parse_rule_list(data: Any) -> list[ChatRule]:
    if not isinstance(data, list):
        raise ValueError("Chat rule entries must be a list")
    rules: list[ChatRule] = []
    for item in data:
        if isinstance(item, str):
            if item.strip():
                rules.append(ChatRule(canonical_name=item.strip()))
        elif isinstance(item, dict):
            canonical = item.get("canonical_name") or item.get("name")
            if not isinstance(canonical, str) or not canonical.strip():
                raise ValueError(f"Chat rule entry missing canonical_name: {item!r}")
            aliases_raw = item.get("aliases") or []
            prefixes_raw = item.get("prefix_matches") or []
            if not isinstance(aliases_raw, list) or not isinstance(prefixes_raw, list):
                raise ValueError(
                    f"aliases and prefix_matches must be lists for {canonical!r}"
                )
            rules.append(
                ChatRule(
                    canonical_name=canonical,
                    aliases=tuple(str(x) for x in aliases_raw if x is not None),
                    prefix_matches=tuple(str(x) for x in prefixes_raw if x is not None),
                )
            )
        else:
            raise ValueError(f"Unsupported chat rule entry type: {type(item).__name__}")
    return rules


def _parse_policy_payload(
    data: Any, *, default_mode: PolicyMode = "allowlist"
) -> tuple[PolicyMode, list[ChatRule], list[ChatRule]]:
    if isinstance(data, list):
        parsed = _parse_rule_list(data)
        return (
            ("denylist", [], parsed)
            if default_mode == "denylist"
            else ("allowlist", parsed, [])
        )
    if not isinstance(data, dict):
        raise ValueError("Policy config must be a JSON/YAML object or list")

    raw_mode = data.get("mode")
    if raw_mode is None:
        has_deny = any(k in data for k in ("excluded_chats", "deny_chats", "blacklist"))
        has_allow = any(k in data for k in ("chats", "allow_chats", "whitelist", "rules"))
        mode: PolicyMode = "denylist" if (has_deny and not has_allow) else default_mode
    else:
        mode_str = str(raw_mode).strip().casefold()
        if mode_str not in ("allowlist", "denylist"):
            raise ValueError(f"Unsupported policy mode in config: {raw_mode!r}")
        mode = mode_str  # type: ignore[assignment]

    allow_rules: list[ChatRule] = []
    deny_rules: list[ChatRule] = []
    for key in ("chats", "allow_chats", "whitelist", "rules"):
        if key in data and data[key] is not None:
            allow_rules.extend(_parse_rule_list(data[key]))
            break
    for key in ("excluded_chats", "deny_chats", "blacklist", "excluded"):
        if key in data and data[key] is not None:
            deny_rules.extend(_parse_rule_list(data[key]))
            break
    if mode == "denylist" and not deny_rules and allow_rules:
        deny_rules, allow_rules = allow_rules, []
    return mode, allow_rules, deny_rules


def load_allowlist_file(
    path: str | Path, *, default_mode: PolicyMode = "allowlist"
) -> ChatAllowlist:
    """Load an allowlist or denylist policy from a JSON or YAML (`.yaml`/`.yml`) file."""
    file_path = Path(path).expanduser()
    text = file_path.read_text(encoding="utf-8")
    suffix = file_path.suffix.casefold()
    if suffix == ".json":
        data = json.loads(text)
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-not-found]
        except ImportError:
            data = parse_simple_yaml(text)
        else:
            data = yaml.safe_load(text)
    else:
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = parse_simple_yaml(text)
    mode, allow_rules, deny_rules = _parse_policy_payload(data, default_mode=default_mode)
    return ChatAllowlist(allow_rules, mode=mode, excluded_rules=deny_rules)


def parse_inline_allow_chats(values: Sequence[str] | str | None) -> list[ChatRule]:
    """Parse inline `--allow-chats` / `--deny-chats` specifications."""
    if values is None:
        return []
    raw_items = [values] if isinstance(values, str) else list(values)
    rules: list[ChatRule] = []
    for raw in raw_items:
        s = raw.strip()
        if not s:
            continue
        if s.startswith("[") or s.startswith("{"):
            _, a_rules, d_rules = _parse_policy_payload(json.loads(s))
            rules.extend(a_rules or d_rules)
            continue
        for piece in s.replace("\n", ",").split(","):
            if piece.strip():
                rules.append(ChatRule(canonical_name=piece.strip()))
    return rules


@dataclass(frozen=True)
class P0GuardConfig:
    """Resolved runtime configuration for the P0 independent guard and radar layer."""

    read_only: bool = False
    allowlist: ChatAllowlist | None = None
    state_file: Path | None = None
    title_cache_file: Path | None = None
    wechat_files_dir: Path | None = None
    allow_click_download: bool = False
    max_click_download_mb: float = 50.0
    click_download_cooldown_sec: float = 2.0
    download_timeout_sec: float = 15.0
    max_scroll_pages: int = 3
    stop_after_clean_rows: int = 4
    max_chats_per_poll: int = 10
    min_action_delay_sec: float = 0.0
    max_action_delay_sec: float = 0.0
    enable_p0_tools: bool = False

    @property
    def is_active(self) -> bool:
        return (
            self.read_only
            or self.allowlist is not None
            or self.enable_p0_tools
            or self.state_file is not None
            or self.title_cache_file is not None
            or self.wechat_files_dir is not None
            or self.allow_click_download
        )


def build_p0_config(
    *,
    read_only: bool | None = None,
    policy_mode: PolicyMode | None = None,
    allow_chats: Sequence[str] | None = None,
    allow_chats_file: str | Path | None = None,
    deny_chats: Sequence[str] | None = None,
    deny_chats_file: str | Path | None = None,
    state_file: str | Path | None = None,
    title_cache_file: str | Path | None = None,
    wechat_files_dir: str | Path | None = None,
    allow_click_download: bool | None = None,
    max_click_download_mb: float | None = None,
    click_download_cooldown_sec: float | None = None,
    download_timeout_sec: float | None = None,
    max_scroll_pages: int | None = None,
    stop_after_clean_rows: int | None = None,
    max_chats_per_poll: int | None = None,
    min_action_delay_sec: float | None = None,
    max_action_delay_sec: float | None = None,
    enable_p0_tools: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> P0GuardConfig:
    """Merge explicit CLI flags with `WECHAT_MCP_*` environment variables."""
    environ = os.environ if env is None else env

    resolved_read_only = (
        read_only if read_only is not None else parse_bool_flag(environ.get(ENV_READ_ONLY))
    )
    resolved_enable_tools = (
        enable_p0_tools
        if enable_p0_tools is not None
        else parse_bool_flag(environ.get(ENV_P0_TOOLS))
    )
    resolved_allow_click = (
        allow_click_download
        if allow_click_download is not None
        else parse_bool_flag(environ.get(ENV_ALLOW_CLICK_DOWNLOAD))
    )

    explicit_mode_raw = policy_mode or environ.get(ENV_POLICY_MODE)
    explicit_mode: PolicyMode | None = None
    if explicit_mode_raw:
        m = str(explicit_mode_raw).strip().casefold()
        if m not in ("allowlist", "denylist"):
            raise ValueError(f"Invalid policy mode: {explicit_mode_raw!r}")
        explicit_mode = m  # type: ignore[assignment]

    allow_rules: list[ChatRule] = []
    deny_rules: list[ChatRule] = []
    policy_configured = explicit_mode is not None
    detected_mode: PolicyMode = explicit_mode or "allowlist"

    allow_file = allow_chats_file or environ.get(ENV_ALLOW_CHATS_FILE)
    if allow_file:
        policy_configured = True
        loaded = load_allowlist_file(allow_file, default_mode=detected_mode)
        if explicit_mode is None:
            detected_mode = loaded.mode
        allow_rules.extend(loaded.rules)
        deny_rules.extend(loaded.excluded_rules)

    deny_file = deny_chats_file or environ.get(ENV_DENY_CHATS_FILE)
    if deny_file:
        policy_configured = True
        if explicit_mode is None:
            detected_mode = "denylist"
        loaded_deny = load_allowlist_file(deny_file, default_mode="denylist")
        deny_rules.extend(loaded_deny.excluded_rules or loaded_deny.rules)

    inline_allow = list(allow_chats) if allow_chats else (
        [environ[ENV_ALLOW_CHATS]] if environ.get(ENV_ALLOW_CHATS) else []
    )
    if inline_allow:
        policy_configured = True
        allow_rules.extend(parse_inline_allow_chats(inline_allow))

    inline_deny = list(deny_chats) if deny_chats else (
        [environ[ENV_DENY_CHATS]] if environ.get(ENV_DENY_CHATS) else []
    )
    if inline_deny:
        policy_configured = True
        if explicit_mode is None:
            detected_mode = "denylist"
        deny_rules.extend(parse_inline_allow_chats(inline_deny))

    resolved_allowlist = (
        ChatAllowlist(allow_rules, mode=detected_mode, excluded_rules=deny_rules)
        if policy_configured
        else None
    )

    def _opt_path(val: str | Path | None, env_key: str) -> Path | None:
        raw = val or environ.get(env_key)
        return Path(raw).expanduser() if raw else None

    def _opt_float(val: float | None, env_key: str, default: float) -> float:
        if val is not None:
            return float(val)
        raw = environ.get(env_key)
        return float(raw) if raw is not None and raw.strip() else default

    def _opt_int(val: int | None, env_key: str, default: int) -> int:
        if val is not None:
            return int(val)
        raw = environ.get(env_key)
        return int(raw) if raw is not None and raw.strip() else default

    max_mb = _opt_float(max_click_download_mb, ENV_MAX_CLICK_DOWNLOAD_MB, 50.0)
    cooldown = _opt_float(click_download_cooldown_sec, ENV_CLICK_DOWNLOAD_COOLDOWN_SEC, 2.0)
    timeout = _opt_float(download_timeout_sec, ENV_DOWNLOAD_TIMEOUT_SEC, 15.0)
    max_pages = _opt_int(max_scroll_pages, ENV_MAX_SCROLL_PAGES, 3)
    clean_rows = _opt_int(stop_after_clean_rows, ENV_STOP_AFTER_CLEAN_ROWS, 4)
    max_chats = _opt_int(max_chats_per_poll, ENV_MAX_CHATS_PER_POLL, 10)
    min_delay = _opt_float(min_action_delay_sec, ENV_MIN_ACTION_DELAY_SEC, 0.0)
    max_delay = _opt_float(max_action_delay_sec, ENV_MAX_ACTION_DELAY_SEC, 0.0)

    if max_mb <= 0 or cooldown < 0 or timeout <= 0:
        raise ValueError("Invalid attachment download guardrail parameters")
    if max_pages < 1 or clean_rows < 1 or max_chats < 1:
        raise ValueError("Invalid radar sweep limit parameters")
    if min_delay < 0 or max_delay < 0 or max_delay < min_delay:
        raise ValueError("Invalid action delay range")

    return P0GuardConfig(
        read_only=resolved_read_only,
        allowlist=resolved_allowlist,
        state_file=_opt_path(state_file, ENV_RADAR_STATE_FILE),
        title_cache_file=_opt_path(title_cache_file, ENV_TITLE_CACHE_FILE),
        wechat_files_dir=_opt_path(wechat_files_dir, ENV_FILES_DIR),
        allow_click_download=resolved_allow_click,
        max_click_download_mb=max_mb,
        click_download_cooldown_sec=cooldown,
        download_timeout_sec=timeout,
        max_scroll_pages=max_pages,
        stop_after_clean_rows=clean_rows,
        max_chats_per_poll=max_chats,
        min_action_delay_sec=min_delay,
        max_action_delay_sec=max_delay,
        enable_p0_tools=resolved_enable_tools,
    )
