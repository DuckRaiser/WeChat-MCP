"""
[INPUT]: 依赖 Python 标准库 dataclasses、math、os、pathlib、typing；依赖 allowlist.py 的 ChatAllowlist、ChatRule、PolicyMode；依赖 yaml_loader.py 的 parse_simple_yaml、parse_strict_json
[OUTPUT]: 导出 ReadOnlyProfile、AttachmentLayout、P0GuardConfig、parse_bool_flag、load_allowlist_file、parse_inline_allow_chats、build_p0_config
[POS]: p0_guard 的严格单语义配置加载层，逐源校验 mode 与 allow_empty_denylist 透传、有限数与 offset/附件布局校验及路径隔离
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from .allowlist import ChatAllowlist, ChatRule, PolicyMode
from .yaml_loader import parse_simple_yaml, parse_strict_json

ReadOnlyProfile = Literal["strict", "compat"]
AttachmentLayout = Literal["shared", "per-chat"]

ENV_READ_ONLY = "WECHAT_MCP_READ_ONLY"
ENV_READ_ONLY_PROFILE = "WECHAT_MCP_READ_ONLY_PROFILE"
ENV_POLICY_MODE = "WECHAT_MCP_POLICY_MODE"
ENV_ALLOW_CHATS = "WECHAT_MCP_ALLOW_CHATS"
ENV_ALLOW_CHATS_FILE = "WECHAT_MCP_ALLOW_CHATS_FILE"
ENV_DENY_CHATS = "WECHAT_MCP_DENY_CHATS"
ENV_DENY_CHATS_FILE = "WECHAT_MCP_DENY_CHATS_FILE"
ENV_ALLOW_EMPTY_DENYLIST = "WECHAT_MCP_ALLOW_EMPTY_DENYLIST"
ENV_RADAR_STATE_FILE = "WECHAT_MCP_RADAR_STATE_FILE"
ENV_TITLE_CACHE_FILE = "WECHAT_MCP_TITLE_CACHE_FILE"
ENV_FILES_DIR = "WECHAT_MCP_FILES_DIR"
ENV_ATTACHMENT_LAYOUT = "WECHAT_MCP_ATTACHMENT_LAYOUT"
ENV_ALLOW_CLICK_DOWNLOAD = "WECHAT_MCP_ALLOW_CLICK_DOWNLOAD"
ENV_MAX_CLICK_DOWNLOAD_MB = "WECHAT_MCP_MAX_CLICK_DOWNLOAD_MB"
ENV_CLICK_DOWNLOAD_COOLDOWN_SEC = "WECHAT_MCP_CLICK_DOWNLOAD_COOLDOWN_SEC"
ENV_DOWNLOAD_TIMEOUT_SEC = "WECHAT_MCP_DOWNLOAD_TIMEOUT_SEC"
ENV_ATTACHMENT_TIME_WINDOW_SEC = "WECHAT_MCP_ATTACHMENT_TIME_WINDOW_SEC"
ENV_MAX_SCROLL_PAGES = "WECHAT_MCP_MAX_SCROLL_PAGES"
ENV_STOP_AFTER_CLEAN_ROWS = "WECHAT_MCP_STOP_AFTER_CLEAN_ROWS"
ENV_MAX_CHATS_PER_POLL = "WECHAT_MCP_MAX_CHATS_PER_POLL"
ENV_MAX_MESSAGES_PER_CHAT = "WECHAT_MCP_MAX_MESSAGES_PER_CHAT"
ENV_MAX_MESSAGE_OFFSET = "WECHAT_MCP_MAX_MESSAGE_OFFSET"
ENV_MIN_ACTION_DELAY_SEC = "WECHAT_MCP_MIN_ACTION_DELAY_SEC"
ENV_MAX_ACTION_DELAY_SEC = "WECHAT_MCP_MAX_ACTION_DELAY_SEC"
ENV_P0_TOOLS = "WECHAT_MCP_P0_TOOLS"

_TRUE_TOKENS = frozenset({"1", "true", "yes", "on"})
_FALSE_TOKENS = frozenset({"0", "false", "no", "off", ""})

_ALLOW_KEYS = ("chats", "allow_chats", "whitelist", "rules")
_DENY_KEYS = ("excluded_chats", "deny_chats", "blacklist", "excluded")
_TOP_LEVEL_KEYS = frozenset({"mode", "allow_empty_denylist", *_ALLOW_KEYS, *_DENY_KEYS})
_RULE_ITEM_KEYS = frozenset({"canonical_name", "name", "aliases", "prefix_matches", "files_subdir"})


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
            rules.append(ChatRule(canonical_name=item))
        elif isinstance(item, dict):
            unknown = set(item.keys()) - _RULE_ITEM_KEYS
            if unknown:
                raise ValueError(f"Unknown keys in chat rule entry: {sorted(unknown)}")
            if "canonical_name" in item and "name" in item:
                raise ValueError("Specify either 'canonical_name' or 'name', not both")
            canonical = item.get("canonical_name") if "canonical_name" in item else item.get("name")
            if not isinstance(canonical, str):
                raise ValueError(f"Chat rule entry missing string canonical_name: {item!r}")
            aliases_raw = item.get("aliases", [])
            prefixes_raw = item.get("prefix_matches", [])
            if not isinstance(aliases_raw, list) or not isinstance(prefixes_raw, list):
                raise ValueError(f"aliases and prefix_matches must be lists for {canonical!r}")
            rules.append(
                ChatRule(
                    canonical_name=canonical,
                    aliases=tuple(aliases_raw),
                    prefix_matches=tuple(prefixes_raw),
                    files_subdir=item.get("files_subdir"),
                )
            )
        else:
            raise ValueError(f"Unsupported chat rule entry type: {type(item).__name__}")
    return rules


def _parse_policy_payload(
    data: Any,
    *,
    default_mode: PolicyMode = "allowlist",
    allow_empty_denylist_override: bool = False,
) -> tuple[PolicyMode, list[ChatRule], list[ChatRule], bool]:
    if isinstance(data, list):
        parsed = _parse_rule_list(data)
        if default_mode == "denylist":
            if not parsed and not allow_empty_denylist_override:
                raise ValueError(
                    "Denylist config has no excluded rules; set allow_empty_denylist=true to permit an empty denylist"
                )
            return ("denylist", [], parsed, allow_empty_denylist_override)
        return ("allowlist", parsed, [], False)

    if not isinstance(data, dict):
        raise ValueError("Policy config must be a JSON/YAML object or list")

    unknown_top = set(data.keys()) - _TOP_LEVEL_KEYS
    if unknown_top:
        raise ValueError(f"Unknown top-level keys in policy config: {sorted(unknown_top)}")

    present_allow_keys = [k for k in _ALLOW_KEYS if k in data]
    present_deny_keys = [k for k in _DENY_KEYS if k in data]
    if len(present_allow_keys) > 1:
        raise ValueError(f"Conflicting allowlist keys present together: {present_allow_keys}")
    if len(present_deny_keys) > 1:
        raise ValueError(f"Conflicting denylist keys present together: {present_deny_keys}")
    if present_allow_keys and present_deny_keys:
        raise ValueError(
            f"Cannot mix allowlist keys {present_allow_keys} with denylist keys {present_deny_keys}"
        )

    raw_allow_empty = data.get("allow_empty_denylist", False)
    if not isinstance(raw_allow_empty, bool):
        raise ValueError("allow_empty_denylist must be a boolean")
    allow_empty_deny = raw_allow_empty or allow_empty_denylist_override

    raw_mode = data.get("mode")
    if raw_mode is None:
        if present_deny_keys:
            mode: PolicyMode = "denylist"
        elif present_allow_keys:
            mode = "allowlist"
        else:
            mode = default_mode
    else:
        mode_str = str(raw_mode).strip().casefold()
        if mode_str not in ("allowlist", "denylist"):
            raise ValueError(f"Unsupported policy mode in config: {raw_mode!r}")
        mode = mode_str  # type: ignore[assignment]

    if mode == "allowlist" and present_deny_keys:
        raise ValueError(f"mode='allowlist' cannot be paired with {present_deny_keys}")
    if mode == "denylist" and present_allow_keys:
        raise ValueError(f"mode='denylist' cannot be paired with {present_allow_keys}")

    allow_rules = _parse_rule_list(data[present_allow_keys[0]]) if present_allow_keys else []
    deny_rules = _parse_rule_list(data[present_deny_keys[0]]) if present_deny_keys else []

    if mode == "denylist" and not deny_rules and not allow_empty_deny:
        raise ValueError(
            "mode='denylist' requires at least one excluded chat rule unless allow_empty_denylist=true"
        )
    return mode, allow_rules, deny_rules, allow_empty_deny


def load_allowlist_file(
    path: str | Path,
    *,
    default_mode: PolicyMode = "allowlist",
    allow_empty_denylist: bool = False,
) -> ChatAllowlist:
    """Load an allowlist/denylist policy using a single strict JSON/YAML semantic parser."""
    file_path = Path(path).expanduser()
    text = file_path.read_text(encoding="utf-8")
    suffix = file_path.suffix.casefold()
    if suffix == ".json":
        data = parse_strict_json(text)
    elif suffix in (".yaml", ".yml"):
        data = parse_simple_yaml(text)
    else:
        stripped = text.lstrip()
        data = (
            parse_strict_json(text)
            if (stripped.startswith("{") or stripped.startswith("["))
            else parse_simple_yaml(text)
        )

    mode, allow_rules, deny_rules, empty_auth = _parse_policy_payload(
        data,
        default_mode=default_mode,
        allow_empty_denylist_override=allow_empty_denylist,
    )
    return ChatAllowlist(
        allow_rules,
        mode=mode,
        excluded_rules=deny_rules,
        allow_empty_denylist=empty_auth,
    )


def parse_inline_allow_chats(
    values: Sequence[str] | str | None, *, expected_mode: PolicyMode | None = None
) -> list[ChatRule]:
    """Parse inline `--allow-chats` / `--deny-chats` specifications strictly."""
    if values is None:
        return []
    raw_items = [values] if isinstance(values, str) else list(values)
    rules: list[ChatRule] = []
    for raw in raw_items:
        s = raw.strip()
        if not s:
            continue
        if s.startswith("[") or s.startswith("{"):
            mode, a_rules, d_rules, _ = _parse_policy_payload(
                parse_strict_json(s),
                default_mode=expected_mode or "allowlist",
                allow_empty_denylist_override=True,
            )
            if expected_mode is not None and mode != expected_mode:
                raise ValueError(
                    f"Inline policy mode {mode!r} conflicts with expected {expected_mode!r}"
                )
            rules.extend(d_rules if mode == "denylist" else a_rules)
            continue
        for piece in s.replace("\n", ",").split(","):
            if piece.strip():
                rules.append(ChatRule(canonical_name=piece.strip()))
    return rules


def _resolve_server_path(raw: str | Path | None) -> Path | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    return Path(raw).expanduser().resolve(strict=False)


def _require_finite_float(name: str, val: float, *, min_value: float | None = None, strictly_positive: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    fval = float(val)
    if strictly_positive and fval <= 0.0:
        raise ValueError(f"{name} must be > 0, got {val!r}")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val!r}")
    return fval


@dataclass(frozen=True)
class P0GuardConfig:
    """Resolved runtime configuration for the P0 independent guard and radar layer."""

    read_only: bool = False
    read_only_profile: ReadOnlyProfile = "strict"
    allowlist: ChatAllowlist | None = None
    state_file: Path | None = None
    title_cache_file: Path | None = None
    wechat_files_dir: Path | None = None
    attachment_layout: AttachmentLayout = "shared"
    allow_click_download: bool = False
    max_click_download_mb: float = 50.0
    click_download_cooldown_sec: float = 2.0
    download_timeout_sec: float = 15.0
    attachment_time_window_sec: float = 1800.0
    max_scroll_pages: int = 3
    stop_after_clean_rows: int = 4
    max_chats_per_poll: int = 10
    max_messages_per_chat: int = 50
    max_message_offset: int = 200
    min_action_delay_sec: float = 0.0
    max_action_delay_sec: float = 0.0
    enable_p0_tools: bool = False

    def __post_init__(self) -> None:
        if self.read_only_profile not in ("strict", "compat"):
            raise ValueError(f"Unsupported read_only_profile: {self.read_only_profile!r}")
        if self.attachment_layout not in ("shared", "per-chat"):
            raise ValueError(f"Unsupported attachment_layout: {self.attachment_layout!r}")
        _require_finite_float("max_click_download_mb", self.max_click_download_mb, strictly_positive=True)
        _require_finite_float("click_download_cooldown_sec", self.click_download_cooldown_sec, min_value=0.0)
        _require_finite_float("download_timeout_sec", self.download_timeout_sec, strictly_positive=True)
        _require_finite_float("attachment_time_window_sec", self.attachment_time_window_sec, strictly_positive=True)
        _require_finite_float("min_action_delay_sec", self.min_action_delay_sec, min_value=0.0)
        _require_finite_float("max_action_delay_sec", self.max_action_delay_sec, min_value=0.0)
        if self.max_action_delay_sec < self.min_action_delay_sec:
            raise ValueError("max_action_delay_sec must be >= min_action_delay_sec")
        if self.max_scroll_pages < 1 or self.stop_after_clean_rows < 1 or self.max_chats_per_poll < 1:
            raise ValueError("Radar sweep limits must be >= 1")
        if self.max_messages_per_chat < 1 or self.max_messages_per_chat > 200:
            raise ValueError("max_messages_per_chat must be between 1 and 200")
        if self.max_message_offset < 0 or self.max_message_offset > 2000:
            raise ValueError("max_message_offset must be between 0 and 2000")
        if self.state_file is not None and self.title_cache_file is not None:
            if (
                self.state_file.expanduser().resolve(strict=False)
                == self.title_cache_file.expanduser().resolve(strict=False)
            ):
                raise ValueError("state_file and title_cache_file must not resolve to the same path")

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
    read_only_profile: ReadOnlyProfile | None = None,
    policy_mode: PolicyMode | None = None,
    allow_chats: Sequence[str] | None = None,
    allow_chats_file: str | Path | None = None,
    deny_chats: Sequence[str] | None = None,
    deny_chats_file: str | Path | None = None,
    allow_empty_denylist: bool | None = None,
    state_file: str | Path | None = None,
    title_cache_file: str | Path | None = None,
    wechat_files_dir: str | Path | None = None,
    attachment_layout: AttachmentLayout | None = None,
    allow_click_download: bool | None = None,
    max_click_download_mb: float | None = None,
    click_download_cooldown_sec: float | None = None,
    download_timeout_sec: float | None = None,
    attachment_time_window_sec: float | None = None,
    max_scroll_pages: int | None = None,
    stop_after_clean_rows: int | None = None,
    max_chats_per_poll: int | None = None,
    max_messages_per_chat: int | None = None,
    max_message_offset: int | None = None,
    min_action_delay_sec: float | None = None,
    max_action_delay_sec: float | None = None,
    enable_p0_tools: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> P0GuardConfig:
    """Merge explicit CLI flags with `WECHAT_MCP_*` environment variables strictly."""
    environ = os.environ if env is None else env

    resolved_read_only = (
        read_only if read_only is not None else parse_bool_flag(environ.get(ENV_READ_ONLY))
    )
    profile_raw = read_only_profile or environ.get(ENV_READ_ONLY_PROFILE) or "strict"
    profile_norm = str(profile_raw).strip().casefold()
    if profile_norm not in ("strict", "compat"):
        raise ValueError(f"Invalid read_only_profile: {profile_raw!r}")
    resolved_profile: ReadOnlyProfile = profile_norm  # type: ignore[assignment]

    layout_raw = attachment_layout or environ.get(ENV_ATTACHMENT_LAYOUT) or "shared"
    layout_norm = str(layout_raw).strip().casefold()
    if layout_norm not in ("shared", "per-chat"):
        raise ValueError(f"Invalid attachment_layout: {layout_raw!r}")
    resolved_layout: AttachmentLayout = layout_norm  # type: ignore[assignment]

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
    resolved_empty_deny = (
        allow_empty_denylist
        if allow_empty_denylist is not None
        else parse_bool_flag(environ.get(ENV_ALLOW_EMPTY_DENYLIST))
    )

    explicit_mode_raw = policy_mode or environ.get(ENV_POLICY_MODE)
    explicit_mode: PolicyMode | None = None
    if explicit_mode_raw:
        m = str(explicit_mode_raw).strip().casefold()
        if m not in ("allowlist", "denylist"):
            raise ValueError(f"Invalid policy mode: {explicit_mode_raw!r}")
        explicit_mode = m  # type: ignore[assignment]

    allow_file = allow_chats_file or environ.get(ENV_ALLOW_CHATS_FILE)
    deny_file = deny_chats_file or environ.get(ENV_DENY_CHATS_FILE)
    inline_allow = list(allow_chats) if allow_chats else (
        [environ[ENV_ALLOW_CHATS]] if environ.get(ENV_ALLOW_CHATS) else []
    )
    inline_deny = list(deny_chats) if deny_chats else (
        [environ[ENV_DENY_CHATS]] if environ.get(ENV_DENY_CHATS) else []
    )

    allow_rules: list[ChatRule] = []
    deny_rules: list[ChatRule] = []
    detected_mode: PolicyMode = explicit_mode or "allowlist"
    policy_configured = bool(explicit_mode or allow_file or deny_file or inline_allow or inline_deny)

    if allow_file:
        loaded = load_allowlist_file(
            allow_file,
            default_mode=detected_mode,
            allow_empty_denylist=resolved_empty_deny,
        )
        if explicit_mode is not None and loaded.mode != explicit_mode:
            raise ValueError(
                f"Policy file mode {loaded.mode!r} conflicts with explicit --policy-mode={explicit_mode!r}"
            )
        detected_mode = loaded.mode
        resolved_empty_deny = resolved_empty_deny or loaded.allow_empty_denylist
        allow_rules.extend(loaded.rules)
        deny_rules.extend(loaded.excluded_rules)

    if deny_file:
        if explicit_mode == "allowlist" or (allow_file and detected_mode == "allowlist"):
            raise ValueError("Cannot pass --deny-chats-file alongside allowlist mode/file")
        loaded_deny = load_allowlist_file(
            deny_file,
            default_mode="denylist",
            allow_empty_denylist=resolved_empty_deny,
        )
        # P0-7: Explicitly verify deny file declares denylist mode (never silently drop allow rules!).
        if loaded_deny.mode != "denylist":
            raise ValueError(
                f"--deny-chats-file {deny_file!r} declares mode={loaded_deny.mode!r}, expected 'denylist'"
            )
        detected_mode = "denylist"
        resolved_empty_deny = resolved_empty_deny or loaded_deny.allow_empty_denylist
        deny_rules.extend(loaded_deny.excluded_rules)

    if inline_allow:
        if detected_mode == "denylist" and (explicit_mode == "denylist" or deny_file or inline_deny):
            raise ValueError("Cannot pass --allow-chats in denylist mode")
        allow_rules.extend(parse_inline_allow_chats(inline_allow, expected_mode="allowlist"))

    if inline_deny:
        if explicit_mode == "allowlist" or allow_rules:
            raise ValueError("Cannot pass --deny-chats alongside allowlist mode/rules")
        detected_mode = "denylist"
        deny_rules.extend(parse_inline_allow_chats(inline_deny, expected_mode="denylist"))

    if allow_rules and deny_rules:
        raise ValueError("Cannot mix allowlist and denylist chat rules simultaneously")
    if (
        policy_configured
        and detected_mode == "denylist"
        and not deny_rules
        and not resolved_empty_deny
    ):
        raise ValueError(
            "denylist mode requires at least one excluded chat rule unless allow_empty_denylist=true"
        )

    resolved_allowlist = (
        ChatAllowlist(
            allow_rules,
            mode=detected_mode,
            excluded_rules=deny_rules,
            allow_empty_denylist=resolved_empty_deny,
        )
        if policy_configured
        else None
    )

    def _opt_float(val: float | None, env_key: str, default: float) -> float:
        if val is not None:
            return _require_finite_float(env_key, float(val))
        raw = environ.get(env_key)
        if raw is not None and raw.strip():
            return _require_finite_float(env_key, float(raw))
        return default

    def _opt_int(val: int | None, env_key: str, default: int) -> int:
        if val is not None:
            if isinstance(val, bool):
                raise ValueError(f"{env_key} must be an integer")
            return int(val)
        raw = environ.get(env_key)
        return int(raw) if raw is not None and raw.strip() else default

    max_mb = _opt_float(max_click_download_mb, ENV_MAX_CLICK_DOWNLOAD_MB, 50.0)
    cooldown = _opt_float(click_download_cooldown_sec, ENV_CLICK_DOWNLOAD_COOLDOWN_SEC, 2.0)
    timeout = _opt_float(download_timeout_sec, ENV_DOWNLOAD_TIMEOUT_SEC, 15.0)
    att_win = _opt_float(attachment_time_window_sec, ENV_ATTACHMENT_TIME_WINDOW_SEC, 1800.0)
    max_pages = _opt_int(max_scroll_pages, ENV_MAX_SCROLL_PAGES, 3)
    clean_rows = _opt_int(stop_after_clean_rows, ENV_STOP_AFTER_CLEAN_ROWS, 4)
    max_chats = _opt_int(max_chats_per_poll, ENV_MAX_CHATS_PER_POLL, 10)
    max_msgs = _opt_int(max_messages_per_chat, ENV_MAX_MESSAGES_PER_CHAT, 50)
    max_off = _opt_int(max_message_offset, ENV_MAX_MESSAGE_OFFSET, 200)
    min_delay = _opt_float(min_action_delay_sec, ENV_MIN_ACTION_DELAY_SEC, 0.0)
    max_delay = _opt_float(max_action_delay_sec, ENV_MAX_ACTION_DELAY_SEC, 0.0)

    if max_mb <= 0 or cooldown < 0 or timeout <= 0 or att_win <= 0:
        raise ValueError("Invalid attachment download guardrail parameters")
    if max_pages < 1 or clean_rows < 1 or max_chats < 1 or not (1 <= max_msgs <= 200) or not (0 <= max_off <= 2000):
        raise ValueError("Invalid radar sweep limit parameters")
    if min_delay < 0 or max_delay < 0 or max_delay < min_delay:
        raise ValueError("Invalid action delay range")

    return P0GuardConfig(
        read_only=resolved_read_only,
        read_only_profile=resolved_profile,
        allowlist=resolved_allowlist,
        state_file=_resolve_server_path(state_file or environ.get(ENV_RADAR_STATE_FILE)),
        title_cache_file=_resolve_server_path(
            title_cache_file or environ.get(ENV_TITLE_CACHE_FILE)
        ),
        wechat_files_dir=_resolve_server_path(wechat_files_dir or environ.get(ENV_FILES_DIR)),
        attachment_layout=resolved_layout,
        allow_click_download=resolved_allow_click,
        max_click_download_mb=max_mb,
        click_download_cooldown_sec=cooldown,
        download_timeout_sec=timeout,
        attachment_time_window_sec=att_win,
        max_scroll_pages=max_pages,
        stop_after_clean_rows=clean_rows,
        max_chats_per_poll=max_chats,
        max_messages_per_chat=max_msgs,
        max_message_offset=max_off,
        min_action_delay_sec=min_delay,
        max_action_delay_sec=max_delay,
        enable_p0_tools=resolved_enable_tools,
    )
