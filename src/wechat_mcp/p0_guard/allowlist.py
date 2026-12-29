"""
[INPUT]: 依赖 Python 标准库 dataclasses、re、typing、unicodedata
[OUTPUT]: 导出 PolicyMode、ChatRule、AllowlistMatch、PolicyDecision、ChatAllowlist、ChatPolicy、normalize_chat_name、min_prefix_len、are_builtin_equivalent_names
[POS]: p0_guard 的双模式会话名单门禁引擎，执行跨索引冲突校验、严格非截断精确 Header 否决权、中英内置别名等价及严格字段白名单防泄露过滤
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Iterable, Literal
import unicodedata

MatchType = Literal["canonical", "alias", "prefix"]
PolicyMode = Literal["allowlist", "denylist"]

_TRAILING_ELLIPSIS_RE = re.compile(r"(?:\u2026+|\.{2,})\s*$")
_DASH_RUN_RE = re.compile(r"\s*[-‐‑‒–—―−－~～_]+\s*")
_AMP_RUN_RE = re.compile(r"\s*&\s*")
_WS_RUN_RE = re.compile(r"\s+")
_CJK_CHAR_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)

_BUILTIN_ALIAS_GROUPS: tuple[tuple[str, ...], ...] = (
    ("File Transfer", "文件传输助手", "檔案傳輸助手"),
    ("WeChat Team", "微信团队", "微信團隊"),
    ("Weixin Pay", "WeChat Pay", "微信支付"),
)

_SAFE_CERTAIN_ROW_KEYS: frozenset[str] = frozenset(
    {
        "chat_name",
        "time",
        "preview",
        "unread",
        "unread_badge",
        "unread_count",
        "unread_count_capped",
        "mentioned_me",
        "has_draft",
    }
)
_SAFE_ERROR_KEYS: frozenset[str] = frozenset(
    {"ok", "error", "error_code", "policy_mode", "reason", "detail", "message", "tool", "param"}
)


def _has_cjk(text: str) -> bool:
    return bool(_CJK_CHAR_RE.search(text))


def min_prefix_len(text: str, *, truncated: bool = False) -> int:
    if _has_cjk(text):
        return 3 if truncated else 2
    return 5 if truncated else 4


def normalize_chat_name(raw: str) -> tuple[str, bool]:
    """
    Normalize a WeChat chat title deterministically for policy matching.

    Returns `(normalized_text, was_truncated)`. Punctuation-only strings such as
    `"..."` or `"---"` normalize to `""` so they are always rejected as invalid.
    """
    if not isinstance(raw, str):
        return ("", False)
    text = unicodedata.normalize("NFKC", raw).strip()
    if not text:
        return ("", False)

    was_truncated = False
    stripped = _TRAILING_ELLIPSIS_RE.sub("", text).strip()
    if stripped != text:
        was_truncated = True
        text = stripped

    if not text:
        return ("", was_truncated)

    text = _DASH_RUN_RE.sub("-", text)
    text = _AMP_RUN_RE.sub("&", text)
    text = _WS_RUN_RE.sub(" ", text).strip()
    norm = text.casefold()
    if not norm or _PUNCT_ONLY_RE.match(norm):
        return ("", was_truncated)
    return (norm, was_truncated)


def _expand_builtin_aliases(name: str) -> tuple[str, ...]:
    norm, _ = normalize_chat_name(name)
    if not norm:
        return ()
    for group in _BUILTIN_ALIAS_GROUPS:
        if norm in {normalize_chat_name(item)[0] for item in group}:
            return group
    return ()


def are_builtin_equivalent_names(a: str, b: str) -> bool:
    """Return True when two non-truncated chat names belong to the same builtin alias group."""
    na, ta = normalize_chat_name(a)
    nb, tb = normalize_chat_name(b)
    if not na or not nb or ta or tb:
        return False
    if na == nb:
        return True
    for group in _BUILTIN_ALIAS_GROUPS:
        norms = {normalize_chat_name(item)[0] for item in group}
        if na in norms and nb in norms:
            return True
    return False


@dataclass(frozen=True)
class ChatRule:
    """Validated chat rule supporting canonical name, OCR aliases, prefixes, and optional per-chat subdir."""

    canonical_name: str
    aliases: tuple[str, ...] = ()
    prefix_matches: tuple[str, ...] = ()
    files_subdir: str | None = None

    def __post_init__(self) -> None:
        canonical = self.canonical_name.strip() if isinstance(self.canonical_name, str) else ""
        norm_canon, _ = normalize_chat_name(canonical)
        if not canonical or not norm_canon:
            raise ValueError(
                f"ChatRule.canonical_name must remain non-empty after normalization: {self.canonical_name!r}"
            )
        cleaned_aliases: list[str] = []
        for alias in self.aliases:
            if not isinstance(alias, str) or not normalize_chat_name(alias)[0]:
                raise ValueError(f"Invalid alias {alias!r} in ChatRule({canonical!r})")
            cleaned_aliases.append(alias.strip())
        cleaned_prefixes: list[str] = []
        for prefix in self.prefix_matches:
            if not isinstance(prefix, str):
                raise ValueError(f"Invalid prefix {prefix!r} in ChatRule({canonical!r})")
            norm_p, _ = normalize_chat_name(prefix)
            if not norm_p or len(norm_p) < min_prefix_len(norm_p):
                raise ValueError(
                    f"prefix_matches entry {prefix!r} in ChatRule({canonical!r}) is empty or too short"
                )
            cleaned_prefixes.append(prefix.strip())
        cleaned_subdir: str | None = None
        if self.files_subdir is not None:
            if not isinstance(self.files_subdir, str) or not self.files_subdir.strip():
                raise ValueError(f"Invalid files_subdir {self.files_subdir!r} in ChatRule({canonical!r})")
            sub = self.files_subdir.strip()
            parts = sub.replace("\\", "/").split("/")
            if sub.startswith("/") or sub.startswith("\\") or "\x00" in sub or any(
                p in ("", ".", "..") for p in parts
            ):
                raise ValueError(
                    f"files_subdir must be a safe relative path without '..': {self.files_subdir!r}"
                )
            cleaned_subdir = "/".join(parts)
        object.__setattr__(self, "canonical_name", canonical)
        object.__setattr__(self, "aliases", tuple(cleaned_aliases))
        object.__setattr__(self, "prefix_matches", tuple(cleaned_prefixes))
        object.__setattr__(self, "files_subdir", cleaned_subdir)


@dataclass(frozen=True)
class AllowlistMatch:
    """Structured result describing how an input chat name matched a rule set."""

    canonical_name: str
    match_type: MatchType
    matched_pattern: str
    raw_input: str

    def to_dict(self) -> dict[str, str]:
        return {
            "canonical_name": self.canonical_name,
            "match_type": self.match_type,
            "matched_pattern": self.matched_pattern,
            "raw_input": self.raw_input,
        }


@dataclass(frozen=True)
class PolicyDecision:
    """Structured authorization decision returned by `ChatAllowlist`."""

    allowed: bool
    policy_mode: PolicyMode
    reason: str
    canonical_name: str | None
    raw_input: str
    match_type: MatchType | None = None
    matched_pattern: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "policy_mode": self.policy_mode,
            "reason": self.reason,
            "canonical_name": self.canonical_name,
            "raw_input": self.raw_input,
            "match_type": self.match_type,
            "matched_pattern": self.matched_pattern,
        }


class _RuleMatcher:
    """Indexed matcher supporting both sidebar candidate matching and exact Header verification."""

    def __init__(self, rules: Iterable[ChatRule]) -> None:
        self.rules: tuple[ChatRule, ...] = tuple(rules)
        self._canonical_index: dict[str, list[tuple[ChatRule, str]]] = {}
        self._alias_index: dict[str, list[tuple[ChatRule, str]]] = {}
        self._prefix_entries: list[tuple[str, ChatRule, str]] = []
        self._full_targets: list[tuple[str, ChatRule, str]] = []

        for rule in self.rules:
            norm_canon, _ = normalize_chat_name(rule.canonical_name)
            self._canonical_index.setdefault(norm_canon, []).append((rule, rule.canonical_name))
            self._full_targets.append((norm_canon, rule, rule.canonical_name))
            for b_alias in _expand_builtin_aliases(rule.canonical_name):
                nb, _ = normalize_chat_name(b_alias)
                if nb and nb != norm_canon:
                    self._alias_index.setdefault(nb, []).append((rule, b_alias))
                    self._full_targets.append((nb, rule, b_alias))
            for alias in rule.aliases:
                norm_alias, _ = normalize_chat_name(alias)
                self._alias_index.setdefault(norm_alias, []).append((rule, alias))
                self._full_targets.append((norm_alias, rule, alias))
                for b_alias in _expand_builtin_aliases(alias):
                    nb, _ = normalize_chat_name(b_alias)
                    if nb and nb != norm_alias:
                        self._alias_index.setdefault(nb, []).append((rule, b_alias))
                        self._full_targets.append((nb, rule, b_alias))
            for prefix in rule.prefix_matches:
                norm_prefix, _ = normalize_chat_name(prefix)
                self._prefix_entries.append((norm_prefix, rule, prefix))

        self._prefix_entries.sort(key=lambda item: len(item[0]), reverse=True)

        # P1-5: Cross-index conflict validation — reject any normalized name that maps to
        # two distinct rules across canonical_name and aliases (prevents silent shadowing).
        for norm_key, canon_hits in self._canonical_index.items():
            owners = {r.canonical_name for r, _ in canon_hits}
            for r, _ in self._alias_index.get(norm_key, ()):
                owners.add(r.canonical_name)
            if len(owners) > 1:
                raise ValueError(
                    f"Conflicting chat rule index for {norm_key!r}: maps to multiple rules {sorted(owners)}"
                )
        for norm_key, alias_hits in self._alias_index.items():
            owners = {r.canonical_name for r, _ in alias_hits}
            if len(owners) > 1:
                raise ValueError(
                    f"Conflicting chat alias {norm_key!r}: maps to multiple rules {sorted(owners)}"
                )

    @staticmethod
    def _pick_unique(
        hits: list[tuple[ChatRule, str]] | None,
        match_type: MatchType,
        raw_name: str,
        *,
        fail_closed_on_ambiguity: bool,
    ) -> AllowlistMatch | None:
        if not hits:
            return None
        unique_canons = {r.canonical_name for r, _ in hits}
        if len(unique_canons) == 1 or not fail_closed_on_ambiguity:
            rule, pat = hits[0]
            return AllowlistMatch(rule.canonical_name, match_type, pat, raw_name)
        return None

    def match_exact(self, raw_name: str | None) -> AllowlistMatch | None:
        """
        Strict full-Header matcher (P0-3): rejects truncated strings (`...`/`…`), never
        uses prefix matching, and fails closed if an alias maps to multiple distinct rules.
        """
        if not isinstance(raw_name, str) or not raw_name.strip():
            return None
        norm_input, was_truncated = normalize_chat_name(raw_name)
        if not norm_input or was_truncated:
            return None

        exact_c = self._pick_unique(
            self._canonical_index.get(norm_input),
            "canonical",
            raw_name,
            fail_closed_on_ambiguity=True,
        )
        if exact_c is not None:
            return exact_c
        return self._pick_unique(
            self._alias_index.get(norm_input),
            "alias",
            raw_name,
            fail_closed_on_ambiguity=True,
        )

    def match(
        self, raw_name: str | None, *, fail_closed_on_ambiguity: bool = True
    ) -> AllowlistMatch | None:
        """Sidebar/candidate matcher supporting canonical, alias, prefix, and truncated stems."""
        if not isinstance(raw_name, str) or not raw_name.strip():
            return None
        norm_input, was_truncated = normalize_chat_name(raw_name)
        if not norm_input:
            return None

        if not was_truncated:
            exact_c = self._pick_unique(
                self._canonical_index.get(norm_input),
                "canonical",
                raw_name,
                fail_closed_on_ambiguity=fail_closed_on_ambiguity,
            )
            if exact_c is not None:
                return exact_c
            exact_a = self._pick_unique(
                self._alias_index.get(norm_input),
                "alias",
                raw_name,
                fail_closed_on_ambiguity=fail_closed_on_ambiguity,
            )
            if exact_a is not None:
                return exact_a

        prefix_candidates = [
            (len(np), rule, rp)
            for np, rule, rp in self._prefix_entries
            if norm_input.startswith(np)
        ]
        if prefix_candidates:
            best_len = prefix_candidates[0][0]
            top = [c for c in prefix_candidates if c[0] == best_len]
            if len({c[1].canonical_name for c in top}) == 1 or not fail_closed_on_ambiguity:
                _, rule, raw_prefix = top[0]
                return AllowlistMatch(rule.canonical_name, "prefix", raw_prefix, raw_name)
            return None

        if was_truncated and len(norm_input) >= min_prefix_len(norm_input, truncated=True):
            trunc_hits: dict[str, tuple[ChatRule, str]] = {}
            for norm_target, rule, raw_target in self._full_targets:
                if norm_target.startswith(norm_input):
                    trunc_hits.setdefault(rule.canonical_name, (rule, raw_target))
            for norm_prefix, rule, raw_prefix in self._prefix_entries:
                if norm_prefix.startswith(norm_input):
                    trunc_hits.setdefault(rule.canonical_name, (rule, raw_prefix))
            if len(trunc_hits) == 1 or (len(trunc_hits) > 1 and not fail_closed_on_ambiguity):
                rule, matched_pat = next(iter(trunc_hits.values()))
                return AllowlistMatch(rule.canonical_name, "prefix", matched_pat, raw_name)

        return None


class ChatAllowlist:
    """
    Dual-mode chat access policy (`allowlist` | `denylist`) where an opened chat's
    non-truncated, uniquely verified full Header has absolute veto authority.
    """

    def __init__(
        self,
        rules: Iterable[ChatRule] = (),
        *,
        mode: PolicyMode = "allowlist",
        excluded_rules: Iterable[ChatRule] = (),
        allow_empty_denylist: bool = False,
    ) -> None:
        if mode not in ("allowlist", "denylist"):
            raise ValueError(f"Unsupported policy mode: {mode!r}")
        self._mode: PolicyMode = mode
        self._allow_empty_denylist = bool(allow_empty_denylist)
        rules_tuple = tuple(rules)
        excluded_tuple = tuple(excluded_rules)
        if mode == "denylist" and not excluded_tuple and rules_tuple:
            excluded_tuple, rules_tuple = rules_tuple, ()
        self._allow_matcher = _RuleMatcher(rules_tuple)
        self._deny_matcher = _RuleMatcher(excluded_tuple)

    @property
    def mode(self) -> PolicyMode:
        return self._mode

    @property
    def allow_empty_denylist(self) -> bool:
        return self._allow_empty_denylist

    @property
    def rules(self) -> tuple[ChatRule, ...]:
        return self._allow_matcher.rules

    @property
    def excluded_rules(self) -> tuple[ChatRule, ...]:
        return self._deny_matcher.rules

    @property
    def canonical_names(self) -> tuple[str, ...]:
        return tuple(rule.canonical_name for rule in self._allow_matcher.rules)

    @property
    def excluded_canonical_names(self) -> tuple[str, ...]:
        return tuple(rule.canonical_name for rule in self._deny_matcher.rules)

    def rule_for_canonical(self, canonical_name: str) -> ChatRule | None:
        target = normalize_chat_name(canonical_name)[0]
        for rule in self._allow_matcher.rules:
            if normalize_chat_name(rule.canonical_name)[0] == target:
                return rule
        return None

    def __len__(self) -> int:
        return len(self._deny_matcher.rules if self._mode == "denylist" else self._allow_matcher.rules)

    def match(self, raw_name: str | None) -> AllowlistMatch | None:
        return self._allow_matcher.match(raw_name, fail_closed_on_ambiguity=True)

    def match_excluded(self, raw_name: str | None) -> AllowlistMatch | None:
        return self._deny_matcher.match(raw_name, fail_closed_on_ambiguity=False)

    def evaluate_header(self, full_header: str | None) -> PolicyDecision:
        """
        Strict post-navigation authorization using ONLY a complete, non-truncated Header.
        Never accepts ellipsis-truncated Headers, prefix-only matches in allowlist mode,
        or ambiguous alias collisions.
        """
        hdr = full_header.strip() if isinstance(full_header, str) else ""
        norm_hdr, was_truncated = normalize_chat_name(hdr)
        if not hdr or not norm_hdr:
            return PolicyDecision(False, self._mode, "missing_or_invalid_header", None, hdr)
        if was_truncated:
            return PolicyDecision(False, self._mode, "truncated_header_rejected", None, hdr)

        if self._mode == "allowlist":
            exact_hit = self._allow_matcher.match_exact(hdr)
            if exact_hit is not None:
                return PolicyDecision(
                    allowed=True,
                    policy_mode="allowlist",
                    reason="allowlist_exact_header",
                    canonical_name=exact_hit.canonical_name,
                    raw_input=hdr,
                    match_type=exact_hit.match_type,
                    matched_pattern=exact_hit.matched_pattern,
                )
            return PolicyDecision(False, "allowlist", "not_in_allowlist", None, hdr)

        # Denylist: block conservatively on exact, alias, or prefix match.
        deny_hit = self.match_excluded(hdr)
        if deny_hit is not None:
            return PolicyDecision(
                allowed=False,
                policy_mode="denylist",
                reason="chat_excluded",
                canonical_name=deny_hit.canonical_name,
                raw_input=hdr,
                match_type=deny_hit.match_type,
                matched_pattern=deny_hit.matched_pattern,
            )
        return PolicyDecision(True, "denylist", "denylist_pass", hdr, hdr)

    def evaluate(
        self, raw_name: str | None, *, resolved_header: str | None = None
    ) -> PolicyDecision:
        """
        Evaluate sidebar candidate or request authorization.
        When `resolved_header` is supplied, delegates strictly to `evaluate_header`.
        """
        if resolved_header is not None:
            return self.evaluate_header(resolved_header)

        primary = raw_name.strip() if isinstance(raw_name, str) else ""
        norm, _ = normalize_chat_name(primary)
        if not primary:
            return PolicyDecision(False, self._mode, "missing_chat_name", None, "")
        if not norm:
            return PolicyDecision(False, self._mode, "invalid_chat_name", None, primary)

        if self._mode == "allowlist":
            hit = self.match(primary)
            if hit is not None:
                return PolicyDecision(
                    True, "allowlist", "allowlist_match", hit.canonical_name, primary,
                    hit.match_type, hit.matched_pattern,
                )
            return PolicyDecision(False, "allowlist", "not_in_allowlist", None, primary)

        deny_hit = self.match_excluded(primary)
        if deny_hit is not None:
            return PolicyDecision(
                False, "denylist", "chat_excluded", deny_hit.canonical_name, primary,
                deny_hit.match_type, deny_hit.matched_pattern,
            )
        return PolicyDecision(True, "denylist", "denylist_pass", primary, primary)

    def is_allowed(
        self, raw_name: str | None, *, resolved_header: str | None = None
    ) -> bool:
        return self.evaluate(raw_name, resolved_header=resolved_header).allowed

    def filter_recent_chats_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """
        Construct a safe whitelist-filtered `list_recent_chats` payload:
        - Certain verified rows keep only whitelisted display fields.
        - Truncated or prefix-matched (uncertain) rows strip `preview` and all
          non-essential metadata to prevent leakage across colliding prefixes.
        """
        if not isinstance(payload, dict) or not payload.get("ok"):
            return self.sanitize_error_payload(payload) if isinstance(payload, dict) else payload

        filtered_rows: list[dict[str, Any]] = []
        raw_rows = payload.get("recent_chats")
        if isinstance(raw_rows, list):
            for row in raw_rows:
                if not isinstance(row, dict):
                    continue
                raw_title = row.get("chat_name")
                decision = self.evaluate(raw_title if isinstance(raw_title, str) else None)
                if not decision.allowed:
                    continue
                _, was_trunc = normalize_chat_name(str(raw_title or ""))
                is_uncertain = was_trunc or decision.match_type == "prefix"
                if is_uncertain:
                    # Strict minimal field whitelist for uncertain/truncated sidebar rows (P0-5).
                    filtered_rows.append(
                        {
                            "chat_name": str(raw_title),
                            "canonical_name": decision.canonical_name,
                            "unread": bool(row.get("unread", False)),
                            "preview": None,
                            "preview_redacted": True,
                        }
                    )
                else:
                    safe_row = {k: row[k] for k in _SAFE_CERTAIN_ROW_KEYS if k in row}
                    if decision.canonical_name:
                        safe_row["canonical_name"] = decision.canonical_name
                    filtered_rows.append(safe_row)

        out: dict[str, Any] = {
            "ok": True,
            "policy_mode": self._mode,
            "policy_filtered": True,
            "allowlist_filtered": True,
            "sidebar_collapsed": bool(payload.get("sidebar_collapsed", False)),
            "recent_chats": filtered_rows,
            "returned_count": len(filtered_rows),
            "scanned_count": len(filtered_rows),
            "has_more": False,
        }
        current_chat = payload.get("current_chat")
        if isinstance(current_chat, str) and current_chat.strip():
            cur_dec = self.evaluate_header(current_chat)
            if cur_dec.allowed:
                out["current_chat"] = current_chat
                out["current_chat_canonical"] = cur_dec.canonical_name
            else:
                out["current_chat"] = None
                out["current_chat_filtered"] = True
        else:
            out["current_chat"] = None
        return out

    def sanitize_error_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Construct a strict field-whitelisted error payload stripping any unauthorized data."""
        cleaned: dict[str, Any] = {
            k: payload[k] for k in _SAFE_ERROR_KEYS if k in payload
        }
        cleaned["ok"] = False
        cleaned.setdefault("policy_mode", self._mode)
        cands = payload.get("candidates")
        if isinstance(cands, dict):
            cleaned["candidates"] = {
                bucket: [
                    c for c in items if isinstance(c, str) and self.evaluate_header(c).allowed
                ]
                for bucket, items in cands.items()
                if isinstance(items, list)
            }
        return cleaned


ChatPolicy = ChatAllowlist
