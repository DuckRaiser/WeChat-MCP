"""
[INPUT]: 依赖 Python 标准库 dataclasses、re、typing、unicodedata
[OUTPUT]: 导出 PolicyMode、ChatRule、AllowlistMatch、PolicyDecision、ChatAllowlist、ChatPolicy、normalize_chat_name
[POS]: p0_guard 独立外挂层的会话名单门禁引擎，支持 allowlist 白名单与 denylist 黑名单排除双模式及 OCR 归一化匹配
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


def _has_cjk(text: str) -> bool:
    return bool(_CJK_CHAR_RE.search(text))


def _min_prefix_len(text: str, *, truncated: bool = False) -> int:
    if _has_cjk(text):
        return 3 if truncated else 2
    return 5 if truncated else 4


def normalize_chat_name(raw: str) -> tuple[str, bool]:
    """
    Normalize a WeChat chat title deterministically for policy matching.

    Applies NFKC normalization (converting full-width symbols such as `＆`/`－` to ASCII),
    strips trailing sidebar truncation ellipses (`...`/`…`), normalizes dash/ampersand OCR
    variants (`--`/`—`/`–` -> `-`, ` & ` -> `&`), collapses whitespace, and casefolds.

    Returns `(normalized_text, was_truncated)`.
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
    return (text.casefold(), was_truncated)


@dataclass(frozen=True)
class ChatRule:
    """Single chat rule supporting canonical name, OCR aliases, and prefix matches."""

    canonical_name: str
    aliases: tuple[str, ...] = ()
    prefix_matches: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        canonical = self.canonical_name.strip()
        if not canonical:
            raise ValueError("ChatRule.canonical_name must be a non-empty string")
        object.__setattr__(self, "canonical_name", canonical)
        object.__setattr__(self, "aliases", tuple(a.strip() for a in self.aliases if isinstance(a, str) and a.strip()))
        object.__setattr__(self, "prefix_matches", tuple(p.strip() for p in self.prefix_matches if isinstance(p, str) and p.strip()))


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
    """Structured authorization decision returned by `ChatAllowlist.evaluate`."""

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
    """Internal indexed matcher shared by allowlist rules and denylist exclusion rules."""

    def __init__(self, rules: Iterable[ChatRule]) -> None:
        self.rules: tuple[ChatRule, ...] = tuple(rules)
        self._canonical_index: dict[str, tuple[ChatRule, str]] = {}
        self._alias_index: dict[str, tuple[ChatRule, str]] = {}
        self._prefix_entries: list[tuple[str, ChatRule, str]] = []
        self._full_targets: list[tuple[str, ChatRule, str]] = []

        for rule in self.rules:
            norm_canon, _ = normalize_chat_name(rule.canonical_name)
            if norm_canon:
                self._canonical_index.setdefault(norm_canon, (rule, rule.canonical_name))
                self._full_targets.append((norm_canon, rule, rule.canonical_name))
            for alias in rule.aliases:
                norm_alias, _ = normalize_chat_name(alias)
                if norm_alias:
                    self._alias_index.setdefault(norm_alias, (rule, alias))
                    self._full_targets.append((norm_alias, rule, alias))
            for prefix in rule.prefix_matches:
                norm_prefix, _ = normalize_chat_name(prefix)
                if norm_prefix and len(norm_prefix) >= _min_prefix_len(norm_prefix):
                    self._prefix_entries.append((norm_prefix, rule, prefix))

        self._prefix_entries.sort(key=lambda item: len(item[0]), reverse=True)

    def match(self, raw_name: str | None, *, fail_closed_on_ambiguity: bool = True) -> AllowlistMatch | None:
        if not isinstance(raw_name, str) or not raw_name.strip():
            return None
        norm_input, was_truncated = normalize_chat_name(raw_name)
        if not norm_input:
            return None

        canon_hit = self._canonical_index.get(norm_input)
        if canon_hit is not None:
            rule, pattern = canon_hit
            return AllowlistMatch(rule.canonical_name, "canonical", pattern, raw_name)

        alias_hit = self._alias_index.get(norm_input)
        if alias_hit is not None:
            rule, pattern = alias_hit
            return AllowlistMatch(rule.canonical_name, "alias", pattern, raw_name)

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

        if was_truncated and len(norm_input) >= _min_prefix_len(norm_input, truncated=True):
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
    Dual-mode chat access policy supporting:
    - `mode="allowlist"`: allow only chats matching `rules` (default-deny).
    - `mode="denylist"`: allow all chats EXCEPT those matching `excluded_rules`
      (anti-leakage OCR-tolerant matching on canonical/aliases/prefix/truncation).
    """

    def __init__(
        self,
        rules: Iterable[ChatRule] = (),
        *,
        mode: PolicyMode = "allowlist",
        excluded_rules: Iterable[ChatRule] = (),
    ) -> None:
        if mode not in ("allowlist", "denylist"):
            raise ValueError(f"Unsupported policy mode: {mode!r}")
        self._mode: PolicyMode = mode
        rules_tuple = tuple(rules)
        excluded_tuple = tuple(excluded_rules)
        if mode == "denylist" and not excluded_tuple and rules_tuple:
            excluded_tuple = rules_tuple
            rules_tuple = ()
        self._allow_matcher = _RuleMatcher(rules_tuple)
        self._deny_matcher = _RuleMatcher(excluded_tuple)

    @property
    def mode(self) -> PolicyMode:
        return self._mode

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

    def __len__(self) -> int:
        if self._mode == "denylist":
            return len(self._deny_matcher.rules)
        return len(self._allow_matcher.rules)

    def match(self, raw_name: str | None) -> AllowlistMatch | None:
        """
        Match `raw_name` against the allowlist rules (used in allowlist mode and
        canonical resolution). In denylist mode, returns None unless an allow rule exists.
        """
        return self._allow_matcher.match(raw_name, fail_closed_on_ambiguity=True)

    def match_excluded(self, raw_name: str | None) -> AllowlistMatch | None:
        """
        Match `raw_name` against denylist exclusion rules. Uses conservative matching
        (`fail_closed_on_ambiguity=False`) so even an ambiguous truncated match to
        excluded entries blocks rather than leaks.
        """
        return self._deny_matcher.match(raw_name, fail_closed_on_ambiguity=False)

    def evaluate(
        self,
        raw_name: str | None,
        *,
        resolved_header: str | None = None,
    ) -> PolicyDecision:
        """Evaluate whether a chat is permitted under the active policy mode."""
        primary_raw = raw_name if isinstance(raw_name, str) else ""
        header_str = resolved_header.strip() if isinstance(resolved_header, str) else ""

        if not primary_raw.strip() and not header_str:
            return PolicyDecision(
                allowed=False,
                policy_mode=self._mode,
                reason="missing_chat_name",
                canonical_name=None,
                raw_input=primary_raw,
            )

        if self._mode == "allowlist":
            # Prefer full header when provided, then fall back to raw sidebar/input name.
            for candidate in (header_str, primary_raw):
                if not candidate.strip():
                    continue
                hit = self.match(candidate)
                if hit is not None:
                    return PolicyDecision(
                        allowed=True,
                        policy_mode="allowlist",
                        reason="allowlist_match",
                        canonical_name=hit.canonical_name,
                        raw_input=primary_raw or header_str,
                        match_type=hit.match_type,
                        matched_pattern=hit.matched_pattern,
                    )
            return PolicyDecision(
                allowed=False,
                policy_mode="allowlist",
                reason="not_in_allowlist",
                canonical_name=None,
                raw_input=primary_raw or header_str,
            )

        # Denylist mode: block if EITHER resolved_header OR raw_name matches excluded rules!
        for candidate in (header_str, primary_raw):
            if not candidate.strip():
                continue
            deny_hit = self.match_excluded(candidate)
            if deny_hit is not None:
                return PolicyDecision(
                    allowed=False,
                    policy_mode="denylist",
                    reason="chat_excluded",
                    canonical_name=deny_hit.canonical_name,
                    raw_input=candidate,
                    match_type=deny_hit.match_type,
                    matched_pattern=deny_hit.matched_pattern,
                )

        # Not excluded -> permitted. Canonical name prefers full header over truncated raw.
        effective_name = header_str or primary_raw.strip()
        return PolicyDecision(
            allowed=True,
            policy_mode="denylist",
            reason="denylist_pass",
            canonical_name=effective_name,
            raw_input=primary_raw or header_str,
        )

    def is_allowed(
        self,
        raw_name: str | None,
        *,
        resolved_header: str | None = None,
    ) -> bool:
        return self.evaluate(raw_name, resolved_header=resolved_header).allowed

    def filter_recent_chats_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """
        Filter `list_recent_chats` response according to the active policy mode:
        - `allowlist`: keep only matching sessions and attach `canonical_name`.
        - `denylist`: drop any session matching `excluded_chats`.
        """
        if not isinstance(payload, dict) or not payload.get("ok"):
            return payload

        result = dict(payload)
        result["policy_mode"] = self._mode
        raw_rows = payload.get("recent_chats")
        if isinstance(raw_rows, list):
            filtered_rows: list[dict[str, Any]] = []
            for row in raw_rows:
                if not isinstance(row, dict):
                    continue
                decision = self.evaluate(row.get("chat_name"))
                if not decision.allowed:
                    continue
                enriched = dict(row)
                if decision.canonical_name:
                    enriched["canonical_name"] = decision.canonical_name
                filtered_rows.append(enriched)
            result["recent_chats"] = filtered_rows
            result["returned_count"] = len(filtered_rows)
            result["allowlist_filtered"] = True

        current_chat = payload.get("current_chat")
        if isinstance(current_chat, str) and current_chat.strip():
            cur_decision = self.evaluate(current_chat)
            if not cur_decision.allowed:
                result["current_chat"] = None
                result["current_chat_filtered"] = True
            elif cur_decision.canonical_name:
                result["current_chat_canonical"] = cur_decision.canonical_name

        return result


ChatPolicy = ChatAllowlist
