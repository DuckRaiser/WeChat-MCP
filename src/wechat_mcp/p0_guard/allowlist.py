"""
[INPUT]: 依赖 Python 标准库 dataclasses、re、typing、unicodedata
[OUTPUT]: 导出 PolicyMode、ChatRule、AllowlistMatch、PolicyDecision、ChatAllowlist、ChatPolicy、normalize_chat_name
[POS]: p0_guard 的双模式会话名单门禁引擎，强化完整 Header 绝对否决权、中英内置别名等价、错误候选与预览防泄露过滤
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

# Built-in WeChat bilingual session aliases so excluding/allowing one covers all variants.
_BUILTIN_ALIAS_GROUPS: tuple[tuple[str, ...], ...] = (
    ("File Transfer", "文件传输助手", "檔案傳輸助手"),
    ("WeChat Team", "微信团队", "微信團隊"),
    ("Weixin Pay", "WeChat Pay", "微信支付"),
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
        group_norms = {normalize_chat_name(item)[0] for item in group}
        if norm in group_norms:
            return group
    return ()


@dataclass(frozen=True)
class ChatRule:
    """Validated chat rule supporting canonical name, OCR aliases, and prefixes."""

    canonical_name: str
    aliases: tuple[str, ...] = ()
    prefix_matches: tuple[str, ...] = ()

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
        object.__setattr__(self, "canonical_name", canonical)
        object.__setattr__(self, "aliases", tuple(cleaned_aliases))
        object.__setattr__(self, "prefix_matches", tuple(cleaned_prefixes))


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
    """Internal indexed matcher shared by allowlist rules and denylist exclusion rules."""

    def __init__(self, rules: Iterable[ChatRule]) -> None:
        self.rules: tuple[ChatRule, ...] = tuple(rules)
        self._canonical_index: dict[str, tuple[ChatRule, str]] = {}
        self._alias_index: dict[str, tuple[ChatRule, str]] = {}
        self._prefix_entries: list[tuple[str, ChatRule, str]] = []
        self._full_targets: list[tuple[str, ChatRule, str]] = []

        for rule in self.rules:
            norm_canon, _ = normalize_chat_name(rule.canonical_name)
            self._canonical_index.setdefault(norm_canon, (rule, rule.canonical_name))
            self._full_targets.append((norm_canon, rule, rule.canonical_name))
            for builtin_alias in _expand_builtin_aliases(rule.canonical_name):
                nb, _ = normalize_chat_name(builtin_alias)
                if nb and nb != norm_canon:
                    self._alias_index.setdefault(nb, (rule, builtin_alias))
                    self._full_targets.append((nb, rule, builtin_alias))
            for alias in rule.aliases:
                norm_alias, _ = normalize_chat_name(alias)
                self._alias_index.setdefault(norm_alias, (rule, alias))
                self._full_targets.append((norm_alias, rule, alias))
                for builtin_alias in _expand_builtin_aliases(alias):
                    nb, _ = normalize_chat_name(builtin_alias)
                    if nb and nb != norm_alias:
                        self._alias_index.setdefault(nb, (rule, builtin_alias))
                        self._full_targets.append((nb, rule, builtin_alias))
            for prefix in rule.prefix_matches:
                norm_prefix, _ = normalize_chat_name(prefix)
                self._prefix_entries.append((norm_prefix, rule, prefix))

        self._prefix_entries.sort(key=lambda item: len(item[0]), reverse=True)

    def match(
        self, raw_name: str | None, *, fail_closed_on_ambiguity: bool = True
    ) -> AllowlistMatch | None:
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
    verified full Header has absolute veto authority over sidebar titles and cache.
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
            excluded_tuple, rules_tuple = rules_tuple, ()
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
        return len(self._deny_matcher.rules if self._mode == "denylist" else self._allow_matcher.rules)

    def match(self, raw_name: str | None) -> AllowlistMatch | None:
        return self._allow_matcher.match(raw_name, fail_closed_on_ambiguity=True)

    def match_excluded(self, raw_name: str | None) -> AllowlistMatch | None:
        return self._deny_matcher.match(raw_name, fail_closed_on_ambiguity=False)

    def evaluate_header(self, full_header: str | None) -> PolicyDecision:
        """
        Strict post-navigation authorization using ONLY the verified full Header title.
        Never falls back to sidebar strings or cached titles.
        """
        hdr = full_header.strip() if isinstance(full_header, str) else ""
        norm_hdr, _ = normalize_chat_name(hdr)
        if not hdr or not norm_hdr:
            return PolicyDecision(
                allowed=False,
                policy_mode=self._mode,
                reason="missing_or_invalid_header",
                canonical_name=None,
                raw_input=hdr,
            )

        if self._mode == "allowlist":
            hit = self.match(hdr)
            if hit is not None:
                return PolicyDecision(
                    allowed=True,
                    policy_mode="allowlist",
                    reason="allowlist_match",
                    canonical_name=hit.canonical_name,
                    raw_input=hdr,
                    match_type=hit.match_type,
                    matched_pattern=hit.matched_pattern,
                )
            return PolicyDecision(
                allowed=False,
                policy_mode="allowlist",
                reason="not_in_allowlist",
                canonical_name=None,
                raw_input=hdr,
            )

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
        return PolicyDecision(
            allowed=True,
            policy_mode="denylist",
            reason="denylist_pass",
            canonical_name=hdr,
            raw_input=hdr,
        )

    def evaluate(
        self,
        raw_name: str | None,
        *,
        resolved_header: str | None = None,
    ) -> PolicyDecision:
        """
        Evaluate authorization. When `resolved_header` is supplied, it has absolute
        authority (no fallback to `raw_name` if header is invalid or unauthorized).
        """
        if resolved_header is not None:
            return self.evaluate_header(resolved_header)

        primary = raw_name.strip() if isinstance(raw_name, str) else ""
        norm, _ = normalize_chat_name(primary)
        if not primary:
            return PolicyDecision(False, self._mode, "missing_chat_name", None, "")
        if not norm:
            return PolicyDecision(False, self._mode, "invalid_chat_name", None, primary)
        return self.evaluate_header(primary)

    def is_allowed(
        self, raw_name: str | None, *, resolved_header: str | None = None
    ) -> bool:
        return self.evaluate(raw_name, resolved_header=resolved_header).allowed

    def filter_recent_chats_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """
        Filter `list_recent_chats` response without leaking unauthorized chats,
        global session counts, or previews of ambiguous short-truncated rows.
        """
        if not isinstance(payload, dict) or not payload.get("ok"):
            return self.sanitize_error_payload(payload) if isinstance(payload, dict) else payload

        result = dict(payload)
        result["policy_mode"] = self._mode
        result["policy_filtered"] = True
        raw_rows = payload.get("recent_chats")
        if isinstance(raw_rows, list):
            filtered_rows: list[dict[str, Any]] = []
            for row in raw_rows:
                if not isinstance(row, dict):
                    continue
                raw_title = row.get("chat_name")
                decision = self.evaluate(raw_title if isinstance(raw_title, str) else None)
                if not decision.allowed:
                    continue
                enriched = dict(row)
                if decision.canonical_name:
                    enriched["canonical_name"] = decision.canonical_name
                # In denylist mode, redact previews of short-truncated titles whose full
                # name cannot yet be proven distinct from excluded entries.
                norm_t, was_trunc = normalize_chat_name(str(raw_title or ""))
                if self._mode == "denylist" and was_trunc and len(norm_t) < min_prefix_len(
                    norm_t, truncated=True
                ):
                    enriched["preview"] = None
                    enriched["preview_redacted"] = True
                filtered_rows.append(enriched)
            result["recent_chats"] = filtered_rows
            result["returned_count"] = len(filtered_rows)
            result["scanned_count"] = len(filtered_rows)
            result["has_more"] = False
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

    def sanitize_error_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Strip unauthorized chat names from error `candidates` and `current_chat`."""
        cleaned = dict(payload)
        cands = cleaned.get("candidates")
        if isinstance(cands, dict):
            new_cands: dict[str, Any] = {}
            for bucket, items in cands.items():
                if isinstance(items, list):
                    new_cands[bucket] = [
                        c for c in items if isinstance(c, str) and self.is_allowed(c)
                    ]
                else:
                    new_cands[bucket] = items
            cleaned["candidates"] = new_cands
        cur = cleaned.get("current_chat")
        if isinstance(cur, str) and not self.is_allowed(cur):
            cleaned["current_chat"] = None
        return cleaned


ChatPolicy = ChatAllowlist
