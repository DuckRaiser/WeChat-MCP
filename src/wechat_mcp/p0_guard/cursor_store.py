"""
[INPUT]: 依赖 Python 标准库 dataclasses、datetime、hashlib、json、pathlib、re、typing、unicodedata；依赖 title_cache.py 的 atomic_write_json、file_lock、quarantine_corrupt_file、merge_title_mapping_dicts
[OUTPUT]: 导出 OverlapStatus、CursorDiffResult、StagedCursorUpdate、MessageCursorStore、compute_message_base_hash、extract_message_id
[POS]: p0_guard 的确定性增量游标与已核验文件卡存储层，持久化并按 message_id 对齐去重、跨进程 flock 逐键合并、坏 UTF-8/JSON 去重隔离与后置原子提交
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Sequence
import unicodedata

from .title_cache import (
    atomic_write_json,
    file_lock,
    merge_title_mapping_dicts,
    quarantine_corrupt_file,
)

OverlapStatus = Literal[
    "initial",
    "aligned",
    "no_overlap_gap",
    "ambiguous_identical_window",
    "ambiguous_periodic_window",
]
_WS_RE = re.compile(r"\s+")
_MAX_VERIFIED_CARDS = 2000


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _norm_token(value: Any) -> str:
    if value is None:
        return ""
    return _WS_RE.sub(" ", unicodedata.normalize("NFKC", str(value)).strip())


def extract_message_id(msg: Mapping[str, Any]) -> str | None:
    """Extract normalized non-empty message ID (`message_id`, `msg_id`, or `id`) if present."""
    for key in ("message_id", "msg_id", "id"):
        raw = msg.get(key)
        if raw is not None and not isinstance(raw, bool):
            token = _norm_token(raw)
            if token:
                return token
    return None


def _extract_sender_key(msg: Mapping[str, Any]) -> str:
    sender_name = _norm_token(msg.get("sender_name"))
    sender_role = _norm_token(msg.get("sender") or "UNKNOWN").upper()
    return f"{sender_role}:{sender_name.casefold()}" if sender_name else sender_role


def _extract_content_key(msg: Mapping[str, Any]) -> str:
    parts: list[str] = []
    text = _norm_token(msg.get("text"))
    if text:
        parts.append(text)
    for field in ("filename", "media_type", "forwarded_title", "url", "link_title"):
        val = _norm_token(msg.get(field))
        if val:
            parts.append(f"{field}={val}")
    if msg.get("is_voice"):
        parts.append(f"voice:{msg.get('voice_duration_sec', '')}")
    return "|".join(parts)


def compute_message_base_hash(
    msg: Mapping[str, Any], *, inherited_time_bucket: str = ""
) -> tuple[str, str]:
    """Compute a deterministic SHA-256 base hash from normalized sender, time bucket, and body."""
    explicit_time = _norm_token(msg.get("time"))
    time_bucket = explicit_time if explicit_time else inherited_time_bucket
    canonical = f"{_extract_sender_key(msg)}\x1f{time_bucket}\x1f{_extract_content_key(msg)}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest(), time_bucket


def _longest_suffix_prefix_overlap(
    prev_keys: Sequence[str], curr_keys: Sequence[str]
) -> int:
    max_k = min(len(prev_keys), len(curr_keys))
    for k in range(max_k, 0, -1):
        if list(prev_keys[-k:]) == list(curr_keys[:k]):
            return k
    return 0


def _merge_verified_cards(
    existing: Mapping[str, Any], incoming: Mapping[str, Any]
) -> dict[str, Any]:
    merged: dict[str, Any] = {
        str(k): dict(v) for k, v in existing.items() if isinstance(k, str) and isinstance(v, dict)
    }
    for k, v in incoming.items():
        if isinstance(k, str) and isinstance(v, dict):
            merged[k] = dict(v)
    if len(merged) > _MAX_VERIFIED_CARDS:
        ordered = sorted(
            merged.items(),
            key=lambda kv: str(kv[1].get("created_at") or ""),
        )
        merged = dict(ordered[-_MAX_VERIFIED_CARDS:])
    return merged


@dataclass(frozen=True)
class CursorDiffResult:
    """Result of comparing a chronological message batch against stored cursor state."""

    chat_key: str
    new_messages: list[dict[str, Any]]
    total_input: int
    skipped_duplicate_count: int
    overlap_aligned_count: int
    overlap_status: OverlapStatus
    possible_gap: bool
    upstream_has_more: bool
    next_offset: int | None
    dry_run: bool
    window_size: int


@dataclass(frozen=True)
class StagedCursorUpdate:
    """Deferred cursor mutation committed only after full chat/attachment delivery succeeds."""

    chat_key: str
    appended_entries: tuple[dict[str, Any], ...]
    new_message_count: int
    last_message_time: str | None


class MessageCursorStore:
    """
    Per-chat deterministic cursor, verified file-card provenance registry, and bounded
    sliding-window store with `message_id` alignment, cross-process `flock` per-key
    merging, corrupt UTF-8/JSON quarantine, and two-phase `stage_diff` -> `commit_staged`.
    """

    SCHEMA_VERSION = 1

    def __init__(
        self,
        state_file: Path | str | None = None,
        *,
        max_window_size: int = 500,
        dry_run: bool = False,
    ) -> None:
        if max_window_size < 1:
            raise ValueError("max_window_size must be >= 1")
        self._path: Path | None = Path(state_file).expanduser() if state_file else None
        self._max_window_size = int(max_window_size)
        self._state: dict[str, Any] = {
            "schema_version": self.SCHEMA_VERSION,
            "updated_at": None,
            "chats": {},
            "verified_cards": {},
        }
        if self._path is not None and self._path.exists():
            self.load(dry_run=dry_run)

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def max_window_size(self) -> int:
        return self._max_window_size

    def _validate_state_schema(self, loaded: Any) -> dict[str, Any]:
        if not isinstance(loaded, dict):
            raise ValueError("state root must be a JSON object")
        chats = loaded.get("chats")
        if not isinstance(chats, dict):
            raise ValueError("state.chats must be a JSON object")
        for ck, entry in chats.items():
            if not isinstance(ck, str) or not isinstance(entry, dict):
                raise ValueError(f"invalid chat state entry for {ck!r}")
            win = entry.get("window")
            if not isinstance(win, list):
                raise ValueError(f"chat state window must be a list for {ck!r}")
            for item in win:
                if not isinstance(item, dict) or not isinstance(item.get("fp"), str):
                    raise ValueError(f"invalid window item in chat {ck!r}")
        if "title_cache" in loaded and not isinstance(loaded["title_cache"], dict):
            raise ValueError("state.title_cache must be a JSON object")
        raw_cards = loaded.get("verified_cards", {})
        if not isinstance(raw_cards, dict):
            raise ValueError("state.verified_cards must be a JSON object")
        for cid, card in raw_cards.items():
            if not isinstance(cid, str) or not isinstance(card, dict):
                raise ValueError(f"invalid verified_cards entry for {cid!r}")
        out: dict[str, Any] = {
            "schema_version": int(loaded.get("schema_version", self.SCHEMA_VERSION)),
            "updated_at": loaded.get("updated_at"),
            "chats": dict(chats),
            "verified_cards": {k: dict(v) for k, v in raw_cards.items()},
        }
        if "title_cache" in loaded:
            out["title_cache"] = dict(loaded["title_cache"])
        return out

    def load(self, *, dry_run: bool = False) -> None:
        if self._path is None or not self._path.exists():
            return
        with file_lock(self._path):
            self._load_unlocked(dry_run=dry_run)

    def _load_unlocked(self, *, dry_run: bool = False) -> None:
        assert self._path is not None
        try:
            loaded = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise quarantine_corrupt_file(self._path, str(exc), dry_run=dry_run) from exc
        try:
            self._state = self._validate_state_schema(loaded)
        except (TypeError, ValueError) as exc:
            raise quarantine_corrupt_file(self._path, str(exc), dry_run=dry_run) from exc

    def get_embedded_title_cache(self) -> dict[str, Any]:
        raw = self._state.get("title_cache")
        return dict(raw) if isinstance(raw, dict) else {}

    def get_verified_card(self, card_id: str, *, reload_disk: bool = True) -> dict[str, Any] | None:
        if not isinstance(card_id, str) or not card_id.strip():
            return None
        if reload_disk and self._path is not None and self._path.exists():
            self.load(dry_run=True)
        cards = self._state.get("verified_cards")
        if not isinstance(cards, dict):
            return None
        entry = cards.get(card_id.strip())
        return dict(entry) if isinstance(entry, dict) else None

    def set_embedded_title_cache(self, mappings: dict[str, Any], *, save: bool = True) -> None:
        if not save or self._path is None:
            self._state["title_cache"] = merge_title_mapping_dicts(
                self.get_embedded_title_cache(), mappings
            )
            self._state["updated_at"] = _utc_now_iso()
            return
        with file_lock(self._path):
            if self._path.exists():
                self._load_unlocked()
            self._state["title_cache"] = merge_title_mapping_dicts(
                self.get_embedded_title_cache(), mappings
            )
            self._state["schema_version"] = self.SCHEMA_VERSION
            self._state["updated_at"] = _utc_now_iso()
            atomic_write_json(self._path, self._state)

    def save(self) -> None:
        if self._path is None:
            return
        with file_lock(self._path):
            self._state["schema_version"] = self.SCHEMA_VERSION
            self._state["updated_at"] = _utc_now_iso()
            atomic_write_json(self._path, self._state)

    def get_chat_window(self, chat_key: str) -> list[dict[str, Any]]:
        chat_entry = self._state["chats"].get(chat_key)
        if not isinstance(chat_entry, dict):
            return []
        raw_win = chat_entry.get("window")
        return list(raw_win) if isinstance(raw_win, list) else []

    def stage_diff(
        self,
        chat_key: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        dry_run: bool = False,
        upstream_has_more: bool = False,
        next_offset: int | None = None,
    ) -> tuple[CursorDiffResult, StagedCursorUpdate | None]:
        """Compute incremental diff with `message_id` alignment without mutating disk state."""
        existing_window = self.get_chat_window(chat_key)
        if not messages:
            return (
                CursorDiffResult(
                    chat_key=chat_key,
                    new_messages=[],
                    total_input=0,
                    skipped_duplicate_count=0,
                    overlap_aligned_count=0,
                    overlap_status="initial" if not existing_window else "aligned",
                    possible_gap=False,
                    upstream_has_more=upstream_has_more,
                    next_offset=next_offset,
                    dry_run=dry_run,
                    window_size=len(existing_window),
                ),
                None,
            )

        # P1-2: Build alignment keys incorporating persisted `message_id` whenever present.
        prev_align_keys: list[str] = []
        prev_has_id: list[bool] = []
        for item in existing_window:
            if not isinstance(item, dict):
                continue
            mid = item.get("message_id")
            if isinstance(mid, str) and mid.strip():
                prev_align_keys.append(f"id:{mid.strip()}")
                prev_has_id.append(True)
            elif item.get("base_hash"):
                prev_align_keys.append(f"bh:{item['base_hash']}")
                prev_has_id.append(False)

        seen_fps = {
            str(item["fp"])
            for item in existing_window
            if isinstance(item, dict) and item.get("fp")
        }

        batch_items: list[tuple[dict[str, Any], str, str, str | None, str]] = []
        current_time_bucket = ""
        for raw_msg in messages:
            msg_dict = dict(raw_msg)
            base_hash, current_time_bucket = compute_message_base_hash(
                msg_dict, inherited_time_bucket=current_time_bucket
            )
            msg_id = extract_message_id(msg_dict)
            align_key = f"id:{msg_id}" if msg_id is not None else f"bh:{base_hash}"
            batch_items.append((msg_dict, base_hash, current_time_bucket, msg_id, align_key))

        curr_align_keys = [item[4] for item in batch_items]
        overlap_len = _longest_suffix_prefix_overlap(prev_align_keys, curr_align_keys)

        ordinal_counts: dict[str, int] = {}
        for entry in existing_window:
            if isinstance(entry, dict) and entry.get("base_hash"):
                bh = str(entry["base_hash"])
                ord_val = int(entry.get("ordinal", 1))
                if ord_val > ordinal_counts.get(bh, 0):
                    ordinal_counts[bh] = ord_val

        new_messages: list[dict[str, Any]] = []
        appended_entries: list[dict[str, Any]] = []
        skipped_count = overlap_len
        overlap_status: OverlapStatus
        possible_gap = False

        distinct_time_buckets = {item[2] for item in batch_items if item[2]}
        curr_all_have_id = all(item[3] is not None for item in batch_items)
        matched_prev_all_have_id = (
            overlap_len > 0 and all(prev_has_id[-overlap_len:])
        )
        aligned_by_unique_id = curr_all_have_id and matched_prev_all_have_id

        if not existing_window:
            overlap_status = "initial"
            possible_gap = bool(upstream_has_more)
        elif overlap_len > 0:
            if overlap_len == len(curr_align_keys) and upstream_has_more and not aligned_by_unique_id:
                if len(set(curr_align_keys)) == 1 and len(curr_align_keys) >= 2:
                    overlap_status = "ambiguous_identical_window"
                    possible_gap = True
                elif len(distinct_time_buckets) <= 1:
                    overlap_status = "ambiguous_periodic_window"
                    possible_gap = True
                else:
                    overlap_status = "aligned"
            else:
                overlap_status = "aligned"
        else:
            overlap_status = "no_overlap_gap"
            possible_gap = True

        def _make_entry(
            msg_dict: dict[str, Any],
            base_hash: str,
            time_bucket: str,
            msg_id: str | None,
            ordinal: int,
        ) -> tuple[str, dict[str, Any]]:
            if msg_id is not None:
                fp = hashlib.sha256(f"id:{msg_id}".encode("utf-8")).hexdigest()
            else:
                fp = hashlib.sha256(f"{base_hash}#{ordinal}".encode("utf-8")).hexdigest()
            entry: dict[str, Any] = {
                "base_hash": base_hash,
                "ordinal": ordinal,
                "fp": fp,
                "time_bucket": time_bucket,
            }
            if msg_id is not None:
                entry["message_id"] = msg_id
            return fp, entry

        if overlap_len > 0:
            for msg_dict, base_hash, time_bucket, msg_id, _ in batch_items[overlap_len:]:
                next_ord = ordinal_counts.get(base_hash, 0) + 1
                ordinal_counts[base_hash] = next_ord
                fp, entry = _make_entry(msg_dict, base_hash, time_bucket, msg_id, next_ord)
                if fp in seen_fps:
                    skipped_count += 1
                    continue
                seen_fps.add(fp)
                enriched = dict(msg_dict)
                enriched["fingerprint"] = fp
                new_messages.append(enriched)
                appended_entries.append(entry)
        else:
            batch_ordinals: dict[str, int] = {}
            for msg_dict, base_hash, time_bucket, msg_id, _ in batch_items:
                occ = batch_ordinals.get(base_hash, 0) + 1
                batch_ordinals[base_hash] = occ
                fp, entry = _make_entry(msg_dict, base_hash, time_bucket, msg_id, occ)
                if fp in seen_fps:
                    skipped_count += 1
                    continue
                seen_fps.add(fp)
                enriched = dict(msg_dict)
                enriched["fingerprint"] = fp
                new_messages.append(enriched)
                appended_entries.append(entry)

        projected_len = min(self._max_window_size, len(existing_window) + len(appended_entries))
        staged = (
            None
            if dry_run
            else StagedCursorUpdate(
                chat_key=chat_key,
                appended_entries=tuple(appended_entries),
                new_message_count=len(new_messages),
                last_message_time=batch_items[-1][2] or None,
            )
        )
        return (
            CursorDiffResult(
                chat_key=chat_key,
                new_messages=new_messages,
                total_input=len(messages),
                skipped_duplicate_count=skipped_count,
                overlap_aligned_count=overlap_len,
                overlap_status=overlap_status,
                possible_gap=possible_gap,
                upstream_has_more=upstream_has_more,
                next_offset=next_offset,
                dry_run=dry_run,
                window_size=projected_len,
            ),
            staged,
        )

    def commit_staged(
        self,
        updates: Sequence[StagedCursorUpdate],
        *,
        embedded_title_cache: dict[str, Any] | None = None,
        verified_cards: Mapping[str, dict[str, Any]] | None = None,
    ) -> None:
        """Atomically apply staged cursors, title cache, and verified cards under `flock`."""
        if not updates and embedded_title_cache is None and not verified_cards:
            return
        with file_lock(self._path):
            if self._path is not None and self._path.exists():
                self._load_unlocked()
            now_iso = _utc_now_iso()
            for upd in updates:
                prev_chat = self._state["chats"].get(upd.chat_key)
                prev_win = (
                    list(prev_chat.get("window", [])) if isinstance(prev_chat, dict) else []
                )
                prev_total = (
                    int(prev_chat.get("total_seen", 0)) if isinstance(prev_chat, dict) else 0
                )
                prev_last_time = (
                    prev_chat.get("last_message_time") if isinstance(prev_chat, dict) else None
                )
                seen_fps = {str(x["fp"]) for x in prev_win if isinstance(x, dict) and x.get("fp")}
                merged_new = [e for e in upd.appended_entries if e["fp"] not in seen_fps]
                new_window = (prev_win + merged_new)[-self._max_window_size :]
                self._state["chats"][upd.chat_key] = {
                    "window": new_window,
                    "total_seen": prev_total + len(merged_new),
                    "last_poll_at": now_iso,
                    "last_message_time": upd.last_message_time or prev_last_time,
                }
            if embedded_title_cache is not None:
                self._state["title_cache"] = merge_title_mapping_dicts(
                    self.get_embedded_title_cache(), embedded_title_cache
                )
            if verified_cards:
                self._state["verified_cards"] = _merge_verified_cards(
                    self._state.get("verified_cards", {}), verified_cards
                )
            self._state["schema_version"] = self.SCHEMA_VERSION
            self._state["updated_at"] = now_iso
            if self._path is not None:
                atomic_write_json(self._path, self._state)

    def diff_and_advance(
        self,
        chat_key: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        dry_run: bool = False,
        upstream_has_more: bool = False,
        next_offset: int | None = None,
    ) -> CursorDiffResult:
        """Compute diff and immediately commit atomically when `dry_run=False`."""
        diff, staged = self.stage_diff(
            chat_key,
            messages,
            dry_run=dry_run,
            upstream_has_more=upstream_has_more,
            next_offset=next_offset,
        )
        if staged is not None:
            self.commit_staged([staged])
        return diff
