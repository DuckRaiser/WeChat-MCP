"""
[INPUT]: 依赖 Python 标准库 dataclasses、datetime、hashlib、json、pathlib、re、typing、unicodedata；依赖 title_cache.py 的 atomic_write_json
[OUTPUT]: 导出 CursorDiffResult、MessageCursorStore、compute_message_base_hash
[POS]: p0_guard 的确定性增量游标与消息指纹去重存储层；提供滑窗重叠对齐、相同短消息防误杀、有界裁剪与原子写盘
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
import unicodedata

from .title_cache import atomic_write_json

_WS_RE = re.compile(r"\s+")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _norm_token(value: Any) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).strip()
    return _WS_RE.sub(" ", text)


def _extract_sender_key(msg: Mapping[str, Any]) -> str:
    sender_name = _norm_token(msg.get("sender_name"))
    sender_role = _norm_token(msg.get("sender") or "UNKNOWN").upper()
    if sender_name:
        return f"{sender_role}:{sender_name.casefold()}"
    return sender_role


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
    """
    Compute a deterministic SHA-256 base hash for a message using normalized sender,
    resolved time bucket, and normalized text/media summary.

    Returns `(base_hash_hex, effective_time_bucket)`.
    """
    explicit_time = _norm_token(msg.get("time"))
    time_bucket = explicit_time if explicit_time else inherited_time_bucket
    sender_key = _extract_sender_key(msg)
    content_key = _extract_content_key(msg)
    canonical = f"{sender_key}\x1f{time_bucket}\x1f{content_key}"
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return digest, time_bucket


def _longest_suffix_prefix_overlap(
    prev_hashes: Sequence[str], curr_hashes: Sequence[str]
) -> int:
    """Return length `k` of the longest suffix of `prev_hashes` matching prefix of `curr_hashes`."""
    max_k = min(len(prev_hashes), len(curr_hashes))
    for k in range(max_k, 0, -1):
        if list(prev_hashes[-k:]) == list(curr_hashes[:k]):
            return k
    return 0


@dataclass(frozen=True)
class CursorDiffResult:
    """Result of comparing an incoming chronological message batch against stored cursor state."""

    chat_key: str
    new_messages: list[dict[str, Any]]
    total_input: int
    skipped_duplicate_count: int
    overlap_aligned_count: int
    dry_run: bool
    window_size: int


class MessageCursorStore:
    """
    Per-chat deterministic cursor & bounded sliding-window fingerprint store.

    Handles both overlapping sliding-window re-reads (via suffix-prefix alignment)
    and repeated identical short messages within the same minute (e.g. two consecutive
    `"收到"` messages receive distinct per-bucket ordinals).
    """

    SCHEMA_VERSION = 1

    def __init__(
        self,
        state_file: Path | str | None = None,
        *,
        max_window_size: int = 500,
    ) -> None:
        if max_window_size < 1:
            raise ValueError("max_window_size must be >= 1")
        self._path: Path | None = Path(state_file).expanduser() if state_file else None
        self._max_window_size = int(max_window_size)
        self._state: dict[str, Any] = {
            "schema_version": self.SCHEMA_VERSION,
            "updated_at": None,
            "chats": {},
        }
        if self._path is not None and self._path.exists():
            self.load()

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def max_window_size(self) -> int:
        return self._max_window_size

    def load(self) -> None:
        if self._path is None or not self._path.exists():
            return
        loaded = json.loads(self._path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            chats = loaded.get("chats")
            self._state = {
                "schema_version": int(loaded.get("schema_version", self.SCHEMA_VERSION)),
                "updated_at": loaded.get("updated_at"),
                "chats": dict(chats) if isinstance(chats, dict) else {},
            }
            if isinstance(loaded.get("title_cache"), dict):
                self._state["title_cache"] = dict(loaded["title_cache"])

    def get_embedded_title_cache(self) -> dict[str, Any]:
        raw = self._state.get("title_cache")
        return dict(raw) if isinstance(raw, dict) else {}

    def set_embedded_title_cache(
        self, mappings: dict[str, Any], *, save: bool = True
    ) -> None:
        self._state["title_cache"] = dict(mappings)
        self._state["updated_at"] = _utc_now_iso()
        if save:
            self.save()

    def save(self) -> None:
        if self._path is None:
            return
        self._state["schema_version"] = self.SCHEMA_VERSION
        self._state["updated_at"] = _utc_now_iso()
        atomic_write_json(self._path, self._state)

    def get_chat_window(self, chat_key: str) -> list[dict[str, Any]]:
        chat_entry = self._state["chats"].get(chat_key)
        if not isinstance(chat_entry, dict):
            return []
        raw_win = chat_entry.get("window")
        return list(raw_win) if isinstance(raw_win, list) else []

    def diff_and_advance(
        self,
        chat_key: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        dry_run: bool = False,
    ) -> CursorDiffResult:
        """
        Compute truly new messages for `chat_key` and optionally advance + persist cursor.

        `messages` must be ordered oldest -> newest (matching `fetch_messages_by_chat`).
        """
        if not messages:
            existing_window = self.get_chat_window(chat_key)
            return CursorDiffResult(
                chat_key=chat_key,
                new_messages=[],
                total_input=0,
                skipped_duplicate_count=0,
                overlap_aligned_count=0,
                dry_run=dry_run,
                window_size=len(existing_window),
            )

        existing_window = self.get_chat_window(chat_key)
        prev_base_hashes = [
            str(item["base_hash"])
            for item in existing_window
            if isinstance(item, dict) and item.get("base_hash")
        ]
        seen_fps = {
            str(item["fp"])
            for item in existing_window
            if isinstance(item, dict) and item.get("fp")
        }

        # Pre-compute base hashes carrying forward canvas timestamp dividers.
        batch_items: list[tuple[dict[str, Any], str, str]] = []
        current_time_bucket = ""
        for raw_msg in messages:
            msg_dict = dict(raw_msg)
            base_hash, current_time_bucket = compute_message_base_hash(
                msg_dict, inherited_time_bucket=current_time_bucket
            )
            batch_items.append((msg_dict, base_hash, current_time_bucket))

        curr_base_hashes = [item[1] for item in batch_items]
        overlap_len = _longest_suffix_prefix_overlap(prev_base_hashes, curr_base_hashes)

        # Count occurrences of each base_hash already present in the aligned overlap tail
        # so a new repeated message in the same minute gets the next ordinal cleanly.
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

        if overlap_len > 0:
            # Everything strictly after the aligned overlap is chronologically newer.
            for msg_dict, base_hash, time_bucket in batch_items[overlap_len:]:
                next_ord = ordinal_counts.get(base_hash, 0) + 1
                ordinal_counts[base_hash] = next_ord
                fp = hashlib.sha256(f"{base_hash}#{next_ord}".encode("utf-8")).hexdigest()
                enriched = dict(msg_dict)
                enriched["fingerprint"] = fp
                new_messages.append(enriched)
                appended_entries.append(
                    {
                        "base_hash": base_hash,
                        "ordinal": next_ord,
                        "fp": fp,
                        "time_bucket": time_bucket,
                    }
                )
        else:
            # No suffix-prefix overlap (first poll or large jump ahead): assign within-batch
            # ordinals so repeated messages in the same minute are distinct, while still
            # skipping any fingerprint already in the bounded sliding window.
            batch_ordinals: dict[str, int] = {}
            for msg_dict, base_hash, time_bucket in batch_items:
                occ = batch_ordinals.get(base_hash, 0) + 1
                batch_ordinals[base_hash] = occ
                fp = hashlib.sha256(f"{base_hash}#{occ}".encode("utf-8")).hexdigest()
                if fp in seen_fps:
                    skipped_count += 1
                    continue
                seen_fps.add(fp)
                enriched = dict(msg_dict)
                enriched["fingerprint"] = fp
                new_messages.append(enriched)
                appended_entries.append(
                    {
                        "base_hash": base_hash,
                        "ordinal": occ,
                        "fp": fp,
                        "time_bucket": time_bucket,
                    }
                )

        new_window = (existing_window + appended_entries)[-self._max_window_size :]
        if not dry_run:
            prev_chat = self._state["chats"].get(chat_key)
            prev_total = (
                int(prev_chat.get("total_seen", 0)) if isinstance(prev_chat, dict) else 0
            )
            last_time = (
                batch_items[-1][2]
                or (
                    prev_chat.get("last_message_time")
                    if isinstance(prev_chat, dict)
                    else None
                )
            )
            self._state["chats"][chat_key] = {
                "window": new_window,
                "total_seen": prev_total + len(new_messages),
                "last_poll_at": _utc_now_iso(),
                "last_message_time": last_time,
            }
            self.save()

        return CursorDiffResult(
            chat_key=chat_key,
            new_messages=new_messages,
            total_input=len(messages),
            skipped_duplicate_count=skipped_count,
            overlap_aligned_count=overlap_len,
            dry_run=dry_run,
            window_size=len(new_window),
        )
