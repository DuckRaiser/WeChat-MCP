"""
[INPUT]: 依赖 Python 标准库 dataclasses、datetime、difflib、json、os、pathlib、tempfile、typing；依赖 allowlist.py 的 normalize_chat_name
[OUTPUT]: 导出 TitleMappingEntry、TitleMappingCache、atomic_write_json
[POS]: p0_guard 的侧边栏截断名与完整 Header 标题持久化映射缓存层；供 pinned_radar.py 精准消歧并原子写盘
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from .allowlist import normalize_chat_name


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via same-directory temp file + fsync + os.replace."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_name = handle.name
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
        tmp_name = None
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _title_compatibility(sidebar_title: str, full_header: str) -> float:
    """Estimate compatibility between a sidebar OCR title and opened chat Header."""
    norm_sb, was_trunc = normalize_chat_name(sidebar_title)
    norm_hdr, _ = normalize_chat_name(full_header)
    if not norm_sb or not norm_hdr:
        return 0.0
    if norm_sb == norm_hdr:
        return 1.0
    if norm_hdr.startswith(norm_sb):
        return 0.98 if was_trunc else 0.92
    if norm_sb in norm_hdr and len(norm_sb) >= 3:
        return 0.85
    prefix_slice = norm_hdr[: len(norm_sb)]
    ratio = SequenceMatcher(None, norm_sb, prefix_slice if was_trunc else norm_hdr).ratio()
    return round(ratio, 4)


@dataclass(frozen=True)
class TitleMappingEntry:
    """Cached resolution from a normalized sidebar display name to its full Header."""

    sidebar_key: str
    full_header: str
    canonical_name: str
    confidence: float
    hits: int
    ambiguous: bool
    conflict_headers: tuple[str, ...]
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sidebar_key": self.sidebar_key,
            "full_header": self.full_header,
            "canonical_name": self.canonical_name,
            "confidence": self.confidence,
            "hits": self.hits,
            "ambiguous": self.ambiguous,
            "conflict_headers": list(self.conflict_headers),
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, sidebar_key: str, data: dict[str, Any]) -> TitleMappingEntry:
        return cls(
            sidebar_key=sidebar_key,
            full_header=str(data.get("full_header") or ""),
            canonical_name=str(data.get("canonical_name") or data.get("full_header") or ""),
            confidence=float(data.get("confidence", 0.0)),
            hits=int(data.get("hits", 1)),
            ambiguous=bool(data.get("ambiguous", False)),
            conflict_headers=tuple(str(x) for x in data.get("conflict_headers", [])),
            updated_at=str(data.get("updated_at") or ""),
        )


class TitleMappingCache:
    """
    Persistent mapping cache for `normalized_sidebar_title -> (full_header, canonical_name)`.

    Guards against accidental misclicks (low sidebar/header similarity) and prefix
    collisions (two distinct full headers sharing the exact same truncated sidebar string).
    """

    SCHEMA_VERSION = 1

    def __init__(
        self,
        cache_file: Path | str | None = None,
        *,
        min_learn_similarity: float = 0.55,
        min_lookup_confidence: float = 0.70,
    ) -> None:
        self._path: Path | None = Path(cache_file).expanduser() if cache_file else None
        self._min_learn_similarity = float(min_learn_similarity)
        self._min_lookup_confidence = float(min_lookup_confidence)
        self._entries: dict[str, TitleMappingEntry] = {}
        if self._path is not None and self._path.exists():
            self.load()

    @property
    def path(self) -> Path | None:
        return self._path

    def load(self) -> None:
        if self._path is None or not self._path.exists():
            return
        raw = json.loads(self._path.read_text(encoding="utf-8"))
        entries_raw = raw.get("mappings") if isinstance(raw, dict) else None
        if isinstance(entries_raw, dict):
            self.load_from_dict(entries_raw)

    def load_from_dict(self, mappings: dict[str, Any]) -> None:
        loaded: dict[str, TitleMappingEntry] = {}
        for key, item in mappings.items():
            if isinstance(key, str) and isinstance(item, dict) and item.get("full_header"):
                loaded[key] = TitleMappingEntry.from_dict(key, item)
        self._entries = loaded

    def to_dict(self) -> dict[str, dict[str, Any]]:
        return {k: v.to_dict() for k, v in sorted(self._entries.items())}

    def save(self) -> None:
        if self._path is None:
            return
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "updated_at": _utc_now_iso(),
            "mappings": self.to_dict(),
        }
        atomic_write_json(self._path, payload)

    def lookup(self, sidebar_title: str | None) -> TitleMappingEntry | None:
        """Return an unambiguous, high-confidence mapping for `sidebar_title`, else None."""
        if not isinstance(sidebar_title, str) or not sidebar_title.strip():
            return None
        key, _ = normalize_chat_name(sidebar_title)
        if not key:
            return None
        entry = self._entries.get(key)
        if entry is None:
            return None
        if entry.ambiguous or entry.confidence < self._min_lookup_confidence:
            return None
        return entry

    def get_raw_entry(self, sidebar_title: str) -> TitleMappingEntry | None:
        key, _ = normalize_chat_name(sidebar_title)
        return self._entries.get(key) if key else None

    def record(
        self,
        sidebar_title: str,
        full_header: str,
        *,
        canonical_name: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """
        Learn or reinforce `sidebar_title -> full_header` mapping.

        Refuses unrelated header mismatches and marks colliding full headers as
        `ambiguous=True` without overwriting the original mapping.
        """
        key, _ = normalize_chat_name(sidebar_title)
        clean_header = full_header.strip() if isinstance(full_header, str) else ""
        if not key or not clean_header:
            return {"status": "ignored", "reason": "empty_title"}

        similarity = _title_compatibility(sidebar_title, clean_header)
        if similarity < self._min_learn_similarity:
            return {
                "status": "rejected_mismatch",
                "reason": "header_sidebar_mismatch",
                "similarity": similarity,
            }

        resolved_canonical = (canonical_name or clean_header).strip()
        now_iso = _utc_now_iso()
        existing = self._entries.get(key)

        if existing is None:
            entry = TitleMappingEntry(
                sidebar_key=key,
                full_header=clean_header,
                canonical_name=resolved_canonical,
                confidence=similarity,
                hits=1,
                ambiguous=False,
                conflict_headers=(),
                updated_at=now_iso,
            )
            if not dry_run:
                self._entries[key] = entry
                self.save()
            return {"status": "learned", "entry": entry.to_dict()}

        existing_norm_hdr, _ = normalize_chat_name(existing.full_header)
        new_norm_hdr, _ = normalize_chat_name(clean_header)
        if existing_norm_hdr == new_norm_hdr:
            updated = TitleMappingEntry(
                sidebar_key=key,
                full_header=existing.full_header,
                canonical_name=resolved_canonical or existing.canonical_name,
                confidence=max(existing.confidence, similarity),
                hits=existing.hits + 1,
                ambiguous=existing.ambiguous,
                conflict_headers=existing.conflict_headers,
                updated_at=now_iso,
            )
            if not dry_run:
                self._entries[key] = updated
                self.save()
            return {"status": "confirmed", "entry": updated.to_dict()}

        # Distinct full header under the exact same sidebar key -> mark ambiguous, never blind-overwrite!
        conflicts = list(existing.conflict_headers)
        if clean_header not in conflicts:
            conflicts.append(clean_header)
        flagged = TitleMappingEntry(
            sidebar_key=key,
            full_header=existing.full_header,
            canonical_name=existing.canonical_name,
            confidence=min(existing.confidence, 0.35),
            hits=existing.hits,
            ambiguous=True,
            conflict_headers=tuple(conflicts),
            updated_at=now_iso,
        )
        if not dry_run:
            self._entries[key] = flagged
            self.save()
        return {
            "status": "conflict_ambiguous",
            "reason": "distinct_full_header_collision",
            "entry": flagged.to_dict(),
        }
