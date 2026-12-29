"""
[INPUT]: 依赖 Python 标准库 contextlib、dataclasses、datetime、difflib、fcntl、json、os、pathlib、shutil、tempfile、typing；依赖 allowlist.py 的 normalize_chat_name
[OUTPUT]: 导出 CorruptStateError、TitleMappingEntry、TitleMappingCache、atomic_write_json、file_lock、quarantine_corrupt_file
[POS]: p0_guard 的原子落盘、跨进程文件锁、损坏隔离与截断名↔完整 Header 映射缓存层
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterator

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover
    _fcntl = None  # type: ignore[assignment]

from .allowlist import normalize_chat_name


class CorruptStateError(RuntimeError):
    """Raised when a persisted cursor or title cache JSON file is corrupt or invalid."""

    def __init__(self, message: str, *, path: Path, quarantine_path: Path | None = None) -> None:
        super().__init__(message)
        self.path = path
        self.quarantine_path = quarantine_path


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_compact_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


@contextmanager
def file_lock(path: Path | None) -> Iterator[None]:
    """Acquire an exclusive cross-process `fcntl.flock` lock alongside `path`."""
    if path is None or _fcntl is None:
        yield
        return
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.parent / f".{target.name}.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        _fcntl.flock(fd, _fcntl.LOCK_EX)
        try:
            yield
        finally:
            _fcntl.flock(fd, _fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _fsync_directory(directory: Path) -> None:
    try:
        dir_fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via same-dir temp file + fsync + os.replace + parent-dir fsync."""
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
        _fsync_directory(target.parent)
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def quarantine_corrupt_file(path: Path, reason: str) -> CorruptStateError:
    """Copy a corrupt state file to `<file>.corrupt.<ts>` and return `CorruptStateError`."""
    target = Path(path).expanduser()
    quarantine_path = target.parent / f"{target.name}.corrupt.{_utc_compact_ts()}"
    try:
        if target.exists():
            shutil.copy2(target, quarantine_path)
    except OSError:
        quarantine_path = None  # type: ignore[assignment]
    return CorruptStateError(
        f"Corrupt state file {target}: {reason} (backup: {quarantine_path})",
        path=target,
        quarantine_path=quarantine_path,
    )


def _title_compatibility(sidebar_title: str, full_header: str) -> float:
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
        if not isinstance(data.get("full_header"), str) or not data["full_header"].strip():
            raise ValueError(f"Invalid full_header for key {sidebar_key!r}")
        conflicts_raw = data.get("conflict_headers", [])
        if not isinstance(conflicts_raw, list):
            raise ValueError(f"conflict_headers must be a list for key {sidebar_key!r}")
        return cls(
            sidebar_key=sidebar_key,
            full_header=data["full_header"],
            canonical_name=str(data.get("canonical_name") or data["full_header"]),
            confidence=float(data.get("confidence", 0.0)),
            hits=int(data.get("hits", 1)),
            ambiguous=bool(data.get("ambiguous", False)),
            conflict_headers=tuple(str(x) for x in conflicts_raw),
            updated_at=str(data.get("updated_at") or ""),
        )


class TitleMappingCache:
    """
    Persistent mapping cache for `normalized_sidebar_title -> (full_header, canonical_name)`.

    Only stores authorized chats; protects against misclicks, full-header collisions,
    concurrent cross-process writes (`flock`), and corrupt state files.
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
        with file_lock(self._path):
            self._load_unlocked()

    def _load_unlocked(self) -> None:
        assert self._path is not None
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise quarantine_corrupt_file(self._path, str(exc)) from exc
        if not isinstance(raw, dict) or not isinstance(raw.get("mappings"), dict):
            raise quarantine_corrupt_file(self._path, "expected object with 'mappings' dict")
        try:
            self.load_from_dict(raw["mappings"])
        except (TypeError, ValueError) as exc:
            raise quarantine_corrupt_file(self._path, str(exc)) from exc

    def load_from_dict(self, mappings: dict[str, Any]) -> None:
        if not isinstance(mappings, dict):
            raise ValueError("title_cache mappings must be a dict")
        loaded: dict[str, TitleMappingEntry] = {}
        for key, item in mappings.items():
            if not isinstance(key, str) or not isinstance(item, dict):
                raise ValueError(f"Invalid title_cache entry for key {key!r}")
            loaded[key] = TitleMappingEntry.from_dict(key, item)
        self._entries = loaded

    def to_dict(self) -> dict[str, dict[str, Any]]:
        return {k: v.to_dict() for k, v in sorted(self._entries.items())}

    def save(self) -> None:
        if self._path is None:
            return
        with file_lock(self._path):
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
        if entry is None or entry.ambiguous or entry.confidence < self._min_lookup_confidence:
            return None
        return entry

    def get_raw_entry(self, sidebar_title: str) -> TitleMappingEntry | None:
        key, _ = normalize_chat_name(sidebar_title)
        return self._entries.get(key) if key else None

    def check_conflict(self, sidebar_title: str, full_header: str) -> tuple[bool, str | None]:
        """
        Check whether `(sidebar_title, full_header)` is already ambiguous, collides
        with a previously cached distinct full Header, or is unrelated (possible misclick).
        """
        key, _ = normalize_chat_name(sidebar_title)
        norm_hdr, _ = normalize_chat_name(full_header)
        if not key or not norm_hdr:
            return (True, "empty_title")
        if _title_compatibility(sidebar_title, full_header) < self._min_learn_similarity:
            return (True, "header_sidebar_mismatch")
        existing = self._entries.get(key)
        if existing is None:
            return (False, None)
        if existing.ambiguous:
            return (True, "cached_ambiguous")
        existing_norm_hdr, _ = normalize_chat_name(existing.full_header)
        if existing_norm_hdr != norm_hdr:
            return (True, "distinct_full_header_collision")
        return (False, None)

    def record(
        self,
        sidebar_title: str,
        full_header: str,
        *,
        canonical_name: str | None = None,
        dry_run: bool = False,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Learn or reinforce an authorized `sidebar_title -> full_header` mapping."""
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
                if persist:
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
                if persist:
                    self.save()
            return {"status": "confirmed", "entry": updated.to_dict()}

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
            if persist:
                self.save()
        return {
            "status": "conflict_ambiguous",
            "reason": "distinct_full_header_collision",
            "entry": flagged.to_dict(),
        }
