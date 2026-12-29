"""
[INPUT]: 依赖 Python 标准库 dataclasses、datetime、difflib、hashlib、os、pathlib、re、typing、unicodedata
[OUTPUT]: 导出 DEFAULT_SUPPORTED_EXTENSIONS、AttachmentClue、parse_size_to_bytes、extract_attachment_clues、compute_file_sha256、mtime_to_iso、iter_candidate_files、score_attachment_candidate、find_local_attachments
[POS]: p0_guard 的纯本地磁盘只读附件扫描与模糊评分器；被 attachments.py（L1/L2/L3 管线）与 server_guard.py 调用
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
import hashlib
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
import unicodedata

DEFAULT_SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".xlsx",
        ".xls",
        ".xlsm",
        ".xlsb",
        ".csv",
        ".docx",
        ".doc",
        ".pptx",
        ".ppt",
        ".txt",
        ".md",
        ".zip",
        ".rar",
        ".7z",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
    }
)

_TEMP_SUFFIXES: frozenset[str] = frozenset(
    {".tmp", ".part", ".partial", ".downloading", ".crdownload", ".download", ".bak"}
)

_DUP_SUFFIX_RE = re.compile(r"(?:\s*[\(（]\s*\d+\s*[\)）]|\s*_\d+)\s*$")
_ELLIPSIS_RE = re.compile(r"(?:\u2026+|\.{2,})")
_SIZE_RE = re.compile(r"(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>GB|G|MB|M|KB|K|B)\b", re.IGNORECASE)
_FILENAME_IN_TEXT_RE = re.compile(
    r"(?P<name>[^\s\[\]()（）<>\"'：:]{1,180}?\.(?:pdf|xlsx|xls|xlsm|xlsb|csv|docx|doc|pptx|ppt|txt|md|zip|rar|7z|png|jpe?g|webp))",
    re.IGNORECASE,
)
_FILE_PREFIX_RE = re.compile(r"^\s*[\[【(]?(?:file|文件)[\]】)]?\s*", re.IGNORECASE)


def parse_size_to_bytes(raw: Any) -> int | None:
    """Parse human-readable file sizes such as `'12.5 MB'` or `'450KB'` into bytes."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return int(raw) if raw >= 0 else None
    text = unicodedata.normalize("NFKC", str(raw)).strip()
    if not text:
        return None
    m = _SIZE_RE.search(text)
    if m is None:
        return None
    multipliers = {
        "B": 1,
        "K": 1024,
        "KB": 1024,
        "M": 1024**2,
        "MB": 1024**2,
        "G": 1024**3,
        "GB": 1024**3,
    }
    return int(float(m.group("num")) * multipliers[m.group("unit").upper()])


def _norm_stem(name: str) -> str:
    text = unicodedata.normalize("NFKC", name).strip()
    stem = Path(text).stem if "." in text else text
    stem = _DUP_SUFFIX_RE.sub("", stem).strip()
    stem = re.sub(r"[\s_\-‐‑‒–—―]+", "", stem)
    return stem.casefold()


def _strip_dup_suffix_from_filename(filename: str) -> str:
    p = Path(unicodedata.normalize("NFKC", filename).strip())
    clean_stem = _DUP_SUFFIX_RE.sub("", p.stem).strip()
    return f"{clean_stem}{p.suffix.casefold()}"


def _is_temp_or_hidden(path: Path) -> bool:
    name = path.name
    if not name or name.startswith(".") or name.startswith("~$"):
        return True
    lowered = name.casefold()
    return any(lowered.endswith(suf) for suf in _TEMP_SUFFIXES)


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def mtime_to_iso(mtime: float) -> str:
    return datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class AttachmentClue:
    """Attachment metadata extracted from a WeChat message or explicit search query."""

    filename: str
    expected_ext: str | None = None
    declared_size_bytes: int | None = None
    message_index: int | None = None
    sender: str | None = None
    time_hint: str | None = None
    reference_epoch: float | None = None
    card_hint: dict[str, Any] | None = None


def extract_attachment_clues(
    messages: Sequence[Mapping[str, Any]],
    *,
    reference_epoch: float | None = None,
) -> list[AttachmentClue]:
    """Extract attachment clues from incremental WeChat messages."""
    clues: list[AttachmentClue] = []
    for idx, msg in enumerate(messages):
        explicit_filename = msg.get("filename")
        text = str(msg.get("text") or "")
        declared_size = parse_size_to_bytes(msg.get("size_bytes") or msg.get("file_size"))
        if declared_size is None and text:
            declared_size = parse_size_to_bytes(text)

        filename: str | None = None
        if isinstance(explicit_filename, str) and explicit_filename.strip():
            filename = explicit_filename.strip()
        else:
            m = _FILENAME_IN_TEXT_RE.search(_FILE_PREFIX_RE.sub("", text))
            if m is not None:
                filename = m.group("name").strip()

        if not filename:
            continue

        clues.append(
            AttachmentClue(
                filename=filename,
                expected_ext=Path(filename).suffix.casefold() or None,
                declared_size_bytes=declared_size,
                message_index=idx,
                sender=str(msg.get("sender_name") or msg.get("sender") or "") or None,
                time_hint=str(msg.get("time") or "") or None,
                reference_epoch=reference_epoch,
                card_hint=dict(msg["card_hint"]) if isinstance(msg.get("card_hint"), dict) else None,
            )
        )
    return clues


def iter_candidate_files(
    root_dir: Path,
    *,
    allowed_extensions: frozenset[str] = DEFAULT_SUPPORTED_EXTENSIONS,
    max_files: int = 5000,
) -> list[tuple[Path, os.stat_result]]:
    """Read-only recursive scan skipping hidden, temp/partial, and 0-byte files."""
    root = Path(root_dir).expanduser()
    if not root.exists() or not root.is_dir():
        return []

    found: list[tuple[Path, os.stat_result]] = []
    stack: list[Path] = [root]
    while stack and len(found) < max_files:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                entries = list(it)
        except OSError:
            continue
        for entry in entries:
            if len(found) >= max_files:
                break
            entry_path = Path(entry.path)
            try:
                if entry.is_dir(follow_symlinks=False):
                    if not entry.name.startswith("."):
                        stack.append(entry_path)
                    continue
                if not entry.is_file(follow_symlinks=False) or _is_temp_or_hidden(entry_path):
                    continue
                if allowed_extensions and entry_path.suffix.casefold() not in allowed_extensions:
                    continue
                st = entry.stat(follow_symlinks=False)
                if st.st_size > 0:
                    found.append((entry_path, st))
            except OSError:
                continue
    return found


def score_attachment_candidate(
    clue: AttachmentClue,
    file_path: Path,
    st: os.stat_result,
    *,
    time_window_sec: float | None = None,
) -> tuple[float, str]:
    """Return `(confidence, reason)` in `[0.0, 1.0]` for matching `file_path` to `clue`."""
    cand_name = unicodedata.normalize("NFKC", file_path.name)
    clue_name = unicodedata.normalize("NFKC", clue.filename).strip()
    cand_ext = file_path.suffix.casefold()
    clue_ext = (clue.expected_ext or Path(clue_name).suffix).casefold()

    if clue_ext and cand_ext != clue_ext:
        return (0.0, "extension_mismatch")
    if time_window_sec is not None and clue.reference_epoch is not None:
        if abs(st.st_mtime - clue.reference_epoch) > time_window_sec:
            return (0.0, "outside_time_window")

    score, reason = 0.0, "no_match"
    if cand_name.casefold() == clue_name.casefold():
        score, reason = 0.96, "exact_filename"
    elif (
        _strip_dup_suffix_from_filename(cand_name).casefold()
        == _strip_dup_suffix_from_filename(clue_name).casefold()
    ):
        score, reason = 0.93, "duplicate_suffix_match"
    else:
        clue_stem_raw = Path(clue_name).stem if "." in clue_name else clue_name
        has_ellipsis = bool(_ELLIPSIS_RE.search(clue_stem_raw))
        cand_stem = _norm_stem(cand_name)
        clue_stem = _norm_stem(_ELLIPSIS_RE.sub("", clue_stem_raw))

        if has_ellipsis:
            parts = [_norm_stem(p) for p in _ELLIPSIS_RE.split(clue_stem_raw) if _norm_stem(p)]
            if parts and all(p in cand_stem for p in parts):
                score, reason = 0.88, "truncated_ellipsis_match"
        if score == 0.0 and clue_stem and cand_stem:
            if cand_stem == clue_stem:
                score, reason = 0.91, "normalized_stem_match"
            elif len(clue_stem) >= 3 and (
                cand_stem.startswith(clue_stem) or clue_stem.startswith(cand_stem)
            ):
                score, reason = 0.84, "prefix_stem_match"
            else:
                ratio = SequenceMatcher(None, clue_stem, cand_stem).ratio()
                if ratio >= 0.65:
                    score, reason = round(0.55 + 0.35 * ratio, 4), "fuzzy_stem_match"

    if score <= 0.0:
        return (0.0, reason)

    if clue.declared_size_bytes and clue.declared_size_bytes > 0:
        rel_diff = abs(st.st_size - clue.declared_size_bytes) / float(clue.declared_size_bytes)
        if rel_diff <= 0.08:
            score = min(1.0, score + 0.04)
        elif rel_diff > 0.50:
            score = max(0.0, score - 0.15)
    if clue.reference_epoch is not None and time_window_sec and time_window_sec > 0:
        if abs(st.st_mtime - clue.reference_epoch) <= time_window_sec * 0.25:
            score = min(1.0, score + 0.02)

    return (round(score, 4), reason)


def find_local_attachments(
    files_dir: Path | str,
    *,
    filename_query: str | None = None,
    extension: str | None = None,
    declared_size_bytes: int | None = None,
    reference_epoch: float | None = None,
    time_window_sec: float | None = None,
    min_confidence: float = 0.65,
    limit: int = 20,
) -> dict[str, Any]:
    """Pure local read-only scanner for WeChat 4.x plaintext files under `files_dir`."""
    root = Path(files_dir).expanduser()
    if not root.exists() or not root.is_dir():
        return {
            "ok": True,
            "files_dir": str(root),
            "matches": [],
            "returned_count": 0,
            "download_pending": True,
            "pending_reason": "files_dir_not_found",
        }

    if extension and extension.strip():
        norm_ext = extension.strip().casefold()
        ext_filter = frozenset({norm_ext if norm_ext.startswith(".") else f".{norm_ext}"})
    else:
        ext_filter = DEFAULT_SUPPORTED_EXTENSIONS

    candidates = iter_candidate_files(root, allowed_extensions=ext_filter)
    results: list[dict[str, Any]] = []

    if filename_query and filename_query.strip():
        clue = AttachmentClue(
            filename=filename_query.strip(),
            expected_ext=next(iter(ext_filter)) if len(ext_filter) == 1 else None,
            declared_size_bytes=declared_size_bytes,
            reference_epoch=reference_epoch,
        )
        scored = [
            (conf, st.st_mtime, reason, path, st)
            for path, st in candidates
            for conf, reason in [score_attachment_candidate(clue, path, st, time_window_sec=time_window_sec)]
            if conf >= min_confidence
        ]
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for conf, _, reason, path, st in scored[: max(1, limit)]:
            results.append(
                {
                    "path": str(path.resolve()),
                    "filename": path.name,
                    "size_bytes": st.st_size,
                    "sha256": compute_file_sha256(path),
                    "mtime_iso": mtime_to_iso(st.st_mtime),
                    "match_confidence": conf,
                    "match_reason": reason,
                    "retrieval_tier": "L1",
                    "download_pending": False,
                }
            )
    else:
        filtered = [
            (p, st)
            for p, st in candidates
            if time_window_sec is None
            or reference_epoch is None
            or abs(st.st_mtime - reference_epoch) <= time_window_sec
        ]
        filtered.sort(key=lambda item: item[1].st_mtime, reverse=True)
        for path, st in filtered[: max(1, limit)]:
            results.append(
                {
                    "path": str(path.resolve()),
                    "filename": path.name,
                    "size_bytes": st.st_size,
                    "sha256": compute_file_sha256(path),
                    "mtime_iso": mtime_to_iso(st.st_mtime),
                    "match_confidence": 1.0,
                    "match_reason": "recent_disk_scan",
                    "retrieval_tier": "L1",
                    "download_pending": False,
                }
            )

    return {
        "ok": True,
        "files_dir": str(root),
        "matches": results,
        "returned_count": len(results),
        "download_pending": len(results) == 0,
        **({"pending_reason": "not_found_on_disk"} if len(results) == 0 else {}),
    }
