"""
[INPUT]: 依赖 Python 标准库 dataclasses、datetime、difflib、hashlib、os、pathlib、re、stat、time、typing、unicodedata
[OUTPUT]: 导出 DEFAULT_SUPPORTED_EXTENSIONS、AttachmentClue、parse_size_to_bytes、extract_attachment_clues、open_file_safely_under_root、compute_file_sha256_verified、mtime_to_iso、iter_candidate_files、score_attachment_candidate、find_local_attachments
[POS]: p0_guard 的纯本地只读附件扫描与评分器，采用 dir_fd + O_NOFOLLOW 安全打开、流式 scandir 预算消费、取消检查与年月优先排序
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
import stat as stat_mod
import time
from typing import Any, Callable, Mapping, Sequence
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
_FILE_CARD_MARKER_RE = re.compile(r"^\s*[\[【(](?:file|文件)[\]】)]\s*", re.IGNORECASE)
_YEAR_MONTH_RE = re.compile(r"^\d{4}-\d{2}$")

_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)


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


def open_file_safely_under_root(root_dir: Path, file_path: Path) -> int | None:
    """
    Open `file_path` strictly inside `root_dir` via step-by-step `dir_fd` + `O_NOFOLLOW`
    traversal so concurrent symlink swaps anywhere along the path cannot escape `root_dir`.
    Returns an open regular-file descriptor or `None` if unsafe/missing.
    """
    try:
        rel = file_path.relative_to(root_dir)
    except ValueError:
        return None
    parts = rel.parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        return None

    dir_flags = os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW
    file_flags = os.O_RDONLY | _O_NOFOLLOW

    cur_fd: int | None = None
    try:
        cur_fd = os.open(str(root_dir), os.O_RDONLY | _O_DIRECTORY)
        for part in parts[:-1]:
            nxt = os.open(part, dir_flags, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = nxt
        leaf_fd = os.open(parts[-1], file_flags, dir_fd=cur_fd)
        os.close(cur_fd)
        cur_fd = None
        st = os.fstat(leaf_fd)
        if not stat_mod.S_ISREG(st.st_mode):
            os.close(leaf_fd)
            return None
        return leaf_fd
    except OSError:
        if cur_fd is not None:
            try:
                os.close(cur_fd)
            except OSError:
                pass
        return None


def compute_file_sha256_verified(
    path: Path,
    expected_stat: os.stat_result | None = None,
    *,
    root_dir: Path | None = None,
    deadline: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[str, os.stat_result] | None:
    """
    Compute streaming SHA-256 via `dir_fd` + `O_NOFOLLOW` while verifying open-fd identity
    (`st_ino`, `st_size`, `st_mtime_ns`) both before and after hashing within `deadline`.
    """
    if root_dir is not None:
        fd = open_file_safely_under_root(root_dir, path)
    else:
        try:
            fd = os.open(str(path), os.O_RDONLY | _O_NOFOLLOW)
        except OSError:
            fd = None
    if fd is None:
        return None

    try:
        st_before = os.fstat(fd)
        if not stat_mod.S_ISREG(st_before.st_mode) or st_before.st_size <= 0:
            return None
        if expected_stat is not None and (
            st_before.st_ino != expected_stat.st_ino
            or st_before.st_size != expected_stat.st_size
            or st_before.st_mtime_ns != expected_stat.st_mtime_ns
        ):
            return None
        h = hashlib.sha256()
        with os.fdopen(fd, "rb", closefd=False) as f:
            while True:
                if deadline is not None and clock() >= deadline:
                    return None
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        st_after = os.fstat(fd)
        if (
            st_after.st_ino != st_before.st_ino
            or st_after.st_size != st_before.st_size
            or st_after.st_mtime_ns != st_before.st_mtime_ns
        ):
            return None
        return (h.hexdigest(), st_after)
    except OSError:
        return None
    finally:
        os.close(fd)


def mtime_to_iso(mtime: float) -> str:
    return datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class AttachmentClue:
    """Structured attachment metadata extracted from a file card message or explicit query."""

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
    """Extract attachment clues ONLY from structured file-card messages."""
    clues: list[AttachmentClue] = []
    for idx, msg in enumerate(messages):
        explicit_filename = msg.get("filename")
        media_type = str(msg.get("media_type") or "").strip().casefold()
        text = str(msg.get("text") or "")

        is_file_card = (
            (isinstance(explicit_filename, str) and bool(explicit_filename.strip()))
            or media_type == "file"
            or bool(_FILE_CARD_MARKER_RE.match(text))
        )
        if not is_file_card:
            continue

        declared_size = parse_size_to_bytes(msg.get("size_bytes") or msg.get("file_size"))
        if declared_size is None and text:
            declared_size = parse_size_to_bytes(text)

        filename: str | None = None
        if isinstance(explicit_filename, str) and explicit_filename.strip():
            filename = explicit_filename.strip()
        else:
            cleaned = _FILE_CARD_MARKER_RE.sub("", text)
            m = _FILENAME_IN_TEXT_RE.search(cleaned)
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
    max_entries_visited: int = 20000,
    target_year_month: str | None = None,
    deadline: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[list[tuple[Path, os.stat_result]], bool]:
    """
    Streaming `os.scandir()` read-only scan (never materializes whole directories upfront),
    prioritizing `target_year_month` folders while enforcing visited-entry, cancellation,
    and wall-clock budgets. Returns `(candidates, scan_truncated)`.
    """
    root = Path(root_dir).expanduser().resolve(strict=False)
    if not root.exists() or not root.is_dir():
        return ([], False)

    found: list[tuple[Path, os.stat_result]] = []
    visited = 0
    truncated = False
    stack: list[Path] = [root]

    while stack:
        if check_cancelled is not None:
            check_cancelled()
        if deadline is not None and clock() >= deadline:
            truncated = True
            break
        cur = stack.pop()
        subdirs: list[Path] = []
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    visited += 1
                    if visited > max_entries_visited or len(found) >= max_files:
                        truncated = True
                        break
                    if (visited % 64) == 0:
                        if check_cancelled is not None:
                            check_cancelled()
                        if deadline is not None and clock() >= deadline:
                            truncated = True
                            break
                    entry_path = Path(entry.path)
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if not entry.name.startswith("."):
                                subdirs.append(entry_path)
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
        except OSError:
            continue

        if truncated:
            break

        def _dir_priority(p: Path) -> tuple[int, str]:
            name = p.name
            if target_year_month and name == target_year_month:
                return (3, name)
            if _YEAR_MONTH_RE.match(name):
                return (2, name)
            return (1, name)

        subdirs.sort(key=_dir_priority)
        stack.extend(subdirs)

    return (found, truncated)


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

    if clue.declared_size_bytes and clue.declared_size_bytes > 0:
        rel_diff = abs(st.st_size - clue.declared_size_bytes) / float(clue.declared_size_bytes)
        if rel_diff > 0.25:
            return (0.0, "size_mismatch")
    else:
        rel_diff = None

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

    if rel_diff is not None and rel_diff <= 0.08:
        score = min(1.0, score + 0.04)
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
    time_window_sec: float | None = 1800.0,
    min_confidence: float = 0.65,
    limit: int = 20,
    max_entries_visited: int = 20000,
    scan_timeout_sec: float | None = 10.0,
    check_cancelled: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Pure local read-only scanner for WeChat 4.x plaintext files under `files_dir`."""
    root = Path(files_dir).expanduser().resolve(strict=False)
    if not root.exists() or not root.is_dir():
        return {
            "ok": True,
            "files_dir": str(root),
            "matches": [],
            "returned_count": 0,
            "scan_truncated": False,
            "download_pending": True,
            "pending_reason": "files_dir_not_found",
        }

    eff_ref_epoch = (
        reference_epoch
        if reference_epoch is not None
        else (time.time() if time_window_sec is not None else None)
    )
    target_ym = datetime.fromtimestamp(
        eff_ref_epoch or time.time(), tz=timezone.utc
    ).strftime("%Y-%m")
    deadline = (time.monotonic() + scan_timeout_sec) if scan_timeout_sec else None

    if extension and extension.strip():
        norm_ext = extension.strip().casefold()
        ext_filter = frozenset({norm_ext if norm_ext.startswith(".") else f".{norm_ext}"})
    else:
        ext_filter = DEFAULT_SUPPORTED_EXTENSIONS

    candidates, scan_truncated = iter_candidate_files(
        root,
        allowed_extensions=ext_filter,
        max_entries_visited=max_entries_visited,
        target_year_month=target_ym,
        deadline=deadline,
        check_cancelled=check_cancelled,
    )
    results: list[dict[str, Any]] = []

    if filename_query and filename_query.strip():
        clue = AttachmentClue(
            filename=filename_query.strip(),
            expected_ext=next(iter(ext_filter)) if len(ext_filter) == 1 else None,
            declared_size_bytes=declared_size_bytes,
            reference_epoch=eff_ref_epoch,
        )
        scored = [
            (conf, st.st_mtime, reason, path, st)
            for path, st in candidates
            for conf, reason in [score_attachment_candidate(clue, path, st, time_window_sec=time_window_sec)]
            if conf >= min_confidence
        ]
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for conf, _, reason, path, st in scored[: max(1, limit)]:
            hashed = compute_file_sha256_verified(
                path, st, root_dir=root, deadline=deadline
            )
            if hashed is None:
                continue
            digest, final_st = hashed
            results.append(
                {
                    "path": str(path.resolve()),
                    "filename": path.name,
                    "size_bytes": final_st.st_size,
                    "sha256": digest,
                    "mtime_iso": mtime_to_iso(final_st.st_mtime),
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
            or eff_ref_epoch is None
            or abs(st.st_mtime - eff_ref_epoch) <= time_window_sec
        ]
        filtered.sort(key=lambda item: item[1].st_mtime, reverse=True)
        for path, st in filtered[: max(1, limit)]:
            hashed = compute_file_sha256_verified(
                path, st, root_dir=root, deadline=deadline
            )
            if hashed is None:
                continue
            digest, final_st = hashed
            results.append(
                {
                    "path": str(path.resolve()),
                    "filename": path.name,
                    "size_bytes": final_st.st_size,
                    "sha256": digest,
                    "mtime_iso": mtime_to_iso(final_st.st_mtime),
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
        "scan_truncated": scan_truncated,
        "download_pending": len(results) == 0,
        **({"pending_reason": "not_found_on_disk"} if len(results) == 0 else {}),
    }
