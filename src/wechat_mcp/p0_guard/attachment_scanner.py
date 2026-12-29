"""
[INPUT]: 依赖 Python 标准库 dataclasses、datetime、difflib、hashlib、math、os、pathlib、re、time、typing、unicodedata；依赖 anchored_fs.py 的 AnchoredRoot 与 dir_fd 遍历/哈希原语
[OUTPUT]: 导出 AttachmentClue、parse_size_to_bytes、extract_attachment_clues、make_verified_card_id、mtime_to_iso、is_within_time_window、score_attachment_candidate、find_local_attachments 并重导出 anchored_fs 符号
[POS]: p0_guard 的本地附件线索解析、评分与纯本地只读扫描器，执行超窗硬过滤与超时截断显式上报
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
import hashlib
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Sequence
import unicodedata

from .anchored_fs import (
    DEFAULT_SUPPORTED_EXTENSIONS,
    AnchoredCandidate,
    AnchoredRoot,
    compute_file_sha256_verified,
    hash_anchored_candidate,
    iter_anchored_candidates,
    iter_candidate_files,
    open_file_safely_under_root,
    resolve_chat_subdir_parts,
)

_DUP_SUFFIX_RE = re.compile(r"(?:\s*[\(（]\s*\d+\s*[\)）]|\s*_\d+)\s*$")
_ELLIPSIS_RE = re.compile(r"(?:\u2026+|\.{2,})")
_SIZE_RE = re.compile(r"(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>GB|G|MB|M|KB|K|B)\b", re.IGNORECASE)
_FILENAME_IN_TEXT_RE = re.compile(
    r"(?P<name>[^\s\[\]()（）<>\"'：:]{1,180}?\.(?:pdf|xlsx|xls|xlsm|xlsb|csv|docx|doc|pptx|ppt|txt|md|zip|rar|7z|png|jpe?g|webp))",
    re.IGNORECASE,
)
_FILE_CARD_MARKER_RE = re.compile(r"^\s*[\[【(](?:file|文件)[\]】)]\s*", re.IGNORECASE)
_ISO_DATETIME_TIME_RE = re.compile(r"[T ]\d{1,2}:\d{2}")
_CN_FULL_DATETIME_RE = re.compile(
    r"^(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日\s+(\d{1,2}):(\d{2})(?::(\d{2}))?$"
)


def parse_size_to_bytes(raw: Any) -> int | None:
    """Parse human-readable file sizes such as `'12.5 MB'` or `'450KB'` into bytes."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        if not math.isfinite(float(raw)):
            return None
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


def is_within_time_window(
    st: os.stat_result,
    reference_epoch: float | None,
    time_window_sec: float | None,
) -> bool:
    """Hard time-window gate (P1-4): returns False if candidate mtime is outside window."""
    if time_window_sec is None or reference_epoch is None:
        return True
    if not math.isfinite(time_window_sec) or time_window_sec <= 0:
        return False
    return abs(st.st_mtime - reference_epoch) <= time_window_sec


def mtime_to_iso(mtime: float) -> str:
    return datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_message_time_credential(
    msg: Mapping[str, Any], *, reference_epoch: float | None
) -> tuple[float | None, bool]:
    """
    Parse a strict complete timestamp credential from a file-card message (P0-2):
    - Numeric finite `timestamp_epoch` -> `(epoch, True)`.
    - Complete ISO date+time (`YYYY-MM-DD[T ]HH:MM...`) or Chinese full date+time
      (`YYYY年M月D日 HH:MM[:SS]`) -> exact epoch (`has_time_credential=True`), interpreting
      naive strings in local timezone while preserving explicit `Z`/`±HH:MM` offsets.
    - Clock-only, relative, or year-less strings (`"09:15"`, `"14:20"`, `"今天 14:20"`,
      `"昨天 14:20"`, `"12月29日 14:20"`) NEVER substitute `reference_epoch` (poll time)
      and ALWAYS return `(None, False)`.
    """
    _ = reference_epoch  # Never substitute poll time for a missing/incomplete card timestamp.
    raw_ts = msg.get("timestamp_epoch")
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
        fval = float(raw_ts)
        if math.isfinite(fval) and fval > 0:
            return (fval, True)
    raw_time = str(msg.get("time") or "").strip()
    if not raw_time:
        return (None, False)

    local_tz = datetime.now().astimezone().tzinfo or timezone.utc
    if _ISO_DATETIME_TIME_RE.search(raw_time):
        iso_candidate = raw_time.replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(iso_candidate)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=local_tz)
            return (dt.timestamp(), True)
        except ValueError:
            pass

    cn_m = _CN_FULL_DATETIME_RE.match(raw_time)
    if cn_m is not None:
        try:
            dt = datetime(
                int(cn_m.group(1)),
                int(cn_m.group(2)),
                int(cn_m.group(3)),
                int(cn_m.group(4)),
                int(cn_m.group(5)),
                int(cn_m.group(6) or 0),
                tzinfo=local_tz,
            )
            return (dt.timestamp(), True)
        except ValueError:
            pass

    return (None, False)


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
    has_time_credential: bool | None = None
    verified_card_id: str | None = None
    card_hint: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.has_time_credential is None:
            object.__setattr__(self, "has_time_credential", self.reference_epoch is not None)


def make_verified_card_id(
    canonical_chat: str, clue: AttachmentClue, *, message_fingerprint: str | None = None
) -> str:
    """Compute a deterministic read-only ID binding a verified file card to one authorized chat."""
    ts_bucket = int(clue.reference_epoch) if clue.reference_epoch is not None else 0
    payload = (
        f"{unicodedata.normalize('NFKC', canonical_chat).strip().casefold()}\x1f"
        f"{unicodedata.normalize('NFKC', clue.filename).strip().casefold()}\x1f"
        f"{clue.declared_size_bytes or 0}\x1f{ts_bucket}\x1f{message_fingerprint or ''}"
    )
    return f"card_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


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

        card_epoch, has_time_cred = _parse_message_time_credential(
            msg, reference_epoch=reference_epoch
        )
        clues.append(
            AttachmentClue(
                filename=filename,
                expected_ext=Path(filename).suffix.casefold() or None,
                declared_size_bytes=declared_size,
                message_index=idx,
                sender=str(msg.get("sender_name") or msg.get("sender") or "") or None,
                time_hint=str(msg.get("time") or "") or None,
                reference_epoch=card_epoch,
                has_time_credential=has_time_cred,
                card_hint=dict(msg["card_hint"]) if isinstance(msg.get("card_hint"), dict) else None,
            )
        )
    return clues


def score_attachment_candidate(
    clue: AttachmentClue,
    file_path: Path | str,
    st: os.stat_result,
    *,
    time_window_sec: float | None = None,
) -> tuple[float, str]:
    """Return `(confidence, reason)` in `[0.0, 1.0]` for matching `file_path` to `clue`."""
    p_name = file_path.name if isinstance(file_path, Path) else Path(file_path).name
    cand_name = unicodedata.normalize("NFKC", p_name)
    clue_name = unicodedata.normalize("NFKC", clue.filename).strip()
    cand_ext = Path(p_name).suffix.casefold()
    clue_ext = (clue.expected_ext or Path(clue_name).suffix).casefold()

    if clue_ext and cand_ext != clue_ext:
        return (0.0, "extension_mismatch")
    if not is_within_time_window(st, clue.reference_epoch, time_window_sec):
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
    start_rel_parts: tuple[str, ...] = (),
    filename_query: str | None = None,
    extension: str | None = None,
    declared_size_bytes: int | None = None,
    reference_epoch: float | None = None,
    time_window_sec: float | None = 1800.0,
    min_confidence: float = 0.65,
    limit: int = 20,
    max_entries_visited: int = 20000,
    scan_timeout_sec: float | None = 10.0,
    clock: Callable[[], float] = time.monotonic,
    check_cancelled: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Pure local read-only scanner anchored end-to-end by `AnchoredRoot` (`dir_fd` + `O_NOFOLLOW`)."""
    if time_window_sec is not None and (not math.isfinite(time_window_sec) or time_window_sec <= 0):
        return {
            "ok": False,
            "error": "invalid_argument",
            "detail": "time_window_sec must be finite and > 0",
            "matches": [],
            "returned_count": 0,
            "scan_truncated": False,
            "download_pending": True,
        }
    if not math.isfinite(min_confidence) or not (0.0 <= min_confidence <= 1.0):
        return {
            "ok": False,
            "error": "invalid_argument",
            "detail": "min_confidence must be finite and in [0.0, 1.0]",
            "matches": [],
            "returned_count": 0,
            "scan_truncated": False,
            "download_pending": True,
        }

    try:
        anchored_ctx = AnchoredRoot(files_dir)
    except (OSError, ValueError):
        return {
            "ok": True,
            "files_dir": str(Path(files_dir).expanduser()),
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
    deadline = (clock() + scan_timeout_sec) if scan_timeout_sec is not None else None

    if extension and extension.strip():
        norm_ext = extension.strip().casefold()
        ext_filter = frozenset({norm_ext if norm_ext.startswith(".") else f".{norm_ext}"})
    else:
        ext_filter = DEFAULT_SUPPORTED_EXTENSIONS

    results: list[dict[str, Any]] = []
    with anchored_ctx as anchored:
        candidates, scan_truncated, trunc_reason = iter_anchored_candidates(
            anchored,
            start_rel_parts=start_rel_parts,
            allowed_extensions=ext_filter,
            max_entries_visited=max_entries_visited,
            target_year_month=target_ym,
            deadline=deadline,
            clock=clock,
            check_cancelled=check_cancelled,
        )
        in_window = [
            cand
            for cand in candidates
            if is_within_time_window(cand.stat, eff_ref_epoch, time_window_sec)
        ]

        if filename_query and filename_query.strip():
            clue = AttachmentClue(
                filename=filename_query.strip(),
                expected_ext=next(iter(ext_filter)) if len(ext_filter) == 1 else None,
                declared_size_bytes=declared_size_bytes,
                reference_epoch=eff_ref_epoch,
                has_time_credential=True,
            )
            scored = []
            for cand in in_window:
                conf, reason = score_attachment_candidate(
                    clue, cand.name, cand.stat, time_window_sec=time_window_sec
                )
                if conf > 0.0 and conf >= min_confidence:
                    scored.append((conf, cand.stat.st_mtime, reason, cand))
            scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for conf, _, reason, cand in scored[: max(1, limit)]:
                digest, final_st, timed_out = hash_anchored_candidate(
                    anchored, cand, deadline=deadline, clock=clock, check_cancelled=check_cancelled
                )
                if timed_out:
                    scan_truncated = True
                    trunc_reason = trunc_reason or "hash_timeout"
                    break
                if digest is None or final_st is None:
                    continue
                results.append(
                    {
                        "path": anchored.join_verified_path(cand.rel_parts),
                        "filename": cand.name,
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
            in_window.sort(key=lambda c: c.stat.st_mtime, reverse=True)
            for cand in in_window[: max(1, limit)]:
                digest, final_st, timed_out = hash_anchored_candidate(
                    anchored, cand, deadline=deadline, clock=clock, check_cancelled=check_cancelled
                )
                if timed_out:
                    scan_truncated = True
                    trunc_reason = trunc_reason or "hash_timeout"
                    break
                if digest is None or final_st is None:
                    continue
                results.append(
                    {
                        "path": anchored.join_verified_path(cand.rel_parts),
                        "filename": cand.name,
                        "size_bytes": final_st.st_size,
                        "sha256": digest,
                        "mtime_iso": mtime_to_iso(final_st.st_mtime),
                        "match_confidence": 1.0,
                        "match_reason": "recent_disk_scan",
                        "retrieval_tier": "L1",
                        "download_pending": False,
                    }
                )
        files_dir_str = str(anchored.anchor_path)

    out: dict[str, Any] = {
        "ok": True,
        "files_dir": files_dir_str,
        "matches": results,
        "returned_count": len(results),
        "scan_truncated": scan_truncated,
        "download_pending": len(results) == 0,
    }
    if trunc_reason:
        out["truncation_reason"] = trunc_reason
    if len(results) == 0:
        out["pending_reason"] = "scan_truncated_unverified" if scan_truncated else "not_found_on_disk"
    return out


__all__ = [
    "AnchoredCandidate",
    "AnchoredRoot",
    "AttachmentClue",
    "DEFAULT_SUPPORTED_EXTENSIONS",
    "compute_file_sha256_verified",
    "extract_attachment_clues",
    "find_local_attachments",
    "hash_anchored_candidate",
    "is_within_time_window",
    "iter_anchored_candidates",
    "iter_candidate_files",
    "make_verified_card_id",
    "mtime_to_iso",
    "open_file_safely_under_root",
    "parse_size_to_bytes",
    "resolve_chat_subdir_parts",
    "score_attachment_candidate",
]
