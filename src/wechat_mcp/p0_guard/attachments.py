"""
[INPUT]: 依赖 Python 标准库 datetime、os、pathlib、threading、time、typing；依赖 attachment_scanner.py 的扫描、评分、dir_fd 安全打开与双 stat 哈希原语
[OUTPUT]: 导出 SharedCooldownTracker、AttachmentRetriever、ClickDownloadCallback 并重导出 attachment_scanner 公共符号
[POS]: p0_guard 的本地明文附件三层阶梯取件管线，默认启用有界时间窗拒旧同名文件、透传 scan_truncated、强制统一 deadline 与共享冷却
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from .attachment_scanner import (
    DEFAULT_SUPPORTED_EXTENSIONS,
    AttachmentClue,
    compute_file_sha256_verified,
    extract_attachment_clues,
    find_local_attachments,
    iter_candidate_files,
    mtime_to_iso,
    open_file_safely_under_root,
    parse_size_to_bytes,
    score_attachment_candidate,
)

ClickDownloadCallback = Callable[[AttachmentClue], bool]


class SharedCooldownTracker:
    """Thread-safe server-scoped cooldown state shared across consecutive radar invocations."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.last_click_ts: float | None = None

    def wait_and_mark(
        self,
        cooldown_sec: float,
        *,
        clock: Callable[[], float],
        sleep_fn: Callable[[float], None],
        check_cancelled: Callable[[], None],
    ) -> None:
        with self._lock:
            now = clock()
            if self.last_click_ts is not None and cooldown_sec > 0:
                remaining = cooldown_sec - (now - self.last_click_ts)
                if remaining > 0:
                    check_cancelled()
                    sleep_fn(remaining)
                    check_cancelled()
            self.last_click_ts = clock()


class AttachmentRetriever:
    """
    Hardened three-tier local plaintext attachment retrieval pipeline:
    - L1: Bounded-time-window zero-click disk scan (default 1800s window rejecting stale
      old files like 2001 archives), `dir_fd` + `O_NOFOLLOW` verified SHA-256, and
      ambiguity/size-mismatch rejection.
    - L2: Opt-in single-left-click auto-download with pre-click baseline delta, shared
      cooldown, stability polling, and unified scan+hash deadline.
    - L3: Non-blocking graceful degradation returning `download_pending=True` + `scan_truncated`.
    """

    def __init__(
        self,
        files_dir: Path | str | None,
        *,
        allow_click_download: bool = False,
        supports_click_download: bool = True,
        max_click_download_mb: float = 50.0,
        click_download_cooldown_sec: float = 2.0,
        download_timeout_sec: float = 15.0,
        poll_interval_sec: float = 0.25,
        stability_checks: int = 2,
        time_window_sec: float | None = 1800.0,
        min_confidence: float = 0.65,
        max_entries_visited: int = 20000,
        click_callback: ClickDownloadCallback | None = None,
        cooldown_tracker: SharedCooldownTracker | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        check_cancelled_fn: Callable[[], None] | None = None,
    ) -> None:
        self._files_dir = Path(files_dir).expanduser().resolve(strict=False) if files_dir else None
        self._allow_click_download = bool(allow_click_download)
        self._supports_click_download = bool(supports_click_download)
        self._max_click_bytes = int(max_click_download_mb * 1024 * 1024)
        self._cooldown_sec = float(click_download_cooldown_sec)
        self._timeout_sec = float(download_timeout_sec)
        self._poll_interval_sec = float(poll_interval_sec)
        self._stability_checks = max(2, int(stability_checks))
        self._time_window_sec = time_window_sec
        self._min_confidence = float(min_confidence)
        self._max_entries_visited = int(max_entries_visited)
        self._click_callback = click_callback
        self._cooldown = cooldown_tracker if cooldown_tracker is not None else SharedCooldownTracker()
        self._clock = clock
        self._sleep = sleep_fn
        self._check_cancelled = check_cancelled_fn or (lambda: None)

    @property
    def cooldown_tracker(self) -> SharedCooldownTracker:
        return self._cooldown

    def _l3_pending(
        self, clue: AttachmentClue, reason: str, *, scan_truncated: bool = False
    ) -> dict[str, Any]:
        return {
            "path": None,
            "filename": clue.filename,
            "declared_size_bytes": clue.declared_size_bytes,
            "size_bytes": None,
            "sha256": None,
            "mtime_iso": None,
            "match_confidence": 0.0,
            "match_reason": None,
            "retrieval_tier": "L3",
            "download_pending": True,
            "pending_reason": reason,
            "scan_truncated": scan_truncated,
            **({"message_index": clue.message_index} if clue.message_index is not None else {}),
        }

    def _snapshot_baseline(self, *, deadline: float | None = None) -> dict[Path, tuple[int, int, int]]:
        if self._files_dir is None or not self._files_dir.exists():
            return {}
        entries, _ = iter_candidate_files(
            self._files_dir,
            max_entries_visited=self._max_entries_visited,
            deadline=deadline,
            clock=self._clock,
            check_cancelled=self._check_cancelled,
        )
        return {p: (st.st_ino, st.st_size, st.st_mtime_ns) for p, st in entries}

    def _scan_scored_matches(
        self,
        clue: AttachmentClue,
        *,
        baseline: dict[Path, tuple[int, int, int]] | None = None,
        deadline: float | None = None,
    ) -> tuple[list[tuple[float, float, Path, os.stat_result, str]], bool]:
        if self._files_dir is None or not self._files_dir.exists():
            return ([], False)
        eff_clue = (
            clue
            if clue.reference_epoch is not None or self._time_window_sec is None
            else AttachmentClue(
                filename=clue.filename,
                expected_ext=clue.expected_ext,
                declared_size_bytes=clue.declared_size_bytes,
                message_index=clue.message_index,
                sender=clue.sender,
                time_hint=clue.time_hint,
                reference_epoch=time.time(),
                card_hint=clue.card_hint,
            )
        )
        target_ym = datetime.fromtimestamp(
            eff_clue.reference_epoch or time.time(), tz=timezone.utc
        ).strftime("%Y-%m")
        candidates, truncated = iter_candidate_files(
            self._files_dir,
            max_entries_visited=self._max_entries_visited,
            target_year_month=target_ym,
            deadline=deadline,
            clock=self._clock,
            check_cancelled=self._check_cancelled,
        )
        scored: list[tuple[float, float, Path, os.stat_result, str]] = []
        for path, st in candidates:
            if baseline is not None:
                if baseline.get(path) == (st.st_ino, st.st_size, st.st_mtime_ns):
                    continue
            conf, reason = score_attachment_candidate(
                eff_clue, path, st, time_window_sec=self._time_window_sec
            )
            if conf >= self._min_confidence:
                scored.append((conf, st.st_mtime, path, st, reason))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return (scored, truncated)

    def _build_verified_hit(
        self,
        clue: AttachmentClue,
        path: Path,
        st: os.stat_result,
        conf: float,
        reason: str,
        tier: str,
        *,
        scan_truncated: bool,
        deadline: float | None = None,
    ) -> dict[str, Any] | None:
        hashed = compute_file_sha256_verified(
            path,
            st,
            root_dir=self._files_dir,
            deadline=deadline,
            clock=self._clock,
        )
        if hashed is None:
            return None
        digest, final_st = hashed
        return {
            "path": str(path.resolve()),
            "filename": path.name,
            "queried_filename": clue.filename,
            "size_bytes": final_st.st_size,
            "sha256": digest,
            "mtime_iso": mtime_to_iso(final_st.st_mtime),
            "match_confidence": conf,
            "match_reason": reason,
            "retrieval_tier": tier,
            "download_pending": False,
            "scan_truncated": scan_truncated,
            **({"message_index": clue.message_index} if clue.message_index is not None else {}),
        }

    def retrieve(self, clue: AttachmentClue, *, dry_run: bool = False) -> dict[str, Any]:
        """Resolve one attachment through L1 -> optional L2 -> L3 fallback."""
        self._check_cancelled()
        if self._files_dir is None:
            return self._l3_pending(clue, "files_dir_unconfigured")

        l1_deadline = self._clock() + self._timeout_sec
        l1_matches, l1_truncated = self._scan_scored_matches(clue, deadline=l1_deadline)
        if len(l1_matches) >= 2 and (l1_matches[0][0] - l1_matches[1][0]) < 0.06:
            return self._l3_pending(clue, "ambiguous_match", scan_truncated=l1_truncated)
        if l1_matches:
            conf, _, path, st, reason = l1_matches[0]
            built = self._build_verified_hit(
                clue, path, st, conf, reason, "L1", scan_truncated=l1_truncated, deadline=l1_deadline
            )
            if built is not None:
                return built

        if dry_run:
            return self._l3_pending(clue, "dry_run_no_click", scan_truncated=l1_truncated)
        if not self._allow_click_download:
            return self._l3_pending(clue, "click_download_disabled", scan_truncated=l1_truncated)
        if not self._supports_click_download or self._click_callback is None:
            return self._l3_pending(clue, "click_callback_unavailable", scan_truncated=l1_truncated)
        if clue.declared_size_bytes is None or clue.declared_size_bytes <= 0:
            return self._l3_pending(clue, "unknown_file_size", scan_truncated=l1_truncated)
        if clue.declared_size_bytes > self._max_click_bytes:
            return self._l3_pending(
                clue, "exceeds_max_click_download_mb", scan_truncated=l1_truncated
            )

        baseline = self._snapshot_baseline()
        self._cooldown.wait_and_mark(
            self._cooldown_sec,
            clock=self._clock,
            sleep_fn=self._sleep,
            check_cancelled=self._check_cancelled,
        )

        try:
            triggered = bool(self._click_callback(clue))
        except Exception:  # noqa: BLE001
            return self._l3_pending(clue, "click_callback_error", scan_truncated=l1_truncated)
        if not triggered:
            return self._l3_pending(clue, "click_callback_rejected", scan_truncated=l1_truncated)

        deadline = self._clock() + self._timeout_sec
        tracked_path: Path | None = None
        last_sig: tuple[int, int, int] | None = None
        stable_hits = 0
        any_truncated = l1_truncated

        while True:
            self._check_cancelled()
            matches, truncated = self._scan_scored_matches(
                clue, baseline=baseline, deadline=deadline
            )
            any_truncated = any_truncated or truncated
            if len(matches) >= 2 and (matches[0][0] - matches[1][0]) < 0.06:
                return self._l3_pending(clue, "ambiguous_match", scan_truncated=any_truncated)
            if matches:
                conf, _, cand_path, cand_st, reason = matches[0]
                cur_sig = (cand_st.st_ino, cand_st.st_size, cand_st.st_mtime_ns)
                if tracked_path == cand_path and last_sig == cur_sig:
                    stable_hits += 1
                else:
                    tracked_path, last_sig, stable_hits = cand_path, cur_sig, 1
                if stable_hits >= self._stability_checks:
                    built = self._build_verified_hit(
                        clue,
                        cand_path,
                        cand_st,
                        conf,
                        reason,
                        "L2",
                        scan_truncated=any_truncated,
                        deadline=deadline,
                    )
                    if built is not None:
                        return built
                    tracked_path, last_sig, stable_hits = None, None, 0
            else:
                tracked_path, last_sig, stable_hits = None, None, 0

            if self._clock() >= deadline:
                return self._l3_pending(clue, "download_timeout", scan_truncated=any_truncated)
            self._sleep(self._poll_interval_sec)

    def retrieve_for_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        reference_epoch: float | None = None,
        dry_run: bool = False,
    ) -> list[dict[str, Any]]:
        """Extract structured attachment clues and resolve each with per-item fault isolation."""
        eff_ref = reference_epoch if reference_epoch is not None else time.time()
        clues = extract_attachment_clues(messages, reference_epoch=eff_ref)
        results: list[dict[str, Any]] = []
        for clue in clues:
            try:
                results.append(self.retrieve(clue, dry_run=dry_run))
            except Exception:  # noqa: BLE001
                results.append(self._l3_pending(clue, "retrieval_error"))
        return results


__all__ = [
    "AttachmentClue",
    "AttachmentRetriever",
    "ClickDownloadCallback",
    "DEFAULT_SUPPORTED_EXTENSIONS",
    "SharedCooldownTracker",
    "extract_attachment_clues",
    "find_local_attachments",
    "open_file_safely_under_root",
    "parse_size_to_bytes",
]
