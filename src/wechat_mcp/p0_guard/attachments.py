"""
[INPUT]: 依赖 Python 标准库 os、pathlib、time、typing；依赖 attachment_scanner.py 的扫描与评分原语
[OUTPUT]: 导出 AttachmentRetriever、ClickDownloadCallback 并重导出 AttachmentClue、extract_attachment_clues、find_local_attachments、parse_size_to_bytes
[POS]: p0_guard 的本地明文附件三层阶梯取件管线（L1 零点击扫盘 -> L2 可选单击自下并盯盘稳态验收 -> L3 优雅降级）
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

from .attachment_scanner import (
    DEFAULT_SUPPORTED_EXTENSIONS,
    AttachmentClue,
    compute_file_sha256,
    extract_attachment_clues,
    find_local_attachments,
    iter_candidate_files,
    mtime_to_iso,
    parse_size_to_bytes,
    score_attachment_candidate,
)

ClickDownloadCallback = Callable[[AttachmentClue], bool]


class AttachmentRetriever:
    """
    Three-tier local plaintext attachment retrieval pipeline (zero Save-As dialogs):
    - L1: Zero-click local disk scan under `files_dir`.
    - L2: Opt-in single-left-click card trigger (`allow_click_download=True`) guarded by
      `max_click_download_mb`, `click_download_cooldown_sec`, `download_timeout_sec`,
      and consecutive size-stability polling.
    - L3: Non-blocking graceful degradation returning `download_pending=True`.
    """

    def __init__(
        self,
        files_dir: Path | str | None,
        *,
        allow_click_download: bool = False,
        max_click_download_mb: float = 50.0,
        click_download_cooldown_sec: float = 2.0,
        download_timeout_sec: float = 15.0,
        poll_interval_sec: float = 0.25,
        stability_checks: int = 2,
        time_window_sec: float | None = None,
        min_confidence: float = 0.65,
        click_callback: ClickDownloadCallback | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._files_dir = Path(files_dir).expanduser() if files_dir else None
        self._allow_click_download = bool(allow_click_download)
        self._max_click_bytes = int(max_click_download_mb * 1024 * 1024)
        self._cooldown_sec = float(click_download_cooldown_sec)
        self._timeout_sec = float(download_timeout_sec)
        self._poll_interval_sec = float(poll_interval_sec)
        self._stability_checks = max(2, int(stability_checks))
        self._time_window_sec = time_window_sec
        self._min_confidence = float(min_confidence)
        self._click_callback = click_callback
        self._clock = clock
        self._sleep = sleep_fn
        self._last_click_ts: float | None = None

    def _l3_pending(self, clue: AttachmentClue, reason: str) -> dict[str, Any]:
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
            **({"message_index": clue.message_index} if clue.message_index is not None else {}),
        }

    def _find_best_on_disk(
        self, clue: AttachmentClue
    ) -> tuple[Path, os.stat_result, float, str] | None:
        if self._files_dir is None or not self._files_dir.exists():
            return None
        best: tuple[float, float, Path, os.stat_result, str] | None = None
        for path, st in iter_candidate_files(self._files_dir):
            conf, reason = score_attachment_candidate(
                clue, path, st, time_window_sec=self._time_window_sec
            )
            if conf >= self._min_confidence:
                item = (conf, st.st_mtime, path, st, reason)
                if best is None or (item[0], item[1]) > (best[0], best[1]):
                    best = item
        return (best[2], best[3], best[0], best[4]) if best is not None else None

    def _build_hit_payload(
        self,
        clue: AttachmentClue,
        path: Path,
        st: os.stat_result,
        conf: float,
        reason: str,
        tier: str,
    ) -> dict[str, Any]:
        return {
            "path": str(path.resolve()),
            "filename": path.name,
            "queried_filename": clue.filename,
            "size_bytes": st.st_size,
            "sha256": compute_file_sha256(path),
            "mtime_iso": mtime_to_iso(st.st_mtime),
            "match_confidence": conf,
            "match_reason": reason,
            "retrieval_tier": tier,
            "download_pending": False,
            **({"message_index": clue.message_index} if clue.message_index is not None else {}),
        }

    def retrieve(self, clue: AttachmentClue) -> dict[str, Any]:
        """Resolve one attachment through L1 -> optional L2 -> L3 fallback."""
        if self._files_dir is None:
            return self._l3_pending(clue, "files_dir_not_configured")

        # L1: Zero-click local disk scan.
        l1_hit = self._find_best_on_disk(clue)
        if l1_hit is not None:
            return self._build_hit_payload(clue, *l1_hit, "L1")

        # L2 guardrails (default OFF).
        if not self._allow_click_download:
            return self._l3_pending(clue, "click_download_disabled")
        if (
            clue.declared_size_bytes is not None
            and clue.declared_size_bytes > self._max_click_bytes
        ):
            return self._l3_pending(clue, "exceeds_max_click_download_mb")
        if self._click_callback is None:
            return self._l3_pending(clue, "no_click_callback")

        # Cooldown guard across consecutive L2 clicks.
        now = self._clock()
        if self._last_click_ts is not None and self._cooldown_sec > 0:
            remaining = self._cooldown_sec - (now - self._last_click_ts)
            if remaining > 0:
                self._sleep(remaining)
        self._last_click_ts = self._clock()

        try:
            triggered = bool(self._click_callback(clue))
        except Exception:  # noqa: BLE001
            return self._l3_pending(clue, "click_callback_error")
        if not triggered:
            return self._l3_pending(clue, "click_callback_rejected")

        # L2 disk watch loop: wait for landing + consecutive stable size checks.
        deadline = self._clock() + self._timeout_sec
        tracked_path: Path | None = None
        last_size: int | None = None
        stable_hits = 0

        while True:
            hit = self._find_best_on_disk(clue)
            if hit is not None:
                cand_path, cand_st, conf, reason = hit
                if tracked_path == cand_path and last_size == cand_st.st_size:
                    stable_hits += 1
                else:
                    tracked_path, last_size, stable_hits = cand_path, cand_st.st_size, 1
                if stable_hits >= self._stability_checks:
                    try:
                        final_st = cand_path.stat()
                    except OSError:
                        final_st = cand_st
                    if final_st.st_size == last_size and final_st.st_size > 0:
                        return self._build_hit_payload(
                            clue, cand_path, final_st, conf, reason, "L2"
                        )
                    last_size, stable_hits = final_st.st_size, 1
            else:
                tracked_path, last_size, stable_hits = None, None, 0

            if self._clock() >= deadline:
                return self._l3_pending(clue, "download_timeout")
            self._sleep(self._poll_interval_sec)

    def retrieve_for_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        reference_epoch: float | None = None,
    ) -> list[dict[str, Any]]:
        """Extract all attachment clues from `messages` and resolve each independently."""
        clues = extract_attachment_clues(messages, reference_epoch=reference_epoch)
        return [self.retrieve(clue) for clue in clues]


__all__ = [
    "AttachmentClue",
    "AttachmentRetriever",
    "ClickDownloadCallback",
    "DEFAULT_SUPPORTED_EXTENSIONS",
    "extract_attachment_clues",
    "find_local_attachments",
    "parse_size_to_bytes",
]
