"""
[INPUT]: 依赖 Python 标准库 datetime、pathlib、threading、time、typing；依赖 allowlist.py、attachment_guard.py、attachment_scanner.py、config.py
[OUTPUT]: 导出 SharedCooldownTracker、AttachmentRetriever、ClickDownloadCallback 并重导出 attachment_guard 与 attachment_scanner 公共符号
[POS]: p0_guard 的本地明文附件三层阶梯取件（L1/L2/L3）管线，执行端到端 AnchoredRoot dir_fd 扫盘、共享根凭证校验与不完整扫描/基线 L3 降级
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from .allowlist import ChatAllowlist
from .attachment_guard import guarded_find_local_attachments
from .attachment_scanner import (
    DEFAULT_SUPPORTED_EXTENSIONS,
    AnchoredCandidate,
    AnchoredRoot,
    AttachmentClue,
    compute_file_sha256_verified,
    extract_attachment_clues,
    find_local_attachments,
    hash_anchored_candidate,
    is_within_time_window,
    iter_anchored_candidates,
    iter_candidate_files,
    make_verified_card_id,
    mtime_to_iso,
    open_file_safely_under_root,
    parse_size_to_bytes,
    resolve_chat_subdir_parts,
    score_attachment_candidate,
)
from .config import AttachmentLayout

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
    - P0-2: Enforces strict chat attribution (`per-chat` subdir isolation OR `shared`
      layout requiring filename + positive declared size + time credential + unique match).
    - P0-3: Uses pinned `AnchoredRoot` (`dir_fd` + `O_NOFOLLOW`) end-to-end.
    - P1-5: Any truncated scan, hash timeout, or incomplete L2 baseline degrades to L3.
    """

    def __init__(
        self,
        files_dir: Path | str | None,
        *,
        attachment_layout: AttachmentLayout = "shared",
        policy: ChatAllowlist | None = None,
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
        self._files_dir = Path(files_dir).expanduser() if files_dir else None
        self._layout: AttachmentLayout = attachment_layout
        self._policy = policy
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

    @property
    def attachment_layout(self) -> AttachmentLayout:
        return self._layout

    def _l3_pending(
        self,
        clue: AttachmentClue,
        reason: str,
        *,
        scan_truncated: bool = False,
        verified_card_id: str | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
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
        }
        if clue.message_index is not None:
            out["message_index"] = clue.message_index
        if verified_card_id:
            out["verified_card_id"] = verified_card_id
        return out

    def _snapshot_baseline(
        self,
        anchored: AnchoredRoot,
        *,
        start_rel_parts: tuple[str, ...],
        deadline: float | None = None,
    ) -> tuple[dict[tuple[str, ...], tuple[int, int, int, int]], bool]:
        entries, truncated, _ = iter_anchored_candidates(
            anchored,
            start_rel_parts=start_rel_parts,
            max_entries_visited=self._max_entries_visited,
            deadline=deadline,
            clock=self._clock,
            check_cancelled=self._check_cancelled,
        )
        snap = {
            c.rel_parts: (c.stat.st_dev, c.stat.st_ino, c.stat.st_size, c.stat.st_mtime_ns)
            for c in entries
        }
        return (snap, truncated)

    def _scan_scored_matches(
        self,
        anchored: AnchoredRoot,
        clue: AttachmentClue,
        *,
        start_rel_parts: tuple[str, ...],
        baseline: dict[tuple[str, ...], tuple[int, int, int, int]] | None = None,
        deadline: float | None = None,
    ) -> tuple[list[tuple[float, float, AnchoredCandidate, str]], bool]:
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
                has_time_credential=clue.has_time_credential,
                verified_card_id=clue.verified_card_id,
                card_hint=clue.card_hint,
            )
        )
        target_ym = datetime.fromtimestamp(
            eff_clue.reference_epoch or time.time(), tz=timezone.utc
        ).strftime("%Y-%m")
        candidates, truncated, _ = iter_anchored_candidates(
            anchored,
            start_rel_parts=start_rel_parts,
            max_entries_visited=self._max_entries_visited,
            target_year_month=target_ym,
            deadline=deadline,
            clock=self._clock,
            check_cancelled=self._check_cancelled,
        )
        scored: list[tuple[float, float, AnchoredCandidate, str]] = []
        for cand in candidates:
            if not is_within_time_window(cand.stat, eff_clue.reference_epoch, self._time_window_sec):
                continue
            if baseline is not None:
                sig = (cand.stat.st_dev, cand.stat.st_ino, cand.stat.st_size, cand.stat.st_mtime_ns)
                if baseline.get(cand.rel_parts) == sig:
                    continue
            conf, reason = score_attachment_candidate(
                eff_clue, cand.name, cand.stat, time_window_sec=self._time_window_sec
            )
            if conf > 0.0 and conf >= self._min_confidence:
                scored.append((conf, cand.stat.st_mtime, cand, reason))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return (scored, truncated)

    def _build_verified_hit(
        self,
        anchored: AnchoredRoot,
        clue: AttachmentClue,
        cand: AnchoredCandidate,
        conf: float,
        reason: str,
        tier: str,
        *,
        scan_truncated: bool,
        verified_card_id: str | None,
        deadline: float | None = None,
    ) -> tuple[dict[str, Any] | None, bool]:
        digest, final_st, timed_out = hash_anchored_candidate(
            anchored,
            cand,
            deadline=deadline,
            clock=self._clock,
            check_cancelled=self._check_cancelled,
        )
        if timed_out:
            return (None, True)
        if digest is None or final_st is None:
            return (None, False)
        out: dict[str, Any] = {
            "path": anchored.join_verified_path(cand.rel_parts),
            "filename": cand.name,
            "queried_filename": clue.filename,
            "size_bytes": final_st.st_size,
            "sha256": digest,
            "mtime_iso": mtime_to_iso(final_st.st_mtime),
            "match_confidence": conf,
            "match_reason": reason,
            "retrieval_tier": tier,
            "download_pending": False,
            "scan_truncated": scan_truncated,
        }
        if clue.message_index is not None:
            out["message_index"] = clue.message_index
        if verified_card_id:
            out["verified_card_id"] = verified_card_id
        return (out, False)

    def retrieve(
        self,
        clue: AttachmentClue,
        *,
        dry_run: bool = False,
        canonical_chat: str | None = None,
        verified_card_id: str | None = None,
    ) -> dict[str, Any]:
        """Resolve one attachment through L1 -> optional L2 -> L3 fallback."""
        self._check_cancelled()
        eff_card_id = verified_card_id or clue.verified_card_id
        if self._files_dir is None:
            return self._l3_pending(clue, "files_dir_unconfigured", verified_card_id=eff_card_id)

        start_rel: tuple[str, ...] = ()
        if self._layout == "per-chat":
            if not canonical_chat:
                return self._l3_pending(clue, "unverified_chat_attribution", verified_card_id=eff_card_id)
            sub_parts = resolve_chat_subdir_parts(canonical_chat, self._policy)
            if sub_parts is None:
                return self._l3_pending(clue, "chat_subdir_unavailable", verified_card_id=eff_card_id)
            start_rel = sub_parts
        elif canonical_chat is not None:
            # P0-2 shared layout inside patrol: require full card provenance (size + time anchor).
            if (
                clue.declared_size_bytes is None
                or clue.declared_size_bytes <= 0
                or not clue.has_time_credential
                or clue.reference_epoch is None
            ):
                return self._l3_pending(
                    clue, "unverified_chat_attribution", verified_card_id=eff_card_id
                )

        try:
            anchored_ctx = AnchoredRoot(self._files_dir)
        except (OSError, ValueError):
            return self._l3_pending(clue, "files_dir_not_found", verified_card_id=eff_card_id)

        with anchored_ctx as anchored:
            l1_deadline = self._clock() + self._timeout_sec
            l1_matches, l1_truncated = self._scan_scored_matches(
                anchored, clue, start_rel_parts=start_rel, deadline=l1_deadline
            )
            # P1-5: Never claim a unique L1 match from a truncated scan!
            if l1_truncated:
                return self._l3_pending(
                    clue, "scan_truncated_unverified", scan_truncated=True, verified_card_id=eff_card_id
                )
            if len(l1_matches) >= 2 and (l1_matches[0][0] - l1_matches[1][0]) < 0.06:
                return self._l3_pending(
                    clue, "ambiguous_match", scan_truncated=False, verified_card_id=eff_card_id
                )
            if l1_matches:
                conf, _, cand, reason = l1_matches[0]
                built, hash_timed_out = self._build_verified_hit(
                    anchored,
                    clue,
                    cand,
                    conf,
                    reason,
                    "L1",
                    scan_truncated=False,
                    verified_card_id=eff_card_id,
                    deadline=l1_deadline,
                )
                if hash_timed_out:
                    return self._l3_pending(
                        clue,
                        "scan_truncated_unverified",
                        scan_truncated=True,
                        verified_card_id=eff_card_id,
                    )
                if built is not None:
                    return built

            if dry_run:
                return self._l3_pending(
                    clue, "dry_run_no_click", scan_truncated=False, verified_card_id=eff_card_id
                )
            if not self._allow_click_download:
                return self._l3_pending(
                    clue, "click_download_disabled", scan_truncated=False, verified_card_id=eff_card_id
                )
            if not self._supports_click_download or self._click_callback is None:
                return self._l3_pending(
                    clue,
                    "click_callback_unavailable",
                    scan_truncated=False,
                    verified_card_id=eff_card_id,
                )
            if clue.declared_size_bytes is None or clue.declared_size_bytes <= 0:
                return self._l3_pending(
                    clue, "unknown_file_size", scan_truncated=False, verified_card_id=eff_card_id
                )
            if clue.declared_size_bytes > self._max_click_bytes:
                return self._l3_pending(
                    clue,
                    "exceeds_max_click_download_mb",
                    scan_truncated=False,
                    verified_card_id=eff_card_id,
                )

            base_deadline = self._clock() + self._timeout_sec
            baseline, base_truncated = self._snapshot_baseline(
                anchored, start_rel_parts=start_rel, deadline=base_deadline
            )
            # P1-5: Incomplete baseline -> MUST NOT click; degrade cleanly to L3!
            if base_truncated:
                return self._l3_pending(
                    clue, "baseline_incomplete", scan_truncated=True, verified_card_id=eff_card_id
                )

            self._cooldown.wait_and_mark(
                self._cooldown_sec,
                clock=self._clock,
                sleep_fn=self._sleep,
                check_cancelled=self._check_cancelled,
            )

            try:
                triggered = bool(self._click_callback(clue))
            except Exception:  # noqa: BLE001
                return self._l3_pending(
                    clue, "click_callback_error", scan_truncated=False, verified_card_id=eff_card_id
                )
            if not triggered:
                return self._l3_pending(
                    clue, "click_callback_rejected", scan_truncated=False, verified_card_id=eff_card_id
                )

            deadline = self._clock() + self._timeout_sec
            tracked_rel: tuple[str, ...] | None = None
            last_sig: tuple[int, int, int, int] | None = None
            stable_hits = 0
            any_truncated = False

            while True:
                self._check_cancelled()
                matches, truncated = self._scan_scored_matches(
                    anchored, clue, start_rel_parts=start_rel, baseline=baseline, deadline=deadline
                )
                any_truncated = any_truncated or truncated
                if truncated:
                    tracked_rel, last_sig, stable_hits = None, None, 0
                elif len(matches) >= 2 and (matches[0][0] - matches[1][0]) < 0.06:
                    return self._l3_pending(
                        clue,
                        "ambiguous_match",
                        scan_truncated=any_truncated,
                        verified_card_id=eff_card_id,
                    )
                elif matches:
                    conf, _, cand, reason = matches[0]
                    cur_sig = (
                        cand.stat.st_dev,
                        cand.stat.st_ino,
                        cand.stat.st_size,
                        cand.stat.st_mtime_ns,
                    )
                    if tracked_rel == cand.rel_parts and last_sig == cur_sig:
                        stable_hits += 1
                    else:
                        tracked_rel, last_sig, stable_hits = cand.rel_parts, cur_sig, 1
                    if stable_hits >= self._stability_checks:
                        built, hash_timed_out = self._build_verified_hit(
                            anchored,
                            clue,
                            cand,
                            conf,
                            reason,
                            "L2",
                            scan_truncated=any_truncated,
                            verified_card_id=eff_card_id,
                            deadline=deadline,
                        )
                        if hash_timed_out:
                            any_truncated = True
                        elif built is not None:
                            return built
                        tracked_rel, last_sig, stable_hits = None, None, 0
                else:
                    tracked_rel, last_sig, stable_hits = None, None, 0

                if self._clock() >= deadline:
                    return self._l3_pending(
                        clue,
                        "scan_truncated_unverified" if any_truncated else "download_timeout",
                        scan_truncated=any_truncated,
                        verified_card_id=eff_card_id,
                    )
                self._sleep(self._poll_interval_sec)

    def retrieve_for_messages_with_cards(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        canonical_chat: str | None = None,
        reference_epoch: float | None = None,
        dry_run: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        """Extract structured file-card clues, record verified cards, and resolve with fault isolation."""
        eff_ref = reference_epoch if reference_epoch is not None else time.time()
        clues = extract_attachment_clues(messages, reference_epoch=eff_ref)
        results: list[dict[str, Any]] = []
        verified_cards: dict[str, dict[str, Any]] = {}
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        for clue in clues:
            card_id: str | None = None
            if (
                canonical_chat
                and clue.declared_size_bytes is not None
                and clue.declared_size_bytes > 0
                and clue.has_time_credential
                and clue.reference_epoch is not None
            ):
                msg_fp = None
                if clue.message_index is not None and 0 <= clue.message_index < len(messages):
                    raw_fp = messages[clue.message_index].get("fingerprint")
                    msg_fp = str(raw_fp) if raw_fp else None
                card_id = make_verified_card_id(canonical_chat, clue, message_fingerprint=msg_fp)
                verified_cards[card_id] = {
                    "card_id": card_id,
                    "canonical_chat": canonical_chat,
                    "filename": clue.filename,
                    "expected_ext": clue.expected_ext,
                    "declared_size_bytes": clue.declared_size_bytes,
                    "timestamp_epoch": float(clue.reference_epoch),
                    "created_at": now_iso,
                }
            try:
                results.append(
                    self.retrieve(
                        clue,
                        dry_run=dry_run,
                        canonical_chat=canonical_chat,
                        verified_card_id=card_id,
                    )
                )
            except Exception:  # noqa: BLE001
                results.append(
                    self._l3_pending(clue, "retrieval_error", verified_card_id=card_id)
                )
        return (results, verified_cards)

    def retrieve_for_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        canonical_chat: str | None = None,
        reference_epoch: float | None = None,
        dry_run: bool = False,
    ) -> list[dict[str, Any]]:
        results, _ = self.retrieve_for_messages_with_cards(
            messages,
            canonical_chat=canonical_chat,
            reference_epoch=reference_epoch,
            dry_run=dry_run,
        )
        return results


__all__ = [
    "AnchoredCandidate",
    "AnchoredRoot",
    "AttachmentClue",
    "AttachmentRetriever",
    "ClickDownloadCallback",
    "DEFAULT_SUPPORTED_EXTENSIONS",
    "SharedCooldownTracker",
    "extract_attachment_clues",
    "find_local_attachments",
    "guarded_find_local_attachments",
    "hash_anchored_candidate",
    "is_within_time_window",
    "iter_anchored_candidates",
    "make_verified_card_id",
    "open_file_safely_under_root",
    "parse_size_to_bytes",
    "resolve_chat_subdir_parts",
]
