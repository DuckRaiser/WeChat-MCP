"""
[INPUT]: 依赖 Python 标准库 hashlib、os、pathlib、re、stat、time、typing
[OUTPUT]: 导出 DEFAULT_SUPPORTED_EXTENSIONS、AnchoredCandidate、AnchoredRoot、open_file_safely_under_root、hash_anchored_candidate、compute_file_sha256_verified、iter_anchored_candidates、iter_candidate_files、resolve_chat_subdir_parts
[POS]: p0_guard 的纯本地只读 dir_fd 锚定文件系统原语层，固定根目录描述符并沿树 O_NOFOLLOW 遍历、双 fstat 哈希与按群相对子目录解析
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import stat as stat_mod
import time
from typing import Any, Callable, Sequence

from .allowlist import ChatAllowlist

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
_YEAR_MONTH_RE = re.compile(r"^\d{4}-\d{2}$")
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_MAX_TRAVERSAL_DEPTH = 16


def _is_temp_or_hidden_name(name: str) -> bool:
    if not name or name.startswith(".") or name.startswith("~$"):
        return True
    lowered = name.casefold()
    return any(lowered.endswith(suf) for suf in _TEMP_SUFFIXES)


def resolve_chat_subdir_parts(
    canonical_chat: str, policy: ChatAllowlist | None = None
) -> tuple[str, ...] | None:
    """Resolve safe relative path components for a chat under `per-chat` isolated layout."""
    raw_sub: str | None = None
    if policy is not None:
        rule = policy.rule_for_canonical(canonical_chat)
        if rule is not None and rule.files_subdir:
            raw_sub = rule.files_subdir
    if raw_sub is None:
        cand = canonical_chat.strip()
        if not cand or "/" in cand or "\\" in cand or "\x00" in cand or cand in (".", ".."):
            return None
        return (cand,)
    parts = tuple(raw_sub.replace("\\", "/").split("/"))
    if not parts or any(p in ("", ".", "..") or "\x00" in p for p in parts):
        return None
    return parts


@dataclass(frozen=True)
class AnchoredCandidate:
    """Candidate file anchored strictly by relative path components inside an `AnchoredRoot`."""

    rel_parts: tuple[str, ...]
    stat: os.stat_result

    @property
    def name(self) -> str:
        return self.rel_parts[-1]

    @property
    def suffix(self) -> str:
        return Path(self.rel_parts[-1]).suffix.casefold()


class AnchoredRoot:
    """
    P0-3 trusted root directory descriptor (`O_RDONLY | O_DIRECTORY | O_NOFOLLOW`) pinned
    by `(st_dev, st_ino)` for the full lifetime of traversal, hashing, and path reporting.
    """

    def __init__(self, root_dir: Path | str) -> None:
        raw_path = Path(root_dir).expanduser()
        if ".." in raw_path.parts:
            raise ValueError(f"Refusing root path containing '..': {root_dir!r}")
        fd = os.open(str(raw_path), os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW)
        try:
            st = os.fstat(fd)
            if not stat_mod.S_ISDIR(st.st_mode):
                raise NotADirectoryError(f"Not a directory: {root_dir!r}")
            anchor = raw_path.resolve(strict=True)
            st_anchor = os.stat(anchor, follow_symlinks=False)
            if (st_anchor.st_dev, st_anchor.st_ino) != (st.st_dev, st.st_ino):
                raise PermissionError(f"Root path changed during anchor pin: {root_dir!r}")
        except BaseException:
            os.close(fd)
            raise
        self.root_fd: int = fd
        self.root_identity: tuple[int, int] = (st.st_dev, st.st_ino)
        self.anchor_path: Path = anchor
        self._closed = False

    def __enter__(self) -> AnchoredRoot:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                os.close(self.root_fd)
            except OSError:
                pass

    def verify_unchanged(self) -> bool:
        if self._closed:
            return False
        try:
            st = os.fstat(self.root_fd)
            return (st.st_dev, st.st_ino) == self.root_identity
        except OSError:
            return False

    def open_subdir(self, rel_parts: Sequence[str]) -> int | None:
        if self._closed or any(p in ("", ".", "..") or "/" in p or "\\" in p for p in rel_parts):
            return None
        if not rel_parts:
            try:
                return os.dup(self.root_fd)
            except OSError:
                return None
        dir_flags = os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW
        cur_fd = self.root_fd
        owns_cur = False
        try:
            for part in rel_parts:
                nxt = os.open(part, dir_flags, dir_fd=cur_fd)
                if owns_cur:
                    os.close(cur_fd)
                cur_fd = nxt
                owns_cur = True
            return cur_fd
        except OSError:
            if owns_cur:
                try:
                    os.close(cur_fd)
                except OSError:
                    pass
            return None

    def open_leaf(self, rel_parts: Sequence[str]) -> int | None:
        if self._closed or not rel_parts:
            return None
        if any(p in ("", ".", "..") or "/" in p or "\\" in p for p in rel_parts):
            return None
        parent_fd: int | None = None
        try:
            if len(rel_parts) > 1:
                parent_fd = self.open_subdir(rel_parts[:-1])
                if parent_fd is None:
                    return None
                dir_fd = parent_fd
            else:
                dir_fd = self.root_fd
            leaf_fd = os.open(rel_parts[-1], os.O_RDONLY | _O_NOFOLLOW, dir_fd=dir_fd)
            st = os.fstat(leaf_fd)
            if not stat_mod.S_ISREG(st.st_mode):
                os.close(leaf_fd)
                return None
            return leaf_fd
        except OSError:
            return None
        finally:
            if parent_fd is not None:
                try:
                    os.close(parent_fd)
                except OSError:
                    pass

    def join_verified_path(self, rel_parts: Sequence[str]) -> str:
        """Build path purely from pinned `anchor_path` + verified relative parts (no re-resolve)."""
        return str(self.anchor_path.joinpath(*rel_parts))


def open_file_safely_under_root(root_dir: Path, file_path: Path) -> int | None:
    """Open `file_path` strictly inside `root_dir` via `AnchoredRoot` + `dir_fd` + `O_NOFOLLOW`."""
    try:
        rel = Path(file_path).relative_to(Path(root_dir))
    except ValueError:
        return None
    parts = rel.parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        return None
    try:
        with AnchoredRoot(root_dir) as anchored:
            return anchored.open_leaf(parts)
    except (OSError, ValueError):
        return None


def _hash_open_fd_verified(
    fd: int,
    expected_stat: os.stat_result | None,
    *,
    deadline: float | None,
    clock: Callable[[], float],
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[str | None, os.stat_result | None, bool]:
    """Return `(digest, final_stat, timed_out)` on an already-opened regular-file fd."""
    try:
        st_before = os.fstat(fd)
        if not stat_mod.S_ISREG(st_before.st_mode) or st_before.st_size <= 0:
            return (None, None, False)
        if expected_stat is not None and (
            st_before.st_dev != expected_stat.st_dev
            or st_before.st_ino != expected_stat.st_ino
            or st_before.st_size != expected_stat.st_size
            or st_before.st_mtime_ns != expected_stat.st_mtime_ns
        ):
            return (None, None, False)
        h = hashlib.sha256()
        with os.fdopen(fd, "rb", closefd=False) as f:
            while True:
                if check_cancelled is not None:
                    check_cancelled()
                if deadline is not None and clock() >= deadline:
                    return (None, None, True)
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        st_after = os.fstat(fd)
        if (
            st_after.st_dev != st_before.st_dev
            or st_after.st_ino != st_before.st_ino
            or st_after.st_size != st_before.st_size
            or st_after.st_mtime_ns != st_before.st_mtime_ns
        ):
            return (None, None, False)
        return (h.hexdigest(), st_after, False)
    except OSError:
        return (None, None, False)


def hash_anchored_candidate(
    anchored: AnchoredRoot,
    cand: AnchoredCandidate,
    *,
    deadline: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[str | None, os.stat_result | None, bool]:
    """Open, double-fstat verify, and SHA-256 hash a candidate strictly through `anchored.root_fd`."""
    if not anchored.verify_unchanged():
        return (None, None, False)
    fd = anchored.open_leaf(cand.rel_parts)
    if fd is None:
        return (None, None, False)
    try:
        digest, final_st, timed_out = _hash_open_fd_verified(
            fd,
            cand.stat,
            deadline=deadline,
            clock=clock,
            check_cancelled=check_cancelled,
        )
        if digest is not None and not anchored.verify_unchanged():
            return (None, None, False)
        return (digest, final_st, timed_out)
    finally:
        os.close(fd)


def compute_file_sha256_verified(
    path: Path,
    expected_stat: os.stat_result | None = None,
    *,
    root_dir: Path | None = None,
    deadline: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[str, os.stat_result] | None:
    """Backward-compatible single-file verified SHA-256 helper."""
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
        digest, final_st, _ = _hash_open_fd_verified(
            fd, expected_stat, deadline=deadline, clock=clock, check_cancelled=check_cancelled
        )
        return (digest, final_st) if (digest is not None and final_st is not None) else None
    finally:
        os.close(fd)


def iter_anchored_candidates(
    anchored: AnchoredRoot,
    *,
    start_rel_parts: tuple[str, ...] = (),
    allowed_extensions: frozenset[str] = DEFAULT_SUPPORTED_EXTENSIONS,
    max_files: int = 5000,
    max_entries_visited: int = 20000,
    target_year_month: str | None = None,
    deadline: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[list[AnchoredCandidate], bool, str | None]:
    """
    P0-3 end-to-end `dir_fd` streaming `os.scandir(dir_fd)` traversal starting from `anchored.root_fd`.
    Never re-opens queued directories by string path and closes every child fd in `finally`.
    """
    start_fd = anchored.open_subdir(start_rel_parts)
    if start_fd is None:
        return ([], False, None)

    found: list[AnchoredCandidate] = []
    visited = 0
    truncated = False
    trunc_reason: str | None = None
    stack: list[tuple[int, tuple[str, ...]]] = [(start_fd, tuple(start_rel_parts))]

    try:
        while stack:
            if check_cancelled is not None:
                check_cancelled()
            if deadline is not None and clock() >= deadline:
                truncated, trunc_reason = True, "scan_timeout"
                break
            cur_fd, cur_rel = stack.pop()
            subdir_names: list[str] = []
            try:
                try:
                    os.lseek(cur_fd, 0, os.SEEK_SET)
                except OSError:
                    pass
                with os.scandir(cur_fd) as it:
                    for entry in it:
                        visited += 1
                        if visited > max_entries_visited or len(found) >= max_files:
                            truncated, trunc_reason = True, "entry_budget_exhausted"
                            break
                        if (visited % 64) == 0:
                            if check_cancelled is not None:
                                check_cancelled()
                            if deadline is not None and clock() >= deadline:
                                truncated, trunc_reason = True, "scan_timeout"
                                break
                        name = entry.name
                        if not name or name in (".", ".."):
                            continue
                        try:
                            if entry.is_symlink():
                                continue
                            if entry.is_dir(follow_symlinks=False):
                                if not name.startswith("."):
                                    if len(cur_rel) < _MAX_TRAVERSAL_DEPTH:
                                        subdir_names.append(name)
                                    else:
                                        truncated, trunc_reason = True, "max_depth_reached"
                                continue
                            if not entry.is_file(follow_symlinks=False) or _is_temp_or_hidden_name(name):
                                continue
                            ext = Path(name).suffix.casefold()
                            if allowed_extensions and ext not in allowed_extensions:
                                continue
                            st = os.stat(name, dir_fd=cur_fd, follow_symlinks=False)
                            if stat_mod.S_ISREG(st.st_mode) and st.st_size > 0:
                                found.append(AnchoredCandidate(cur_rel + (name,), st))
                        except OSError:
                            continue

                if not truncated and subdir_names:
                    def _dir_priority(dname: str) -> tuple[int, str]:
                        if target_year_month and dname == target_year_month:
                            return (3, dname)
                        if _YEAR_MONTH_RE.match(dname):
                            return (2, dname)
                        return (1, dname)

                    subdir_names.sort(key=_dir_priority)
                    for dname in subdir_names:
                        try:
                            child_fd = os.open(
                                dname, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW, dir_fd=cur_fd
                            )
                            stack.append((child_fd, cur_rel + (dname,)))
                        except OSError:
                            continue
            except OSError:
                continue
            finally:
                try:
                    os.close(cur_fd)
                except OSError:
                    pass
    finally:
        for rem_fd, _ in stack:
            try:
                os.close(rem_fd)
            except OSError:
                pass

    return (found, truncated, trunc_reason)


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
    """Backward-compatible wrapper returning `(Path, stat)` tuples backed by `AnchoredRoot`."""
    try:
        with AnchoredRoot(root_dir) as anchored:
            cands, truncated, _ = iter_anchored_candidates(
                anchored,
                allowed_extensions=allowed_extensions,
                max_files=max_files,
                max_entries_visited=max_entries_visited,
                target_year_month=target_year_month,
                deadline=deadline,
                clock=clock,
                check_cancelled=check_cancelled,
            )
            return ([(anchored.anchor_path.joinpath(*c.rel_parts), c.stat) for c in cands], truncated)
    except (OSError, ValueError):
        return ([], False)
