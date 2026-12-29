"""
[INPUT]: 依赖 Python 标准库 contextlib、errno、fcntl、os、pathlib、tempfile、threading、time、typing
[OUTPUT]: 导出 ENV_GUI_LOCK_FILE、GuiLockUnavailableError、default_gui_lock_path、get_shared_gui_lock_object、register_gui_lock_context、get_gui_lock_context_factory、get_default_gui_lock_factory、process_gui_mutex
[POS]: p0_guard 的全局唯一进程内+跨进程 GUI 互斥锁中心：独立于 state_file、支持同线程可重入计数与非阻塞可取消 flock 轮询，彻底消灭 __main__ 双锁与跨进程并发切群
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from contextlib import contextmanager
import errno
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable, ContextManager, Iterator

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover
    _fcntl = None  # type: ignore[assignment]

ENV_GUI_LOCK_FILE = "WECHAT_MCP_GUI_LOCK_FILE"


class GuiLockUnavailableError(RuntimeError):
    """Raised fail-closed when the shared WeChat GUI lock cannot be obtained."""


_INIT_MUTEX = threading.Lock()
_SHARED_GUI_LOCK_OBJ: Any = None
_REGISTERED_GUI_LOCK_CM: Callable[[], ContextManager[Any]] | None = None
_FALLBACK_INPROC_RLOCK = threading.RLock()
_TLS = threading.local()


def _default_check_cancelled() -> Callable[[], None]:
    try:
        from ..operation_monitor import check_cancelled as _chk

        return _chk
    except Exception:  # noqa: BLE001
        return lambda: None


def default_gui_lock_path() -> Path:
    """
    Return the macOS-user-unique cross-process GUI lock path, independent of `state_file`
    and immune to `TMPDIR` divergence between launchd/cron and terminal sessions (uses
    `/tmp/wechat-mcp-gui-{uid}.lock` on POSIX unless `WECHAT_MCP_GUI_LOCK_FILE` is set).
    """
    env_path = os.environ.get(ENV_GUI_LOCK_FILE)
    if env_path and env_path.strip():
        return Path(env_path).expanduser().resolve(strict=False)
    uid = os.getuid() if hasattr(os, "getuid") else 0
    base = Path("/tmp") if os.name == "posix" else Path(tempfile.gettempdir())
    return base / f"wechat-mcp-gui-{uid}.lock"


def get_shared_gui_lock_object(factory: Callable[[], Any]) -> Any:
    """
    Return the process-wide singleton GUI lock instance, creating it once via `factory`.
    Guarantees `__main__` and `wechat_mcp.mcp_server` share the exact same lock object.
    """
    global _SHARED_GUI_LOCK_OBJ
    with _INIT_MUTEX:
        if _SHARED_GUI_LOCK_OBJ is None:
            _SHARED_GUI_LOCK_OBJ = factory()
        return _SHARED_GUI_LOCK_OBJ


def register_gui_lock_context(cm_factory: Callable[[], ContextManager[Any]]) -> None:
    """Register the authoritative serialized GUI context manager (e.g. `mcp_server._run_serialized`)."""
    global _REGISTERED_GUI_LOCK_CM
    with _INIT_MUTEX:
        _REGISTERED_GUI_LOCK_CM = cm_factory


def get_gui_lock_context_factory() -> Callable[[], ContextManager[Any]]:
    """
    Return the registered singleton GUI lock context manager factory, failing closed
    if none has been registered (never silently degrades to a no-op lock).
    """
    with _INIT_MUTEX:
        cm = _REGISTERED_GUI_LOCK_CM
    if cm is None:
        raise GuiLockUnavailableError(
            "Shared WeChat GUI lock is not registered; refusing to run unlocked GUI operation."
        )
    return cm


def _held_locks() -> dict[str, tuple[int, int]]:
    held = getattr(_TLS, "held_locks", None)
    if held is None:
        held = {}
        _TLS.held_locks = held
    return held


@contextmanager
def process_gui_mutex(
    state_file: Path | None = None,
    *,
    timeout_sec: float | None = None,
    poll_interval_sec: float = 0.02,
    check_cancelled: Callable[[], None] | None = None,
) -> Iterator[None]:
    """
    Acquire the mandatory user-wide cross-process `fcntl.flock` GUI mutex:
    - Independent of `state_file` (parameter kept only for backward compatibility).
    - Reentrant per thread via thread-local depth counting (no nested deadlock).
    - Non-blocking `LOCK_EX | LOCK_NB` poll loop checking `check_cancelled` and optional timeout.
    - Fail-closed: raises `GuiLockUnavailableError` instead of ever degrading to a no-op.
    """
    _ = state_file  # Lock path is intentionally global per user, never scoped to state_file.
    if _fcntl is None:
        raise GuiLockUnavailableError("Cross-process GUI mutex requires POSIX fcntl support.")

    lock_path = default_gui_lock_path()
    key = str(lock_path)
    held = _held_locks()
    if key in held:
        fd, depth = held[key]
        held[key] = (fd, depth + 1)
        try:
            yield
        finally:
            cur_fd, cur_depth = held[key]
            held[key] = (cur_fd, cur_depth - 1)
        return

    chk = check_cancelled if check_cancelled is not None else _default_check_cancelled()
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    except OSError as exc:
        raise GuiLockUnavailableError(f"Unable to open GUI mutex {lock_path}: {exc}") from exc

    deadline = (time.monotonic() + float(timeout_sec)) if timeout_sec is not None else None
    sleep_dt = max(0.002, float(poll_interval_sec))
    acquired = False
    try:
        while True:
            chk()
            try:
                _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                acquired = True
                break
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK):
                    raise GuiLockUnavailableError(
                        f"Failed acquiring cross-process GUI mutex {lock_path}: {exc}"
                    ) from exc
                if deadline is not None and time.monotonic() >= deadline:
                    raise GuiLockUnavailableError(
                        f"Timed out waiting for cross-process GUI mutex {lock_path}"
                    ) from exc
                time.sleep(sleep_dt)

        held[key] = (fd, 1)
        try:
            yield
        finally:
            held.pop(key, None)
    finally:
        if acquired:
            try:
                _fcntl.flock(fd, _fcntl.LOCK_UN)
            except OSError:
                pass
        try:
            os.close(fd)
        except OSError:
            pass


def get_default_gui_lock_factory(
    *,
    inproc_factory: Callable[[], ContextManager[Any]] | None = None,
    timeout_sec: float | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> Callable[[], ContextManager[Any]]:
    """
    Build the unified combined GUI lock (in-process singleton RLock FIRST, then
    reentrant cancellable cross-process `process_gui_mutex` SECOND).
    Used as the mandatory default for Radar, CLI, compat executor, and server guard.
    """
    @contextmanager
    def _combined() -> Iterator[None]:
        chk = check_cancelled if check_cancelled is not None else _default_check_cancelled()
        with _INIT_MUTEX:
            cm_factory = inproc_factory if inproc_factory is not None else _REGISTERED_GUI_LOCK_CM
        if cm_factory is not None:
            with cm_factory():
                with process_gui_mutex(timeout_sec=timeout_sec, check_cancelled=chk):
                    yield
        else:
            with _FALLBACK_INPROC_RLOCK:
                with process_gui_mutex(timeout_sec=timeout_sec, check_cancelled=chk):
                    yield

    return _combined
