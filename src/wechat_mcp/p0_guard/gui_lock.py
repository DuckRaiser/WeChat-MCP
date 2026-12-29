"""
[INPUT]: 依赖 Python 标准库 contextlib、fcntl、os、pathlib、threading、typing
[OUTPUT]: 导出 GuiLockUnavailableError、get_shared_gui_lock_object、register_gui_lock_context、get_gui_lock_context_factory、process_gui_mutex
[POS]: p0_guard 的全局唯一 GUI 串行锁与跨进程互斥锁注册中心，彻底消灭 `python -m wechat_mcp.mcp_server` 下的 `__main__` 双锁问题，取锁失败严格 fail-closed
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import threading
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


def _resolve_gui_lock_path(state_file: Path | None = None) -> Path | None:
    env_path = os.environ.get(ENV_GUI_LOCK_FILE)
    if env_path and env_path.strip():
        return Path(env_path).expanduser().resolve(strict=False)
    if state_file is not None:
        resolved = Path(state_file).expanduser().resolve(strict=False)
        return resolved.parent / ".wechat_mcp_gui.lock"
    return None


@contextmanager
def process_gui_mutex(state_file: Path | None = None) -> Iterator[None]:
    """
    Acquire an optional cross-process `fcntl.flock` GUI mutex (used by CLI one-shot
    commands and multi-process server invocations when a lock path is available).
    """
    lock_path = _resolve_gui_lock_path(state_file)
    if lock_path is None or _fcntl is None:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        _fcntl.flock(fd, _fcntl.LOCK_EX)
        try:
            yield
        finally:
            _fcntl.flock(fd, _fcntl.LOCK_UN)
    finally:
        os.close(fd)
