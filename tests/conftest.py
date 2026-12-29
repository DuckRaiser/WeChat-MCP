from __future__ import annotations

import atexit
import os
from pathlib import Path
import shutil
import tempfile

# Redirect WECHAT_MCP_LOG_DIR to an isolated temporary directory before any
# wechat_mcp module is imported so running pytest never creates or pollutes
# ./logs/wechat_mcp.log in the repository working tree.
if "WECHAT_MCP_LOG_DIR" not in os.environ:
    _PYTEST_LOG_DIR = tempfile.mkdtemp(prefix="wechat_mcp_pytest_")
    os.environ["WECHAT_MCP_LOG_DIR"] = _PYTEST_LOG_DIR
    atexit.register(shutil.rmtree, _PYTEST_LOG_DIR, ignore_errors=True)

import mcp.client.stdio as _mcp_stdio

# Forward WECHAT_MCP_LOG_DIR through MCP's stdio subprocess env allowlist so
# StdioServerParameters child server tests also log into the isolated temp dir.
if "WECHAT_MCP_LOG_DIR" not in _mcp_stdio.DEFAULT_INHERITED_ENV_VARS:
    _mcp_stdio.DEFAULT_INHERITED_ENV_VARS.append("WECHAT_MCP_LOG_DIR")

from types import SimpleNamespace
from PIL import Image, ImageDraw
import pytest
import subprocess

from wechat_mcp.wechat_vision import Rect, WindowSnapshot

_REAL_WECHAT_CONTAINER = os.path.realpath(
    os.path.expanduser("~/Library/Containers/com.tencent.xinWeChat")
)
_BLOCKED_GUI_COMMANDS = frozenset({"screencapture", "osascript", "open"})


def _blocked_gui_call(name: str):
    def _raiser(*_args, **_kwargs):
        raise RuntimeError(
            f"BLOCKED BY OFFLINE TEST GUARD: real macOS/WeChat call {name!r} "
            "is forbidden during pytest."
        )

    return _raiser


@pytest.fixture(autouse=True)
def _block_real_wechat_gui_and_container(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Isolate pytest from real macOS WeChat GUI APIs, screen capture binaries,
    and the real user's WeChat container directory.
    Mutating/capturing calls raise immediately; passive OS window/app queries
    return empty offline stubs so unmocked fallbacks never probe real WeChat.
    Individual tests that explicitly monkeypatch these symbols override this guard
    for the duration of that test.
    """
    import AppKit
    import Quartz

    import wechat_mcp.wechat_accessibility as wx_ax
    import wechat_mcp.wechat_input as wx_in
    import wechat_mcp.wechat_vision as wx_vis

    strict_p0_test = Path(str(request.path)).name.startswith("test_p0_")
    if strict_p0_test:
        guard_cgevent_post = _blocked_gui_call("CGEventPost")
    else:
        # Neutralize unmocked upstream post_scroll HID calls without emitting OS events.
        def guard_cgevent_post(*_args, **_kwargs):
            return None

    monkeypatch.setattr(Quartz, "CGWindowListCopyWindowInfo", lambda *_a, **_kw: [])
    monkeypatch.setattr(Quartz, "CGWindowListCreateImage", _blocked_gui_call("Quartz.CGWindowListCreateImage"))
    monkeypatch.setattr(Quartz, "CGSessionCopyCurrentDictionary", lambda: {})
    monkeypatch.setattr(Quartz, "CGEventPost", guard_cgevent_post)
    monkeypatch.setattr(Quartz, "CGEventPostToPid", _blocked_gui_call("Quartz.CGEventPostToPid"))
    monkeypatch.setattr(wx_ax, "CGEventPost", guard_cgevent_post)
    monkeypatch.setattr(wx_ax, "_ORIG_CGEVENT_POST", guard_cgevent_post)
    monkeypatch.setattr(wx_in, "_post_slps_focus", _blocked_gui_call("wechat_input._post_slps_focus"))
    monkeypatch.setattr(wx_vis, "ensure_screen_recording_permission", lambda: None)

    class _OfflineAppKitProxy:
        """Proxy exposing pure Cocoa data types while isolating workspace/app queries."""

        NSWorkspace = SimpleNamespace(
            sharedWorkspace=lambda: SimpleNamespace(
                frontmostApplication=lambda: None,
                runningApplications=lambda: [],
                openApplicationAtURL_configuration_completionHandler_=_blocked_gui_call(
                    "NSWorkspace.openApplication"
                ),
                launchApplication_=_blocked_gui_call("NSWorkspace.launchApplication"),
            )
        )
        NSRunningApplication = SimpleNamespace(
            runningApplicationsWithBundleIdentifier_=lambda _bid: [],
            runningApplicationWithProcessIdentifier_=lambda _pid: None,
        )

        def __getattr__(self, attr: str):
            return getattr(AppKit, attr)

    offline_appkit = _OfflineAppKitProxy()
    monkeypatch.setattr(wx_ax, "AppKit", offline_appkit)
    monkeypatch.setattr(wx_in, "AppKit", offline_appkit)

    orig_subprocess_run = subprocess.run

    def _guarded_subprocess_run(cmd, *args, **kwargs):
        exe = ""
        if isinstance(cmd, (list, tuple)) and cmd:
            exe = os.path.basename(str(cmd[0]))
        elif isinstance(cmd, str) and cmd.strip():
            exe = os.path.basename(cmd.strip().split()[0])
        if exe in _BLOCKED_GUI_COMMANDS:
            raise RuntimeError(
                f"BLOCKED BY OFFLINE TEST GUARD: subprocess command {cmd!r} is forbidden during pytest."
            )
        return orig_subprocess_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _guarded_subprocess_run)

    orig_scandir = os.scandir
    orig_listdir = os.listdir

    def _check_not_real_wechat_container(path: object) -> None:
        if path is None:
            return
        try:
            real = os.path.realpath(os.fspath(path))
        except (TypeError, ValueError):
            return
        if real == _REAL_WECHAT_CONTAINER or real.startswith(_REAL_WECHAT_CONTAINER + os.sep):
            raise RuntimeError(
                f"BLOCKED BY OFFLINE TEST GUARD: accessing real WeChat container {real!r} is forbidden."
            )

    def _guarded_scandir(path="."):
        _check_not_real_wechat_container(path)
        return orig_scandir(path)

    def _guarded_listdir(path="."):
        _check_not_real_wechat_container(path)
        return orig_listdir(path)

    monkeypatch.setattr(os, "scandir", _guarded_scandir)
    monkeypatch.setattr(os, "listdir", _guarded_listdir)

    if strict_p0_test:
        import builtins

        orig_open = builtins.open
        orig_stat = os.stat

        def _guarded_open(file, *args, **kwargs):
            if isinstance(file, (str, bytes, os.PathLike)):
                _check_not_real_wechat_container(file)
            return orig_open(file, *args, **kwargs)

        def _guarded_stat(path, *args, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)):
                _check_not_real_wechat_container(path)
            return orig_stat(path, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", _guarded_open)
        monkeypatch.setattr(os, "stat", _guarded_stat)


def make_snapshot(
    image_1x: Image.Image,
    bounds: Rect | None = None,
    *,
    window_id: int = 1,
    title: str = "Weixin",
    x: float = 0.0,
    y: float = 0.0,
) -> WindowSnapshot:
    """
    Build a synthetic `WindowSnapshot` wrapping a 1x logical-point PIL image.

    When `bounds` is omitted, defaults to `(x, y, image_1x.width, image_1x.height)`.
    """
    if bounds is None:
        width, height = image_1x.size
        bounds = Rect(x, y, float(width), float(height))
    return WindowSnapshot(
        window_id=window_id,
        title=title,
        bounds=bounds,
        cg_image=None,
        image_1x=image_1x,
    )


def paint_text_box(
    img: Image.Image,
    rect: Rect,
    color: tuple[int, int, int],
) -> None:
    """
    Fill `rect` on a synthetic PIL window image to simulate rendered glyph strokes.
    """
    draw = ImageDraw.Draw(img)
    draw.rectangle(
        (int(rect.x), int(rect.y), int(rect.right), int(rect.bottom)),
        fill=color,
    )


def make_dark_wechat_window(
    width: int,
    height: int,
    nav_x: int = 60,
    sidebar_x: int = 300,
    header_y: int | None = 51,
    composer_y: int | None = None,
    with_bubbles: bool = False,
) -> Image.Image:
    """Synthesize a Dark Mode WeChat 4.x 3-pane window at arbitrary resolution and splitter layout."""
    img = Image.new("RGB", (width, height), (30, 30, 31))
    draw = ImageDraw.Draw(img)

    # Left navigation rail
    draw.rectangle((0, 0, nav_x - 1, height - 1), fill=(69, 69, 71))
    # Session list sidebar + 1px splitter
    draw.rectangle((nav_x, 0, sidebar_x - 1, height - 1), fill=(47, 47, 48))
    draw.line((sidebar_x, 0, sidebar_x, height - 1), fill=(32, 32, 33))

    # Search bar pill in top sidebar
    draw.rectangle((nav_x, 0, sidebar_x - 1, 51), fill=(59, 59, 61))
    draw.rectangle(
        (nav_x + 12, 16, max(nav_x + 24, sidebar_x - 45), 39), fill=(69, 69, 71)
    )

    if header_y is not None and composer_y is not None:
        # Header bottom 1px hairline
        draw.line((sidebar_x + 1, header_y, width - 1, header_y), fill=(37, 37, 38))
        # Composer top 2px hairline + bottom status hairline near H-14
        draw.line((sidebar_x + 1, composer_y, width - 1, composer_y), fill=(41, 41, 42))
        draw.line(
            (sidebar_x + 1, composer_y + 1, width - 1, composer_y + 1),
            fill=(43, 43, 44),
        )
        draw.line(
            (sidebar_x + 1, height - 14, width - 1, height - 14),
            fill=(41, 41, 42),
        )

        if with_bubbles and composer_y - header_y > 240:
            # Draw left-aligned OTHER avatars/bubbles to verify they don't fool sidebar_x
            y_cursor = header_y + 30
            while y_cursor + 50 < composer_y - 20:
                draw.rectangle(
                    (sidebar_x + 20, y_cursor, sidebar_x + 56, y_cursor + 36),
                    fill=(90, 120, 160),
                )
                draw.rectangle(
                    (
                        sidebar_x + 68,
                        y_cursor,
                        min(width - 60, sidebar_x + 260),
                        y_cursor + 42,
                    ),
                    fill=(47, 47, 48),
                )
                y_cursor += 95

    return img
