"""ctypes bindings for wgc_core.dll (Windows Graphics Capture) and the public Python API."""
from __future__ import annotations

import ctypes as C
import os
import platform
import struct
import sys
import threading
from ctypes import wintypes as W
from importlib import resources
from typing import List, NamedTuple, Optional, Union

import numpy as np

__all__ = [
    "Capturer",
    "Window",
    "capture_screen",
    "find_window",
    "is_supported",
    "list_windows",
    "WGCaptureError",
    "WindowNotFoundError",
    "WindowMinimizedError",
    "WindowClosedError",
    "CaptureTimeoutError",
    "UnsupportedError",
    "DeviceError",
]

_REQUIRED_API_VERSION = 2

# --- status codes (mirror wgc_api.h) -----------------------------------------
_OK = 0
_ERR_INVALID_ARG = -1
_ERR_TIMEOUT = -3
_ERR_UNSUPPORTED = -6
_ERR_INVALID_WINDOW = -7
_ERR_MINIMIZED = -8
_ERR_WINDOW_CLOSED = -9
_ERR_DEVICE = -10
_ERR_BUFFER_TOO_SMALL = -11
_ERR_NO_MEMORY = -12

_FLAG_CAPTURE_CURSOR = 1 << 0
_FLAG_SHOW_BORDER = 1 << 1
_GRAB_NEW_FRAME = 1 << 0

_FORMATS = ("rgba", "bgra", "rgb", "bgr")


# --- exceptions --------------------------------------------------------------
class WGCaptureError(RuntimeError):
    """Base class for capture errors. ``status`` is the DLL status code, if any."""

    def __init__(self, message: str, status: Optional[int] = None):
        super().__init__(message)
        self.status = status


class WindowNotFoundError(WGCaptureError, LookupError):
    """No window matches the title, or the handle is not a capturable window."""


class WindowMinimizedError(WGCaptureError):
    """The window is minimized; Windows Graphics Capture delivers no frames for it."""


class WindowClosedError(WGCaptureError):
    """The window was closed while it was being captured."""


class CaptureTimeoutError(WGCaptureError, TimeoutError):
    """No frame arrived within the timeout."""


class UnsupportedError(WGCaptureError):
    """Windows Graphics Capture is not available (needs Windows 10 1903+, 64-bit Python)."""


class DeviceError(WGCaptureError):
    """The Direct3D device could not be created or was lost. Create a new Capturer."""


_STATUS_EXCEPTIONS = {
    _ERR_TIMEOUT: CaptureTimeoutError,
    _ERR_UNSUPPORTED: UnsupportedError,
    _ERR_INVALID_WINDOW: WindowNotFoundError,
    _ERR_MINIMIZED: WindowMinimizedError,
    _ERR_WINDOW_CLOSED: WindowClosedError,
    _ERR_DEVICE: DeviceError,
    _ERR_NO_MEMORY: MemoryError,
}


def _raise_for_status(rc: int, context: str = "") -> None:
    if rc == _OK:
        return
    message = _get_dll().wgc_status_string(rc).decode("utf-8", "replace")
    if context:
        message = f"{context}: {message}"
    exc = _STATUS_EXCEPTIONS.get(rc, WGCaptureError)
    if exc is MemoryError:
        raise MemoryError(message)
    raise exc(message, rc)


# --- DLL loading -------------------------------------------------------------
class _BGRAFrame(C.Structure):
    _fields_ = [
        ("data", C.POINTER(C.c_uint8)),
        ("width", C.c_int32),
        ("height", C.c_int32),
        ("stride", C.c_int32),
        ("size", C.c_int32),
    ]


_dll = None
_dll_lock = threading.Lock()
_dll_dir_handle = None  # keeps the DLL search directory registered


def _is_platform_ok() -> bool:
    return sys.platform == "win32" and struct.calcsize("P") * 8 == 64


def _dll_path() -> str:
    try:
        ref = resources.files(__package__ or "wgcapture") / "dlls" / "wgc_core.dll"
        if ref.is_file():
            return str(ref)
    except Exception:
        pass
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "dlls", "wgc_core.dll")


def _load_dll():
    global _dll_dir_handle
    if not _is_platform_ok():
        raise UnsupportedError(
            "wgcapture only supports 64-bit Python on Windows; detected "
            f"{platform.system()} with {struct.calcsize('P') * 8}-bit Python"
        )
    path = _dll_path()
    if not os.path.exists(path):
        raise WGCaptureError(f"wgc_core.dll not found at {path!r}")
    try:
        _dll_dir_handle = os.add_dll_directory(os.path.dirname(path))
    except (AttributeError, OSError):
        _dll_dir_handle = None
    try:
        dll = C.CDLL(path)
    except OSError as e:
        raise WGCaptureError(f"failed to load {path!r}: {e}") from e

    try:
        dll.wgc_api_version.restype = C.c_int
        version = dll.wgc_api_version()
    except AttributeError:
        version = 1
    if version < _REQUIRED_API_VERSION:
        raise WGCaptureError(
            f"{path!r} is API version {version}; wgcapture needs {_REQUIRED_API_VERSION}+"
        )

    dll.wgc_is_supported.restype = C.c_int
    dll.wgc_status_string.argtypes = [C.c_int]
    dll.wgc_status_string.restype = C.c_char_p
    dll.wgc_free.argtypes = [C.c_void_p]
    dll.wgc_free.restype = None
    dll.wgc_session_create.argtypes = [W.HWND, C.c_int, C.POINTER(C.c_void_p)]
    dll.wgc_session_create.restype = C.c_int
    dll.wgc_session_destroy.argtypes = [C.c_void_p]
    dll.wgc_session_destroy.restype = None
    dll.wgc_session_grab.argtypes = [C.c_void_p, C.POINTER(_BGRAFrame), C.c_int, C.c_int]
    dll.wgc_session_grab.restype = C.c_int
    dll.wgc_session_grab_into.argtypes = [
        C.c_void_p, C.c_void_p, C.c_size_t,
        C.POINTER(C.c_int32), C.POINTER(C.c_int32), C.c_int, C.c_int,
    ]
    dll.wgc_session_grab_into.restype = C.c_int
    dll.wgc_capture_bgra.argtypes = [W.HWND, C.POINTER(_BGRAFrame), C.c_int]
    dll.wgc_capture_bgra.restype = C.c_int
    return dll


def _get_dll():
    global _dll
    if _dll is None:
        with _dll_lock:
            if _dll is None:
                _dll = _load_dll()
    return _dll


def is_supported() -> bool:
    """True if this system and Python process can use Windows Graphics Capture."""
    if not _is_platform_ok():
        return False
    try:
        return bool(_get_dll().wgc_is_supported())
    except WGCaptureError:
        return False


# --- window lookup -----------------------------------------------------------
class Window(NamedTuple):
    hwnd: int
    title: str


if sys.platform == "win32":
    _user32 = C.WinDLL("user32", use_last_error=True)
    _dwmapi = C.WinDLL("dwmapi")
    _EnumWindowsProc = C.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
    _user32.EnumWindows.argtypes = [_EnumWindowsProc, W.LPARAM]
    _user32.IsWindowVisible.argtypes = [W.HWND]
    _user32.IsWindow.argtypes = [W.HWND]
    _user32.GetWindowTextLengthW.argtypes = [W.HWND]
    _user32.GetWindowTextW.argtypes = [W.HWND, W.LPWSTR, C.c_int]
    _dwmapi.DwmGetWindowAttribute.argtypes = [W.HWND, W.DWORD, C.c_void_p, W.DWORD]
_DWMWA_CLOAKED = 14


def _is_cloaked(hwnd: int) -> bool:
    # Suspended UWP apps and windows on other virtual desktops are "cloaked":
    # visible to Win32 but not on screen.
    cloaked = W.DWORD(0)
    hr = _dwmapi.DwmGetWindowAttribute(hwnd, _DWMWA_CLOAKED, C.byref(cloaked), C.sizeof(cloaked))
    return hr == 0 and cloaked.value != 0


def list_windows() -> List[Window]:
    """Visible, titled top-level windows, front to back."""
    if sys.platform != "win32":
        raise UnsupportedError("wgcapture only supports Windows")
    windows: List[Window] = []

    @_EnumWindowsProc
    def callback(hwnd, _lparam):
        if _user32.IsWindowVisible(hwnd) and not _is_cloaked(hwnd):
            length = _user32.GetWindowTextLengthW(hwnd)
            if length > 0:
                buf = C.create_unicode_buffer(length + 1)
                _user32.GetWindowTextW(hwnd, buf, length + 1)
                if buf.value:
                    windows.append(Window(int(hwnd), buf.value))
        return True

    _user32.EnumWindows(callback, 0)
    return windows


def find_window(title: str, exact: bool = False) -> int:
    """Return the HWND of the window whose title matches.

    With ``exact=False`` (default) an exact title match wins; otherwise the frontmost
    window whose title contains ``title`` (case-insensitive) is used.
    """
    windows = list_windows()
    for w in windows:
        if w.title == title:
            return w.hwnd
    if not exact:
        needle = title.casefold()
        for w in windows:
            if needle in w.title.casefold():
                return w.hwnd
    raise WindowNotFoundError(f"no window matching {title!r}")


def _resolve_hwnd(window: Union[str, int], exact: bool) -> int:
    if isinstance(window, str):
        return find_window(window, exact=exact)
    hwnd = int(window)
    if not hwnd or not _user32.IsWindow(hwnd):
        raise WindowNotFoundError(f"invalid window handle {hwnd:#x}")
    return hwnd


def _timeout_ms(timeout: Optional[float]) -> int:
    if timeout is None:
        return -1
    if timeout < 0:
        raise ValueError("timeout must be >= 0 or None")
    return min(int(timeout * 1000), 2**31 - 1)


def _convert(bgra: np.ndarray, fmt: str) -> np.ndarray:
    if fmt == "bgra":
        return bgra
    if fmt == "rgba":
        bgra[..., [0, 2]] = bgra[..., [2, 0]]  # swap B and R in place
        return bgra
    if fmt == "bgr":
        return np.ascontiguousarray(bgra[..., :3])
    return np.ascontiguousarray(bgra[..., 2::-1])  # rgb


# --- capture -----------------------------------------------------------------
class Capturer:
    """A capture session for one window. Reuse it to grab many frames cheaply.

    >>> with Capturer("Untitled - Notepad") as cap:
    ...     frame = cap.grab()          # (H, W, 4) uint8 RGBA

    ``window`` is a title (see :func:`find_window`) or an HWND. ``cursor`` includes the
    mouse cursor; ``border`` shows the yellow capture border (Windows 11 can hide it).
    A Capturer may be shared between threads; grabs are serialized.
    """

    def __init__(self, window: Union[str, int], *, cursor: bool = False,
                 border: bool = False, exact: bool = False):
        self._lock = threading.Lock()
        self._session = C.c_void_p()
        self._shape = None  # (h, w) of the last frame, to size the next buffer
        dll = _get_dll()  # raises UnsupportedError off Windows x64
        self.hwnd = _resolve_hwnd(window, exact)
        flags = (_FLAG_CAPTURE_CURSOR if cursor else 0) | (_FLAG_SHOW_BORDER if border else 0)
        rc = dll.wgc_session_create(self.hwnd, flags, C.byref(self._session))
        _raise_for_status(rc, f"cannot capture window {self.hwnd:#x}")

    @property
    def closed(self) -> bool:
        return not self._session

    def grab(self, *, timeout: Optional[float] = 2.0, new_frame: bool = False,
             format: str = "rgba") -> np.ndarray:
        """Return the window's most recent frame as a ``(H, W, C)`` uint8 array.

        timeout:   seconds to wait if no frame is available yet (None = forever).
        new_frame: wait for a frame not returned by an earlier grab. Windows only sends
                   frames when the content changes, so this can time out on a static window.
        format:    "rgba" (default), "bgra" (no conversion; OpenCV order), "rgb" or "bgr".
        """
        if format not in _FORMATS:
            raise ValueError(f"format must be one of {_FORMATS}, not {format!r}")
        dll = _get_dll()
        timeout_ms = _timeout_ms(timeout)
        flags = _GRAB_NEW_FRAME if new_frame else 0
        width, height = C.c_int32(), C.c_int32()

        with self._lock:
            if self.closed:
                raise WGCaptureError("Capturer is closed")
            # Guess the size from the last frame; on a mismatch the DLL reports the real
            # size and keeps the frame pending, so the retry returns the same frame.
            buf = np.empty(self._shape + (4,), np.uint8) if self._shape else None
            for _ in range(3):
                ptr, size = (buf.ctypes.data, buf.nbytes) if buf is not None else (None, 0)
                rc = dll.wgc_session_grab_into(self._session, ptr, size, C.byref(width),
                                               C.byref(height), timeout_ms, flags)
                if rc != _ERR_BUFFER_TOO_SMALL:
                    break
                buf = np.empty((height.value, width.value, 4), np.uint8)
            _raise_for_status(rc, "grab failed")
            h, w = height.value, width.value
            self._shape = (h, w)

        if buf.shape[:2] != (h, w):  # window shrank: frame fills the front of the buffer
            buf = buf.reshape(-1)[: h * w * 4].reshape(h, w, 4).copy()
        return _convert(buf, format)

    def close(self) -> None:
        with self._lock:
            if self._session:
                _get_dll().wgc_session_destroy(self._session)
                self._session = C.c_void_p()

    def __enter__(self) -> "Capturer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        try:
            if self._session:
                _get_dll().wgc_session_destroy(self._session)
        except Exception:
            pass

    def __repr__(self) -> str:
        state = "closed" if self.closed else "open"
        return f"<Capturer hwnd={self.hwnd:#x} {state}>"


def capture_screen(screen: Union[str, int], *, timeout: Optional[float] = 2.0,
                   cursor: bool = False, border: bool = False, exact: bool = False,
                   format: str = "rgba") -> np.ndarray:
    """Capture one frame of a window (by title or HWND).

    Returns a ``(height, width, 4)`` uint8 RGBA array by default. Each call starts and
    stops a capture session; to grab repeatedly, use :class:`Capturer`.
    """
    # Validate before starting a session, so bad arguments aren't reported as capture errors.
    _timeout_ms(timeout)
    if format not in _FORMATS:
        raise ValueError(f"format must be one of {_FORMATS}, not {format!r}")
    with Capturer(screen, cursor=cursor, border=border, exact=exact) as cap:
        return cap.grab(timeout=timeout, format=format)
