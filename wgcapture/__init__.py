"""Window-specific screen capture on Windows using Windows Graphics Capture."""
from .core import (
    CaptureTimeoutError,
    Capturer,
    DeviceError,
    UnsupportedError,
    WGCaptureError,
    Window,
    WindowClosedError,
    WindowMinimizedError,
    WindowNotFoundError,
    capture_screen,
    find_window,
    is_supported,
    list_windows,
)

__version__ = "0.2.0"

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
