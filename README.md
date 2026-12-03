# wgcapture

> Consistent, window-based screen captures on Windows using WinRT + Windows Graphics Capture (WGC).

A small library that makes it easy to capture screenshots of *Windows (application windows)* rather than whole monitors. In particular this helps produce consistent captures across multiple displays, scaling/DPI settings, and systems where monitor-based grabs are unreliable. This also works in borderless and full screen modes.

> **Note:** This package targets **Microsoft Windows** and uses Windows-specific APIs (WinRT + Windows Graphics Capture). It will not work on macOS or Linux.
  **Note** You can view the project files related to the DLL on the github repo
    ```
    https://github.com/spartan3661/WGCapture
    ```

---

## Features

* Capture a specific application window by title or HWND
* Persistent sessions for fast repeated capture
* Produce a numpy.ndarray
    dtype: np.uint8(0-255)
    shape: (height, width, 4)
    channels: RGBA
* Lightweight, dependency-minimal wrapper around WinRT/WGC functionality
* Works reliably across high-DPI displays and mixed-scaling setups

---

## Installation

Install from PyPI:

```powershell
pip install wgcapture
```

Or install from TestPyPI:

```powershell
pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple wgcapture
```

**Requirements**

* Windows 10 (1903+) or Windows 11, 64-bit Python 3.9+
* `numpy` (installed automatically)
* Optional: `pip install wgcapture[image]` adds Pillow for saving/showing images

---

## Quickstart

```python
from wgcapture import capture_screen
from PIL import Image

# One frame, by window title (exact match preferred, else case-insensitive substring)
img = capture_screen("Untitled - Notepad")
Image.fromarray(img).show()
```

Grabbing repeatedly? Keep a `Capturer` open; each grab after the first is fast.

```python
from wgcapture import Capturer

with Capturer("My Game", cursor=False) as cap:
    while running:
        frame = cap.grab()                    # most recent frame, (H, W, 4) RGBA
        frame = cap.grab(format="bgra")       # OpenCV channel order, no conversion
        frame = cap.grab(new_frame=True)      # wait for the window to change
```

From the command line:

```powershell
python -m wgcapture --list
python -m wgcapture "Untitled - Notepad" -o shot.png
```

## API

* `capture_screen(screen, *, timeout=2.0, cursor=False, border=False, exact=False, format="rgba")`
  One frame of a window given by title or HWND. Starts and stops a session per call.
* `Capturer(window, *, cursor=False, border=False, exact=False)`
  A persistent capture session; use as a context manager or call `close()`. Thread-safe.
  * `grab(*, timeout=2.0, new_frame=False, format="rgba")` returns a `numpy.ndarray`
    of dtype `uint8`, shape `(H, W, 4)` for `"rgba"`/`"bgra"` or `(H, W, 3)` for `"rgb"`/`"bgr"`.
    `timeout=None` waits forever. Windows only delivers frames when a window's content
    changes, so `new_frame=True` can time out on a static window.
* `list_windows()` lists visible, titled windows as `Window(hwnd, title)`.
* `find_window(title, exact=False)` returns an HWND.
* `is_supported()` reports whether Windows Graphics Capture is available.

Errors derive from `WGCaptureError`: `WindowNotFoundError`, `WindowMinimizedError`
(minimized windows produce no frames), `WindowClosedError`, `CaptureTimeoutError`,
`UnsupportedError` and `DeviceError` (create a new `Capturer`).

## Building the DLL

Open `cpp_backend/wgc_core/wgc_core.sln` in Visual Studio 2022 (or use the Build Tools)
and build **Release | x64**, then copy `x64/Release/wgc_core.dll` to `wgcapture/dlls/`.
The C API is documented in `cpp_backend/wgc_core/wgc_api.h`.

## Tests

```powershell
pip install -e .[test]
pytest
```

The tests open a small tkinter window and need an interactive desktop session.

## Releasing

CI (`.github/workflows/ci.yml`) builds the DLL from source on every push and PR, packages
it into the wheel, and tests that wheel on Python 3.9–3.13. To release:

1. Bump `__version__` in `wgcapture/__init__.py`, add a `## [x.y.z]` section to
   `CHANGELOG.md` (it becomes the release notes), and merge to `main`.
2. Tag and push: `git tag v0.2.0 && git push origin v0.2.0`.

The tag build publishes to PyPI and creates a GitHub release with the wheel, sdist and
`SHA256SUMS`. To try a build on TestPyPI first, run the workflow manually
(Actions → CI → Run workflow) with "Publish this build to TestPyPI" ticked.

---

## Contributing

Contributions welcome! Please follow these guidelines:

1. Open an issue to discuss significant changes.
2. Branch from `main` using `feature/<short-desc>`.
3. Keep commits small and focused. Add tests for bug fixes/features.
4. Open a PR and request review.

Add a `CONTRIBUTING.md` with more specifics if you want.

---

## License

This project is licensed under the MIT License — see the `LICENSE` file for details.

---

## Acknowledgements

Built on top of WinRT and Windows Graphics Capture APIs.