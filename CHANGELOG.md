# Changelog

Notable changes to wgcapture. Each release's section is used as its GitHub release notes.

## [0.2.0]

### Fixed
- `wgc_core.dll` failed to load on machines without Visual Studio installed: the 0.1.0 DLL
  was a Debug build that depended on the Visual C++ debug runtime. The DLL is now always
  built `Release|x64` from source in CI and depends only on system libraries.
  Thanks [@andrewstar](https://github.com/andrewstar) for reporting this and proposing a
  fix in [#3](https://github.com/spartan3661/WGCapture/pull/3).
- A missing window raised `IndexError`; it now raises `WindowNotFoundError`.
- Captures taken right after a window was resized could be cropped to the old size.
- The wheel was tagged `py3-none-any` and installed on platforms it can't run on; it is now
  `win_amd64`.

### Added
- `Capturer`: a persistent, thread-safe capture session for fast repeated grabs, with
  `grab(timeout=..., new_frame=..., format="rgba" | "bgra" | "rgb" | "bgr")`.
- `list_windows()`, `find_window()` and `is_supported()`.
- Specific exceptions: `WindowNotFoundError`, `WindowMinimizedError`, `WindowClosedError`,
  `CaptureTimeoutError`, `UnsupportedError`, `DeviceError` (all subclass `WGCaptureError`).
- Command line: `python -m wgcapture --list` and `python -m wgcapture TITLE -o shot.png`.
- `capture_screen()` accepts an HWND and the same options as `Capturer`.

### Changed
- Requires Python 3.9+.
- Only depends on numpy; pygetwindow is no longer used and Pillow is the optional
  `wgcapture[image]` extra.
- Frames arrive from Windows as they're produced instead of being polled, and are copied
  fewer times on the way to numpy.

## [0.1.0]

- Initial release.
