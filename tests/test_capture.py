"""Integration tests: capture a tkinter window we control in a child process.

Needs an interactive Windows desktop (not a headless CI runner).
"""
import subprocess
import sys
import textwrap
import time
import uuid

import numpy as np
import pytest

import wgcapture as wgc

pytestmark = pytest.mark.skipif(not wgc.is_supported(), reason="Windows Graphics Capture unavailable")

_CHILD = textwrap.dedent("""
    import sys, threading, tkinter as tk
    root = tk.Tk(); root.title(sys.argv[1]); root.geometry("400x300+120+120")
    canvas = tk.Canvas(root, bg="#ff0000", highlightthickness=0)
    canvas.pack(fill="both", expand=True)
    def handle(cmd):
        if cmd.startswith("color "): canvas.configure(bg=cmd.split()[1])
        elif cmd.startswith("size "): root.geometry(cmd.split()[1])
        elif cmd == "min": root.iconify()
        elif cmd == "restore": root.deiconify()
        elif cmd == "quit": root.destroy()
    def reader():
        for line in sys.stdin:
            root.after(0, handle, line.strip())
    threading.Thread(target=reader, daemon=True).start()
    root.mainloop()
""")


class ChildWindow:
    def __init__(self):
        self.title = f"wgcapture-test-{uuid.uuid4().hex[:8]}"
        self.proc = subprocess.Popen([sys.executable, "-c", _CHILD, self.title],
                                     stdin=subprocess.PIPE, text=True)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                self.hwnd = wgc.find_window(self.title, exact=True)
                break
            except wgc.WindowNotFoundError:
                time.sleep(0.1)
        else:
            self.close()
            raise RuntimeError("test window did not appear")
        time.sleep(0.5)  # let it paint

    def send(self, cmd, settle=0.6):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()
        time.sleep(settle)

    def close(self):
        if self.proc.poll() is None:
            try:
                self.send("quit", settle=0)
                self.proc.wait(5)
            except Exception:
                self.proc.kill()


@pytest.fixture
def window():
    w = ChildWindow()
    yield w
    w.close()


def center(frame):
    h, w = frame.shape[:2]
    return tuple(int(v) for v in frame[h // 2, w // 2])


def test_list_and_find(window):
    assert any(w.hwnd == window.hwnd and w.title == window.title for w in wgc.list_windows())
    assert wgc.find_window(window.title.upper()) == window.hwnd  # case-insensitive substring
    with pytest.raises(wgc.WindowNotFoundError):
        wgc.find_window(window.title.upper(), exact=True)


def test_capture_screen_rgba(window):
    frame = wgc.capture_screen(window.title)
    assert frame.dtype == np.uint8 and frame.ndim == 3 and frame.shape[2] == 4
    assert frame.flags.c_contiguous
    assert center(frame) == (255, 0, 0, 255)


@pytest.mark.parametrize("fmt,expected", [
    ("rgba", (255, 0, 0, 255)), ("bgra", (0, 0, 255, 255)),
    ("rgb", (255, 0, 0)), ("bgr", (0, 0, 255)),
])
def test_formats(window, fmt, expected):
    frame = wgc.capture_screen(window.hwnd, format=fmt)
    assert frame.shape[2] == len(expected) and frame.flags.c_contiguous
    assert center(frame) == expected


def test_capturer_reuse_and_new_frame(window):
    with wgc.Capturer(window.hwnd) as cap:
        first = cap.grab()
        again = cap.grab(timeout=0)  # latest frame, no waiting
        assert np.array_equal(first, again) and first is not again
        with pytest.raises(wgc.CaptureTimeoutError):
            cap.grab(new_frame=True, timeout=0.3)  # static window sends no frames
        window.send("color #0000ff")
        assert center(cap.grab(new_frame=True)) == (0, 0, 255, 255)
    assert cap.closed
    with pytest.raises(wgc.WGCaptureError):
        cap.grab()


def test_resize(window):
    with wgc.Capturer(window.hwnd) as cap:
        h0, w0 = cap.grab().shape[:2]
        window.send("size 640x480")
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            frame = cap.grab()
            if frame.shape[1] > w0:
                break
            time.sleep(0.05)
        assert frame.shape[1] > w0 and frame.shape[0] > h0
        h, w = frame.shape[:2]
        assert tuple(frame[h - 10, w // 2]) == (255, 0, 0, 255)  # no padding from old size

        window.send("size 300x200")
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            frame = cap.grab()
            if frame.shape[1] < w0:
                break
            time.sleep(0.05)
        assert frame.shape[1] < w0 and frame.flags.c_contiguous


def test_minimized(window):
    window.send("min")
    with pytest.raises(wgc.WindowMinimizedError):
        wgc.Capturer(window.hwnd)


def test_window_closed(window):
    cap = wgc.Capturer(window.hwnd)
    cap.grab()
    window.send("quit")
    with pytest.raises(wgc.WindowClosedError):
        cap.grab(new_frame=True, timeout=1)
    cap.close()


def test_bad_inputs():
    with pytest.raises(wgc.WindowNotFoundError):
        wgc.capture_screen("no window has this title " + uuid.uuid4().hex)
    with pytest.raises(wgc.WindowNotFoundError):
        wgc.Capturer(0x1234)
    with pytest.raises(ValueError):
        wgc.capture_screen("anything", timeout=-1)


def test_bad_format(window):
    with wgc.Capturer(window.hwnd) as cap, pytest.raises(ValueError):
        cap.grab(format="xyz")


def test_thread_safety(window):
    import threading
    errors = []
    with wgc.Capturer(window.hwnd) as cap:
        def worker():
            try:
                for _ in range(50):
                    assert center(cap.grab()) == (255, 0, 0, 255)
            except Exception as e:  # pragma: no cover
                errors.append(e)
        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert not errors
