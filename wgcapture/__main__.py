"""Command line: python -m wgcapture [--list] [TITLE] [-o out.png]"""
import argparse
import sys

from . import WGCaptureError, __version__, capture_screen, list_windows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m wgcapture",
                                     description="Capture a window with Windows Graphics Capture.")
    parser.add_argument("title", nargs="?", help="window title (substring match unless --exact)")
    parser.add_argument("-l", "--list", action="store_true", help="list capturable windows and exit")
    parser.add_argument("-o", "--output", help="save to this image file instead of showing it")
    parser.add_argument("--hwnd", type=lambda s: int(s, 0), help="capture this window handle instead of a title")
    parser.add_argument("--exact", action="store_true", help="require an exact title match")
    parser.add_argument("--cursor", action="store_true", help="include the mouse cursor")
    parser.add_argument("--border", action="store_true", help="show the yellow capture border")
    parser.add_argument("--timeout", type=float, default=2.0, help="seconds to wait for a frame (default 2)")
    parser.add_argument("--version", action="version", version=f"wgcapture {__version__}")
    args = parser.parse_args(argv)

    if args.list:
        # Titles can hold characters the console's code page can't encode.
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(errors="replace")
        for w in list_windows():
            print(f"{w.hwnd:#010x}  {w.title}")
        return 0
    target = args.hwnd if args.hwnd is not None else args.title
    if target is None:
        parser.error("give a window title, --hwnd, or --list")

    try:
        from PIL import Image
    except ImportError:
        print("Saving or showing images needs Pillow: pip install Pillow", file=sys.stderr)
        return 2

    try:
        frame = capture_screen(target, timeout=args.timeout, cursor=args.cursor,
                               border=args.border, exact=args.exact)
    except WGCaptureError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    image = Image.fromarray(frame)
    if args.output:
        image.save(args.output)
        print(f"saved {frame.shape[1]}x{frame.shape[0]} to {args.output}")
    else:
        image.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
