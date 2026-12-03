"""Sanity-check built distributions: one win_amd64 wheel containing a v2+ wgc_core.dll, one sdist,
and (when RELEASE_TAG is set) a version matching the tag."""
import ctypes
import os
import pathlib
import sys
import tempfile
import zipfile

dist = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
wheels = list(dist.glob("*.whl"))
sdists = list(dist.glob("*.tar.gz"))
errors = []

if len(wheels) != 1:
    errors.append(f"expected 1 wheel, found {[w.name for w in wheels]}")
if len(sdists) != 1:
    errors.append(f"expected 1 sdist, found {[s.name for s in sdists]}")

for wheel in wheels:
    if not wheel.name.endswith("-py3-none-win_amd64.whl"):
        errors.append(f"{wheel.name}: expected tag py3-none-win_amd64")
    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
        if "wgcapture/dlls/wgc_core.dll" not in names:
            errors.append(f"{wheel.name}: wgcapture/dlls/wgc_core.dll missing")
        else:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                path = zf.extract("wgcapture/dlls/wgc_core.dll", tmp)
                dll = ctypes.CDLL(path)
                try:
                    for export in ("wgc_api_version", "wgc_session_create",
                                   "wgc_session_grab_into", "wgc_capture_bgra"):
                        if not hasattr(dll, export):
                            errors.append(f"{wheel.name}: DLL missing export {export}")
                    if hasattr(dll, "wgc_api_version"):
                        version = dll.wgc_api_version()
                        print(f"{wheel.name}: wgc_core.dll API version {version}")
                        if version < 2:
                            errors.append(f"{wheel.name}: DLL API version {version} < 2")
                finally:
                    # Release the DLL so the temp dir can be removed on Windows.
                    ctypes.windll.kernel32.FreeLibrary.argtypes = [ctypes.c_void_p]
                    ctypes.windll.kernel32.FreeLibrary(dll._handle)
        stray = [n for n in names if n.startswith("tests/") or n.endswith(".pyc")]
        if stray:
            errors.append(f"{wheel.name}: unexpected files {stray}")

# On a release tag, the tag must name the version being built.
tag = os.environ.get("RELEASE_TAG", "")
if tag:
    for wheel in wheels:
        version = wheel.name.split("-")[1]
        if tag != f"v{version}":
            errors.append(f"tag {tag} does not match package version {version}")

for error in errors:
    print(f"::error::{error}")
sys.exit(1 if errors else 0)
