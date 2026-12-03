#define NOMINMAX
#include <Windows.h>
#include <objbase.h>

#include <limits>
#include <mutex>
#include <new>
#include <thread>

#include <winrt/base.h>
#include <winrt/windows.graphics.capture.h>

#include "wgc_capture.h"
#include "wgc_api.h"

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "windowsapp.lib")
#pragma comment(lib, "ole32.lib")

struct wgc_session {
    std::shared_ptr<WgcCapture> capture;
};

namespace {

// Keep the process MTA alive for the life of the DLL, so WinRT objects created on
// worker threads stay usable and threads that never called CoInitialize (such as
// Python threads) run in the implicit MTA. Intentionally never released.
void EnsureMta() {
    static std::once_flag once;
    std::call_once(once, [] {
        CO_MTA_USAGE_COOKIE cookie{};
        (void)::CoIncrementMTAUsage(&cookie);
    });
}

int StatusFromException() {
    try {
        throw;
    }
    catch (std::bad_alloc const&) {
        return WGC_ERR_NO_MEMORY;
    }
    catch (winrt::hresult_error const& e) {
        const HRESULT hr = e.code();
        if (hr == E_OUTOFMEMORY) return WGC_ERR_NO_MEMORY;
        if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) return WGC_ERR_DEVICE;
        return WGC_ERR_START;
    }
    catch (...) {
        return WGC_ERR_START;
    }
}

// Run fn on a fresh MTA thread and wait for it. The caller's thread may be an STA
// (e.g. a Qt GUI thread), where blocking on WinRT async operations isn't allowed.
template <typename Fn>
int RunOnMtaThread(Fn&& fn) {
    EnsureMta();
    int rc = WGC_ERR_START;
    try {
        std::thread worker([&] {
            bool inited = false;
            try {
                winrt::init_apartment(winrt::apartment_type::multi_threaded);
                inited = true;
                rc = fn();
            }
            catch (...) {
                rc = StatusFromException();
            }
            if (inited) winrt::uninit_apartment();
        });
        worker.join();
    }
    catch (...) {
        rc = StatusFromException();
    }
    return rc;
}

}  // namespace

extern "C" {

WGC_API int __cdecl wgc_api_version(void) { return WGC_API_VERSION; }

WGC_API int __cdecl wgc_is_supported(void) {
    return RunOnMtaThread([] {
        return winrt::Windows::Graphics::Capture::GraphicsCaptureSession::IsSupported() ? 1 : 0;
    }) == 1 ? 1 : 0;
}

WGC_API const char* __cdecl wgc_status_string(int status) {
    switch (status) {
    case WGC_OK:                   return "ok";
    case WGC_ERR_INVALID_ARG:      return "invalid argument";
    case WGC_ERR_START:            return "failed to start capture session";
    case WGC_ERR_TIMEOUT:          return "timed out waiting for a frame";
    case WGC_ERR_COPY:             return "failed to copy frame from GPU";
    case WGC_ERR_ENCODE:           return "encode failed";
    case WGC_ERR_UNSUPPORTED:      return "Windows Graphics Capture is not supported on this system";
    case WGC_ERR_INVALID_WINDOW:   return "window handle is invalid or cannot be captured";
    case WGC_ERR_MINIMIZED:        return "window is minimized";
    case WGC_ERR_WINDOW_CLOSED:    return "window was closed";
    case WGC_ERR_DEVICE:           return "Direct3D device unavailable or lost";
    case WGC_ERR_BUFFER_TOO_SMALL: return "buffer too small";
    case WGC_ERR_NO_MEMORY:        return "out of memory";
    default:                       return "unknown error";
    }
}

WGC_API void __cdecl wgc_free(void* p) {
    if (p) ::CoTaskMemFree(p);
}

WGC_API int __cdecl wgc_session_create(void* hwnd, int flags, wgc_session** out_session) {
    if (!out_session) return WGC_ERR_INVALID_ARG;
    *out_session = nullptr;
    if (!hwnd) return WGC_ERR_INVALID_ARG;

    std::shared_ptr<WgcCapture> capture;
    const int rc = RunOnMtaThread([&] {
        return WgcCapture::Create(static_cast<HWND>(hwnd),
            (flags & WGC_FLAG_CAPTURE_CURSOR) != 0,
            (flags & WGC_FLAG_SHOW_BORDER) != 0,
            capture);
    });
    if (rc != WGC_OK) return rc;

    auto* session = new (std::nothrow) wgc_session{ std::move(capture) };
    if (!session) return WGC_ERR_NO_MEMORY;
    *out_session = session;
    return WGC_OK;
}

WGC_API void __cdecl wgc_session_destroy(wgc_session* session) {
    try { delete session; }
    catch (...) {}
}

WGC_API int __cdecl wgc_session_grab(wgc_session* session, struct wgc_bgra_frame* out,
    int timeout_ms, int grab_flags)
{
    if (!session || !session->capture || !out) return WGC_ERR_INVALID_ARG;
    EnsureMta();
    try {
        wgc_bgra_frame result{};
        const int rc = session->capture->Grab(timeout_ms, (grab_flags & WGC_GRAB_NEW_FRAME) != 0,
            [&](int w, int h, uint8_t** dst) -> int {
                const size_t size = static_cast<size_t>(w) * h * 4;
                if (size > static_cast<size_t>(std::numeric_limits<int32_t>::max())) return WGC_ERR_NO_MEMORY;
                *dst = static_cast<uint8_t*>(::CoTaskMemAlloc(size));
                if (!*dst) return WGC_ERR_NO_MEMORY;
                result = { *dst, w, h, w * 4, static_cast<int32_t>(size) };
                return WGC_OK;
            });
        if (rc == WGC_OK) *out = result;
        return rc;
    }
    catch (...) {
        return StatusFromException();
    }
}

WGC_API int __cdecl wgc_session_grab_into(wgc_session* session, void* buf, size_t buf_size,
    int32_t* out_width, int32_t* out_height, int timeout_ms, int grab_flags)
{
    if (!session || !session->capture || !out_width || !out_height) return WGC_ERR_INVALID_ARG;
    EnsureMta();
    try {
        return session->capture->Grab(timeout_ms, (grab_flags & WGC_GRAB_NEW_FRAME) != 0,
            [&](int w, int h, uint8_t** dst) -> int {
                *out_width = w;
                *out_height = h;
                if (!buf || buf_size < static_cast<size_t>(w) * h * 4) return WGC_ERR_BUFFER_TOO_SMALL;
                *dst = static_cast<uint8_t*>(buf);
                return WGC_OK;
            });
    }
    catch (...) {
        return StatusFromException();
    }
}

WGC_API int __cdecl wgc_capture_bgra(void* hwnd, struct wgc_bgra_frame* out, int timeout_ms) {
    if (!hwnd || !out) return WGC_ERR_INVALID_ARG;
    wgc_session* session = nullptr;
    int rc = wgc_session_create(hwnd, 0, &session);
    if (rc != WGC_OK) return rc;
    rc = wgc_session_grab(session, out, timeout_ms > 0 ? timeout_ms : 2000, 0);
    wgc_session_destroy(session);
    return rc;
}

}  // extern "C"
