#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef WGCCORE_EXPORTS
#define WGC_API __declspec(dllexport)
#else
#define WGC_API __declspec(dllimport)
#endif

#ifdef __cplusplus
extern "C" {
#endif

    /* Bumped whenever exports are added or changed. */
#define WGC_API_VERSION 2

    enum wgc_status {
        WGC_OK = 0,
        WGC_ERR_INVALID_ARG = -1,
        WGC_ERR_START = -2,           /* capture session could not be started */
        WGC_ERR_TIMEOUT = -3,         /* no frame arrived within the timeout */
        WGC_ERR_COPY = -4,            /* GPU -> CPU readback failed */
        WGC_ERR_ENCODE = -5,          /* reserved (unused) */
        WGC_ERR_UNSUPPORTED = -6,     /* Windows Graphics Capture not available on this system */
        WGC_ERR_INVALID_WINDOW = -7,  /* HWND is not a capturable window */
        WGC_ERR_MINIMIZED = -8,       /* window is minimized; WGC delivers no frames for it */
        WGC_ERR_WINDOW_CLOSED = -9,   /* window was closed while the session was open */
        WGC_ERR_DEVICE = -10,         /* D3D11 device could not be created or was lost */
        WGC_ERR_BUFFER_TOO_SMALL = -11, /* wgc_session_grab_into: buffer too small, width/height set */
        WGC_ERR_NO_MEMORY = -12
    };

    /* Session creation flags. Default (0): no cursor, no yellow border. */
    enum wgc_session_flags {
        WGC_FLAG_CAPTURE_CURSOR = 1 << 0,
        WGC_FLAG_SHOW_BORDER = 1 << 1
    };

    /* Grab flags. */
    enum wgc_grab_flags {
        /* Wait for a frame that has not been returned by a previous grab.
           Without it, grab returns the most recent frame immediately once one exists
           (WGC only delivers frames when the window's content changes). */
        WGC_GRAB_NEW_FRAME = 1 << 0
    };

    /* Pixels are BGRA8, rows tightly packed: stride == width * 4, size == stride * height. */
    struct wgc_bgra_frame {
        uint8_t* data;   /* free with wgc_free */
        int32_t  width;
        int32_t  height;
        int32_t  stride;
        int32_t  size;
    };

    typedef struct wgc_session wgc_session;

    WGC_API int  __cdecl wgc_api_version(void);
    WGC_API int  __cdecl wgc_is_supported(void);
    WGC_API const char* __cdecl wgc_status_string(int status);
    WGC_API void __cdecl wgc_free(void* p);

    /* Persistent capture of one window. A session may be used from any thread; grabs on
       one session are serialized. Do not destroy a session while a grab on it is running. */
    WGC_API int  __cdecl wgc_session_create(void* hwnd, int flags, wgc_session** out_session);
    WGC_API void __cdecl wgc_session_destroy(wgc_session* session);

    /* timeout_ms: how long to wait for a frame if none is ready; 0 = don't wait, < 0 = wait forever. */
    WGC_API int  __cdecl wgc_session_grab(wgc_session* session, struct wgc_bgra_frame* out,
        int timeout_ms, int grab_flags);

    /* Writes tightly packed BGRA into buf. If buf_size is too small (buf may be NULL),
       returns WGC_ERR_BUFFER_TOO_SMALL with *out_width/*out_height set; the frame stays
       pending, so retrying with a big enough buffer returns that same frame. */
    WGC_API int  __cdecl wgc_session_grab_into(wgc_session* session, void* buf, size_t buf_size,
        int32_t* out_width, int32_t* out_height, int timeout_ms, int grab_flags);

    /* One-shot capture: create session, grab one frame, destroy. timeout_ms <= 0 means 2000. */
    WGC_API int  __cdecl wgc_capture_bgra(void* hwnd, struct wgc_bgra_frame* out, int timeout_ms);

#ifdef __cplusplus
}
#endif
