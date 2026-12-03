#pragma once

#include <d3d11.h>
#include <wrl/client.h>
#include <winrt/base.h>
#include <winrt/windows.foundation.h>
#include <winrt/windows.graphics.capture.h>
#include <winrt/windows.graphics.directx.direct3d11.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>

// Captures one window with Windows Graphics Capture.
//
// Frames arrive on a WinRT thread-pool thread (FrameArrived); the newest one is held
// until a caller pulls it with Grab(). Create() must run on an MTA thread because it
// blocks on a WinRT async call. Grab() may be called from any thread.
class WgcCapture : public std::enable_shared_from_this<WgcCapture> {
public:
    // Called by Grab() with the frame size; returns WGC_OK and a destination for
    // width*height*4 bytes, or an error status that Grab() passes through.
    using AllocFn = std::function<int(int width, int height, uint8_t** dst)>;

    static int Create(HWND hwnd, bool captureCursor, bool showBorder,
        std::shared_ptr<WgcCapture>& out);

    ~WgcCapture();
    WgcCapture(const WgcCapture&) = delete;
    WgcCapture& operator=(const WgcCapture&) = delete;

    int Grab(int timeoutMs, bool requireNewFrame, const AllocFn& alloc);

private:
    WgcCapture() = default;

    int Start(HWND hwnd, bool captureCursor, bool showBorder);
    void CreatePool();
    void StartSession();
    void RestartCapture();
    void OnFrameArrived(winrt::Windows::Graphics::Capture::Direct3D11CaptureFramePool const& pool,
        uint64_t generation);
    void OnItemClosed();
    int CopyToStaging(winrt::Windows::Graphics::Capture::Direct3D11CaptureFrame const& frame);
    int ReadStaging(const AllocFn& alloc);

    HWND m_hwnd{ nullptr };
    bool m_captureCursor{ false };
    bool m_showBorder{ true };

    // D3D11 (immediate context used only under m_grabMutex)
    Microsoft::WRL::ComPtr<ID3D11Device>        m_d3d;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> m_ctx;
    Microsoft::WRL::ComPtr<ID3D11Texture2D>     m_staging;  // last frame, CPU-readable
    UINT m_stagingWidth{ 0 };
    UINT m_stagingHeight{ 0 };
    bool m_stagingDelivered{ false };

    // WinRT capture
    winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice m_winrtDevice{ nullptr };
    winrt::Windows::Graphics::Capture::GraphicsCaptureItem          m_item{ nullptr };
    winrt::Windows::Graphics::Capture::GraphicsCaptureSession       m_session{ nullptr };  // grab thread
    // The pool, its size and its handler are replaced together under m_poolMutex
    // (RestartCapture); the frame-arrived callback runs under it too.
    std::mutex m_poolMutex;
    winrt::Windows::Graphics::Capture::Direct3D11CaptureFramePool   m_framePool{ nullptr };
    winrt::Windows::Graphics::SizeInt32                             m_poolSize{ 0, 0 };
    uint64_t m_poolGeneration{ 0 };
    winrt::Windows::Graphics::Capture::Direct3D11CaptureFramePool::FrameArrived_revoker m_frameArrived;
    winrt::Windows::Graphics::Capture::GraphicsCaptureItem::Closed_revoker              m_itemClosed;

    // Hand-off between the frame-arrived thread and Grab()
    std::mutex m_frameMutex;
    std::condition_variable m_frameCv;
    winrt::Windows::Graphics::Capture::Direct3D11CaptureFrame m_pending{ nullptr };
    bool m_closed{ false };
    // The newest frame was cropped by a resize and no full-size frame has followed yet.
    bool m_awaitingFullFrame{ false };
    std::chrono::steady_clock::time_point m_awaitingSince{};

    std::mutex m_grabMutex;
};
