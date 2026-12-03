#define NOMINMAX
#include "wgc_capture.h"
#include "wgc_api.h"
#include "wgc_interop.h"

#include <d3d11_4.h>
#include <windows.graphics.capture.interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <utility>

namespace wgc = winrt::Windows::Graphics::Capture;
namespace wd3d = winrt::Windows::Graphics::DirectX::Direct3D11;
using winrt::Windows::Graphics::SizeInt32;
using winrt::Windows::Graphics::DirectX::DirectXPixelFormat;
using Microsoft::WRL::ComPtr;

namespace {

constexpr auto kPixelFormat = DirectXPixelFormat::B8G8R8A8UIntNormalized;
constexpr int32_t kBufferCount = 2;
// How long a cropped frame may stand before Grab() restarts the session to get a full one.
constexpr auto kFullFrameWait = std::chrono::milliseconds(100);
// How long Grab() then waits for the restarted session's first frame.
constexpr int kRestartFrameWaitMs = 1000;

bool SameSize(SizeInt32 a, SizeInt32 b) {
    return a.Width == b.Width && a.Height == b.Height;
}

bool IsDeviceLost(HRESULT hr) {
    return hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET ||
        hr == DXGI_ERROR_DEVICE_HUNG || hr == DXGI_ERROR_DRIVER_INTERNAL_ERROR;
}

int StatusFromHresult(HRESULT hr, int fallback) {
    if (IsDeviceLost(hr)) return WGC_ERR_DEVICE;
    if (hr == E_OUTOFMEMORY) return WGC_ERR_NO_MEMORY;
    return fallback;
}

HRESULT CreateD3DDevice(ComPtr<ID3D11Device>& device) {
    const UINT flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
    HRESULT hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, flags,
        nullptr, 0, D3D11_SDK_VERSION, &device, nullptr, nullptr);
    if (hr == DXGI_ERROR_UNSUPPORTED) {
        // No hardware device (e.g. some VMs / RDP sessions): fall back to software.
        hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, flags,
            nullptr, 0, D3D11_SDK_VERSION, &device, nullptr, nullptr);
    }
    return hr;
}

}  // namespace

int WgcCapture::Create(HWND hwnd, bool captureCursor, bool showBorder,
    std::shared_ptr<WgcCapture>& out)
{
    std::shared_ptr<WgcCapture> cap(new WgcCapture());
    const int rc = cap->Start(hwnd, captureCursor, showBorder);
    if (rc == WGC_OK) out = std::move(cap);
    return rc;
}

int WgcCapture::Start(HWND hwnd, bool captureCursor, bool showBorder) {
    if (!hwnd || !::IsWindow(hwnd)) return WGC_ERR_INVALID_WINDOW;
    if (::IsIconic(hwnd)) return WGC_ERR_MINIMIZED;
    if (!wgc::GraphicsCaptureSession::IsSupported()) return WGC_ERR_UNSUPPORTED;
    m_hwnd = hwnd;

    if (FAILED(CreateD3DDevice(m_d3d))) return WGC_ERR_DEVICE;
    m_d3d->GetImmediateContext(&m_ctx);

    // The frame pool touches the device from the frame-arrived thread.
    ComPtr<ID3D11Multithread> multithread;
    if (SUCCEEDED(m_ctx.As(&multithread))) multithread->SetMultithreadProtected(TRUE);

    ComPtr<IDXGIDevice> dxgi;
    if (FAILED(m_d3d.As(&dxgi))) return WGC_ERR_DEVICE;
    winrt::com_ptr<::IInspectable> inspectable;
    if (FAILED(CreateDirect3D11DeviceFromDXGIDevice(dxgi.Get(), inspectable.put()))) return WGC_ERR_DEVICE;
    m_winrtDevice = inspectable.as<wd3d::IDirect3DDevice>();

    auto interop = winrt::get_activation_factory<wgc::GraphicsCaptureItem, IGraphicsCaptureItemInterop>();
    wgc::GraphicsCaptureItem item{ nullptr };
    if (FAILED(interop->CreateForWindow(hwnd, winrt::guid_of<wgc::GraphicsCaptureItem>(),
        winrt::put_abi(item)))) {
        return WGC_ERR_INVALID_WINDOW;
    }
    m_item = item;

    if (!showBorder) {
        // Needed for IsBorderRequired(false); absent before Windows 10 build 20348.
        try {
            wgc::GraphicsCaptureAccess::RequestAccessAsync(wgc::GraphicsCaptureAccessKind::Borderless).get();
        }
        catch (...) {}
    }

    // Handlers hold a weak reference so an in-flight callback can't outlive the object.
    std::weak_ptr<WgcCapture> weak = weak_from_this();
    m_itemClosed = m_item.Closed(winrt::auto_revoke,
        [weak](wgc::GraphicsCaptureItem const&, winrt::Windows::Foundation::IInspectable const&) {
            if (auto self = weak.lock()) self->OnItemClosed();
        });

    m_captureCursor = captureCursor;
    m_showBorder = showBorder;
    {
        std::lock_guard<std::mutex> lock(m_poolMutex);
        CreatePool();
    }
    StartSession();
    return WGC_OK;
}

// Caller holds m_poolMutex. Replaces m_framePool with a new pool sized to the window;
// callbacks still running for an earlier pool see a stale generation and do nothing.
void WgcCapture::CreatePool() {
    m_poolSize = m_item.Size();
    m_framePool = wgc::Direct3D11CaptureFramePool::CreateFreeThreaded(
        m_winrtDevice, kPixelFormat, kBufferCount, m_poolSize);
    const uint64_t generation = ++m_poolGeneration;
    std::weak_ptr<WgcCapture> weak = weak_from_this();
    m_frameArrived = m_framePool.FrameArrived(winrt::auto_revoke,
        [weak, generation](wgc::Direct3D11CaptureFramePool const& pool,
            winrt::Windows::Foundation::IInspectable const&) {
            if (auto self = weak.lock()) {
                try { self->OnFrameArrived(pool, generation); }
                catch (...) {}
            }
        });
}

// Grab thread only. A fresh pool and session; the new session's first frame is full size.
void WgcCapture::RestartCapture() {
    wgc::Direct3D11CaptureFramePool oldPool{ nullptr };
    {
        std::lock_guard<std::mutex> lock(m_poolMutex);
        oldPool = m_framePool;
        CreatePool();
    }
    // Close outside m_poolMutex: closing can wait for a callback that takes it.
    try { m_session.Close(); }
    catch (...) {}
    try { oldPool.Close(); }
    catch (...) {}
    StartSession();
}

void WgcCapture::StartSession() {
    m_session = m_framePool.CreateCaptureSession(m_item);
    // Each property is missing on older Windows builds.
    try { m_session.IsBorderRequired(m_showBorder); }
    catch (...) {}
    try { m_session.IsCursorCaptureEnabled(m_captureCursor); }
    catch (...) {}
    m_session.StartCapture();  // a new session always delivers a first frame
}

WgcCapture::~WgcCapture() {
    m_frameArrived.revoke();
    m_itemClosed.revoke();
    try { if (m_pending) m_pending.Close(); }
    catch (...) {}
    try { if (m_session) m_session.Close(); }
    catch (...) {}
    try { if (m_framePool) m_framePool.Close(); }
    catch (...) {}
}

void WgcCapture::OnFrameArrived(wgc::Direct3D11CaptureFramePool const& pool, uint64_t generation) {
    std::lock_guard<std::mutex> poolLock(m_poolMutex);
    if (generation != m_poolGeneration) return;  // pool replaced by RestartCapture()
    auto frame = pool.TryGetNextFrame();
    if (!frame) return;
    const SizeInt32 size = frame.ContentSize();
    // The window grew past the pool's buffers, so this frame holds only part of it.
    const bool cropped = size.Width > m_poolSize.Width || size.Height > m_poolSize.Height;

    wgc::Direct3D11CaptureFrame stale{ nullptr };
    {
        std::lock_guard<std::mutex> lock(m_frameMutex);
        stale = std::exchange(m_pending, frame);
        if (cropped && !m_awaitingFullFrame) m_awaitingSince = std::chrono::steady_clock::now();
        m_awaitingFullFrame = cropped;
    }
    m_frameCv.notify_all();
    if (stale) stale.Close();  // return its buffer to the pool

    if (!SameSize(size, m_poolSize) && size.Width > 0 && size.Height > 0) {
        m_poolSize = size;
        pool.Recreate(m_winrtDevice, kPixelFormat, kBufferCount, size);
        // The frame just stored may be cropped to the old pool size, and a window whose
        // content isn't changing won't produce another one. Ask it to repaint so a
        // full-size frame follows; if none does, Grab() restarts the session.
        // (No RDW_UPDATENOW: never block on a hung window.)
        ::RedrawWindow(m_hwnd, nullptr, nullptr, RDW_INVALIDATE | RDW_ALLCHILDREN | RDW_FRAME);
    }
}

void WgcCapture::OnItemClosed() {
    {
        std::lock_guard<std::mutex> lock(m_frameMutex);
        m_closed = true;
    }
    m_frameCv.notify_all();
}

int WgcCapture::Grab(int timeoutMs, bool requireNewFrame, const AllocFn& alloc) {
    std::lock_guard<std::mutex> grabLock(m_grabMutex);

    // After a resize the newest frame can be cropped to the old size, and a window that
    // doesn't repaint sends no full-size frame to replace it. Restarting the capture
    // makes Windows send one. (Not under m_frameMutex: closing the session can wait for
    // a frame-arrived callback, which takes that lock.)
    bool restarted = false;
    {
        std::lock_guard<std::mutex> lock(m_frameMutex);
        if (m_awaitingFullFrame && !m_pending && !m_closed &&
            std::chrono::steady_clock::now() - m_awaitingSince >= kFullFrameWait) {
            m_awaitingFullFrame = false;
            restarted = true;
        }
    }
    if (restarted) {
        try { RestartCapture(); }
        catch (...) {
            restarted = false;  // keep returning the cropped frame rather than failing
        }
    }

    wgc::Direct3D11CaptureFrame frame{ nullptr };
    {
        std::unique_lock<std::mutex> lock(m_frameMutex);
        // After a restart, wait for its first frame rather than return the cropped one.
        auto ready = [&] {
            return m_closed || m_pending ||
                (m_staging && !restarted && !(requireNewFrame && m_stagingDelivered));
        };
        auto fallback = [&] {  // timed out after a restart: the cropped frame beats an error
            return restarted && m_staging && !(requireNewFrame && m_stagingDelivered);
        };

        if (!ready()) {
            // A minimized window produces no frames; fail fast rather than time out.
            if (::IsIconic(m_hwnd)) return WGC_ERR_MINIMIZED;

            // With a cropped frame to fall back on, don't wait long (or forever) for the
            // restarted session's first frame.
            if (fallback() && (timeoutMs < 0 || timeoutMs > kRestartFrameWaitMs)) {
                timeoutMs = kRestartFrameWaitMs;
            }

            bool got;
            if (timeoutMs < 0) {
                m_frameCv.wait(lock, ready);
                got = true;
            }
            else {
                got = m_frameCv.wait_for(lock, std::chrono::milliseconds(timeoutMs), ready);
            }
            if (!got && !fallback()) {
                if (!::IsWindow(m_hwnd)) return WGC_ERR_WINDOW_CLOSED;
                return ::IsIconic(m_hwnd) ? WGC_ERR_MINIMIZED : WGC_ERR_TIMEOUT;
            }
        }
        if (m_closed) return WGC_ERR_WINDOW_CLOSED;
        frame = std::exchange(m_pending, nullptr);
    }

    if (frame) {
        int rc;
        try { rc = CopyToStaging(frame); }
        catch (...) { rc = WGC_ERR_COPY; }
        frame.Close();
        if (rc != WGC_OK) return rc;
    }
    return ReadStaging(alloc);
}

int WgcCapture::CopyToStaging(wgc::Direct3D11CaptureFrame const& frame) {
    auto texture = GetDXGIInterfaceFromObject<ID3D11Texture2D>(frame.Surface());
    if (!texture) return WGC_ERR_COPY;

    D3D11_TEXTURE2D_DESC desc{};
    texture->GetDesc(&desc);

    // The pool texture can be larger than the window content (e.g. right after a
    // resize, before the pool is recreated); copy only the content area.
    const SizeInt32 content = frame.ContentSize();
    const UINT width = std::min<UINT>(desc.Width, static_cast<UINT>(std::max(content.Width, 1)));
    const UINT height = std::min<UINT>(desc.Height, static_cast<UINT>(std::max(content.Height, 1)));

    if (!m_staging || m_stagingWidth != width || m_stagingHeight != height) {
        m_staging.Reset();
        m_stagingWidth = m_stagingHeight = 0;

        desc.Width = width;
        desc.Height = height;
        desc.MipLevels = 1;
        desc.ArraySize = 1;
        desc.SampleDesc = { 1, 0 };
        desc.Usage = D3D11_USAGE_STAGING;
        desc.BindFlags = 0;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        desc.MiscFlags = 0;
        const HRESULT hr = m_d3d->CreateTexture2D(&desc, nullptr, &m_staging);
        if (FAILED(hr)) return StatusFromHresult(hr, WGC_ERR_COPY);
        m_stagingWidth = width;
        m_stagingHeight = height;
    }

    const D3D11_BOX box{ 0, 0, 0, width, height, 1 };
    m_ctx->CopySubresourceRegion(m_staging.Get(), 0, 0, 0, 0, texture.get(), 0, &box);
    m_stagingDelivered = false;
    return WGC_OK;
}

int WgcCapture::ReadStaging(const AllocFn& alloc) {
    D3D11_MAPPED_SUBRESOURCE mapped{};
    const HRESULT hr = m_ctx->Map(m_staging.Get(), 0, D3D11_MAP_READ, 0, &mapped);
    if (FAILED(hr)) return StatusFromHresult(hr, WGC_ERR_COPY);

    uint8_t* dst = nullptr;
    const int rc = alloc(static_cast<int>(m_stagingWidth), static_cast<int>(m_stagingHeight), &dst);
    if (rc != WGC_OK || !dst) {
        m_ctx->Unmap(m_staging.Get(), 0);
        return rc != WGC_OK ? rc : WGC_ERR_NO_MEMORY;
    }

    const size_t rowBytes = static_cast<size_t>(m_stagingWidth) * 4;
    const auto* src = static_cast<const uint8_t*>(mapped.pData);
    if (mapped.RowPitch == rowBytes) {
        std::memcpy(dst, src, rowBytes * m_stagingHeight);
    }
    else {
        for (UINT y = 0; y < m_stagingHeight; ++y) {
            std::memcpy(dst + y * rowBytes, src + static_cast<size_t>(y) * mapped.RowPitch, rowBytes);
        }
    }
    m_ctx->Unmap(m_staging.Get(), 0);
    m_stagingDelivered = true;
    return WGC_OK;
}
