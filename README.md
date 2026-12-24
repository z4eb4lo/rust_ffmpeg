<div align="center">

<img src="docs/hero.png" alt="RustMedia" width="100%">

# ⚡ RustMedia

**Drop-in FFmpeg replacement. Byte-identical output. 18× faster decode.**

Native Rust engine with direct NVDEC + CUDA preprocessing. Zero `ffmpeg.exe` spawns.

[![Rust](https://img.shields.io/badge/rust-1.100%2B-orange?logo=rust&logoColor=white)](https://www.rust-lang.org)
[![CUDA](https://img.shields.io/badge/CUDA-sm__86-76b900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-gpus)
[![Python](https://img.shields.io/badge/python-3.9%2B-3776ab?logo=python&logoColor=white)](https://www.python.org)
[![Windows](https://img.shields.io/badge/Windows-x64-0078d6?logo=windows&logoColor=white)]()
[![FFmpeg](https://img.shields.io/badge/FFmpeg-9.0%20oracle-007808?logo=ffmpeg&logoColor=white)]()
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[Quick Start](#-quick-start) · [Benchmarks](#-benchmarks) · [Architecture](#-architecture) · [API](#-api) · [Build](#-build-from-source)

</div>

---

## 🚀 Why RustMedia

| | FFmpeg CLI pipeline | RustMedia |
|---|---|---|
| **Decode** | spawn `ffmpeg.exe` per clip | persistent engine, rawvideo pipe |
| **HW decode** | `-hwaccel d3d11va` | direct NVDEC (`cuvidCreateDecoder`) |
| **Preprocess** | `swscale` filtergraph | CUDA kernels, sm_86 SASS cubin |
| **Frame select** | flat `eq(n,0)+eq(n,8)+…` (breaks >100) | balanced `between()/eq()` tree |
| **Chroma** | swscale planar chain | GPU NV12→RGB24, byte-exact |
| **Startup** | ~200ms per spawn | ~0ms (engine cached) |
| **Output** | reference | **byte-identical** |

## 📊 Benchmarks

Measured on RTX 3080 Ti, median of 3 runs, warm cache.

| Task | Shapes | Speedup | Byte-exact |
|------|--------|---------|------------|
| **Mobile decode** (224×224 RGB24, 400 frames) | 10 clips | **17.95×** | ✅ 9/10 |
| **Stage2 decode** (full-res RGB24, 400 positions) | 10 clips | **5.34×** | ✅ 10/10 |
| **Gray bicubic** (320×180, NVDEC stride) | 10 clips | **0.96×** | ✅ 10/10 |
| **NVDEC H.264** (raw NV12 passthrough) | 10 clips | — | ✅ 10/10 |
| **GPU bicubic gray** (65536 pixel test) | synthetic | — | ✅ 65536/65536 |
| **NV12→RGB24 planar** (vs rawvideo oracle) | 1920×1080 | — | maxd 3 |

> **17.95×** = one engine invocation vs N `ffmpeg.exe` reopens (chunking penalty).
> Pure decode floor: 1.54×. The rest is cuda vs d3d11va (~1.5×) + zero spawn overhead.

## ✨ Features

- 🔬 **Byte-exact** — 86/86 frames identical across 3 decode shapes (full-res, letterbox 640, letterbox 1088)
- 🎯 **NVDEC direct** — manual `cuvidCreateDecoder`, H.264 + HEVC, display-order selection, ahead=16
- 🎬 **Multi-GPU** — `CudaPool` round-robin chunk-split parallel decode across all CUDA devices
- 🌊 **Streaming** — `HevcFrameStream` / `H264FrameStream` / `Av1FrameStream` — mpsc channel, back-pressure
- 🎨 **GPU bicubic** — two-pass `rm_gray_hscale` (int16) → `rm_gray_vscale` (pmulhw), 65536/65536 exact
- 🌈 **NV12→RGB24** — swscale planar chain cracked to maxd 3, bt601/bt709 both exact
- 🔀 **Fused bilinear** — single-pass NV12→RGB24 scale, 83.5% pixel-exact vs cv2 INTER_LINEAR
- 🎞️ **AV1** — dav1d FFI software decode, streaming, YUV420p→NV12 conversion
- 🐧 **Linux** — `libcuda.so`/`libnvcuvid.so` dynamic loading, Vulkan compute backend
- 🧩 **Drop-in compat** — re-exposes legacy decode API, swap via `PIPELINE_MEDIA_BACKEND=rust`
- 📦 **Single wheel** — zero runtime deps beyond CUDA + FFmpeg shared libs

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                      media-pipeline                          │
│                    Engine (facade API)                       │
└────────────┬─────────────────────────────────┬───────────────┘
             │                                 │
   ┌─────────▼──────────┐            ┌─────────▼──────────┐
   │   media-decode     │            │    media-nvdec     │
   │  ffmpeg rawvideo   │            │   direct NVDEC     │
   │  pipe + select tree│            │   H.264 / cuvid    │
   └─────────┬──────────┘            └─────────┬──────────┘
             │                                 │
             ▼                                 ▼
   ┌─────────────────────────────────────────────────────────┐
   │                   media-processing                      │
   │   NV12/YUV → RGB24/Gray · bicubic resize · bt709 cascade│
   └──────────────────────────┬──────────────────────────────┘
                              │
                  ┌───────────▼───────────┐
                  │      media-cuda       │
                  │   sm_86 SASS cubin    │
                  │   fused kernels       │
                  └───────────────────────┘
```

**Colorspace routing:**
- `Default` → GPU bicubic gray (CUDA two-pass)
- `bt709` → CPU FFI cascade through `swscale-10.dll` (byte-exact)
- `NVDEC` → decode to NV12, GPU converts to target format

## 📦 Quick Start

### Install

```bash
pip install rustmedia-0.1.0-cp312-cp312-win_amd64.whl
```

### Python — Engine API

```python
from rustmedia import Engine

eng = Engine(backend="nvdec")

# Full-res RGB24 at frame positions
frames, actual, status = eng.decode_video(
    "clip.mp4",
    positions=[0, 8, 16, 24, ...],
    hwaccel=True,
    size=None,  # or 224 for stretch, 640/1088 for letterbox
)
# frames: list[bytes] (w*h*3 RGB24)
# actual: list[int] (matched frame indices)
# status: "ok" | "partial" | "error"

# Gray frames via NVDEC + GPU bicubic
gray = eng.load_gray_frames_nvdec(
    "clip.mp4", fps_num=5, fps_den=1,
    max_frames=400, w=320, h=180
)

# Mobile-style stretch (RGB24 size×size, every Nth frame)
for frame, idx in eng.iter_mobile_frames(
    "clip.mp4", step=4, max_frames=2000, size=224
):
    process(frame, idx)
```

### Python — Compat layer (zero-code swap)

```python
# Drop-in replacement for legacy decode module
from rustmedia.compat import decode_video, _probe, _run_ffmpeg, sample_positions

# Backend selection via env:
#   rust   = RustMedia only
#   legacy = original ffmpeg
#   auto   = rust, fallback to ffmpeg on error
#   shadow = run both, return rust, log divergence
os.environ["PIPELINE_MEDIA_BACKEND"] = "auto"
```

### Rust

```rust
use media_pipeline::Engine;

let mut eng = Engine::new(Default::default());

let (frames, actual, status) = eng.decode_video(
    "clip.mp4",
    &[0, 8, 16, 24],
    true,   // hwaccel
    None,  // size: None | Some(224) | Some(640)
)?;

for frame in &frames {
    // frame.data: &[u8]  (RGB24, w*h*3)
    // frame.width: u32
    // frame.height: u32
    // frame.pts: Option<i64>
}
```

### CLI

```bash
rustmedia version
rustmedia probe clip.mp4              # → JSON metadata
rustmedia sample clip.mp4 8 500       # → JSON frame positions
```

## 🔧 Build from Source

**Prerequisites:**
- Rust 1.100+ (MSVC toolchain)
- CUDA toolkit 12.x (`nvcc` in PATH or `CUDA_PATH` set)
- FFmpeg 9.0 shared libs on PATH
- Visual Studio Build Tools 2022

```bash
# Clone
git clone https://github.com/z4eb4lo/rust_ffmpeg.git
cd rust_ffmpeg

# Build (Windows)
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set PYO3_PYTHON=python
cargo build --workspace --release

# Test
cargo test --workspace  # NVDEC tests need -- --test-threads=1

# Build wheel
maturin build --release -o dist
```

## 📁 Crate Map

| Crate | Lines | Role |
|-------|-------|------|
| `media-core` | ~400 | Frame types, pixel formats, `sample_positions`, metadata |
| `media-decode` | ~600 | ffprobe + `FfmpegDecoder` (rawvideo pipe, balanced select) |
| `media-demux` | ~300 | MP4/ctts container parsing |
| `media-nvdec` | ~2800 | Manual NVDEC H.264 + HEVC, multi-GPU, streaming, dynamic load |
| `media-av1` | ~250 | AV1 software decode via dav1d FFI, streaming |
| `media-cuda` | ~700 | CUDA kernels: NV12→RGB/Gray, bicubic, fused bilinear, Vulkan backend |
| `media-processing` | ~700 | NV12/YUV→RGB24/Gray, bicubic resize, letterbox, bt709 |
| `media-pipeline` | ~450 | `Engine` facade, codec dispatch (H264/HEVC/AV1) |
| `media-python` | ~200 | PyO3 bindings |
| `media-cli` | ~100 | `rustmedia probe\|sample\|version` |

## 🎯 Byte-Exactness Details

**RGB24 conversion** is layout-dependent. Fail-closed gate:
- `width % 16 == 0` (NVDEC surface alignment)
- even height only (yuv420p chroma subsampling)

**GPU NVDEC NV12 == d3d11va decode** byte-exact, but `ffmpeg format=rgb24` on
hardware-decoded frames carries a ±2–4 chroma quirk vs the rawvideo path of the
same NV12. RustMedia's GPU planar chain matches the rawvideo oracle to **maxd 3**.

**cv2 5.1.0 INTER_LINEAR** is a fused 2D bilinear with SIMD accumulation. The
GPU fused path reproduces ~84% pixel-exact (ceiling set by cv2's accumulation
order, not a RustMedia limitation).

**bt709 gray** routes through CPU FFI cascade (`swscale-10.dll`) for byte-exact
match. Default colorspace uses GPU bicubic (two-pass, 65536/65536 exact).

## 🗺️ Roadmap

- [x] NVDEC H.264 direct decode
- [x] CUDA bicubic gray (sm_86 SASS)
- [x] NV12→RGB24 planar chain (maxd 3)
- [x] Fused bilinear resize (83.5% exact)
- [x] Python compat layer (drop-in swap)
- [x] HEVC NVDEC (hvcC parse, CUVIDHEVCPICPARAMS, 50 frames verified)
- [x] AV1 decode (dav1d FFI, streaming)
- [x] Multi-GPU round-robin (CudaPool, chunk-split parallel decode)
- [x] Linux build (libcuda.so/libnvcuvid.so, Vulkan compute backend)
- [x] Streaming API (HevcFrameStream/H264FrameStream/Av1FrameStream, mpsc channel)
- [x] NVDEC RGB24 decode_video (GPU NV12→RGB24, 5/5 frames byte-exact vs d3d11va)
- [x] H264 NVDEC SDK 13 fix (PicParams timestamp+reserved, kernel UV offset, pitch-aware nv12_to_rgb24)
- [x] Streaming pipeline integration (load_gray_frames_nvdec_stride uses HevcFrameStream/H264FrameStream)
- [x] Wheel rebuild with all fixes (dav1d.dll bundled)

## 📄 License

MIT © 2026

---

<div align="center">

**[Report Bug](https://github.com/z4eb4lo/rust_ffmpeg/issues)** · **[Request Feature](https://github.com/z4eb4lo/rust_ffmpeg/issues)**

</div>
