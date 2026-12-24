/// Pixel layouts used by the pipeline pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PixelFormat {
    Nv12,
    Yuv420p,
    P010,
    Rgb24,
    Bgr24,
    Gray8,
}

impl PixelFormat {
    pub fn from_ffmpeg_name(name: &str) -> Option<Self> {
        match name {
            "nv12" => Some(Self::Nv12),
            "yuv420p" | "yuvj420p" => Some(Self::Yuv420p),
            "p010le" | "p010" => Some(Self::P010),
            "rgb24" => Some(Self::Rgb24),
            "bgr24" => Some(Self::Bgr24),
            "gray" | "gray8" => Some(Self::Gray8),
            _ => None,
        }
    }

    /// Bytes per pixel (chroma planes included in their own layout math).
    pub fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::Nv12 | Self::Yuv420p => 2, // 1 luma + 1/4 chroma * 2 planes... exact size computed per-plane
            Self::P010 => 4,
            Self::Rgb24 | Self::Bgr24 => 3,
            Self::Gray8 => 1,
        }
    }

    pub fn frame_size(self, width: u32, height: u32) -> usize {
        match self {
            Self::Nv12 => (width * height * 3 / 2) as usize,
            Self::Yuv420p => (width as usize)
                .checked_mul(height as usize)
                .map(|v| v + v / 2)
                .unwrap_or(0),
            Self::P010 => (width as usize * height as usize) * 4,
            Self::Rgb24 | Self::Bgr24 => (width as usize * height as usize) * 3,
            Self::Gray8 => width as usize * height as usize,
        }
    }
}

/// A decoded frame without payload ownership here; buffers live in the pool.
#[derive(Debug, Clone)]
pub struct FrameInfo {
    pub index: u64,
    pub pts: Option<i64>,
    pub duration: Option<i64>,
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
}

/// Owned frame payload plus metadata.
#[derive(Debug, Clone)]
pub struct Frame {
    pub info: FrameInfo,
    pub data: Vec<u8>,
}

impl Frame {
    pub fn new(info: FrameInfo, data: Vec<u8>) -> Self {
        Self { info, data }
    }
}
