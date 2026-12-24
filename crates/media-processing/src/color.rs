use crate::Yuv420;
use media_core::error::{MediaError, MediaResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorRange {
    Limited,
    Full,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMatrix {
    Bt601,
    Bt709,
}

/// Source color-space descriptor for the resize cascade decision. FFmpeg 9.0
/// cascades yuv420p -> BGR24 -> gray when the source inverse-table differs from
/// the default (BT.601) table; a BT.709 source with limited range is the only
/// real-world case that triggers it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorSpace {
    /// Unknown / unspecified: treated as BT.601 limited (the FFmpeg default),
    /// which uses the direct gray path.
    #[default]
    Default,
    /// BT.709 matrix. `range`: false = limited (tv), true = full (pc).
    Bt709 { range: ColorRange },
}

impl ColorSpace {
    /// True when the source table differs from the FFmpeg default table, which
    /// is exactly when utils.c routes through the BGR24 cascade.
    pub fn needs_cascade(self) -> bool {
        matches!(self, ColorSpace::Bt709 { .. })
    }
}

/// Packed RGB24 with the legacy CPU conversion rounding. The reference
/// FFmpeg's NV12 and planar conversion paths quantize at different stages;
/// keeping their arithmetic separate is necessary for byte compatibility.
/// Currently supports widths divisible by 16 and even heights. Other sizes
/// require the generic chroma-resampling path and fail closed for fallback.
pub fn rgb24(image: &Yuv420<'_>, matrix: ColorMatrix, range: ColorRange) -> MediaResult<Vec<u8>> {
    if image.width() % 16 != 0 || image.height() % 2 != 0 {
        return Err(MediaError::UnsupportedPixelFormat(
            "legacy RGB conversion requires width divisible by 16 and even height".into()));
    }
    let size = image.width().checked_mul(image.height()).and_then(|n| n.checked_mul(3))
        .ok_or_else(|| MediaError::InvalidMetadata("RGB dimensions overflow".into()))?;
    let mut output = Vec::new();
    output.try_reserve_exact(size)
        .map_err(|_| MediaError::CpuOutOfMemory { requested: size as u64 })?;
    let transform = RgbTransform::new(matrix, range, image.is_nv12());
    for row in 0..image.height() {
        for col in 0..image.width() {
            let (y, u, v) = image.sample(col, row).expect("validated YUV geometry");
            output.extend_from_slice(&transform.convert(y, u, v));
        }
    }
    Ok(output)
}

struct RgbTransform {
    y_coeff: i64,
    chroma: [i64; 4], // V->R, U->B, U->G, V->G
    full: bool,
    nv12: bool,
}

impl RgbTransform {
    fn new(matrix: ColorMatrix, range: ColorRange, nv12: bool) -> Self {
        // 16-bit fixed point, nominal chroma excursion 224. Matrix constants
        // follow BT.601 / BT.709; green contributions carry negative signs.
        let mut chroma = match matrix {
            ColorMatrix::Bt601 => [104597i64, 132201, -25675, -53279],
            ColorMatrix::Bt709 => [117489i64, 138438, -13975, -34925],
        };
        let full = range == ColorRange::Full;
        let mut y_coeff = if full { 65536 } else { 65536 * 255 / 219 };
        if full {
            for coefficient in &mut chroma { *coefficient = *coefficient * 224 / 255; }
        }
        for coefficient in &mut chroma {
            *coefficient = if nv12 {
                (*coefficient * 65536 + 32768) / y_coeff
            } else {
                (*coefficient + 4) >> 3
            };
        }
        if !nv12 { y_coeff = (y_coeff + 4) >> 3; }
        Self { y_coeff, chroma, full, nv12 }
    }

    fn convert(&self, y: u8, u: u8, v: u8) -> [u8; 3] {
        let [rv, bu, gu, gv] = self.chroma;
        let (y, u, v) = (i64::from(y), i64::from(u), i64::from(v));
        let channels = if self.nv12 {
            // Legacy NV12 conversion rounds the chroma-to-luma offsets first,
            // then performs the shared luma-table quantization.
            let term = |coefficient: i64, value: i64| {
                -(coefficient >> 9) + ((value * coefficient) >> 16)
            };
            let base = y + if self.full { 384 } else { 326 };
            let offsets = [term(rv, v), term(gu, u) + term(gv, v), term(bu, u)];
            offsets.map(|offset| ((base + offset) * self.y_coeff - 384 * 65536
                - if self.full { 0 } else { 16 * 65536 } + 32768) >> 16)
        } else {
            let y = ((y * 8 - if self.full { 0 } else { 128 }) * self.y_coeff) >> 16;
            let (u, v) = ((u - 128) * 8, (v - 128) * 8);
            [y + ((v * rv) >> 16),
                y + ((u * gu) >> 16) + ((v * gv) >> 16),
                y + ((u * bu) >> 16)]
        };
        channels.map(|c| c.clamp(0, 255) as u8)
    }
}

/// Convert luma to packed full-range Gray8, without resizing.
/// Matrix coefficients do not affect gray; the declared input range does.
pub fn gray8(image: &Yuv420<'_>, range: ColorRange) -> MediaResult<Vec<u8>> {
    let size = image.width().checked_mul(image.height())
        .ok_or_else(|| MediaError::InvalidMetadata("gray dimensions overflow".into()))?;
    let mut output = Vec::new();
    output.try_reserve_exact(size)
        .map_err(|_| MediaError::CpuOutOfMemory { requested: size as u64 })?;
    let luma = image.luma();
    for row in 0..image.height() {
        let bytes = luma.row(row).expect("validated luma geometry");
        match range {
            ColorRange::Full => output.extend_from_slice(bytes),
            ColorRange::Limited => output.extend(bytes.iter().map(|&y| {
                (((i32::from(y) - 16) * 255 + 109) / 219).clamp(0, 255) as u8
            })),
        }
    }
    Ok(output)
}
