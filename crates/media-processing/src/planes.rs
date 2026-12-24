use media_core::error::{MediaError, MediaResult};

/// A borrowed plane. Width is the number of active bytes per row, not pixels.
/// The last row need not include trailing stride padding.
#[derive(Debug, Clone, Copy)]
pub struct Plane<'a> {
    data: &'a [u8],
    stride: usize,
    width: usize,
    height: usize,
}

impl<'a> Plane<'a> {
    pub fn new(data: &'a [u8], stride: usize, width: usize, height: usize) -> MediaResult<Self> {
        if width == 0 || height == 0 || stride < width {
            return Err(invalid_geometry());
        }
        let required = (height - 1).checked_mul(stride)
            .and_then(|offset| offset.checked_add(width)).ok_or_else(invalid_geometry)?;
        if data.len() < required {
            return Err(MediaError::IncompleteFrame { expected: required, got: data.len() });
        }
        Ok(Self { data, stride, width, height })
    }

    pub fn width(&self) -> usize { self.width }
    pub fn height(&self) -> usize { self.height }
    pub fn stride(&self) -> usize { self.stride }

    pub fn row(&self, index: usize) -> Option<&'a [u8]> {
        if index >= self.height {
            return None;
        }
        // The constructor checked the maximum offset and the last active byte.
        let start = index * self.stride;
        Some(&self.data[start..start + self.width])
    }
}

#[derive(Debug, Clone, Copy)]
pub enum ChromaView<'a> {
    Planar { u: Plane<'a>, v: Plane<'a> },
    Nv12 { uv: Plane<'a> },
}

/// Validated 8-bit 4:2:0 views. Chroma dimensions use ceiling division,
/// including for odd luma dimensions. No buffer ownership or copies.
#[derive(Debug, Clone, Copy)]
pub struct Yuv420<'a> {
    width: usize,
    height: usize,
    y: Plane<'a>,
    chroma: ChromaView<'a>,
}

impl<'a> Yuv420<'a> {
    pub fn nv12(width: usize, height: usize, y: Plane<'a>, uv: Plane<'a>) -> MediaResult<Self> {
        let (cw, ch) = chroma_geometry(width, height)?;
        let uv_width = cw.checked_mul(2).ok_or_else(invalid_geometry)?;
        if !matches_geometry(y, width, height) || !matches_geometry(uv, uv_width, ch) {
            return Err(invalid_geometry());
        }
        Ok(Self { width, height, y, chroma: ChromaView::Nv12 { uv } })
    }

    pub fn planar(width: usize, height: usize, y: Plane<'a>, u: Plane<'a>, v: Plane<'a>)
        -> MediaResult<Self>
    {
        let (cw, ch) = chroma_geometry(width, height)?;
        if !matches_geometry(y, width, height)
            || !matches_geometry(u, cw, ch) || !matches_geometry(v, cw, ch)
        {
            return Err(invalid_geometry());
        }
        Ok(Self { width, height, y, chroma: ChromaView::Planar { u, v } })
    }

    pub fn width(&self) -> usize { self.width }
    pub fn height(&self) -> usize { self.height }
    pub fn luma(&self) -> Plane<'a> { self.y }
    pub fn chroma(&self) -> ChromaView<'a> { self.chroma }
    pub(crate) fn is_nv12(&self) -> bool { matches!(self.chroma, ChromaView::Nv12 { .. }) }

    /// Return the co-sited 4:2:0 sample without padding bytes.
    /// Chroma resampling for RGB conversion is a separate processing operation.
    pub fn sample(&self, x: usize, y: usize) -> Option<(u8, u8, u8)> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let luma = self.y.row(y)?[x];
        let cx = x / 2;
        let cy = y / 2;
        let (u, v) = match self.chroma {
            ChromaView::Planar { u, v } => (u.row(cy)?[cx], v.row(cy)?[cx]),
            ChromaView::Nv12 { uv } => {
                let row = uv.row(cy)?;
                (row[cx * 2], row[cx * 2 + 1])
            }
        };
        Some((luma, u, v))
    }
}

fn matches_geometry(plane: Plane<'_>, width: usize, height: usize) -> bool {
    plane.width == width && plane.height == height
}

fn chroma_geometry(width: usize, height: usize) -> MediaResult<(usize, usize)> {
    if width == 0 || height == 0 {
        return Err(invalid_geometry());
    }
    Ok((width.checked_add(1).ok_or_else(invalid_geometry)? / 2,
        height.checked_add(1).ok_or_else(invalid_geometry)? / 2))
}

fn invalid_geometry() -> MediaError {
    MediaError::InvalidMetadata("invalid plane dimensions or stride".into())
}
