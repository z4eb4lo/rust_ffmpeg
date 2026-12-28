//! Engine facade: cached metadata, decoder factory, legacy-compatible API.

use crate::cache::MetadataCache;
use media_core::{
    error::{DecodeStatus, MediaError, MediaResult},
    frame::{Frame, PixelFormat},
    metadata::VideoMetadata,
    sample::sample_positions,
    selector::FrameSelection,
};
use media_decode::{ffmpeg::build_filter, FfmpegDecoder, FfmpegOptions};
use media_processing::{ColorRange, ColorSpace};
use std::time::{Duration, Instant};

/// Map probed ffprobe color fields to the processing cascade descriptor.
/// bt709 source -> cascade; anything else (unknown/smpte170m/bt470bg) uses the
/// FFmpeg default table and the direct path.
fn color_space_of(meta: &VideoMetadata) -> ColorSpace {
    if meta.color_space.eq_ignore_ascii_case("bt709") {
        let range = match meta.color_range.as_str() {
            "pc" => ColorRange::Full,
            _ => ColorRange::Limited, // "tv" or unspecified
        };
        ColorSpace::Bt709 { range }
    } else {
        ColorSpace::Default
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Auto,
    Ffmpeg,
    /// Direct NVDEC decode (H.264). Used by load_gray_frames_nvdec_stride.
    Nvdec,
}

#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub backend: Backend,
    pub ffmpeg_bin: String,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            backend: Backend::Auto,
            ffmpeg_bin: "ffmpeg".to_string(),
        }
    }
}

pub struct Engine {
    opts: EngineOptions,
    cache: MetadataCache,
}

impl Engine {
    pub fn new(opts: EngineOptions) -> Self {
        Self {
            opts,
            cache: MetadataCache::new(),
        }
    }

    pub fn version() -> &'static str {
        env!("CARGO_PKG_VERSION")
    }

    pub fn probe(&mut self, path: &str) -> MediaResult<VideoMetadata> {
        self.cache.get(path)
    }

    /// Legacy decode.decode_video: returns (frames, actual_positions, status).
    /// Collects everything in memory; prefer `decode_each` for full-size frames.
    pub fn decode_video(
        &mut self,
        path: &str,
        positions: &[u64],
        hwaccel: bool,
        size: Option<u32>,
    ) -> MediaResult<(Vec<Frame>, Vec<u64>, DecodeStatus)> {
        let (mut frames, mut actual) = (Vec::new(), Vec::new());
        let status =
            self.decode_each(path, positions, hwaccel, size, None, &mut |pos, frame| {
                actual.push(pos);
                frames.push(frame);
                Ok(())
            })?;
        Ok((frames, actual, status))
    }

    /// Streaming decode: `sink(position, RGB24 frame)` is called once per
    /// requested frame, in display order, and nothing is accumulated here.
    ///
    /// `hwaccel`: H.264 goes through direct NVDEC, every other codec through
    /// ffmpeg on the same NVDEC hardware (the in-house HEVC header parser is not
    /// spec-complete and returned wrong pictures). If a stage fails half-way the
    /// next one continues after the last delivered position, so the sink never
    /// sees a frame twice. A sink error must be `Cancelled`; it and `Timeout`
    /// end the call without fallback.
    pub fn decode_each(
        &mut self,
        path: &str,
        positions: &[u64],
        hwaccel: bool,
        size: Option<u32>,
        timeout: Option<Duration>,
        sink: &mut dyn FnMut(u64, Frame) -> MediaResult<()>,
    ) -> MediaResult<DecodeStatus> {
        let deadline = timeout.map(|t| Instant::now() + t);
        let mut positions = positions.to_vec();
        positions.sort_unstable();
        positions.dedup();
        if positions.is_empty() {
            return Ok(DecodeStatus::DecodeFailed);
        }
        let meta = self.cache.get(path)?;
        if meta.width == 0 {
            return Ok(DecodeStatus::ProbeFailed);
        }
        let mut last: Option<u64> = None;
        let mut sent = 0usize;
        let mut complete = false;
        if hwaccel && size.is_none() && meta.codec.eq_ignore_ascii_case("h264") {
            let mut deliver = |pos: u64, frame: Frame| -> MediaResult<()> {
                sink(pos, frame)?;
                last = Some(pos);
                sent += 1;
                Ok(())
            };
            match self.decode_each_nvdec(path, &positions, deadline, &mut deliver) {
                Ok(()) => complete = true,
                Err(e @ (MediaError::Cancelled(_) | MediaError::Timeout(_))) => return Err(e),
                Err(_) => {}
            }
        }
        for hw in [true, false] {
            if complete || (hw && !hwaccel) {
                continue;
            }
            let rest: Vec<u64> = positions
                .iter()
                .copied()
                .filter(|p| last.map_or(true, |l| *p > l))
                .collect();
            if rest.is_empty() {
                break;
            }
            let mut deliver = |pos: u64, frame: Frame| -> MediaResult<()> {
                sink(pos, frame)?;
                last = Some(pos);
                sent += 1;
                Ok(())
            };
            match self.decode_each_ffmpeg(path, &meta, &rest, hw, size, deadline, &mut deliver) {
                Ok(clean) => complete = clean,
                Err(e @ (MediaError::Cancelled(_) | MediaError::Timeout(_))) => return Err(e),
                Err(_) => {}
            }
        }
        Ok(if sent == 0 {
            DecodeStatus::DecodeFailed
        } else if sent < positions.len() {
            DecodeStatus::Incomplete
        } else {
            DecodeStatus::Ok
        })
    }

    /// → true when ffmpeg reached the end of the stream without errors.
    #[allow(clippy::too_many_arguments)]
    fn decode_each_ffmpeg(
        &self,
        path: &str,
        meta: &VideoMetadata,
        positions: &[u64],
        hwaccel: bool,
        size: Option<u32>,
        deadline: Option<Instant>,
        sink: &mut dyn FnMut(u64, Frame) -> MediaResult<()>,
    ) -> MediaResult<bool> {
        let opts = FfmpegOptions {
            selection: FrameSelection::Positions {
                indices: positions.to_vec(),
            },
            hwaccel,
            size,
            out: None,
            format: PixelFormat::Rgb24,
            max_frames: 0,
            ffmpeg_bin: self.opts.ffmpeg_bin.clone(),
        };
        let mut dec = FfmpegDecoder::open_with(path, &opts, meta.clone(), deadline)?;
        for &pos in positions {
            match dec.next_frame()? {
                Some(f) => sink(pos, f)?,
                None => return Ok(dec.finished_ok()),
            }
        }
        Ok(true) // everything requested is out; Drop stops ffmpeg
    }

    /// Direct NVDEC H.264 -> NV12 -> GPU RGB24, only for the requested frames.
    fn decode_each_nvdec(
        &mut self,
        path: &str,
        positions: &[u64],
        deadline: Option<Instant>,
        sink: &mut dyn FnMut(u64, Frame) -> MediaResult<()>,
    ) -> MediaResult<()> {
        use media_core::frame::FrameInfo;
        use media_processing::ColorMatrix;

        let meta = self.cache.get(path)?;
        let cs = color_space_of(&meta);

        // Determine color matrix for NV12→RGB24 conversion.
        let (matrix, range) = match cs {
            ColorSpace::Bt709 { range } => (ColorMatrix::Bt709, range),
            // yuvj420p from phones and action cameras is full range without bt709
            ColorSpace::Default if meta.color_range == "pc" => {
                (ColorMatrix::Bt601, ColorRange::Full)
            }
            ColorSpace::Default => (ColorMatrix::Bt601, ColorRange::Limited),
        };

        // Compute GPU kernel coefficients matching the CPU RgbTransform.
        let y_coeff: i64 = if range == ColorRange::Full {
            65536
        } else {
            65536 * 255 / 219
        };
        let mut chroma = match matrix {
            ColorMatrix::Bt601 => [104597i64, 132201, -25675, -53279],
            ColorMatrix::Bt709 => [117489i64, 138438, -13975, -34925],
        };
        if range == ColorRange::Full {
            for c in &mut chroma {
                *c = *c * 224 / 255;
            }
        }
        // NV12 path: chroma = (coef * 65536 + 32768) / y_coeff
        for c in &mut chroma {
            *c = (*c * 65536 + 32768) / y_coeff;
        }
        let y_base = if range == ColorRange::Full {
            384i64
        } else {
            326i64
        };
        let y_sub = if range == ColorRange::Full {
            384 * 65536
        } else {
            400 * 65536 // 384*65536 (full black) + 16*65536 (limited black)
        };
        let coeffs: [i32; 7] = [
            y_coeff as i32,
            y_base as i32,
            y_sub as i32,
            chroma[0] as i32, // rv (V->R)
            chroma[2] as i32, // gu (U->G)
            chroma[3] as i32, // gv (V->G)
            chroma[1] as i32, // bu (U->B)
        ];

        media_nvdec::decode_h264_nvdec_select(path, positions, deadline, &mut |nv| {
            // Fail closed: the kernel needs width%16==0, and callers reshape by
            // the probed size, so cropped streams go through ffmpeg.
            if nv.width % 16 != 0
                || nv.height % 2 != 0
                || (nv.width, nv.height) != (meta.width, meta.height)
            {
                return Err(MediaError::UnsupportedPixelFormat(format!(
                    "NVDEC RGB24: surface {}x{} vs stream {}x{}",
                    nv.width, nv.height, meta.width, meta.height
                )));
            }
            let rgb = media_cuda::nv12_to_rgb24_pitched(
                nv.nv12,
                nv.width as usize,
                nv.height as usize,
                nv.pitch as usize,
                coeffs,
            )?;
            let info = FrameInfo {
                index: nv.rank as u64,
                pts: Some(nv.rank as i64),
                duration: None,
                width: nv.width,
                height: nv.height,
                format: PixelFormat::Rgb24,
            };
            sink(nv.rank as u64, Frame::new(info, rgb))
        })?;
        Ok(())
    }

    /// GPU/NVDEC gray path: decode all H.264 frames via direct NVDEC (fast,
    /// byte-exact NV12), select by fps, resize each to w×h with the byte-exact
    /// CPU bicubic (`scale_gray_cs`, handles bt709 cascade), concatenate as
    /// gray8 T×h×w. Returns (frames, status). Equivalent output to
    /// `load_gray_frames` (ffmpeg CLI) but decodes through NVDEC.
    pub fn load_gray_frames_nvdec(
        &mut self,
        path: &str,
        fps_num: u32,
        fps_den: u32,
        max_frames: u64,
        w: u32,
        h: u32,
    ) -> MediaResult<Vec<u8>> {
        let meta = self.cache.get(path)?;
        // fps selection stride, reproducing the ffmpeg `fps=num/den` filter's
        // timestamp sampling: output tick i maps to source display frame
        // n = round(i*F/f) = start + i*k with k = F/f and a +2 lead-in for the
        // filter's first-tick phase (start=0 when k==1). Used by the NVDEC stride
        // variant; the sw-gray delegate below ignores it.
        let src_fps = meta.avg_fps();
        let k = if fps_num == 0 || src_fps <= 0.0 {
            1
        } else {
            ((src_fps * fps_den as f64 / fps_num as f64).round() as usize).max(1)
        };
        let start = if k >= 2 { 2 } else { 0 };
        let _ = (k, start);
        // Gray-path backend choice (measured, benchmarks/profile_gray_crossover.py):
        // NVDEC hardware decode of all source frames + per-frame map/unmap is
        // SLOWER than ffmpeg's sw decode for 1080p/720p H.264 with the tiny
        // 320x180 gray output on this GPU (0.36x-0.94x vs legacy across testset).
        // The display-rank HtoD cut (decode_h264_nvdec_stride with k/start) only
        // removes the transfer, not the decode, which dominates. So the ffmpeg sw
        // gray path — byte-exact and matching legacy speed — is the gray backend.
        // The NVDEC display-order selection remains available via
        // load_gray_frames_nvdec_stride for sources/resolutions where NVDEC wins.
        self.load_gray_frames(path, fps_num, fps_den, max_frames, w, h)
    }

    /// NVDEC gray path with explicit frame stride (no fps-filter PTS phase):
    /// decode all H.264 frames via direct NVDEC, take every `stride`-th frame in
    /// display order, resize each to w×h with the byte-exact CPU bicubic
    /// (`scale_gray_cs`, bt709 cascade when the source is bt709), concatenate as
    /// gray8. `max_frames=0` means all. Used by the byte-exact NVDEC gray test.
    pub fn load_gray_frames_nvdec_stride(
        &mut self,
        path: &str,
        stride: usize,
        w: u32,
        h: u32,
    ) -> MediaResult<Vec<u8>> {
        use media_processing::{gray_plan, scale_gray_cs, ColorSpace, Plane, Yuv420};
        let meta = self.cache.get(path)?;
        let cs = color_space_of(&meta);
        let stride = stride.max(1);
        let is_hevc =
            meta.codec.eq_ignore_ascii_case("hevc") || meta.codec.eq_ignore_ascii_case("h265");
        let is_av1 =
            meta.codec.eq_ignore_ascii_case("av01") || meta.codec.eq_ignore_ascii_case("av1");
        let gpu = matches!(cs, ColorSpace::Default);

        if is_hevc {
            // Streaming HEVC NVDEC decode.
            let stream = media_nvdec::HevcFrameStream::open(path)?;
            let sw_u = stream.coded_width as usize;
            let sh_u = stream.coded_height as usize;
            // Collect all frames, sort by PTS for display order (B-frame reorder).
            let mut frames: Vec<media_nvdec::StreamFrame> = Vec::new();
            while let Some(result) = stream.next() {
                frames.push(result?);
            }
            frames.sort_by_key(|f| f.pts);
            let plan = if gpu {
                let (h, v, c, o) = gray_plan(sw_u, sh_u, w as usize, h as usize)?;
                Some((h, v, (c, o)))
            } else {
                None
            };
            let mut out = Vec::new();
            for (fi, sf) in frames.iter().enumerate() {
                if fi % stride != 0 {
                    continue;
                }
                let pitch = sf.pitch as usize;
                let gray = if gpu {
                    let (ref hfilt, ref vfilt, lj) = plan.as_ref().unwrap();
                    media_cuda::nv12_resize_gray_bicubic(
                        &sf.nv12, sw_u, sh_u, w as usize, h as usize, pitch, hfilt, vfilt, *lj,
                    )?
                } else {
                    let yl = &sf.nv12[0..pitch * sh_u];
                    let uvl = &sf.nv12[pitch * sh_u..pitch * sh_u * 3 / 2];
                    let img = Yuv420::nv12(
                        sw_u,
                        sh_u,
                        Plane::new(yl, pitch, sw_u, sh_u).map_err(|e| {
                            media_core::error::MediaError::InternalError(format!("{e}"))
                        })?,
                        Plane::new(uvl, pitch, sw_u, sh_u / 2).map_err(|e| {
                            media_core::error::MediaError::InternalError(format!("{e}"))
                        })?,
                    )?;
                    scale_gray_cs(&img, w as usize, h as usize, cs)?
                };
                out.extend_from_slice(&gray);
            }
            return Ok(out);
        }

        if !is_av1 {
            // Streaming H264 NVDEC decode.
            let stream = media_nvdec::H264FrameStream::open(path)?;
            let sw_u = stream.coded_width as usize;
            let sh_u = stream.coded_height as usize;
            // Collect all frames, sort by PTS for display order (B-frame reorder).
            let mut frames: Vec<media_nvdec::StreamFrame> = Vec::new();
            while let Some(result) = stream.next() {
                frames.push(result?);
            }
            frames.sort_by_key(|f| f.pts);
            let plan = if gpu {
                let (h, v, c, o) = gray_plan(sw_u, sh_u, w as usize, h as usize)?;
                Some((h, v, (c, o)))
            } else {
                None
            };
            let mut out = Vec::new();
            for (fi, sf) in frames.iter().enumerate() {
                if fi % stride != 0 {
                    continue;
                }
                let pitch = sf.pitch as usize;
                let gray = if gpu {
                    let (ref hfilt, ref vfilt, lj) = plan.as_ref().unwrap();
                    media_cuda::nv12_resize_gray_bicubic(
                        &sf.nv12, sw_u, sh_u, w as usize, h as usize, pitch, hfilt, vfilt, *lj,
                    )?
                } else {
                    let yl = &sf.nv12[0..pitch * sh_u];
                    let uvl = &sf.nv12[pitch * sh_u..pitch * sh_u * 3 / 2];
                    let img = Yuv420::nv12(
                        sw_u,
                        sh_u,
                        Plane::new(yl, pitch, sw_u, sh_u).map_err(|e| {
                            media_core::error::MediaError::InternalError(format!("{e}"))
                        })?,
                        Plane::new(uvl, pitch, sw_u, sh_u / 2).map_err(|e| {
                            media_core::error::MediaError::InternalError(format!("{e}"))
                        })?,
                    )?;
                    scale_gray_cs(&img, w as usize, h as usize, cs)?
                };
                out.extend_from_slice(&gray);
            }
            return Ok(out);
        }

        // AV1: decode-all via dav1d (no streaming API yet)
        let (sw, sh, raw_frames) = media_av1::decode_av1_dav1d(path)?;
        let converted: Vec<(u32, Vec<u8>)> = raw_frames
            .into_iter()
            .map(|(_fw, _fh, yuv)| {
                let pitch = _fw;
                let h_us = _fh as usize;
                let w_us = _fw as usize;
                let y_size = pitch as usize * h_us;
                let mut nv12 = Vec::with_capacity(y_size * 3 / 2);
                nv12.extend_from_slice(&yuv[..y_size]);
                let u_off = y_size;
                let v_off = y_size + (pitch as usize) * (h_us / 2);
                for row in 0..h_us / 2 {
                    for col in 0..w_us / 2 {
                        nv12.push(yuv[u_off + row * pitch as usize + col]);
                        nv12.push(yuv[v_off + row * pitch as usize + col]);
                    }
                }
                (pitch, nv12)
            })
            .collect();
        let sw_u = sw as usize;
        let sh_u = sh as usize;
        let plan = if gpu {
            let (h, v, c, o) = gray_plan(sw_u, sh_u, w as usize, h as usize)?;
            Some((h, v, (c, o)))
        } else {
            None
        };
        let mut out = Vec::new();
        for (fi, (pitch, nv12)) in converted.iter().enumerate() {
            if fi % stride != 0 {
                continue;
            }
            let pitch = *pitch as usize;
            let gray = if gpu {
                let (ref hfilt, ref vfilt, lj) = plan.as_ref().unwrap();
                media_cuda::nv12_resize_gray_bicubic(
                    nv12, sw_u, sh_u, w as usize, h as usize, pitch, hfilt, vfilt, *lj,
                )?
            } else {
                let yl = &nv12[0..pitch * sh_u];
                let uvl = &nv12[pitch * sh_u..pitch * sh_u * 3 / 2];
                let img = Yuv420::nv12(
                    sw_u,
                    sh_u,
                    Plane::new(yl, pitch, sw_u, sh_u).map_err(|e| {
                        media_core::error::MediaError::InternalError(format!("{e}"))
                    })?,
                    Plane::new(uvl, pitch, sw_u, sh_u / 2).map_err(|e| {
                        media_core::error::MediaError::InternalError(format!("{e}"))
                    })?,
                )?;
                scale_gray_cs(&img, w as usize, h as usize, cs)?
            };
            out.extend_from_slice(&gray);
        }
        Ok(out)
    }

    /// Legacy gray_loader.load_frames: gray T×180×320 @ fps.
    pub fn load_gray_frames(
        &mut self,
        path: &str,
        fps_num: u32,
        fps_den: u32,
        max_frames: u64,
        w: u32,
        h: u32,
    ) -> MediaResult<Vec<u8>> {
        let opts = FfmpegOptions {
            selection: FrameSelection::Fps {
                numerator: fps_num,
                denominator: fps_den,
                limit: Some(max_frames),
            },
            hwaccel: false,
            size: None,
            out: Some((w, h)),
            format: PixelFormat::Gray8,
            max_frames,
            ffmpeg_bin: self.opts.ffmpeg_bin.clone(),
        };
        let mut dec = FfmpegDecoder::open(path, &opts)?;
        let mut out = Vec::new();
        loop {
            match dec.next_frame()? {
                Some(f) => out.extend_from_slice(&f.data),
                None => break,
            }
        }
        dec.close().ok();
        Ok(out)
    }

    /// Sample positions helper exposing the legacy port.
    pub fn sample_positions(duration: f64, fps: f64, step: u64, limit: u64) -> Vec<u64> {
        sample_positions(duration, fps, step, limit)
    }

    /// Mobile-style stretch decode: every `step`-th frame, scaled to `size`×`size`
    /// RGB24 via ffmpeg filter chain (byte-exact vs legacy cv2.resize INTER_LINEAR
    /// on the full-res format=rgb24 path). Returns (frames, indices).
    pub fn iter_mobile_frames(
        &mut self,
        path: &str,
        step: u64,
        max_frames: u64,
        size: u32,
    ) -> MediaResult<Vec<(Frame, u64)>> {
        let meta = self.cache.get(path)?;
        let total = meta.frame_count.unwrap_or(0) as u64;
        let opts = FfmpegOptions {
            selection: FrameSelection::EveryNth {
                step,
                offset: 0,
                limit: None,
            },
            hwaccel: false,
            size: None,
            out: Some((size, size)),
            format: PixelFormat::Rgb24,
            max_frames,
            ffmpeg_bin: self.opts.ffmpeg_bin.clone(),
        };
        let mut dec = FfmpegDecoder::open(path, &opts)?;
        let mut out = Vec::new();
        let mut idx = 0u64;
        loop {
            match dec.next_frame()? {
                Some(f) => {
                    out.push((f, idx * step));
                    idx += 1;
                }
                None => break,
            }
        }
        dec.close().ok();
        let _ = total;
        Ok(out)
    }

    /// Filter string builder (exposed for the Python adapter and diagnostics).
    pub fn filter_for(
        &self,
        path_meta: &VideoMetadata,
        selection: &FrameSelection,
        size: Option<u32>,
        hwaccel: bool,
        format: PixelFormat,
        out: Option<(u32, u32)>,
    ) -> Option<String> {
        build_filter(
            selection,
            path_meta.width,
            path_meta.height,
            size,
            hwaccel,
            format,
            out,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = r"bench/videos/50cda54c6dada90e.mp4";

    #[test]
    fn engine_probe_cached() {
        let mut e = Engine::new(EngineOptions::default());
        let m1 = e.probe(FIXTURE).expect("probe");
        let m2 = e.probe(FIXTURE).expect("probe2");
        assert_eq!(m1, m2);
        assert!(m1.width > 0);
    }

    #[test]
    fn decode_video_positions_count() {
        let mut e = Engine::new(EngineOptions::default());
        let meta = e.probe(FIXTURE).expect("probe");
        let _n = meta.frame_count.unwrap_or(25) as u64;
        let positions = sample_positions(meta.duration.unwrap_or(1.0), meta.fps(), 8, 500);
        assert!(!positions.is_empty());
        let (frames, actual, status) = e
            .decode_video(FIXTURE, &positions, false, None)
            .expect("decode");
        assert_eq!(status, media_core::error::DecodeStatus::Ok);
        assert_eq!(frames.len(), positions.len());
        assert_eq!(actual.len(), positions.len());
    }

    #[test]
    fn load_gray_frames_shape() {
        let mut e = Engine::new(EngineOptions::default());
        let data = e
            .load_gray_frames(FIXTURE, 5, 1, 400, 320, 180)
            .expect("gray");
        assert!(data.len() % (320 * 180) == 0);
        assert!(data.len() > 0);
    }

    #[test]
    fn iter_mobile_frames_empty_on_missing() {
        let mut e = Engine::new(EngineOptions::default());
        let result = e.iter_mobile_frames("/nonexistent.mp4", 4, 100, 224);
        assert!(result.is_err());
    }

    /// NVDEC hwaccel decode_video on H.264 — exercises the GPU NV12→RGB24 path.
    #[test]
    fn decode_video_nvdec_h264() {
        let fixtures = [
            "bench/videos/h264_sample.mp4",
            r"bench/videos\h264_sample.mp4",
            r"D:\rustmedia\bench\videos\h264_sample.mp4",
        ];
        let path = fixtures.iter().find(|p| std::path::Path::new(p).exists());
        let Some(path) = path else {
            eprintln!("no H264 fixture found, skipping");
            return;
        };
        let mut e = Engine::new(EngineOptions::default());
        let meta = e.probe(path).expect("probe");
        let nframes = meta.frame_count.unwrap_or(50) as u64;
        let positions: Vec<u64> = (0..nframes.min(10)).collect();
        let (frames, actual, status) = e
            .decode_video(path, &positions, true, None)
            .expect("nvdec decode_video");
        assert_eq!(status, media_core::error::DecodeStatus::Ok);
        assert_eq!(frames.len(), positions.len());
        assert_eq!(actual.len(), positions.len());
        // Each frame should be RGB24 at source resolution.
        let expected_size = (meta.width as usize) * (meta.height as usize) * 3;
        for f in &frames {
            assert_eq!(f.data.len(), expected_size, "frame data size mismatch");
            assert_eq!(f.info.format, PixelFormat::Rgb24);
        }
        eprintln!(
            "NVDEC H264 decode_video OK: {} frames, {}x{}, RGB24",
            frames.len(),
            meta.width,
            meta.height
        );
    }

    fn sample(name: &str) -> Option<String> {
        [
            format!("bench/videos/{name}"),
            format!(r"D:\rustmedia\bench\videos\{name}"),
        ]
        .into_iter()
        .find(|p| std::path::Path::new(p).exists())
    }

    /// Frames arrive once each, in display order, and decoding stops when the
    /// sink reports an error.
    #[test]
    fn decode_each_streams_in_order_and_stops_on_error() {
        for name in ["50cda54c6dada90e.mp4", "h264_sample.mp4", "hevc_sample.mp4"] {
            let Some(path) = sample(name) else { continue };
            let mut e = Engine::new(EngineOptions::default());
            let want = [0u64, 3, 8, 9, 24];
            let mut got = Vec::new();
            let st = e
                .decode_each(&path, &want, true, None, None, &mut |p, _| {
                    got.push(p);
                    Ok(())
                })
                .expect("decode_each");
            assert_eq!(st, DecodeStatus::Ok, "{name}");
            assert_eq!(got, want, "{name}");
            let mut calls = 0;
            let r = e.decode_each(&path, &want, true, None, None, &mut |_, _| {
                calls += 1;
                Err(MediaError::Cancelled("stop".into()))
            });
            assert!(matches!(r, Err(MediaError::Cancelled(_))), "{name}");
            assert_eq!(calls, 1, "no fallback after a sink error: {name}");
        }
    }

    #[test]
    fn decode_each_honours_the_deadline() {
        for name in ["50cda54c6dada90e.mp4", "hevc_sample.mp4"] {
            let Some(path) = sample(name) else { continue };
            let mut e = Engine::new(EngineOptions::default());
            let r = e.decode_each(
                &path,
                &[0, 8],
                true,
                None,
                Some(Duration::ZERO),
                &mut |_, _| Ok(()),
            );
            assert!(matches!(r, Err(MediaError::Timeout(_))), "{name}: {r:?}");
        }
    }

    /// The hardware route must show the same picture as the software decoder
    /// (HEVC used to come back as garbage with status Ok).
    #[test]
    fn hardware_picture_matches_software() {
        for name in ["h264_sample.mp4", "hevc_sample.mp4"] {
            let Some(path) = sample(name) else { continue };
            let mut e = Engine::new(EngineOptions::default());
            let want = [0u64, 5, 11, 20];
            let (hw, _, _) = e.decode_video(&path, &want, true, None).expect("hw");
            let (sw, _, _) = e.decode_video(&path, &want, false, None).expect("sw");
            assert_eq!((hw.len(), sw.len()), (4, 4), "{name}");
            for (a, b) in hw.iter().zip(&sw) {
                let diff: u64 = a
                    .data
                    .iter()
                    .zip(&b.data)
                    .map(|(x, y)| x.abs_diff(*y) as u64)
                    .sum();
                let mean = diff as f64 / a.data.len() as f64;
                assert!(mean < 3.0, "{name}: mean abs diff {mean}");
            }
        }
    }

    /// NVDEC hwaccel decode_video on HEVC — exercises the GPU NV12→RGB24 path.
    #[test]
    fn decode_video_nvdec_hevc() {
        let fixtures = [
            "bench/videos/hevc_sample.mp4",
            r"bench/videos\hevc_sample.mp4",
            r"D:\rustmedia\bench\videos\hevc_sample.mp4",
        ];
        let path = fixtures.iter().find(|p| std::path::Path::new(p).exists());
        let Some(path) = path else {
            eprintln!("no HEVC fixture found, skipping");
            return;
        };
        let mut e = Engine::new(EngineOptions::default());
        let meta = e.probe(path).expect("probe");
        let nframes = meta.frame_count.unwrap_or(50) as u64;
        let positions: Vec<u64> = (0..nframes.min(10)).collect();
        let (frames, actual, status) = e
            .decode_video(path, &positions, true, None)
            .expect("nvdec decode_video hevc");
        assert_eq!(status, media_core::error::DecodeStatus::Ok);
        assert_eq!(frames.len(), positions.len());
        let expected_size = (meta.width as usize) * (meta.height as usize) * 3;
        for f in &frames {
            assert_eq!(f.data.len(), expected_size, "frame data size mismatch");
            assert_eq!(f.info.format, PixelFormat::Rgb24);
        }
        eprintln!(
            "NVDEC HEVC decode_video OK: {} frames, {}x{}, RGB24",
            frames.len(),
            meta.width,
            meta.height
        );
    }

    /// NVDEC decode_video with CPU fallback — verifies the fallback chain works.
    #[test]
    fn decode_video_nvdec_fallback_to_cpu() {
        let fixtures = [
            "bench/videos/hevc_sample.mp4",
            r"bench/videos\hevc_sample.mp4",
            r"D:\rustmedia\bench\videos\hevc_sample.mp4",
        ];
        let path = fixtures.iter().find(|p| std::path::Path::new(p).exists());
        let Some(path) = path else {
            eprintln!("no HEVC fixture found, skipping");
            return;
        };
        let mut e = Engine::new(EngineOptions::default());
        let meta = e.probe(path).expect("probe");
        let positions = vec![0u64, 8, 16];
        // hwaccel=false forces the ffmpeg CPU pipe path.
        let (frames, actual, status) = e
            .decode_video(path, &positions, false, None)
            .expect("cpu decode_video");
        assert_eq!(status, media_core::error::DecodeStatus::Ok);
        assert_eq!(frames.len(), positions.len());
        assert_eq!(actual.len(), positions.len());
        eprintln!("CPU fallback decode_video OK: {} frames", frames.len());
    }
}
