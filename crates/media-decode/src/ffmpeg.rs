//! FfmpegDecoder: spawns ffmpeg, reads rawvideo frames from stdout pipe.

use media_core::{
    error::{MediaError, MediaResult},
    frame::{Frame, FrameInfo, PixelFormat},
    metadata::VideoMetadata,
    selector::FrameSelection,
};
use std::io::Read;
use std::process::{Child, Command, Stdio};

/// Builds the legacy `select=eq/between` expression tree from sorted unique
/// positions (port of decode._expr_from_runs / _select_expr).
pub fn select_expr(positions: &[u64]) -> String {
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for &n in positions {
        if let Some(last) = runs.last_mut() {
            if last.1 + 1 == n {
                last.1 = n;
                continue;
            }
        }
        runs.push((n, n));
    }
    expr_from_runs(&runs)
}

fn expr_from_runs(runs: &[(u64, u64)]) -> String {
    if runs.is_empty() {
        return "0".to_string();
    }
    if runs.len() == 1 {
        let (a, b) = runs[0];
        return if a == b {
            format!("eq(n,{a})")
        } else {
            format!("between(n,{a},{b})")
        };
    }
    let mid = runs.len() / 2;
    let (a, b) = runs[mid];
    let left = expr_from_runs(&runs[..mid]);
    if a == b {
        let right = expr_from_runs(&runs[mid + 1..]);
        format!("between(n,{a},{a})+({left})+({right})")
    } else {
        let right = expr_from_runs(&runs[mid..]);
        format!("between(n,{a},{b})+({left})+({right})")
    }
}

/// Filter graph for a selection + output geometry. Mirrors legacy commands.
/// `out`: explicit (w, h) after scale; None = scale to source w/h.
pub fn build_filter(
    sel: &FrameSelection,
    w: u32,
    h: u32,
    size: Option<u32>,
    hwaccel: bool,
    format: PixelFormat,
    out: Option<(u32, u32)>,
) -> Option<String> {
    let (ow, oh) = out.unwrap_or((w, h));
    let fmt = match format {
        PixelFormat::Rgb24 => "rgb24",
        PixelFormat::Gray8 => "gray",
        other => {
            let _ = other;
            return None;
        }
    };
    let select_part = match sel {
        FrameSelection::All => None,
        FrameSelection::EveryNth { step, offset: 0, .. } => {
            Some(format!(r"select=not(mod(n\,{step}))"))
        }
        FrameSelection::EveryNth { step, offset, .. } => Some(format!(
            r"select=gte(mod(n\-{offset}\,{step})\,0)"
        )),
        FrameSelection::Positions { indices } => {
            let uniq: Vec<u64> = {
                let mut v = indices.clone();
                v.sort_unstable();
                v.dedup();
                v
            };
            Some(format!("select={}", select_expr(&uniq).replace(',', r"\,")))
        }
        FrameSelection::Fps { numerator, denominator, .. } => {
            Some(format!("fps={numerator}/{denominator}"))
        }
        FrameSelection::Range { start, end, .. } => {
            Some(format!(r"select=between(n\,{start}\,{end})"))
        }
    };
    let scale_part = if hwaccel {
        match size {
            Some(s) => format!(
                "scale_cuda={s}:{s}:force_original_aspect_ratio=decrease,\
pad_cuda={s}:{s}:(ow-iw)/2:(oh-ih)/2:color=0x00000000,\
hwdownload,format=nv12,format={fmt}"
            ),
            None => format!(
                "scale_cuda={ow}:{oh},hwdownload,format=nv12,format={fmt}"
            ),
        }
    } else {
        match size {
            Some(s) => format!(
                "scale={s}:{s}:force_original_aspect_ratio=decrease,\
pad={s}:{s}:(ow-iw)/2:(oh-ih)/2,format={fmt}"
            ),
            None => format!("scale={ow}:{oh},format={fmt}"),
        }
    };
    Some(match select_part {
        Some(sp) => format!("{sp},{scale_part}"),
        None => scale_part,
    })
}

#[derive(Debug, Clone)]
pub struct FfmpegOptions {
    pub selection: FrameSelection,
    pub hwaccel: bool,
    /// Letterbox target; None = scale to source w/h.
    pub size: Option<u32>,
    /// Explicit output (w, h); None = source dimensions.
    pub out: Option<(u32, u32)>,
    pub format: PixelFormat,
    /// Max output frames (legacy -frames:v); 0 = unlimited.
    pub max_frames: u64,
    pub ffmpeg_bin: String,
}

impl Default for FfmpegOptions {
    fn default() -> Self {
        Self {
            selection: FrameSelection::All,
            hwaccel: false,
            size: None,
            out: None,
            format: PixelFormat::Rgb24,
            max_frames: 0,
            ffmpeg_bin: "ffmpeg".to_string(),
        }
    }
}

pub struct FfmpegDecoder {
    proc: Child,
    stdout: std::process::ChildStdout,
    meta: VideoMetadata,
    frame_size: usize,
    out_w: u32,
    out_h: u32,
    out_fmt: PixelFormat,
    emitted: u64,
    max_frames: u64,
    done: bool,
}

impl FfmpegDecoder {
    pub fn open(path: &str, opts: &FfmpegOptions) -> MediaResult<Self> {
        let meta = crate::metadata::probe_ffprobe(path)?;
        if meta.width == 0 || meta.height == 0 {
            return Err(MediaError::ProbeFailed("zero dimensions".into()));
        }
        let filter = build_filter(
            &opts.selection,
            meta.width,
            meta.height,
            opts.size,
            opts.hwaccel,
            opts.format,
            opts.out,
        )
        .ok_or_else(|| {
            MediaError::UnsupportedPixelFormat(format!("{:?}", opts.format))
        })?;
        let (out_w, out_h) = opts.out.unwrap_or((meta.width, meta.height));
        let frame_size = opts.format.frame_size(
            opts.size.unwrap_or(out_w),
            opts.size.unwrap_or(out_h),
        );
        let mut cmd = Command::new(&opts.ffmpeg_bin);
        cmd.args([
            "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
        ]);
        if opts.hwaccel {
            cmd.args(["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]);
        }
        cmd.args(["-i", path, "-map", "0:v:0", "-an", "-sn", "-dn"]);
        if !matches!(opts.selection, FrameSelection::Fps { .. }) {
            // Legacy uses passthrough for select-based sampling.
            cmd.args(["-fps_mode", "passthrough"]);
        }
        cmd.args(["-vf", &filter]);
        if opts.max_frames > 0 {
            cmd.args(["-frames:v", &opts.max_frames.to_string()]);
        }
        cmd.args(["-f", "rawvideo", "pipe:1"]);
        let mut child = cmd
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| MediaError::DecoderInitializationFailed(e.to_string()))?;
        let stdout = child.stdout.take().expect("piped");
        Ok(Self {
            proc: child,
            stdout,
            meta,
            frame_size,
            out_w,
            out_h,
            out_fmt: opts.format,
            emitted: 0,
            max_frames: opts.max_frames,
            done: false,
        })
    }

    pub fn metadata(&self) -> &VideoMetadata {
        &self.meta
    }

    /// Read next frame. None = EOF.
    pub fn next_frame(&mut self) -> MediaResult<Option<Frame>> {
        if self.done {
            return Ok(None);
        }
        if self.max_frames > 0 && self.emitted >= self.max_frames {
            self.done = true;
            return Ok(None);
        }
        let mut buf = vec![0u8; self.frame_size];
        match read_exact_or_eof(&mut self.stdout, &mut buf) {
            Ok(0) => {
                self.done = true;
                Ok(None)
            }
            Ok(_) => {
                self.emitted += 1;
                let info = FrameInfo {
                    index: self.emitted - 1,
                    pts: None,
                    duration: None,
                    width: self.out_w,
                    height: self.out_h,
                    format: self.out_fmt,
                };
                Ok(Some(Frame::new(info, buf)))
            }
            Err(e) => {
                self.done = true;
                Err(e)
            }
        }
    }

    pub fn close(mut self) -> MediaResult<()> {
        drop(self.stdout);
        let _ = self.proc.wait();
        Ok(())
    }
}

fn read_exact_or_eof(r: &mut impl Read, buf: &mut [u8]) -> MediaResult<usize> {
    let mut n = 0;
    while n < buf.len() {
        match r.read(&mut buf[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) => return Err(MediaError::InternalError(format!("read: {e}"))),
        }
    }
    if n == 0 {
        Ok(0)
    } else if n < buf.len() {
        Err(MediaError::IncompleteFrame { expected: buf.len(), got: n })
    } else {
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_expr_matches_python_port() {
        // Python: runs=[[0,0],[8,8],[16,16],[24,24],[32,32],[40,40],[48,49]]
        // mid=3 (24,24): left=expr([[0,0],[8,8],[16,16]]), right=expr([[32,32],[40,40],[48,49]])
        // left: mid=1 (8,8): left=expr([[0,0]])="eq(n,0)", right=expr([[16,16]])="eq(n,16)"
        //   => "between(n,8,8)+(eq(n,0))+(eq(n,16))"
        // right: mid=1 (40,40): left=expr([[32,32]])="eq(n,32)", right=expr([[48,49]])="between(n,48,49)"
        //   => "between(n,40,40)+(eq(n,32))+(between(n,48,49))"
        // top: "between(n,24,24)+(between(n,8,8)+(eq(n,0))+(eq(n,16)))+(between(n,40,40)+(eq(n,32))+(between(n,48,49)))"
        assert_eq!(
            select_expr(&[0, 8, 16, 24, 32, 40, 48, 49]),
            "between(n,24,24)+(between(n,8,8)+(eq(n,0))+(eq(n,16)))+(between(n,40,40)+(eq(n,32))+(between(n,48,49)))"
        );
    }

    #[test]
    fn select_expr_empty_is_zero() {
        assert_eq!(select_expr(&[]), "0");
    }

    #[test]
    fn filter_mobile_style() {
        let f = build_filter(
            &FrameSelection::EveryNth { step: 4, offset: 0, limit: None },
            1920, 1080, None, false, PixelFormat::Rgb24,
            None,
        ).unwrap();
        assert_eq!(f, r"select=not(mod(n\,4)),scale=1920:1080,format=rgb24");
    }

    #[test]
    fn filter_positions_escaped() {
        let f = build_filter(
            &FrameSelection::Positions { indices: vec![0, 25, 49] },
            64, 64, None, false, PixelFormat::Rgb24,
            None,
        ).unwrap();
        assert_eq!(
            f,
            r"select=between(n\,25\,25)+(eq(n\,0))+(eq(n\,49)),scale=64:64,format=rgb24"
        );
    }

    #[test]
    fn filter_fps_gray_style() {
        let f = build_filter(
            &FrameSelection::Fps { numerator: 5, denominator: 1, limit: None },
            1920, 1080, None, false, PixelFormat::Gray8,
            Some((320, 180)),
        ).unwrap();
        assert_eq!(f, "fps=5/1,scale=320:180,format=gray");
    }

    #[test]
    fn filter_hwaccel_letterbox() {
        let f = build_filter(
            &FrameSelection::Positions { indices: vec![0, 10] },
            1920, 1080, Some(1088), true, PixelFormat::Rgb24,
            None,
        ).unwrap();
        assert!(f.contains("scale_cuda=1088:1088:force_original_aspect_ratio=decrease"));
        assert!(f.contains("pad_cuda=1088:1088"));
        assert!(f.contains("hwdownload,format=nv12,format=rgb24"));
    }
}
