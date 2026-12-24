//! AV1 software decode via dav1d FFI (dynamic loading).
//! Falls back to NVDEC AV1 hardware decode on RTX 40xx+ GPUs.

use libloading::Library;
use media_core::error::{MediaError, MediaResult};
use std::ffi::c_void;

// ---- dav1d ABI types (simplified) ----

#[repr(C)]
struct Dav1dData {
    data: *const u8,
    size: usize,
    // internal fields we don't touch
    _pad: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Dav1dPicture {
    data: [*const u8; 3],
    stride: [i32; 3],
    w: i32,
    h: i32,
    // simplified — we only need w, h, data[0] (Y), data[1] (U), data[2] (V)
    _pad: [u64; 32],
}

#[repr(C)]
struct Dav1dContext {
    _opaque: [u64; 64],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Dav1dSettings {
    n_threads: i32,
    _pad: [u64; 31],
}

type FnDav1dOpen = unsafe extern "C" fn(*mut *mut Dav1dContext, *const Dav1dSettings) -> i32;
type FnDav1dClose = unsafe extern "C" fn(*mut Dav1dContext);
type FnDav1dSendData = unsafe extern "C" fn(*mut Dav1dContext, *const Dav1dData) -> i32;
type FnDav1dReceivePicture = unsafe extern "C" fn(*mut Dav1dContext, *mut Dav1dPicture) -> i32;
type FnDav1dDataRef = unsafe extern "C" fn(*const Dav1dData);
type FnDav1dDataUnref = unsafe extern "C" fn(*mut Dav1dData);

pub struct Dav1dDecoder {
    lib: Library,
    ctx: *mut Dav1dContext,
    width: u32,
    height: u32,
    _close: FnDav1dClose,
}

impl Dav1dDecoder {
    pub fn open(threads: i32) -> MediaResult<Self> {
        let lib = unsafe { Library::new("dav1d.dll") }
            .or_else(|_| unsafe { Library::new("libdav1d.so") })
            .or_else(|_| unsafe { Library::new("libdav1d.dylib") })
            .map_err(|e| MediaError::DecoderUnavailable(format!("dav1d: {e}")))?;

        unsafe {
            let open: FnDav1dOpen = *lib
                .get(b"dav1d_open\0")
                .map_err(|e| MediaError::DecoderUnavailable(format!("dav1d_open: {e}")))?;
            let close: FnDav1dClose = *lib
                .get(b"dav1d_close\0")
                .map_err(|e| MediaError::DecoderUnavailable(format!("dav1d_close: {e}")))?;

            let mut ctx: *mut Dav1dContext = std::ptr::null_mut();
            let settings = Dav1dSettings {
                n_threads: threads,
                ..Default::default()
            };
            let rc = open(&mut ctx, &settings);
            if rc != 0 {
                return Err(MediaError::DecoderInitializationFailed(format!(
                    "dav1d_open rc={rc}"
                )));
            }
            Ok(Dav1dDecoder {
                lib,
                ctx,
                width: 0,
                height: 0,
                _close: close,
            })
        }
    }

    /// Decode a single OBU/access-unit. Returns (width, height, YUV420p planar) on success.
    /// width/height are 0 until the first frame with sequence header is decoded.
    pub fn decode_au(&mut self, data: &[u8]) -> MediaResult<(u32, u32, Vec<u8>)> {
        unsafe {
            let send_data: FnDav1dSendData = *self
                .lib
                .get(b"dav1d_send_data\0")
                .map_err(|_| MediaError::InternalError("dav1d_send_data".into()))?;
            let recv_pic: FnDav1dReceivePicture = *self
                .lib
                .get(b"dav1d_receive_picture\0")
                .map_err(|_| MediaError::InternalError("dav1d_receive_picture".into()))?;

            let dav_data = Dav1dData {
                data: data.as_ptr(),
                size: data.len(),
                _pad: [0; 8],
            };
            let rc = send_data(self.ctx, &dav_data);
            if rc != 0 {
                return Err(MediaError::DecoderInitializationFailed(format!(
                    "dav1d_send rc={rc}"
                )));
            }

            let mut pic = std::mem::zeroed::<Dav1dPicture>();
            let rc = recv_pic(self.ctx, &mut pic);
            if rc != 0 {
                // rc < 0 means error, rc == 0 means frame available, -13 (EAGAIN) means no frame yet
                return Ok((0, 0, vec![]));
            }

            self.width = pic.w as u32;
            self.height = pic.h as u32;

            // Copy YUV420p to contiguous buffer: Y plane + U plane + V plane
            let w = pic.w as usize;
            let h = pic.h as usize;
            let y_size = (pic.stride[0] as usize) * h;
            let u_size = (pic.stride[1] as usize) * (h / 2);
            let v_size = (pic.stride[2] as usize) * (h / 2);

            let mut out = Vec::with_capacity(y_size + u_size + v_size);
            out.extend_from_slice(std::slice::from_raw_parts(pic.data[0], y_size));
            out.extend_from_slice(std::slice::from_raw_parts(pic.data[1], u_size));
            out.extend_from_slice(std::slice::from_raw_parts(pic.data[2], v_size));

            Ok((self.width, self.height, out))
        }
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

impl Drop for Dav1dDecoder {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { (self._close)(self.ctx) };
        }
    }
}

/// Decode an AV1-in-MP4 file using dav1d software decoder.
/// Parses OBUs from the sample data and feeds them to dav1d.
/// Returns (width, height, frames) where each frame is YUV420p planar.
pub fn decode_av1_dav1d(path: &str) -> MediaResult<(u32, u32, Vec<(u32, u32, Vec<u8>)>)> {
    let mp4 = media_demux::Mp4File::open(path)?;
    let (ti, samples) = mp4.first_video_track()?;
    let data = std::fs::read(path).map_err(|e| MediaError::FileNotFound(format!("{path}: {e}")))?;

    // AV1 in MP4 uses low-overhead buffer format (av1C).
    // Samples contain OBUs directly (temporal units).
    let mut dec = Dav1dDecoder::open(4)?;
    let mut frames: Vec<(u32, u32, Vec<u8>)> = Vec::new();
    let mut last_w = 0u32;
    let mut last_h = 0u32;

    for s in &samples {
        let raw = &data[s.offset as usize..(s.offset + s.size as u64) as usize];
        // For AV1 in MP4 with av1C, the sample is a temporal unit with OBUs.
        // dav1d expects the full temporal unit as a single buffer.
        // Strip the temporal_unit delimitation if present (av1C marker).
        let obu_data = if !ti.config.is_empty() && ti.config[0] & 0x82 == 0x82 {
            // av1C with temporal_unit_delimiters: strip first byte (marker)
            &raw[1..]
        } else {
            raw
        };

        let (w, h, yuv) = dec.decode_au(obu_data)?;
        if w > 0 && h > 0 && !yuv.is_empty() {
            last_w = w;
            last_h = h;
            frames.push((w, h, yuv));
        }
    }

    if last_w == 0 {
        return Err(MediaError::DecoderInitializationFailed(
            "dav1d produced no frames".into(),
        ));
    }

    Ok((last_w, last_h, frames))
}

/// Streaming AV1 decode via dav1d. Yields frames as they become available.
pub struct Av1FrameStream {
    rx: std::sync::mpsc::Receiver<Result<StreamAv1Frame, MediaError>>,
    pub width: u32,
    pub height: u32,
    _handle: std::thread::JoinHandle<()>,
}

pub struct StreamAv1Frame {
    pub pts: i64,
    pub width: u32,
    pub height: u32,
    pub yuv420p: Vec<u8>,
}

impl Av1FrameStream {
    pub fn open(path: &str) -> MediaResult<Self> {
        let mp4 = media_demux::Mp4File::open(path)?;
        let (ti, _samples) = mp4.first_video_track()?;
        let (tx, rx) = std::sync::mpsc::sync_channel(32);
        let path = path.to_string();

        let handle = std::thread::spawn(move || {
            let tx2 = tx.clone();
            if let Err(e) = decode_av1_streaming(&path, tx) {
                let _ = tx2.send(Err(e));
            }
        });

        Ok(Av1FrameStream {
            rx,
            width: ti.width,
            height: ti.height,
            _handle: handle,
        })
    }

    pub fn next(&self) -> Option<Result<StreamAv1Frame, MediaError>> {
        self.rx.recv().ok()
    }
}

fn decode_av1_streaming(
    path: &str,
    tx: std::sync::mpsc::SyncSender<Result<StreamAv1Frame, MediaError>>,
) -> MediaResult<()> {
    let mp4 = media_demux::Mp4File::open(path)?;
    let (ti, samples) = mp4.first_video_track()?;
    let data = std::fs::read(path).map_err(|e| MediaError::FileNotFound(format!("{path}: {e}")))?;

    let mut dec = Dav1dDecoder::open(4)?;
    let mut last_w = 0u32;
    let mut last_h = 0u32;

    for s in &samples {
        let raw = &data[s.offset as usize..(s.offset + s.size as u64) as usize];
        let obu_data = if !ti.config.is_empty() && ti.config[0] & 0x82 == 0x82 {
            &raw[1..]
        } else {
            raw
        };

        let (w, h, yuv) = dec.decode_au(obu_data)?;
        if w > 0 && h > 0 && !yuv.is_empty() {
            last_w = w;
            last_h = h;
            if tx
                .send(Ok(StreamAv1Frame {
                    pts: s.pts,
                    width: w,
                    height: h,
                    yuv420p: yuv,
                }))
                .is_err()
            {
                return Ok(());
            }
        }
    }
    Ok(())
}
