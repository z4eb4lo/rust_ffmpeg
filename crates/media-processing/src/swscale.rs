//! Dynamic FFmpeg swscale bindings for the bt709 cascade gray path.
//!
//! When the source color-space table differs from the default table, FFmpeg 9.0
//! utils.c cascades yuv420p -> BGR24 -> gray through two swscale contexts. We
//! drive the very same swscale-10.dll the reference ffmpeg uses, so the cascade
//! is byte-exact by construction (no re-derivation of the MMX schedule needed).
//!
//! Loading mirrors media-nvdec: libloading by DLL name, resolved from PATH.
//! Override the file with RUSTMEDIA_SWScale_LIB when the DLL is not on PATH.

use libloading::{Library, Symbol};
use media_core::error::{MediaError, MediaResult};
use std::sync::OnceLock;

// AVPixelFormat (libavutil/pixfmt.h, FFmpeg 9.0).
pub const PIX_YUV420P: i32 = 0;
pub const PIX_BGR24: i32 = 3;
pub const PIX_GRAY8: i32 = 8;
// SwsFilteringAlgorithm (libswscale/swscale.h).
pub const SWS_BICUBIC: i32 = 1 << 2;

type GetContextFn = unsafe extern "system" fn(
    i32, i32, i32, i32, i32, i32, i32, *const (), *const (), *const f64,
) -> *mut u8;
type ScaleFn = unsafe extern "system" fn(
    *mut u8,
    *const *const u8,
    *const i32,
    i32,
    i32,
    *mut *mut u8,
    *const i32,
) -> i32;
type SetColorspaceFn = unsafe extern "system" fn(
    *mut u8, *const i32, i32, *const i32, i32, i32, i32, i32,
) -> i32;
type FreeContextFn = unsafe extern "system" fn(*mut u8);

struct Sws {
    get_context: GetContextFn,
    scale: ScaleFn,
    set_colorspace: SetColorspaceFn,
    free_context: FreeContextFn,
    _lib: Library,
}

// SAFETY: SwsContext pointers are handed out and used from a single thread per
// call; the Library handle is process-global and read-only after init.
unsafe impl Sync for Sws {}
unsafe impl Send for Sws {}

static SWSCALE: OnceLock<MediaResult<Sws>> = OnceLock::new();

fn load() -> &'static MediaResult<Sws> {
    SWSCALE.get_or_init(|| {
        // Preferred explicit path, then the versioned DLL name (gyan shared
        // build), then the unversioned stub if present.
        let names: Vec<String> = std::env::var_os("RUSTMEDIA_SWScale_LIB")
            .map(|p| vec![p.to_string_lossy().into_owned()])
            .unwrap_or_else(|| {
                vec![
                    "swscale-10.dll".to_string(),
                    "swscale.dll".to_string(),
                ]
            });
        let mut last = String::from("no candidate");
        for name in &names {
            match unsafe { Library::new(name.as_str()) } {
                Ok(lib) => {
                    unsafe {
                        let get_context: Symbol<GetContextFn> = match lib.get(b"sws_getContext") {
                            Ok(s) => s,
                            Err(e) => { last = format!("{name}: {e}"); continue; }
                        };
                        let scale: Symbol<ScaleFn> = match lib.get(b"sws_scale") {
                            Ok(s) => s,
                            Err(e) => { last = format!("{name}: {e}"); continue; }
                        };
                        let set_colorspace: Symbol<SetColorspaceFn> =
                            match lib.get(b"sws_setColorspaceDetails") {
                                Ok(s) => s,
                                Err(e) => { last = format!("{name}: {e}"); continue; }
                            };
                        let free_context: Symbol<FreeContextFn> = match lib.get(b"sws_freeContext") {
                            Ok(s) => s,
                            Err(e) => { last = format!("{name}: {e}"); continue; }
                        };
                        return Ok(Sws {
                            get_context: *get_context,
                            scale: *scale,
                            set_colorspace: *set_colorspace,
                            free_context: *free_context,
                            _lib: lib,
                        });
                    }
                }
                Err(e) => last = format!("{name}: {e}"),
            }
        }
        Err(MediaError::DecoderUnavailable(format!("swscale library: {last}")))
    })
}

/// Two-context bt709 cascade: yuv420p(srcW×srcH, tv) -> BGR24(dstW×dstH) ->
/// gray8(dstW×dstH), mirroring FFmpeg 9.0 utils.c and sws_harness5.c exactly.
///
/// `planes` are the contiguous Y, U, V rows (U/V at srcW/2 × srcH/2). Returns
/// dstW×dstH gray bytes.
pub fn cascade_gray(
    planes: (&[u8], &[u8], &[u8]),
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> MediaResult<Vec<u8>> {
    let sw = match load() {
        Ok(s) => s,
        Err(e) => return Err(clone_err(e)),
    };
    let bt709 = [117489i32, 138438, 13975, 34925];
    let deflt = [104597i32, 132201, 25675, 53279];
    let src_range = 0i32;
    let dst_range = 1i32;

    // ctx0: yuv420p -> BGR24, scaled.
    let c0 = unsafe {
        (sw.get_context)(
            src_w as i32, src_h as i32, PIX_YUV420P, dst_w as i32, dst_h as i32,
            PIX_BGR24, SWS_BICUBIC, std::ptr::null(), std::ptr::null(), std::ptr::null(),
        )
    };
    if c0.is_null() {
        return Err(MediaError::UnsupportedPixelFormat("sws_getContext ctx0".into()));
    }
    unsafe {
        (sw.set_colorspace)(c0, bt709.as_ptr(), src_range, deflt.as_ptr(), dst_range, 0, 1 << 16, 1 << 16);
    }
    let cw = src_w / 2;
    let mut bgr = vec![0u8; dst_w * dst_h * 3];
    {
        let src_slice: [*const u8; 4] = [
            planes.0.as_ptr(),
            planes.1.as_ptr(),
            planes.2.as_ptr(),
            std::ptr::null(),
        ];
        let src_stride = [src_w as i32, cw as i32, cw as i32, src_w as i32];
        let mut dst_slice: [*mut u8; 4] = [bgr.as_mut_ptr(), bgr.as_mut_ptr(), bgr.as_mut_ptr(), std::ptr::null_mut()];
        let dst_stride = [(dst_w * 3) as i32; 4];
        unsafe {
            (sw.scale)(
                c0,
                src_slice.as_ptr(),
                src_stride.as_ptr(),
                0,
                src_h as i32,
                dst_slice.as_mut_ptr(),
                dst_stride.as_ptr(),
            );
        }
    }
    unsafe { (sw.free_context)(c0) };

    // ctx1: BGR24 -> gray8, unscaled.
    let c1 = unsafe {
        (sw.get_context)(
            dst_w as i32, dst_h as i32, PIX_BGR24, dst_w as i32, dst_h as i32, PIX_GRAY8,
            SWS_BICUBIC, std::ptr::null(), std::ptr::null(), std::ptr::null(),
        )
    };
    if c1.is_null() {
        return Err(MediaError::UnsupportedPixelFormat("sws_getContext ctx1".into()));
    }
    unsafe {
        (sw.set_colorspace)(c1, bt709.as_ptr(), src_range, deflt.as_ptr(), dst_range, 0, 1 << 16, 1 << 16);
    }
    let mut gray = vec![0u8; dst_w * dst_h];
    {
        let src_slice: [*const u8; 4] = [bgr.as_ptr(), bgr.as_ptr(), bgr.as_ptr(), std::ptr::null()];
        let src_stride = [(dst_w * 3) as i32; 4];
        let mut dst_slice: [*mut u8; 4] = [gray.as_mut_ptr(), gray.as_mut_ptr(), gray.as_mut_ptr(), std::ptr::null_mut()];
        let dst_stride = [dst_w as i32; 4];
        unsafe {
            (sw.scale)(
                c1,
                src_slice.as_ptr(),
                src_stride.as_ptr(),
                0,
                dst_h as i32,
                dst_slice.as_mut_ptr(),
                dst_stride.as_ptr(),
            );
        }
    }
    unsafe { (sw.free_context)(c1) };

    Ok(gray)
}

fn clone_err(e: &MediaError) -> MediaError {
    match e {
        MediaError::DecoderUnavailable(m) => MediaError::DecoderUnavailable(m.clone()),
        other => MediaError::UnsupportedPixelFormat(format!("{other:?}")),
    }
}
