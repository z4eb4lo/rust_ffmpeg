//! CUDA preprocessing (stage 9): NV12 -> RGB24 / Gray8 on device.
//!
//! Loads the nvcc-compiled PTX (build.rs -> RUSTMEDIA_PTX) through the CUDA
//! driver API (nvcuda.dll, libloading) and launches kernels by name. Mirrors the
//! context-management pattern in media-nvdec: a fresh context with
//! CU_CTX_SCHED_BLOCKING_SYNC, pushed around every call, destroyed on drop.

pub mod vulkan;

use libloading::{Library, Symbol};
use media_core::error::{MediaError, MediaResult};
use std::ffi::c_void;
use std::sync::OnceLock;

type FnCuInit = unsafe extern "system" fn(u32) -> i32;
type FnDevGet = unsafe extern "system" fn(*mut i32, i32) -> i32;
type FnCtxCreate = unsafe extern "system" fn(*mut *mut c_void, u32, i32) -> i32;
type FnCtxDestroy = unsafe extern "system" fn(*mut c_void) -> i32;
type FnCtxSetCurrent = unsafe extern "system" fn(*mut c_void) -> i32;
type FnCtxPush = unsafe extern "system" fn(*mut c_void) -> i32;
type FnCtxPop = unsafe extern "system" fn(*mut *mut c_void) -> i32;
type FnMalloc = unsafe extern "system" fn(*mut *mut c_void, usize) -> i32;
type FnFree = unsafe extern "system" fn(*mut c_void) -> i32;
type FnMemcpyHtoD = unsafe extern "system" fn(*mut c_void, *const c_void, usize) -> i32;
type FnMemcpyDtoH = unsafe extern "system" fn(*mut c_void, *const c_void, usize) -> i32;
type FnMemcpyDtoD = unsafe extern "system" fn(*mut c_void, *const c_void, usize) -> i32;
type FnModuleLoadData = unsafe extern "system" fn(*mut *mut c_void, *const c_void) -> i32;
type FnModuleGetFunction =
    unsafe extern "system" fn(*mut *mut c_void, *mut c_void, *const i8) -> i32;
type FnLaunchKernel = unsafe extern "system" fn(
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;
type FnCtxSynchronize = unsafe extern "system" fn() -> i32;

#[allow(dead_code)]
struct Cuda {
    _cu: Library,
    cu_init: FnCuInit,
    dev_get: FnDevGet,
    ctx_create: FnCtxCreate,
    ctx_destroy: FnCtxDestroy,
    ctx_set_current: FnCtxSetCurrent,
    ctx_push: FnCtxPush,
    ctx_pop: FnCtxPop,
    malloc: FnMalloc,
    free: FnFree,
    memcpy_htod: FnMemcpyHtoD,
    memcpy_dtoh: FnMemcpyDtoH,
    memcpy_dtod: FnMemcpyDtoD,
    module_load_data: FnModuleLoadData,
    module_get_function: FnModuleGetFunction,
    launch_kernel: FnLaunchKernel,
    ctx_sync: FnCtxSynchronize,
    ctx: *mut c_void,
    module: *mut c_void,
}

// SAFETY: context/module pointers are used from one thread per call; the Library
// handle is process-global and read-only after init.
unsafe impl Sync for Cuda {}
unsafe impl Send for Cuda {}

static CUDA: OnceLock<MediaResult<Cuda>> = OnceLock::new();

fn sym<T: Copy>(lib: &Library, name: &[u8]) -> MediaResult<T> {
    unsafe {
        let s: Symbol<T> = lib
            .get(name)
            .map_err(|e| MediaError::DecoderUnavailable(format!("cu symbol {name:?}: {e}")))?;
        Ok(*s)
    }
}

fn load() -> &'static MediaResult<Cuda> {
    CUDA.get_or_init(|| {
        let cu = unsafe { Library::new("nvcuda.dll") }
            .map_err(|e| MediaError::DecoderUnavailable(format!("nvcuda.dll: {e}")))?;
        unsafe {
            let cu_init: FnCuInit = sym(&cu, b"cuInit\0")?;
            let dev_get: FnDevGet = sym(&cu, b"cuDeviceGet\0")?;
            let ctx_create: FnCtxCreate = sym(&cu, b"cuCtxCreate_v2\0")?;
            let ctx_destroy: FnCtxDestroy = sym(&cu, b"cuCtxDestroy_v2\0")?;
            let ctx_set_current: FnCtxSetCurrent = sym(&cu, b"cuCtxSetCurrent\0")?;
            let ctx_push: FnCtxPush = sym(&cu, b"cuCtxPushCurrent_v2\0")?;
            let ctx_pop: FnCtxPop = sym(&cu, b"cuCtxPopCurrent_v2\0")?;
            let malloc: FnMalloc = sym(&cu, b"cuMemAlloc_v2\0")?;
            let free: FnFree = sym(&cu, b"cuMemFree_v2\0")?;
            let memcpy_htod: FnMemcpyHtoD = sym(&cu, b"cuMemcpyHtoD_v2\0")?;
            let memcpy_dtoh: FnMemcpyDtoH = sym(&cu, b"cuMemcpyDtoH_v2\0")?;
            let memcpy_dtod: FnMemcpyDtoD = sym(&cu, b"cuMemcpyDtoD_v2\0")?;
            let module_load_data: FnModuleLoadData = sym(&cu, b"cuModuleLoadData\0")?;
            let module_get_function: FnModuleGetFunction = sym(&cu, b"cuModuleGetFunction\0")?;
            let launch_kernel: FnLaunchKernel = sym(&cu, b"cuLaunchKernel\0")?;
            let ctx_sync: FnCtxSynchronize = sym(&cu, b"cuCtxSynchronize\0")?;
            if cu_init(0) != 0 {
                return Err(MediaError::DecoderInitializationFailed("cuInit".into()));
            }
            let mut dev = 0i32;
            if dev_get(&mut dev, 0) != 0 {
                return Err(MediaError::DecoderInitializationFailed(
                    "cuDeviceGet".into(),
                ));
            }
            let mut ctx: *mut c_void = std::ptr::null_mut();
            if ctx_create(&mut ctx, 4, dev) != 0 {
                return Err(MediaError::DecoderInitializationFailed(
                    "cuCtxCreate".into(),
                ));
            }
            if ctx_set_current(ctx) != 0 {
                ctx_destroy(ctx);
                return Err(MediaError::DecoderInitializationFailed(
                    "cuCtxSetCurrent".into(),
                ));
            }
            // Embedded: the build directory does not exist on the user's machine.
            let ptx = include_bytes!(env!("RUSTMEDIA_PTX")).to_vec();
            let mut module: *mut c_void = std::ptr::null_mut();
            let lrc = module_load_data(&mut module, ptx.as_ptr() as *const c_void);
            if lrc != 0 {
                ctx_destroy(ctx);
                return Err(MediaError::DecoderInitializationFailed(format!(
                    "cuModuleLoadData rc={lrc}"
                )));
            }
            // cuCtxCreate leaves the new context current. Hand the thread back to
            // its owner (PyTorch in the same process fails with "invalid device
            // context" otherwise); every call here enters the context explicitly.
            let mut popped: *mut c_void = std::ptr::null_mut();
            ctx_pop(&mut popped);
            Ok(Cuda {
                _cu: cu,
                cu_init,
                dev_get,
                ctx_create,
                ctx_destroy,
                ctx_set_current,
                ctx_push,
                ctx_pop,
                malloc,
                free,
                memcpy_htod,
                memcpy_dtoh,
                memcpy_dtod,
                module_load_data,
                module_get_function,
                launch_kernel,
                ctx_sync,
                ctx,
                module,
            })
        }
    })
}

struct Scope<'a>(&'a Cuda);
impl Drop for Scope<'_> {
    fn drop(&mut self) {
        let mut prev = std::ptr::null_mut();
        unsafe { (self.0.ctx_pop)(&mut prev) };
    }
}

fn get_fn(c: &Cuda, name: &[u8]) -> MediaResult<*mut c_void> {
    let mut f: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { (c.module_get_function)(&mut f, c.module, name.as_ptr() as *const i8) };
    if rc != 0 {
        return Err(MediaError::DecoderInitializationFailed(format!(
            "cuModuleGetFunction {name:?}: {rc}"
        )));
    }
    Ok(f)
}

/// NV12 (tightly packed, pitch = width) -> RGB24, legacy rounding coefficients.
/// `coeffs` = (y_coeff, y_base, y_sub, rv, gu, gv, bu), all i32.
pub fn nv12_to_rgb24(
    nv12: &[u8],
    width: usize,
    height: usize,
    coeffs: [i32; 7],
) -> MediaResult<Vec<u8>> {
    let c = match load() {
        Ok(c) => c,
        Err(e) => return Err(clone(e)),
    };
    let _scope = enter(c)?;
    let nv12_pitch = width;
    let rgb_pitch = width * 3;
    let nv12_size = width * height * 3 / 2;
    let rgb_size = width * height * 3;
    let d_nv12 = alloc(c, nv12_size)?;
    let d_rgb = alloc(c, rgb_size)?;
    let [yc, yb, ys, rv, gu, gv, bu] = coeffs;
    // Argument slots (each i32/pointer lives at a stable address for the call).
    let a: [usize; 13] = [
        d_nv12 as usize,
        nv12_pitch as usize,
        d_rgb as usize,
        rgb_pitch as usize,
        width as usize,
        height as usize,
        yc as usize,
        yb as usize,
        ys as usize,
        rv as usize,
        gu as usize,
        gv as usize,
        bu as usize,
    ];
    let f = get_fn(c, b"rm_nv12_to_rgb24\0")?;
    let grid_x = (width as u32 + 15) / 16;
    let grid_y = (height as u32 + 15) / 16;
    let mut params: [*mut c_void; 13] = [
        a[0..1].as_ptr() as *mut c_void,
        a[1..2].as_ptr() as *mut c_void,
        a[2..3].as_ptr() as *mut c_void,
        a[3..4].as_ptr() as *mut c_void,
        a[4..5].as_ptr() as *mut c_void,
        a[5..6].as_ptr() as *mut c_void,
        a[6..7].as_ptr() as *mut c_void,
        a[7..8].as_ptr() as *mut c_void,
        a[8..9].as_ptr() as *mut c_void,
        a[9..10].as_ptr() as *mut c_void,
        a[10..11].as_ptr() as *mut c_void,
        a[11..12].as_ptr() as *mut c_void,
        a[12..13].as_ptr() as *mut c_void,
    ];
    unsafe {
        (c.memcpy_htod)(d_nv12, nv12.as_ptr() as *const c_void, nv12_size);
        let rc = (c.launch_kernel)(
            f,
            grid_x,
            grid_y,
            1,
            16,
            16,
            1,
            0,
            std::ptr::null_mut(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        assert_eq!(rc, 0, "cuLaunchKernel rgb24: {rc}");
        (c.ctx_sync)();
        let mut rgb = vec![0u8; rgb_size];
        (c.memcpy_dtoh)(rgb.as_mut_ptr() as *mut c_void, d_rgb, rgb_size);
        (c.free)(d_nv12);
        (c.free)(d_rgb);
        Ok(rgb)
    }
}

/// NV12 -> RGB24 with explicit NVDEC surface pitch (may differ from width).
pub fn nv12_to_rgb24_pitched(
    nv12: &[u8],
    width: usize,
    height: usize,
    nv12_pitch: usize,
    coeffs: [i32; 7],
) -> MediaResult<Vec<u8>> {
    let c = match load() {
        Ok(c) => c,
        Err(e) => return Err(clone(e)),
    };
    let _scope = enter(c)?;
    let rgb_pitch = width * 3;
    let nv12_size = nv12_pitch * height * 3 / 2;
    let rgb_size = width * height * 3;
    let d_nv12 = alloc(c, nv12_size)?;
    let d_rgb = alloc(c, rgb_size)?;
    let [yc, yb, ys, rv, gu, gv, bu] = coeffs;
    let a: [usize; 13] = [
        d_nv12 as usize,
        nv12_pitch,
        d_rgb as usize,
        rgb_pitch,
        width,
        height,
        yc as usize,
        yb as usize,
        ys as usize,
        rv as usize,
        gu as usize,
        gv as usize,
        bu as usize,
    ];
    let f = get_fn(c, b"rm_nv12_to_rgb24\0")?;
    let grid_x = (width as u32 + 15) / 16;
    let grid_y = (height as u32 + 15) / 16;
    let mut params: [*mut c_void; 13] = [
        a[0..1].as_ptr() as *mut c_void,
        a[1..2].as_ptr() as *mut c_void,
        a[2..3].as_ptr() as *mut c_void,
        a[3..4].as_ptr() as *mut c_void,
        a[4..5].as_ptr() as *mut c_void,
        a[5..6].as_ptr() as *mut c_void,
        a[6..7].as_ptr() as *mut c_void,
        a[7..8].as_ptr() as *mut c_void,
        a[8..9].as_ptr() as *mut c_void,
        a[9..10].as_ptr() as *mut c_void,
        a[10..11].as_ptr() as *mut c_void,
        a[11..12].as_ptr() as *mut c_void,
        a[12..13].as_ptr() as *mut c_void,
    ];
    unsafe {
        (c.memcpy_htod)(d_nv12, nv12.as_ptr() as *const c_void, nv12_size);
        let rc = (c.launch_kernel)(
            f,
            grid_x,
            grid_y,
            1,
            16,
            16,
            1,
            0,
            std::ptr::null_mut(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        let mut rgb: Vec<u8> = Vec::new();
        let res = if rc != 0 {
            Err(MediaError::InternalError(format!(
                "cuLaunchKernel rgb24_pitched: {rc}"
            )))
        } else if rgb.try_reserve_exact(rgb_size).is_err() {
            Err(MediaError::CpuOutOfMemory {
                requested: rgb_size as u64,
            })
        } else {
            (c.ctx_sync)();
            rgb.resize(rgb_size, 0);
            match (c.memcpy_dtoh)(rgb.as_mut_ptr() as *mut c_void, d_rgb, rgb_size) {
                0 => Ok(rgb),
                rc => Err(MediaError::InternalError(format!("rgb24 memcpy_dtoh: {rc}"))),
            }
        };
        (c.free)(d_nv12);
        (c.free)(d_rgb);
        res
    }
}

/// NV12 -> Gray8. `full_range=1` expands tv->pc (lumRangeToJpeg); 0 copies luma.
pub fn nv12_to_gray(
    nv12: &[u8],
    width: usize,
    height: usize,
    full_range: bool,
) -> MediaResult<Vec<u8>> {
    let c = match load() {
        Ok(c) => c,
        Err(e) => return Err(clone(e)),
    };
    let _scope = enter(c)?;
    let pitch = width;
    let nv12_size = width * height * 3 / 2;
    let gray_size = width * height;
    let d_nv12 = alloc(c, nv12_size)?;
    let d_gray = alloc(c, gray_size)?;
    let fr = full_range as usize;
    let a: [usize; 7] = [
        d_nv12 as usize,
        pitch as usize,
        d_gray as usize,
        pitch as usize,
        width as usize,
        height as usize,
        fr,
    ];
    // kernelParams[i] must point at the i-th argument slot.
    let mut params: [*mut c_void; 7] = [
        a[0..1].as_ptr() as *mut c_void,
        a[1..2].as_ptr() as *mut c_void,
        a[2..3].as_ptr() as *mut c_void,
        a[3..4].as_ptr() as *mut c_void,
        a[4..5].as_ptr() as *mut c_void,
        a[5..6].as_ptr() as *mut c_void,
        a[6..7].as_ptr() as *mut c_void,
    ];
    let f = get_fn(c, b"rm_nv12_to_gray\0")?;
    let grid_x = (width as u32 + 15) / 16;
    let grid_y = (height as u32 + 15) / 16;
    unsafe {
        (c.memcpy_htod)(d_nv12, nv12.as_ptr() as *const c_void, nv12_size);
        let rc = (c.launch_kernel)(
            f,
            grid_x,
            grid_y,
            1,
            16,
            16,
            1,
            0,
            std::ptr::null_mut(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        assert_eq!(rc, 0, "cuLaunchKernel gray: {rc}");
        (c.ctx_sync)();
        let mut gray = vec![0u8; gray_size];
        (c.memcpy_dtoh)(gray.as_mut_ptr() as *mut c_void, d_gray, gray_size);
        (c.free)(d_nv12);
        (c.free)(d_gray);
        Ok(gray)
    }
}

/// Bilinear NV12 luma resize (GPU fast path). Fixed-point source-coordinate
/// mapping; nearest chroma subsampling is the caller's concern.
pub fn nv12_resize_luma(
    nv12: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> MediaResult<Vec<u8>> {
    let c = match load() {
        Ok(c) => c,
        Err(e) => return Err(clone(e)),
    };
    let _scope = enter(c)?;
    let src_pitch = src_w;
    let dst_pitch = dst_w;
    let nv12_size = src_w * src_h * 3 / 2;
    let dst_size = dst_w * dst_h;
    let d_nv12 = alloc(c, nv12_size)?;
    let d_dst = alloc(c, dst_size)?;
    let fixed_x = ((src_w as usize) << 16) / dst_w;
    let fixed_y = ((src_h as usize) << 16) / dst_h;
    let a: [usize; 10] = [
        d_nv12 as usize,
        src_pitch as usize,
        d_dst as usize,
        dst_pitch as usize,
        src_w as usize,
        src_h as usize,
        dst_w as usize,
        dst_h as usize,
        fixed_x,
        fixed_y,
    ];
    let mut params: [*mut c_void; 10] = [
        a[0..1].as_ptr() as *mut c_void,
        a[1..2].as_ptr() as *mut c_void,
        a[2..3].as_ptr() as *mut c_void,
        a[3..4].as_ptr() as *mut c_void,
        a[4..5].as_ptr() as *mut c_void,
        a[5..6].as_ptr() as *mut c_void,
        a[6..7].as_ptr() as *mut c_void,
        a[7..8].as_ptr() as *mut c_void,
        a[8..9].as_ptr() as *mut c_void,
        a[9..10].as_ptr() as *mut c_void,
    ];
    let f = get_fn(c, b"rm_nv12_resize_luma\0")?;
    let grid_x = (dst_w as u32 + 15) / 16;
    let grid_y = (dst_h as u32 + 15) / 16;
    unsafe {
        (c.memcpy_htod)(d_nv12, nv12.as_ptr() as *const c_void, nv12_size);
        let rc = (c.launch_kernel)(
            f,
            grid_x,
            grid_y,
            1,
            16,
            16,
            1,
            0,
            std::ptr::null_mut(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        assert_eq!(rc, 0, "cuLaunchKernel resize: {rc}");
        (c.ctx_sync)();
        let mut dst = vec![0u8; dst_size];
        (c.memcpy_dtoh)(dst.as_mut_ptr() as *mut c_void, d_dst, dst_size);
        (c.free)(d_nv12);
        (c.free)(d_dst);
        Ok(dst)
    }
}

fn enter(c: &Cuda) -> MediaResult<Scope<'_>> {
    let rc = unsafe { (c.ctx_push)(c.ctx) };
    if rc != 0 {
        return Err(MediaError::InternalError(format!("ctx_push: {rc}")));
    }
    Ok(Scope(c))
}

/// Fused NV12 -> RGB24 with bilinear luma resize + nearest chroma. `coeffs` =
/// (y_coeff, y_base, y_sub, rv, gu, gv, bu).
pub fn nv12_resize_rgb24(
    nv12: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    coeffs: [i32; 7],
) -> MediaResult<Vec<u8>> {
    let c = match load() {
        Ok(c) => c,
        Err(e) => return Err(clone(e)),
    };
    let _scope = enter(c)?;
    let src_pitch = src_w;
    let dst_pitch = dst_w * 3;
    let nv12_size = src_w * src_h * 3 / 2;
    let rgb_size = dst_w * dst_h * 3;
    let d_nv12 = alloc(c, nv12_size)?;
    let d_rgb = alloc(c, rgb_size)?;
    let fixed_x = ((src_w as usize) << 16) / dst_w;
    let fixed_y = ((src_h as usize) << 16) / dst_h;
    let [yc, yb, ys, rv, gu, gv, bu] = coeffs;
    let a: [usize; 17] = [
        d_nv12 as usize,
        src_pitch as usize,
        d_rgb as usize,
        dst_pitch as usize,
        src_w as usize,
        src_h as usize,
        dst_w as usize,
        dst_h as usize,
        fixed_x,
        fixed_y,
        yc as usize,
        yb as usize,
        ys as usize,
        rv as usize,
        gu as usize,
        gv as usize,
        bu as usize,
    ];
    let mut params: [*mut c_void; 17] =
        std::array::from_fn(|i| a[i..i + 1].as_ptr() as *mut c_void);
    let f = get_fn(c, b"rm_nv12_resize_rgb24\0")?;
    let grid_x = (dst_w as u32 + 15) / 16;
    let grid_y = (dst_h as u32 + 15) / 16;
    unsafe {
        (c.memcpy_htod)(d_nv12, nv12.as_ptr() as *const c_void, nv12_size);
        let rc = (c.launch_kernel)(
            f,
            grid_x,
            grid_y,
            1,
            16,
            16,
            1,
            0,
            std::ptr::null_mut(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        assert_eq!(rc, 0, "cuLaunchKernel resize_rgb24: {rc}");
        (c.ctx_sync)();
        let mut rgb = vec![0u8; rgb_size];
        (c.memcpy_dtoh)(rgb.as_mut_ptr() as *mut c_void, d_rgb, rgb_size);
        (c.free)(d_nv12);
        (c.free)(d_rgb);
        Ok(rgb)
    }
}

fn alloc(c: &Cuda, size: usize) -> MediaResult<*mut c_void> {
    let mut p: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { (c.malloc)(&mut p, size) };
    if rc != 0 {
        return Err(MediaError::GpuOutOfMemory(format!(
            "cuMemAlloc {size}: {rc}"
        )));
    }
    Ok(p)
}

fn clone(e: &MediaError) -> MediaError {
    e.clone()
}

/// Byte-exact FFmpeg swscale bicubic NV12 luma -> Gray8 (Default colorspace,
/// direct path). `h`/`v` are the precomputed luma filters from
/// `media_processing::gray_plan`; `lj` = lumRangeToJpeg (coeff, offset). The
/// source NV12 may have device pitch (>= width); luma is read with `src_pitch`.
/// Two-pass on device: hscale+lumRange into an int16 c16 buffer, then vertical
/// pmulhw combine. Matches `scale_gray_cs(.., ColorSpace::Default)` byte-for-byte.
pub fn nv12_resize_gray_bicubic(
    nv12: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    src_pitch: usize,
    h: &media_processing::Filter,
    v: &media_processing::Filter,
    lj: (i32, i32),
) -> MediaResult<Vec<u8>> {
    let c = match load() {
        Ok(c) => c,
        Err(e) => return Err(clone(e)),
    };
    let _scope = enter(c)?;
    let nv12_size = src_pitch * src_h * 3 / 2;
    let hout_size = dst_w * src_h * 2; // int16 c16
    let gray_size = dst_w * dst_h;
    let d_nv12 = alloc(c, nv12_size)?;
    let d_hout = alloc(c, hout_size)?;
    let d_gray = alloc(c, gray_size)?;
    // h.pos / v.pos are one entry per output column/row (length dst_w / dst_h);
    // coeffs are dst_w*h.size / dst_h*v.size int16.
    let d_hpos = alloc(c, dst_w * 4)?;
    let d_hcoeff = alloc(c, dst_w * h.size * 2)?;
    let d_vpos = alloc(c, dst_h * 4)?;
    let d_vcoeff = alloc(c, dst_h * v.size * 2)?;

    // Upload filters.
    unsafe {
        (c.memcpy_htod)(d_hpos, h.pos.as_ptr() as *const c_void, dst_w * 4);
        (c.memcpy_htod)(
            d_hcoeff,
            h.coeffs.as_ptr() as *const c_void,
            dst_w * h.size * 2,
        );
        (c.memcpy_htod)(d_vpos, v.pos.as_ptr() as *const c_void, dst_h * 4);
        (c.memcpy_htod)(
            d_vcoeff,
            v.coeffs.as_ptr() as *const c_void,
            dst_h * v.size * 2,
        );
        (c.memcpy_htod)(d_nv12, nv12.as_ptr() as *const c_void, nv12_size);
    }

    let fh = get_fn(c, b"rm_gray_hscale\0")?;
    let fv = get_fn(c, b"rm_gray_vscale\0")?;
    let (lj_coeff, lj_offset) = lj;
    let scalar_from_luma = (dst_h.saturating_sub(2)).max(1);

    // Pass 1: hscale. grid over (dst_w, src_h). Kernel args: nv12, src_pitch,
    // src_w, src_h, hout, dst_w, hpos, hcoeff, hsize, lj_coeff, lj_offset (11).
    // kernelParams[i] points at the i-th argument slot (usize array, LE).
    let a_h: [usize; 11] = [
        d_nv12 as usize,
        src_pitch,
        src_w,
        src_h,
        d_hout as usize,
        dst_w,
        d_hpos as usize,
        d_hcoeff as usize,
        h.size,
        lj_coeff as usize,
        lj_offset as usize,
    ];
    let mut p_h: [*mut c_void; 11] = std::array::from_fn(|i| a_h[i..i + 1].as_ptr() as *mut c_void);
    let grid_hx = (dst_w as u32 + 15) / 16;
    let grid_hy = (src_h as u32 + 15) / 16;
    let rc = unsafe {
        (c.launch_kernel)(
            fh,
            grid_hx,
            grid_hy,
            1,
            16,
            16,
            1,
            0,
            std::ptr::null_mut(),
            p_h.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(rc, 0, "cuLaunchKernel gray_hscale: {rc}");

    // Pass 2: vscale. grid over (dst_w, dst_h).
    let a_v: [usize; 10] = [
        d_hout as usize,
        dst_w,
        src_h,
        d_gray as usize,
        dst_w,
        dst_h,
        d_vpos as usize,
        d_vcoeff as usize,
        v.size,
        scalar_from_luma,
    ];
    let mut p_v: [*mut c_void; 10] = std::array::from_fn(|i| a_v[i..i + 1].as_ptr() as *mut c_void);
    let grid_vx = (dst_w as u32 + 15) / 16;
    let grid_vy = (dst_h as u32 + 15) / 16;
    let rc = unsafe {
        (c.launch_kernel)(
            fv,
            grid_vx,
            grid_vy,
            1,
            16,
            16,
            1,
            0,
            std::ptr::null_mut(),
            p_v.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(rc, 0, "cuLaunchKernel gray_vscale: {rc}");

    unsafe {
        (c.ctx_sync)();
        let mut gray = vec![0u8; gray_size];
        (c.memcpy_dtoh)(gray.as_mut_ptr() as *mut c_void, d_gray, gray_size);
        (c.free)(d_nv12);
        (c.free)(d_hout);
        (c.free)(d_gray);
        (c.free)(d_hpos);
        (c.free)(d_hcoeff);
        (c.free)(d_vpos);
        (c.free)(d_vcoeff);
        Ok(gray)
    }
}

/// Debug: run only the hscale pass and return the raw int16 c16 buffer.
pub fn debug_hscale(
    nv12: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    src_pitch: usize,
    h: &media_processing::Filter,
    lj: (i32, i32),
) -> MediaResult<Vec<i16>> {
    let c = match load() {
        Ok(c) => c,
        Err(e) => return Err(clone(e)),
    };
    let _scope = enter(c)?;
    let nv12_size = src_pitch * src_h * 3 / 2;
    let hout_size = dst_w * src_h * 2;
    let d_nv12 = alloc(c, nv12_size)?;
    let d_hout = alloc(c, hout_size)?;
    let d_hpos = alloc(c, dst_w * 4)?;
    let d_hcoeff = alloc(c, dst_w * h.size * 2)?;
    let (lj_coeff, lj_offset) = lj;
    let a_h: [usize; 11] = [
        d_nv12 as usize,
        src_pitch,
        src_w,
        src_h,
        d_hout as usize,
        dst_w,
        d_hpos as usize,
        d_hcoeff as usize,
        h.size,
        lj_coeff as usize,
        lj_offset as usize,
    ];
    let mut p_h: [*mut c_void; 11] = std::array::from_fn(|i| a_h[i..i + 1].as_ptr() as *mut c_void);
    let fh = get_fn(c, b"rm_gray_hscale\0")?;
    let grid_hx = (dst_w as u32 + 15) / 16;
    let grid_hy = (src_h as u32 + 15) / 16;
    let rc = unsafe {
        (c.memcpy_htod)(d_nv12, nv12.as_ptr() as *const c_void, nv12_size);
        (c.memcpy_htod)(d_hpos, h.pos.as_ptr() as *const c_void, dst_w * 4);
        (c.memcpy_htod)(
            d_hcoeff,
            h.coeffs.as_ptr() as *const c_void,
            dst_w * h.size * 2,
        );
        (c.launch_kernel)(
            fh,
            grid_hx,
            grid_hy,
            1,
            16,
            16,
            1,
            0,
            std::ptr::null_mut(),
            p_h.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(rc, 0, "launch hscale: {rc}");
    unsafe {
        (c.ctx_sync)();
        let mut hout = vec![0i16; dst_w * src_h];
        (c.memcpy_dtoh)(hout.as_mut_ptr() as *mut c_void, d_hout, hout_size);
        (c.free)(d_nv12);
        (c.free)(d_hout);
        (c.free)(d_hpos);
        (c.free)(d_hcoeff);
        Ok(hout)
    }
}

/// Persistent-device-buffer pool for a fixed source geometry (stage 10).
///
/// Holds one NV12 input buffer and one output buffer (RGB24 or Gray8) allocated
/// once; each `frame_*` call only does HtoD + launch + DtoH into caller-owned
/// host memory, amortizing cuMemAlloc/cuMemFree across a batch. This is the
/// throughput path the per-call free functions cannot offer.
///
/// Not `Sync`: the CUDA context is pushed/popped per call on the owning thread.
pub struct GpuPool {
    cuda: &'static Cuda,
    src_w: usize,
    src_h: usize,
    nv12_size: usize,
    d_nv12: *mut c_void,
    // Output geometry is fixed at construction; one of rgb/gray is used.
    out_rgb: bool,
    dst_w: usize,
    dst_h: usize,
    out_size: usize,
    d_out: *mut c_void,
}

// SAFETY: single-threaded use; the pool owns raw device pointers tied to the
// process-global context.
unsafe impl Send for GpuPool {}

impl GpuPool {
    /// Allocate a pool for NV12 `src_w`×`src_h` producing RGB24 `dst_w`×`dst_h`.
    pub fn new_rgb24(src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> MediaResult<Self> {
        let c = match load() {
            Ok(c) => c,
            Err(e) => return Err(clone(e)),
        };
        let nv12_size = src_w * src_h * 3 / 2;
        let out_size = dst_w * dst_h * 3;
        let _scope = enter(c)?;
        let d_nv12 = alloc(c, nv12_size)?;
        let d_out = alloc(c, out_size)?;
        Ok(Self {
            cuda: c,
            src_w,
            src_h,
            nv12_size,
            d_nv12,
            out_rgb: true,
            dst_w,
            dst_h,
            out_size,
            d_out,
        })
    }

    /// Allocate a pool producing Gray8 `src_w`×`src_h` (luma only).
    pub fn new_gray(src_w: usize, src_h: usize) -> MediaResult<Self> {
        let c = match load() {
            Ok(c) => c,
            Err(e) => return Err(clone(e)),
        };
        let nv12_size = src_w * src_h * 3 / 2;
        let out_size = src_w * src_h;
        let _scope = enter(c)?;
        let d_nv12 = alloc(c, nv12_size)?;
        let d_out = alloc(c, out_size)?;
        Ok(Self {
            cuda: c,
            src_w,
            src_h,
            nv12_size,
            d_nv12,
            out_rgb: false,
            dst_w: src_w,
            dst_h: src_h,
            out_size,
            d_out,
        })
    }

    /// Upload NV12 into the persistent input buffer.
    pub fn upload(&self, nv12: &[u8]) -> MediaResult<()> {
        if nv12.len() < self.nv12_size {
            return Err(MediaError::IncompleteFrame {
                expected: self.nv12_size,
                got: nv12.len(),
            });
        }
        let c = self.cuda;
        let _scope = enter(c)?;
        unsafe { (c.memcpy_htod)(self.d_nv12, nv12.as_ptr() as *const c_void, self.nv12_size) };
        Ok(())
    }

    /// Run the fused RGB24 resize on the uploaded frame into `out` (dst_w*dst_h*3).
    pub fn frame_rgb24(&self, coeffs: [i32; 7], out: &mut [u8]) -> MediaResult<()> {
        assert!(self.out_rgb, "pool is not an rgb24 pool");
        if out.len() < self.out_size {
            return Err(MediaError::IncompleteFrame {
                expected: self.out_size,
                got: out.len(),
            });
        }
        let c = self.cuda;
        let _scope = enter(c)?;
        let (src_pitch, dst_pitch) = (self.src_w, self.dst_w * 3);
        let fixed_x = (self.src_w << 16) / self.dst_w;
        let fixed_y = (self.src_h << 16) / self.dst_h;
        let [yc, yb, ys, rv, gu, gv, bu] = coeffs;
        let a: [usize; 17] = [
            self.d_nv12 as usize,
            src_pitch,
            self.d_out as usize,
            dst_pitch,
            self.src_w,
            self.src_h,
            self.dst_w,
            self.dst_h,
            fixed_x,
            fixed_y,
            yc as usize,
            yb as usize,
            ys as usize,
            rv as usize,
            gu as usize,
            gv as usize,
            bu as usize,
        ];
        let mut params: [*mut c_void; 17] =
            std::array::from_fn(|i| a[i..i + 1].as_ptr() as *mut c_void);
        let f = get_fn(c, b"rm_nv12_resize_rgb24\0")?;
        let grid_x = (self.dst_w as u32 + 15) / 16;
        let grid_y = (self.dst_h as u32 + 15) / 16;
        unsafe {
            let rc = (c.launch_kernel)(
                f,
                grid_x,
                grid_y,
                1,
                16,
                16,
                1,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            assert_eq!(rc, 0, "cuLaunchKernel pool rgb24: {rc}");
            (c.ctx_sync)();
            (c.memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, self.d_out, self.out_size);
        }
        Ok(())
    }

    /// Run the full-range gray (lumRangeToJpeg) on the uploaded frame into `out`.
    pub fn frame_gray(&self, out: &mut [u8]) -> MediaResult<()> {
        assert!(!self.out_rgb, "pool is not a gray pool");
        if out.len() < self.out_size {
            return Err(MediaError::IncompleteFrame {
                expected: self.out_size,
                got: out.len(),
            });
        }
        let c = self.cuda;
        let _scope = enter(c)?;
        let pitch = self.src_w;
        let fr = 1usize;
        let a: [usize; 7] = [
            self.d_nv12 as usize,
            pitch,
            self.d_out as usize,
            pitch,
            self.src_w,
            self.src_h,
            fr,
        ];
        let mut params: [*mut c_void; 7] =
            std::array::from_fn(|i| a[i..i + 1].as_ptr() as *mut c_void);
        let f = get_fn(c, b"rm_nv12_to_gray\0")?;
        let grid_x = (self.src_w as u32 + 15) / 16;
        let grid_y = (self.src_h as u32 + 15) / 16;
        unsafe {
            let rc = (c.launch_kernel)(
                f,
                grid_x,
                grid_y,
                1,
                16,
                16,
                1,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            assert_eq!(rc, 0, "cuLaunchKernel pool gray: {rc}");
            (c.ctx_sync)();
            (c.memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, self.d_out, self.out_size);
        }
        Ok(())
    }
}

impl Drop for GpuPool {
    fn drop(&mut self) {
        let c = self.cuda;
        // Best-effort free; context may already be gone on teardown.
        if let Ok(_scope) = enter(c) {
            unsafe {
                (c.free)(self.d_nv12);
                (c.free)(self.d_out);
            }
        }
    }
}
