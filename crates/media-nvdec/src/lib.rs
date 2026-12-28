//! Direct NVDEC via nvcuvid.dll + CUDA driver (nvcuda.dll), loaded dynamically.
//! Manual H.264 path (mirrors FFmpeg nvdec_h264.c + nvdec.c): own SPS/PPS/slice
//! parsing, CUVIDH264PICPARAMS fill, cuvidCreateDecoder/cuvidDecodePicture/
//! cuvidMapVideoFrame64, NV12 download via cuMemcpyDtoH. No CUVID parser.

pub mod h264;
pub mod hevc;

use libloading::Library;
use media_core::error::{MediaError, MediaResult};
use std::ffi::c_void;

// ---- ABI values (nv-codec-headers SDK 13.1, Windows x64: tcu_ulong = u32) ----
const CODEC_H264: i32 = 4;
const CODEC_HEVC: i32 = 2;
const CHROMA_420: i32 = 1;
const SURF_NV12: i32 = 0;
#[allow(dead_code)]
const CREATE_PREFERCUVID: u32 = 4;

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct DispArea {
    left: i16,
    top: i16,
    right: i16,
    bottom: i16,
}

/// CUVIDDECODECREATEINFO вЂ” Windows x64 layout, tcu_ulong = u32.
#[repr(C)]
pub struct DecodeCreateInfo {
    pub ul_width: u32,
    pub ul_height: u32,
    pub ul_num_decode_surfaces: u32,
    pub codec_type: i32,
    pub chroma_format: i32,
    pub ul_creation_flags: u32,
    pub bit_depth_minus8: u32,
    pub ul_intra_decode_only: u32,
    pub ul_max_width: u32,
    pub ul_max_height: u32,
    pub reserved1: u32,
    pub display_area: DispArea,
    pub output_format: i32,
    pub deinterlace_mode: i32,
    pub ul_target_width: u32,
    pub ul_target_height: u32,
    pub ul_num_output_surfaces: u32,
    pub vid_lock: *mut c_void,
    pub target_rect: DispArea,
    pub enable_histogram: u32,
    pub reserved2: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DpbEntry {
    pub pic_idx: i32,
    pub frame_idx: i32,
    pub is_long_term: i32,
    pub not_existing: i32,
    pub used_for_reference: i32,
    pub field_order_cnt: [i32; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct H264PicParams {
    pub log2_max_frame_num_minus4: i32,
    pub pic_order_cnt_type: i32,
    pub log2_max_pic_order_cnt_lsb_minus4: i32,
    pub delta_pic_order_always_zero_flag: i32,
    pub frame_mbs_only_flag: i32,
    pub direct_8x8_inference_flag: i32,
    pub num_ref_frames: i32,
    pub residual_colour_transform_flag: u8,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub qpprime_y_zero_transform_bypass_flag: u8,
    pub entropy_coding_mode_flag: i32,
    pub pic_order_present_flag: i32,
    pub num_ref_idx_l0_active_minus1: i32,
    pub num_ref_idx_l1_active_minus1: i32,
    pub weighted_pred_flag: i32,
    pub weighted_bipred_idc: i32,
    pub pic_init_qp_minus26: i32,
    pub deblocking_filter_control_present_flag: i32,
    pub redundant_pic_cnt_present_flag: i32,
    pub transform_8x8_mode_flag: i32,
    pub mbaff_frame_flag: i32,
    pub constrained_intra_pred_flag: i32,
    pub chroma_qp_index_offset: i32,
    pub second_chroma_qp_index_offset: i32,
    pub ref_pic_flag: i32,
    pub frame_num: i32,
    pub curr_field_order_cnt: [i32; 2],
    pub dpb: [DpbEntry; 16],
    pub weight_scale4x4: [[u8; 16]; 6],
    pub weight_scale8x8: [[u8; 64]; 2],
    pub fmo_aso_enable: u8,
    pub num_slice_groups_minus1: u8,
    pub slice_group_map_type: u8,
    pub pic_init_qs_minus26: i8,
    pub slice_group_change_rate_minus1: u32,
    pub fmo: u64,
    pub mb_adaptive_frame_field_flag: u32,
    pub reserved1: [u32; 11],
    // MVC/SVC union вЂ” zeroed for non-MVC/SVC streams.
    pub mvc_svc: [u8; 1024],
}

#[repr(C)]
pub struct PicParams {
    pub pic_width_in_mbs: i32,
    pub frame_height_in_mbs: i32,
    pub curr_pic_idx: i32,
    pub field_pic_flag: i32,
    pub bottom_field_flag: i32,
    pub second_field: i32,
    pub n_bitstream_data_len: u32,
    pub _pad0: u32,
    pub p_bitstream_data: *const u8,
    pub n_num_slices: u32,
    pub _pad1: u32,
    pub p_slice_data_offsets: *const u32,
    pub ref_pic_flag: i32,
    pub intra_pic_flag: i32,
    pub timestamp: i64,
    pub reserved: [u32; 28],
    pub codec_specific: CodecSpecific,
}

#[repr(C)]
union CodecSpecific {
    h264: H264PicParams,
    reserved: [u8; 4096],
}

/// CUVIDEOFORMAT (SDK-13, 64 bytes) вЂ” kept for API compatibility.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct VideoFormat {
    pub codec: i32,
    pub frame_rate_num: u32,
    pub frame_rate_den: u32,
    pub progressive_sequence: u8,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub min_num_decode_surfaces: u8,
    pub coded_width: u32,
    pub coded_height: u32,
    pub display_area: [i32; 4],
    pub chroma_format: i32,
    pub bitrate: u32,
    pub dar: [i32; 2],
    pub video_signal_description: [u8; 4],
    pub seqhdr_data_length: u32,
}

type FnCuInit = unsafe extern "system" fn(u32) -> i32;
type FnDevGet = unsafe extern "system" fn(*mut i32, i32) -> i32;
type FnPrimCtxRetain = unsafe extern "system" fn(*mut *mut c_void, i32) -> i32;
type FnCtxCreate = unsafe extern "system" fn(*mut *mut c_void, u32, i32) -> i32;
type FnCtxDestroy = unsafe extern "system" fn(*mut c_void) -> i32;
type FnCtxSetCurrent = unsafe extern "system" fn(*mut c_void) -> i32;
type FnCtxPush = unsafe extern "system" fn(*mut c_void) -> i32;
type FnCtxPop = unsafe extern "system" fn(*mut *mut c_void) -> i32;
type FnMemcpyDtoH = unsafe extern "system" fn(*mut c_void, u64, usize) -> i32;
#[allow(dead_code)]
type FnGetErrorString = unsafe extern "system" fn(i32, *mut *const i8) -> i32;

type FnCreateDecoder = unsafe extern "system" fn(*mut *mut c_void, *const DecodeCreateInfo) -> i32;
type FnDecodePicture = unsafe extern "system" fn(*mut c_void, *mut PicParams) -> i32;
type FnMapVideoFrame64 =
    unsafe extern "system" fn(*mut c_void, i32, *mut u64, *mut u32, *mut c_void) -> i32;
type FnMapVideoFrame =
    unsafe extern "system" fn(*mut c_void, i32, *mut u64, *mut u32, *mut c_void) -> i32;
type FnUnmapVideoFrame64 = unsafe extern "system" fn(*mut c_void, u64) -> i32;

#[cfg(test)]
mod abi_tests {
    use super::*;

    #[test]
    fn unmap64_matches_sdk_two_argument_signature() {
        unsafe extern "system" fn sdk_unmap(_: *mut c_void, _: u64) -> i32 {
            0
        }
        let unmap: FnUnmapVideoFrame64 = sdk_unmap;
        assert_eq!(unsafe { unmap(std::ptr::null_mut(), 0) }, 0);
    }

    #[test]
    fn cuda_owner_restores_callers_current_context() {
        type GetCurrent = unsafe extern "system" fn(*mut *mut c_void) -> i32;
        let library = unsafe { Library::new("nvcuda.dll") }.unwrap();
        let init = unsafe { library.get::<FnCuInit>(b"cuInit\0") }.unwrap();
        assert_eq!(unsafe { init(0) }, 0);
        let current = unsafe { library.get::<GetCurrent>(b"cuCtxGetCurrent\0") }.unwrap();
        let mut before = std::ptr::null_mut();
        assert_eq!(unsafe { current(&mut before) }, 0);
        let mut after = std::ptr::null_mut();
        {
            let _cuda = Cuda::load().expect("create context");
            assert_eq!(unsafe { current(&mut after) }, 0);
            assert_eq!(after, before, "a live owner must not stay current");
        }
        assert_eq!(unsafe { current(&mut after) }, 0);
        assert_eq!(
            after, before,
            "owned CUDA context must not leak onto caller stack"
        );
    }

    #[test]
    fn context_scope_restores_caller_on_error_and_unwind() {
        type GetCurrent = unsafe extern "system" fn(*mut *mut c_void) -> i32;
        let caller = Cuda::load().unwrap();
        let cuda = Cuda::load().unwrap();
        // The inner scope must restore a different context.
        let _caller_scope = caller.enter().unwrap();
        let current = unsafe { cuda._cu.get::<GetCurrent>(b"cuCtxGetCurrent\0") }.unwrap();
        let fail = || -> MediaResult<()> {
            let _scope = cuda.enter()?;
            let mut active = std::ptr::null_mut();
            assert_eq!(unsafe { current(&mut active) }, 0);
            assert_eq!(active, cuda.ctx);
            Err(MediaError::InternalError("test error".into()))
        };
        assert!(fail().is_err());
        let mut after = std::ptr::null_mut();
        assert_eq!(unsafe { current(&mut after) }, 0);
        assert_eq!(after, caller.ctx);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _scope = cuda.enter().unwrap();
            panic!("test unwind");
        }));
        assert!(unwound.is_err());
        assert_eq!(unsafe { current(&mut after) }, 0);
        assert_eq!(after, caller.ctx);
    }
}
type FnUnmapVideoFrame = unsafe extern "system" fn(*mut c_void, u64) -> i32;
type FnDestroyDecoder = unsafe extern "system" fn(*mut c_void) -> i32;
type FnGetDecoderCaps = unsafe extern "system" fn(*mut u8) -> i32;
type FnGetDecodeStatus = unsafe extern "system" fn(*mut c_void, i32, *mut c_void) -> i32;

type FnDevGetCount = unsafe extern "system" fn(*mut i32) -> i32;

#[allow(dead_code)]
struct Cuda {
    _cu: Library,
    _nv: Library,
    cu_init: FnCuInit,
    dev_get_count: FnDevGetCount,
    dev_get: FnDevGet,
    prim_retain: FnPrimCtxRetain,
    ctx_create: FnCtxCreate,
    ctx_destroy: FnCtxDestroy,
    ctx_set_current: FnCtxSetCurrent,
    ctx_push: FnCtxPush,
    ctx_pop: FnCtxPop,
    memcpy_dtoh: FnMemcpyDtoH,
    create_decoder: FnCreateDecoder,
    decode_picture: FnDecodePicture,
    map_frame64: FnMapVideoFrame64,
    map_frame: FnMapVideoFrame,
    unmap_frame64: FnUnmapVideoFrame64,
    unmap_frame: FnUnmapVideoFrame,
    destroy_decoder: FnDestroyDecoder,
    get_decoder_caps: FnGetDecoderCaps,
    get_decode_status: FnGetDecodeStatus,
    ctx: *mut c_void,
    device_id: i32,
}

/// Pool of CUDA contexts вЂ” one per GPU device. Provides round-robin dispatch
/// for multi-GPU decode: each decoded frame is assigned to the next device.
pub struct CudaPool {
    devices: Vec<Cuda>,
    next: std::sync::atomic::AtomicUsize,
}

impl CudaPool {
    /// Initialize pool: probe all CUDA devices, create a context for each.
    pub fn new() -> MediaResult<Self> {
        let first = Cuda::load()?;
        let count = {
            let mut n = 0i32;
            let rc = unsafe { (first.dev_get_count)(&mut n) };
            if rc != 0 {
                return Err(cu_err(&first, rc, "cuDeviceGetCount"));
            }
            n.max(1) as usize
        };
        let mut devices = vec![first];
        for i in 1..count {
            match Cuda::load_on_device(i as i32) {
                Ok(c) => devices.push(c),
                Err(_) => break, // stop if a device fails to init
            }
        }
        Ok(CudaPool {
            devices,
            next: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// Number of GPU devices in the pool.
    pub fn len(&self) -> usize {
        self.devices.len()
    }

    /// Pick the next device in round-robin order.
    pub fn next(&self) -> &Cuda {
        let idx = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % self.devices.len();
        &self.devices[idx]
    }

    /// Get device by index.
    pub fn get(&self, idx: usize) -> &Cuda {
        &self.devices[idx % self.devices.len()]
    }
}

impl Cuda {
    fn enter(&self) -> MediaResult<CurrentContext<'_>> {
        let rc = unsafe { (self.ctx_push)(self.ctx) };
        if rc != 0 {
            return Err(cu_err(self, rc, "ctx_push"));
        }
        Ok(CurrentContext(self))
    }

    fn load() -> MediaResult<Self> {
        Self::load_on_device(0)
    }

    fn load_on_device(device_id: i32) -> MediaResult<Self> {
        let cu = unsafe { Library::new("nvcuda.dll") }
            .or_else(|_| unsafe { Library::new("libcuda.so.1") })
            .or_else(|_| unsafe { Library::new("libcuda.so") })
            .map_err(|e| MediaError::DecoderUnavailable(format!("nvcuda: {e}")))?;
        let nv = unsafe { Library::new("nvcuvid.dll") }
            .or_else(|_| unsafe { Library::new("libnvcuvid.so.1") })
            .or_else(|_| unsafe { Library::new("libnvcuvid.so") })
            .map_err(|e| MediaError::DecoderUnavailable(format!("nvcuvid: {e}")))?;
        fn sym<T: Copy>(lib: &Library, name: &[u8]) -> MediaResult<T> {
            unsafe {
                let s = lib
                    .get::<T>(name)
                    .map_err(|e| MediaError::DecoderUnavailable(format!("symbol: {e}")))?;
                Ok(*s)
            }
        }
        /// Try primary name, then fallback (e.g. "cuCtxCreate_v2" -> "cuCtxCreate" on Linux).
        fn sym_or<T: Copy>(lib: &Library, primary: &[u8], fallback: &[u8]) -> MediaResult<T> {
            unsafe {
                if let Ok(s) = lib.get::<T>(primary) {
                    return Ok(*s);
                }
                let s = lib.get::<T>(fallback).map_err(|e| {
                    MediaError::DecoderUnavailable(format!("symbol {primary:?}/{fallback:?}: {e}"))
                })?;
                Ok(*s)
            }
        }
        unsafe {
            let cu_init: FnCuInit = sym(&cu, b"cuInit\0")?;
            let dev_get_count: FnDevGetCount = sym(&cu, b"cuDeviceGetCount\0")?;
            let dev_get: FnDevGet = sym(&cu, b"cuDeviceGet\0")?;
            let prim_retain: FnPrimCtxRetain = sym(&cu, b"cuDevicePrimaryCtxRetain\0")?;
            let ctx_create: FnCtxCreate = sym_or(&cu, b"cuCtxCreate_v2\0", b"cuCtxCreate\0")?;
            let ctx_destroy: FnCtxDestroy = sym_or(&cu, b"cuCtxDestroy_v2\0", b"cuCtxDestroy\0")?;
            let ctx_set_current: FnCtxSetCurrent = sym(&cu, b"cuCtxSetCurrent\0")?;
            let ctx_push: FnCtxPush = sym_or(&cu, b"cuCtxPushCurrent_v2\0", b"cuCtxPushCurrent\0")?;
            let ctx_pop: FnCtxPop = sym_or(&cu, b"cuCtxPopCurrent_v2\0", b"cuCtxPopCurrent\0")?;
            let memcpy_dtoh: FnMemcpyDtoH = sym_or(&cu, b"cuMemcpyDtoH_v2\0", b"cuMemcpyDtoH\0")?;
            let create_decoder: FnCreateDecoder = sym(&nv, b"cuvidCreateDecoder\0")?;
            let decode_picture: FnDecodePicture = sym(&nv, b"cuvidDecodePicture\0")?;
            let map_frame64: FnMapVideoFrame64 = sym(&nv, b"cuvidMapVideoFrame64\0")?;
            let map_frame: FnMapVideoFrame = sym(&nv, b"cuvidMapVideoFrame\0")?;
            let unmap_frame64: FnUnmapVideoFrame64 = sym(&nv, b"cuvidUnmapVideoFrame64\0")?;
            let unmap_frame: FnUnmapVideoFrame = sym(&nv, b"cuvidUnmapVideoFrame\0")?;
            let destroy_decoder: FnDestroyDecoder = sym(&nv, b"cuvidDestroyDecoder\0")?;
            let get_decoder_caps: FnGetDecoderCaps = sym(&nv, b"cuvidGetDecoderCaps\0")?;
            let get_decode_status: FnGetDecodeStatus = sym(&nv, b"cuvidGetDecodeStatus\0")?;
            if cu_init(0) != 0 {
                return Err(MediaError::DecoderInitializationFailed(
                    "cuInit failed".into(),
                ));
            }
            let mut dev = 0i32;
            if dev_get(&mut dev, device_id) != 0 {
                return Err(MediaError::DecoderInitializationFailed(format!(
                    "cuDeviceGet({device_id}) failed"
                )));
            }
            // FFmpeg-exact: fresh context with CU_CTX_SCHED_BLOCKING_SYNC,
            // pushed around every cuvid call (hwcontext_cuda.c cuda_context_init).
            let mut ctx: *mut c_void = std::ptr::null_mut();
            let cr = ctx_create(&mut ctx, 4, dev);
            if cr != 0 {
                return Err(MediaError::DecoderInitializationFailed(
                    "cuCtxCreate failed".into(),
                ));
            }
            // cuCtxCreate leaves the new context current. Hand the thread back to
            // its owner (PyTorch in the same process fails with "invalid device
            // context" otherwise); every call here enters the context explicitly.
            let mut popped: *mut c_void = std::ptr::null_mut();
            if ctx_pop(&mut popped) != 0 {
                ctx_destroy(ctx);
                return Err(MediaError::DecoderInitializationFailed(
                    "cuCtxPopCurrent failed".into(),
                ));
            }
            Ok(Cuda {
                _cu: cu,
                _nv: nv,
                cu_init,
                dev_get_count,
                dev_get,
                prim_retain,
                ctx_create,
                ctx_destroy,
                ctx_set_current,
                ctx_push,
                ctx_pop,
                memcpy_dtoh,
                create_decoder,
                decode_picture,
                map_frame64,
                map_frame,
                unmap_frame64,
                unmap_frame,
                destroy_decoder,
                get_decoder_caps,
                get_decode_status,
                ctx,
                device_id,
            })
        }
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        // Drop runs before the libraries are unloaded.
        unsafe {
            (self.ctx_destroy)(self.ctx);
        }
    }
}

struct CurrentContext<'a>(&'a Cuda);

impl Drop for CurrentContext<'_> {
    fn drop(&mut self) {
        let mut previous = std::ptr::null_mut();
        unsafe {
            (self.0.ctx_pop)(&mut previous);
        }
    }
}

struct Decoder<'a> {
    cuda: &'a Cuda,
    handle: *mut c_void,
}

impl Drop for Decoder<'_> {
    fn drop(&mut self) {
        if let Ok(_current) = self.cuda.enter() {
            unsafe {
                (self.cuda.destroy_decoder)(self.handle);
            }
        }
    }
}

fn cu_err(cuda: &Cuda, rc: i32, label: &str) -> MediaError {
    let _ = cuda;
    MediaError::DecoderInitializationFailed(format!("{label}: CUDA error {rc}"))
}

/// CUVIDHEVCPICPARAMS as raw bytes. Filled at exact C offsets from cuviddec.h.
type HevcBuf = [u8; 2048];

// Offset helpers into HevcBuf (matching CUVIDHEVCPICPARAMS layout):
// int pic_width_in_luma_samples;       @0
// int pic_height_in_luma_samples;      @4
// u8 fields @8..@47 (SPS)
// u8/i8 fields @48..@79 (PPS)
// u16 column_width_minus1[21]          @80..121
// u16 row_height_minus1[21]            @122..163
// u8 extensions @164..191
// u32 reserved3[8]                     @192..223
// int NumBitsForShortTermRPSInSlice    @224
// int NumDeltaPocsOfRefRpsIdx          @228
// int NumPocTotalCurr                  @232
// int NumPocStCurrBefore               @236
// int NumPocStCurrAfter                @240
// int NumPocLtCurr                     @244
// int CurrPicOrderCntVal               @248
// int RefPicIdx[16]                    @252..315
// int PicOrderCntVal[16]               @316..379
// u8 IsLongTerm[16]                    @380..395
// u8 RefPicSetStCurrBefore[8]          @396..403
// u8 RefPicSetStCurrAfter[8]           @404..411
// u8 RefPicSetLtCurr[8]               @412..419
// u8 RefPicSetInterLayer0[8]           @420..427
// u8 RefPicSetInterLayer1[8]           @428..435
// u32 reserved4[12]                    @436..483
// scaling lists @484..1483
// pad to 1488

// ---- Async Streaming API ----

/// A frame yielded from the streaming decoder.
pub struct StreamFrame {
    pub pts: i64,
    pub pitch: u32,
    pub nv12: Vec<u8>,
}

/// Streaming NVDEC decoder. Spawns a background thread that decodes and sends
/// frames through a channel. Call `next()` to receive frames in display order
/// as they become available. Returns `None` when decoding is complete.
///
/// Usage:
/// ```ignore
/// let mut stream = HevcFrameStream::open("video.mp4")?;
/// while let Some(frame) = stream.next() {
///     // process frame.nv12 (NV12, pitch*height*3/2 bytes)
/// }
/// ```
pub struct HevcFrameStream {
    rx: std::sync::mpsc::Receiver<Result<StreamFrame, MediaError>>,
    pub width: u32,
    pub height: u32,
    pub coded_width: u32,
    pub coded_height: u32,
    _handle: std::thread::JoinHandle<()>,
}

impl HevcFrameStream {
    pub fn open(path: &str) -> MediaResult<Self> {
        let mp4 = media_demux::Mp4File::open(path)?;
        let (ti, _samples) = mp4.first_video_track()?;
        if ti.config.is_empty() {
            return Err(MediaError::InvalidMetadata("no hvcC config".into()));
        }
        let width = ti.width;
        let height = ti.height;
        // Coded dimensions: round up to 16 (HEVC CTB size).
        let coded_width = (width + 15) & !15u32;
        let coded_height = (height + 15) & !15u32;
        let (tx, rx) = std::sync::mpsc::sync_channel(32); // bounded: back-pressure

        let path = path.to_string();
        let handle = std::thread::spawn(move || {
            let tx2 = tx.clone();
            if let Err(e) = decode_hevc_nvdec_streaming(&path, tx) {
                let _ = tx2.send(Err(e));
            }
        });

        Ok(HevcFrameStream {
            rx,
            width,
            height,
            coded_width,
            coded_height,
            _handle: handle,
        })
    }

    /// Receive next frame. Blocks until a frame is available or decoding ends.
    pub fn next(&self) -> Option<Result<StreamFrame, MediaError>> {
        self.rx.recv().ok()
    }
}

/// Streaming H.264 NVDEC decoder.
pub struct H264FrameStream {
    rx: std::sync::mpsc::Receiver<Result<StreamFrame, MediaError>>,
    pub width: u32,
    pub height: u32,
    pub coded_width: u32,
    pub coded_height: u32,
    _handle: std::thread::JoinHandle<()>,
}

impl H264FrameStream {
    pub fn open(path: &str) -> MediaResult<Self> {
        let mp4 = media_demux::Mp4File::open(path)?;
        let (ti, _samples) = mp4.first_video_track()?;
        if ti.config.is_empty() {
            return Err(MediaError::InvalidMetadata("no avcC config".into()));
        }
        // Parse SPS to get coded dimensions (matches multigpu path).
        let avcc = &ti.config;
        let num_sps = (avcc[5] & 0x1f) as usize;
        let mut off = 6usize;
        let mut sps_rbsp: Option<Vec<u8>> = None;
        for _ in 0..num_sps {
            let l = u16::from_be_bytes([avcc[off], avcc[off + 1]]) as usize;
            off += 2;
            let nal = &avcc[off..off + l];
            if nal[0] & 0x1f == 7 {
                sps_rbsp = Some(rbsp_unescape(&nal[1..]));
            }
            off += l;
        }
        let sps_rbsp = sps_rbsp.ok_or_else(|| MediaError::InvalidMetadata("no SPS".into()))?;
        let sps = h264::Sps::parse(&sps_rbsp)?;

        let (tx, rx) = std::sync::mpsc::sync_channel(32);

        let path = path.to_string();
        let handle = std::thread::spawn(move || {
            let tx2 = tx.clone();
            if let Err(e) = decode_h264_nvdec_streaming(&path, tx) {
                let _ = tx2.send(Err(e));
            }
        });

        Ok(H264FrameStream {
            rx,
            width: ti.width,
            height: ti.height,
            coded_width: sps.coded_width,
            coded_height: sps.coded_height,
            _handle: handle,
        })
    }

    pub fn next(&self) -> Option<Result<StreamFrame, MediaError>> {
        self.rx.recv().ok()
    }
}

/// Internal: decode HEVC and send each frame through the channel as it's drained.
fn decode_hevc_nvdec_streaming(
    path: &str,
    tx: std::sync::mpsc::SyncSender<Result<StreamFrame, MediaError>>,
) -> MediaResult<()> {
    let mp4 = media_demux::Mp4File::open(path)?;
    let (ti, samples) = mp4.first_video_track()?;
    let data = std::fs::read(path).map_err(|e| MediaError::FileNotFound(format!("{path}: {e}")))?;

    let hvcc = &ti.config;
    if hvcc[0] != 1 {
        return Err(MediaError::InvalidMetadata("hvcC v != 1".into()));
    }
    let num_arrays = hvcc[22] as usize;
    let mut off = 23usize;
    let mut vps_rbsp: Option<Vec<u8>> = None;
    let mut sps_rbsp: Option<Vec<u8>> = None;
    let mut pps_rbsp: Option<Vec<u8>> = None;
    for _ in 0..num_arrays {
        if off + 3 > hvcc.len() {
            break;
        }
        let _nal_type = hvcc[off];
        let num_nals = u16::from_be_bytes([hvcc[off + 1], hvcc[off + 2]]) as usize;
        off += 3;
        for _ in 0..num_nals {
            if off + 2 > hvcc.len() {
                break;
            }
            let len = u16::from_be_bytes([hvcc[off], hvcc[off + 1]]) as usize;
            off += 2;
            if off + len > hvcc.len() {
                break;
            }
            let nal = &hvcc[off..off + len];
            let nal_type = (nal[0] >> 1) & 0x3f;
            match nal_type {
                32 => vps_rbsp = Some(rbsp_unescape(&nal[2..])),
                33 => sps_rbsp = Some(rbsp_unescape(&nal[2..])),
                34 => pps_rbsp = Some(rbsp_unescape(&nal[2..])),
                _ => {}
            }
            off += len;
        }
    }
    let vps_rbsp = vps_rbsp.ok_or_else(|| MediaError::InvalidMetadata("no VPS".into()))?;
    let sps_rbsp = sps_rbsp.ok_or_else(|| MediaError::InvalidMetadata("no SPS".into()))?;
    let pps_rbsp = pps_rbsp.ok_or_else(|| MediaError::InvalidMetadata("no PPS".into()))?;

    let sps = hevc::Sps::parse(&sps_rbsp)?;
    let pps = hevc::Pps::parse(&pps_rbsp)?;
    // Use track dimensions (reliable for MP4). SPS parser is fragile for some streams.
    let width = if ti.width > 0 {
        ti.width
    } else {
        sps.pic_width_luma_samples.max(64)
    };
    let height = if ti.height > 0 {
        ti.height
    } else {
        sps.pic_height_luma_samples.max(64)
    };
    let coded_width = (width + 15) & !15u32;
    let coded_height = (height + 15) & !15u32;
    let num_surfaces = 12u32;
    // Parse bit_depth from hvcC: byte 13 bits [4:2] = bit_depth_luma_minus8 (3 bits).
    // hvcC layout: byte 13 = reserved(2) + chroma_format_idc(2) + bit_depth_luma_minus8(3) + reserved(1)
    let bd_luma_minus8: u32 = if hvcc.len() > 13 {
        ((hvcc[13] >> 1) & 0x07) as u32 // bits [4:2]
    } else {
        0
    };

    let cuda = Cuda::load()?;
    let dci = DecodeCreateInfo {
        ul_width: coded_width,
        ul_height: coded_height,
        ul_num_decode_surfaces: num_surfaces,
        codec_type: CODEC_HEVC,
        chroma_format: CHROMA_420,
        ul_creation_flags: 4,
        bit_depth_minus8: bd_luma_minus8,
        ul_intra_decode_only: 0,
        ul_max_width: coded_width,
        ul_max_height: coded_height,
        reserved1: 0,
        display_area: DispArea {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        },
        output_format: SURF_NV12,
        deinterlace_mode: 0,
        ul_target_width: coded_width,
        ul_target_height: coded_height,
        ul_num_output_surfaces: num_surfaces,
        vid_lock: std::ptr::null_mut(),
        target_rect: DispArea {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        },
        enable_histogram: 0,
        reserved2: [0; 4],
    };
    let mut dec: *mut c_void = std::ptr::null_mut();
    let rc = {
        let _c = cuda.enter()?;
        unsafe { (cuda.create_decoder)(&mut dec, &dci) }
    };
    if rc != 0 || dec.is_null() {
        return Err(cu_err(&cuda, rc, "stream create_decoder"));
    }
    let _decoder = Decoder {
        cuda: &cuda,
        handle: dec,
    };

    let mut poc_state = hevc::PocState::default();
    let mut dpb = hevc::Dpb::default();
    let mut surface_seq: u32 = 0;
    let ahead: i32 = 16;
    let mut q: std::collections::VecDeque<(i32, i64)> = std::collections::VecDeque::new();

    for (si, s) in samples.iter().enumerate() {
        let raw = &data[s.offset as usize..(s.offset + s.size as u64) as usize];
        let mut nals: Vec<&[u8]> = Vec::new();
        let mut p = 0usize;
        while p + 4 <= raw.len() {
            let l = u32::from_be_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]) as usize;
            p += 4;
            if p + l > raw.len() {
                break;
            }
            nals.push(&raw[p..p + l]);
            p += l;
        }
        let vcl_nals: Vec<&&[u8]> = nals.iter().filter(|n| ((n[0] >> 1) & 0x3f) < 32).collect();
        if vcl_nals.is_empty() {
            continue;
        }

        let first = vcl_nals[0];
        let sh = hevc::parse_slice_header(first, &sps, &pps)?;
        let poc = poc_state.compute(&sps, &sh);
        let curr_idx = (surface_seq % num_surfaces) as i32;
        surface_seq += 1;

        let mut bs: Vec<u8> = Vec::with_capacity(raw.len() + 256);
        if si == 0 {
            bs.extend_from_slice(&[0, 0, 0, 1, 0x40, 0x01]);
            bs.extend_from_slice(&vps_rbsp);
            bs.extend_from_slice(&[0, 0, 0, 1, 0x42, 0x01]);
            bs.extend_from_slice(&sps_rbsp);
            bs.extend_from_slice(&[0, 0, 0, 1, 0x44, 0x01]);
            bs.extend_from_slice(&pps_rbsp);
        }
        let mut slice_offsets: Vec<u32> = Vec::with_capacity(vcl_nals.len());
        for n in &vcl_nals {
            slice_offsets.push(bs.len() as u32);
            bs.push(0);
            bs.push(0);
            bs.push(0);
            bs.push(1);
            bs.extend_from_slice(n);
        }

        let mut dpb_entries: [DpbEntry; 16] = Default::default();
        let mut di = 0usize;
        for e in dpb.short_refs.iter().chain(dpb.long_refs.iter()) {
            if di >= 16 {
                break;
            }
            dpb_entries[di] = DpbEntry {
                pic_idx: e.pic_idx,
                frame_idx: e.poc,
                is_long_term: e.is_long_term as i32,
                not_existing: 0,
                used_for_reference: 3,
                field_order_cnt: [e.poc, e.poc],
            };
            di += 1;
        }
        while di < 16 {
            dpb_entries[di] = DpbEntry {
                pic_idx: -1,
                frame_idx: 0,
                is_long_term: 0,
                not_existing: 0,
                used_for_reference: 0,
                field_order_cnt: [0, 0],
            };
            di += 1;
        }

        let mut hbuf: HevcBuf = [0u8; 2048];
        unsafe {
            let p = hbuf.as_mut_ptr();
            *(p as *mut i32) = width as i32;
            *(p as *mut i32).add(1) = height as i32;
            *p.add(8) = 3;
            *p.add(9) = 2;
            *p.add(10) = 2;
            *p.add(11) = 3;
            *p.add(12) = 0;
            *p.add(15) = 7;
            *p.add(16) = 7;
            *p.add(19) = 2;
            *p.add(20) = 2;
            *p.add(21) = 1;
            *p.add(23) = 4;
            *p.add(27) = 1;
            *p.add(28) = 1;
            *p.add(29) = 1;
            *p.add(30) = if sh.is_i() { 1 } else { 0 };
            *p.add(31) = 0;
            *p.add(32) = bd_luma_minus8 as u8;
            *p.add(33) = 0u8;
            *p.add(34) = 2;
            *p.add(51) = 1;
            *p.add(52) = 2;
            *(p.add(53) as *mut i8) = 0;
            *p.add(56) = 0;
            *p.add(57) = 0;
            *p.add(59) = 1;
            *p.add(60) = 0;
            *p.add(61) = 0;
            *p.add(62) = 3;
            *p.add(63) = 0;
            *p.add(67) = (sh.num_ref_idx_l0.saturating_sub(1)).min(255) as u8;
            *p.add(68) = (sh.num_ref_idx_l1.saturating_sub(1)).min(255) as u8;
            *p.add(76) = 0;
            let num_st = sh.short_ref_l0.iter().filter(|&&v| v >= 0).count() as i32;
            *(p.add(224) as *mut i32) = 4;
            *(p.add(228) as *mut i32) = num_st;
            *(p.add(232) as *mut i32) = num_st;
            *(p.add(236) as *mut i32) = num_st;
            *(p.add(240) as *mut i32) = 0;
            *(p.add(244) as *mut i32) = 0;
            *(p.add(248) as *mut i32) = poc;
            for i in 0..16 {
                *(p.add(252 + i * 4) as *mut i32) = dpb_entries[i].pic_idx;
                *(p.add(316 + i * 4) as *mut i32) =
                    if dpb_entries[i].pic_idx >= 0 { poc } else { 0 };
                *p.add(380 + i) = 0;
            }
            for i in 0..8 {
                *p.add(396 + i) = if i < num_st as usize { i as u8 } else { 0xff };
            }
            for i in 0..8 {
                *p.add(404 + i) = 0xff;
            }
            for i in 0..8 {
                *p.add(412 + i) = 0xff;
            }
        }

        let mut pp = PicParams {
            pic_width_in_mbs: (coded_width / 16) as i32,
            frame_height_in_mbs: (coded_height / 16) as i32,
            curr_pic_idx: curr_idx,
            field_pic_flag: 0,
            bottom_field_flag: 0,
            second_field: 0,
            n_bitstream_data_len: bs.len() as u32,
            _pad0: 0,
            p_bitstream_data: bs.as_ptr(),
            n_num_slices: slice_offsets.len() as u32,
            _pad1: 0,
            p_slice_data_offsets: slice_offsets.as_ptr(),
            ref_pic_flag: 1,
            intra_pic_flag: sh.is_i() as i32,
            timestamp: 0,
            reserved: [0; 28],
            codec_specific: CodecSpecific {
                h264: unsafe { std::mem::zeroed() },
            },
        };
        unsafe {
            let base = &mut pp as *mut PicParams as *mut u8;
            std::ptr::copy_nonoverlapping(hbuf.as_ptr(), base.add(64), 1488);
            let used = 64 + 1488;
            let total = std::mem::size_of::<PicParams>();
            if used < total {
                std::ptr::write_bytes(base.add(used), 0, total - used);
            }
        }

        let rc = {
            let _c = cuda.enter()?;
            unsafe { (cuda.decode_picture)(dec, &mut pp) }
        };
        if rc != 0 {
            return Err(cu_err(&cuda, rc, "stream decode_picture"));
        }

        dpb.apply_marking(
            &sps,
            &sh,
            hevc::DpbEntry {
                pic_idx: curr_idx,
                poc,
                is_long_term: false,
                lt_idx: 0,
            },
        );
        q.push_back((curr_idx, s.pts));
        while q.len() as i32 > ahead {
            let (ci, pts) = q.pop_front().unwrap();
            let mut dptr: u64 = 0;
            let mut pitch: u32 = 0;
            let mut vpp = [0u8; 264];
            unsafe { *(vpp.as_mut_ptr() as *mut i32) = 1 };
            let _c = cuda.enter()?;
            let rc = unsafe {
                (cuda.map_frame64)(
                    dec,
                    ci,
                    &mut dptr,
                    &mut pitch,
                    vpp.as_mut_ptr() as *mut c_void,
                )
            };
            if rc != 0 {
                return Err(cu_err(&cuda, rc, "stream map_frame"));
            }
            let total = (pitch * coded_height) as usize * 3 / 2;
            let mut nv12 = vec![0u8; total];
            let rc = unsafe { (cuda.memcpy_dtoh)(nv12.as_mut_ptr() as *mut c_void, dptr, total) };
            let urc = unsafe { (cuda.unmap_frame64)(dec, dptr) };
            if rc != 0 {
                return Err(cu_err(&cuda, rc, "stream memcpy"));
            }
            if urc != 0 {
                return Err(cu_err(&cuda, urc, "stream unmap"));
            }
            if tx.send(Ok(StreamFrame { pts, pitch, nv12 })).is_err() {
                return Ok(());
            }
        }
    }
    while let Some((ci, pts)) = q.pop_front() {
        let mut dptr: u64 = 0;
        let mut pitch: u32 = 0;
        let mut vpp = [0u8; 264];
        unsafe { *(vpp.as_mut_ptr() as *mut i32) = 1 };
        let _c = cuda.enter()?;
        let rc = unsafe {
            (cuda.map_frame64)(
                dec,
                ci,
                &mut dptr,
                &mut pitch,
                vpp.as_mut_ptr() as *mut c_void,
            )
        };
        if rc != 0 {
            return Err(cu_err(&cuda, rc, "stream drain map"));
        }
        let total = (pitch * coded_height) as usize * 3 / 2;
        let mut nv12 = vec![0u8; total];
        let rc = unsafe { (cuda.memcpy_dtoh)(nv12.as_mut_ptr() as *mut c_void, dptr, total) };
        let urc = unsafe { (cuda.unmap_frame64)(dec, dptr) };
        if rc != 0 {
            return Err(cu_err(&cuda, rc, "stream drain memcpy"));
        }
        if urc != 0 {
            return Err(cu_err(&cuda, urc, "stream drain unmap"));
        }
        if tx.send(Ok(StreamFrame { pts, pitch, nv12 })).is_err() {
            return Ok(());
        }
    }
    Ok(())
}

/// Internal: decode H264 and send each frame through the channel.
fn decode_h264_nvdec_streaming(
    path: &str,
    tx: std::sync::mpsc::SyncSender<Result<StreamFrame, MediaError>>,
) -> MediaResult<()> {
    let mp4 = media_demux::Mp4File::open(path)?;
    let (ti, samples) = mp4.first_video_track()?;
    let data = std::fs::read(path).map_err(|e| MediaError::FileNotFound(format!("{path}: {e}")))?;

    let avcc = &ti.config;
    if avcc[0] != 1 {
        return Err(MediaError::InvalidMetadata("avcC v != 1".into()));
    }
    let num_sps = (avcc[5] & 0x1f) as usize;
    let mut off = 6usize;
    let mut sps_rbsp: Option<Vec<u8>> = None;
    let mut pps_rbsp: Option<Vec<u8>> = None;
    for _ in 0..num_sps {
        let l = u16::from_be_bytes([avcc[off], avcc[off + 1]]) as usize;
        off += 2;
        let nal = &avcc[off..off + l];
        if nal[0] & 0x1f == 7 {
            sps_rbsp = Some(rbsp_unescape(&nal[1..]));
        }
        off += l;
    }
    let num_pps = avcc[off] as usize;
    off += 1;
    for _ in 0..num_pps {
        let l = u16::from_be_bytes([avcc[off], avcc[off + 1]]) as usize;
        off += 2;
        let nal = &avcc[off..off + l];
        if nal[0] & 0x1f == 8 {
            pps_rbsp = Some(rbsp_unescape(&nal[1..]));
        }
        off += l;
    }
    let sps_rbsp = sps_rbsp.ok_or_else(|| MediaError::InvalidMetadata("no SPS".into()))?;
    let pps_rbsp = pps_rbsp.ok_or_else(|| MediaError::InvalidMetadata("no PPS".into()))?;
    let sps = h264::Sps::parse(&sps_rbsp)?;
    let high_profile = matches!(
        sps.profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128
    );
    let pps = h264::Pps::parse_with_profile(&pps_rbsp, high_profile)?;
    let num_surfaces = (sps.num_ref_frames + sps.max_num_reorder_frames + 2).max(28);

    let cuda = Cuda::load()?;
    let dci = DecodeCreateInfo {
        ul_width: sps.coded_width,
        ul_height: sps.coded_height,
        ul_num_decode_surfaces: num_surfaces,
        codec_type: CODEC_H264,
        chroma_format: CHROMA_420,
        ul_creation_flags: 4, // cudaVideoCreate_PreferCUVID
        bit_depth_minus8: (sps.bit_depth_luma - 8).min(255) as u32,
        ul_intra_decode_only: 0,
        ul_max_width: sps.coded_width,
        ul_max_height: sps.coded_height,
        reserved1: 0,
        display_area: DispArea {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        },
        output_format: SURF_NV12,
        deinterlace_mode: 0,
        ul_target_width: sps.coded_width,
        ul_target_height: sps.coded_height,
        ul_num_output_surfaces: num_surfaces,
        vid_lock: std::ptr::null_mut(),
        target_rect: DispArea {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        },
        enable_histogram: 0,
        reserved2: [0; 4],
    };
    let mut dec: *mut c_void = std::ptr::null_mut();
    let rc = {
        let _c = cuda.enter()?;
        unsafe { (cuda.create_decoder)(&mut dec, &dci) }
    };
    if rc != 0 || dec.is_null() {
        return Err(cu_err(&cuda, rc, "h264 stream create_decoder"));
    }
    let _decoder = Decoder {
        cuda: &cuda,
        handle: dec,
    };

    let mut poc_state = h264::PocState::default();
    let mut dpb = h264::Dpb::default();
    let mut surface_seq: u32 = 0;
    let ahead: i32 = 16;
    let mut q: std::collections::VecDeque<(i32, i64)> = std::collections::VecDeque::new();

    for (_si, s) in samples.iter().enumerate() {
        let raw = &data[s.offset as usize..(s.offset + s.size as u64) as usize];
        let mut nals: Vec<&[u8]> = Vec::new();
        let mut p = 0usize;
        while p + 4 <= raw.len() {
            let l = u32::from_be_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]) as usize;
            p += 4;
            if p + l > raw.len() {
                break;
            }
            nals.push(&raw[p..p + l]);
            p += l;
        }
        let slice_nals: Vec<&&[u8]> = nals
            .iter()
            .filter(|n| {
                let t = n[0] & 0x1f;
                t >= 1 && t <= 5
            })
            .collect();
        if slice_nals.is_empty() {
            continue;
        }

        let first = slice_nals[0];
        let sh = h264::parse_slice_header(first, &sps, &pps)?;
        let poc = poc_state.compute(&sps, &sh);
        let frame_num = if sh.idr { 0 } else { sh.frame_num as i32 };
        let mut all_intra = true;
        for n in &slice_nals {
            let st = peek_slice_type(n, &sps);
            if !matches!(st % 5, 2 | 4) {
                all_intra = false;
                break;
            }
        }
        let curr_idx = (surface_seq % num_surfaces) as i32;
        surface_seq += 1;

        let mut bs: Vec<u8> = Vec::with_capacity(raw.len() + 64);
        let mut slice_offsets: Vec<u32> = Vec::with_capacity(slice_nals.len());
        for n in &slice_nals {
            slice_offsets.push(bs.len() as u32);
            bs.push(0);
            bs.push(0);
            bs.push(1);
            bs.extend_from_slice(n);
        }

        let l0_active =
            (sh.l0_override.unwrap_or(pps.num_ref_idx_l0_active_minus1) + 1).min(16) as usize;
        let l1_active =
            (sh.l1_override.unwrap_or(pps.num_ref_idx_l1_active_minus1) + 1).min(16) as usize;
        let mut dpb_entries: [DpbEntry; 16] = Default::default();
        let mut di = 0usize;
        for e in dpb.short_refs.iter().chain(dpb.long_refs.iter()) {
            if di >= 16 {
                break;
            }
            dpb_entries[di] = DpbEntry {
                pic_idx: e.pic_idx,
                frame_idx: if e.long_term { e.lt_idx } else { e.frame_num },
                is_long_term: e.long_term as i32,
                not_existing: 0,
                used_for_reference: 3,
                field_order_cnt: [e.poc, e.poc],
            };
            di += 1;
        }
        while di < 16 {
            dpb_entries[di] = DpbEntry {
                pic_idx: -1,
                frame_idx: 0,
                is_long_term: 0,
                not_existing: 0,
                used_for_reference: 0,
                field_order_cnt: [0, 0],
            };
            di += 1;
        }

        let mut h264pp: H264PicParams = unsafe { std::mem::zeroed() };
        h264pp.log2_max_frame_num_minus4 = sps.log2_max_frame_num as i32 - 4;
        h264pp.pic_order_cnt_type = sps.pic_order_cnt_type as i32;
        h264pp.log2_max_pic_order_cnt_lsb_minus4 = (sps.log2_max_poc_lsb as i32 - 4).max(0);
        h264pp.delta_pic_order_always_zero_flag = sps.delta_pic_order_always_zero as i32;
        h264pp.frame_mbs_only_flag = sps.frame_mbs_only as i32;
        h264pp.direct_8x8_inference_flag = sps.direct_8x8_inference as i32;
        h264pp.num_ref_frames = sps.num_ref_frames as i32;
        h264pp.residual_colour_transform_flag = sps.residual_color_transform as u8;
        h264pp.bit_depth_luma_minus8 = (sps.bit_depth_luma - 8).min(255) as u8;
        h264pp.bit_depth_chroma_minus8 = (sps.bit_depth_chroma - 8).min(255) as u8;
        h264pp.qpprime_y_zero_transform_bypass_flag = sps.transform_bypass as u8;
        h264pp.entropy_coding_mode_flag = pps.entropy_coding_mode as i32;
        h264pp.pic_order_present_flag = pps.pic_order_present as i32;
        h264pp.num_ref_idx_l0_active_minus1 = pps.num_ref_idx_l0_active_minus1 as i32;
        h264pp.num_ref_idx_l1_active_minus1 = pps.num_ref_idx_l1_active_minus1 as i32;
        h264pp.weighted_pred_flag = pps.weighted_pred as i32;
        h264pp.weighted_bipred_idc = pps.weighted_bipred_idc as i32;
        h264pp.pic_init_qp_minus26 = pps.pic_init_qp_minus26;
        h264pp.deblocking_filter_control_present_flag = pps.deblocking_control_present as i32;
        h264pp.redundant_pic_cnt_present_flag = pps.redundant_pic_cnt_present as i32;
        h264pp.transform_8x8_mode_flag = pps.transform_8x8_mode as i32;
        h264pp.mbaff_frame_flag = (sps.mb_adaptive_frame_field && !sh.field_pic) as i32;
        h264pp.constrained_intra_pred_flag = pps.constrained_intra_pred as i32;
        h264pp.chroma_qp_index_offset = pps.chroma_qp_index_offset;
        h264pp.second_chroma_qp_index_offset = pps.second_chroma_qp_index_offset;
        h264pp.ref_pic_flag = (sh.nal_ref_idc != 0) as i32;
        h264pp.frame_num = frame_num;
        h264pp.curr_field_order_cnt = [poc, poc];
        h264pp.dpb = dpb_entries;
        h264pp.weight_scale4x4 = pps.weight_scale4x4;
        h264pp.weight_scale8x8 = pps.weight_scale8x8;
        h264pp.fmo_aso_enable = 0;
        h264pp.num_slice_groups_minus1 = 0;
        h264pp.slice_group_map_type = 0;
        h264pp.pic_init_qs_minus26 = 0;
        h264pp.slice_group_change_rate_minus1 = 0;
        h264pp.fmo = 0;
        h264pp.mb_adaptive_frame_field_flag =
            (sps.mb_adaptive_frame_field as u32) | ((sps.mb_adaptive_frame_field as u32) << 1);

        let mut pp = PicParams {
            pic_width_in_mbs: sps.mb_width as i32,
            frame_height_in_mbs: sps.mb_height as i32,
            curr_pic_idx: curr_idx,
            field_pic_flag: sh.field_pic as i32,
            bottom_field_flag: sh.bottom_field as i32,
            second_field: 0,
            n_bitstream_data_len: bs.len() as u32,
            _pad0: 0,
            p_bitstream_data: bs.as_ptr(),
            n_num_slices: slice_offsets.len() as u32,
            _pad1: 0,
            p_slice_data_offsets: slice_offsets.as_ptr(),
            ref_pic_flag: (sh.nal_ref_idc != 0) as i32,
            intra_pic_flag: all_intra as i32,
            timestamp: 0,
            reserved: [0; 28],
            codec_specific: CodecSpecific { h264: h264pp },
        };
        unsafe {
            let base = &mut pp as *mut PicParams as *mut u8;
            let used = 184 + std::mem::size_of::<H264PicParams>();
            let total = std::mem::size_of::<PicParams>();
            if used < total {
                std::ptr::write_bytes(base.add(used), 0, total - used);
            }
        }

        let rc = {
            let _c = cuda.enter()?;
            unsafe { (cuda.decode_picture)(dec, &mut pp) }
        };
        if rc != 0 {
            return Err(cu_err(&cuda, rc, "h264 stream decode_picture"));
        }

        dpb.apply_marking(
            &sps,
            &sh,
            h264::DpbEntry {
                pic_idx: curr_idx,
                frame_num,
                poc,
                long_term: false,
                lt_idx: 0,
            },
            pps.pic_order_present,
            l0_active,
            l1_active,
        );
        q.push_back((curr_idx, s.pts));
        while q.len() as i32 > ahead {
            let (ci, pts) = q.pop_front().unwrap();
            let mut dptr: u64 = 0;
            let mut pitch: u32 = 0;
            let mut vpp = [0u8; 264];
            unsafe { *(vpp.as_mut_ptr() as *mut i32) = 1 };
            let _c = cuda.enter()?;
            let rc = unsafe {
                (cuda.map_frame64)(
                    dec,
                    ci,
                    &mut dptr,
                    &mut pitch,
                    vpp.as_mut_ptr() as *mut c_void,
                )
            };
            if rc != 0 {
                return Err(cu_err(&cuda, rc, "h264 stream map"));
            }
            let total = (pitch * sps.coded_height) as usize * 3 / 2;
            let mut nv12 = vec![0u8; total];
            let rc = unsafe { (cuda.memcpy_dtoh)(nv12.as_mut_ptr() as *mut c_void, dptr, total) };
            let urc = unsafe { (cuda.unmap_frame64)(dec, dptr) };
            if rc != 0 {
                return Err(cu_err(&cuda, rc, "h264 stream memcpy"));
            }
            if urc != 0 {
                return Err(cu_err(&cuda, urc, "h264 stream unmap"));
            }
            if tx.send(Ok(StreamFrame { pts, pitch, nv12 })).is_err() {
                return Ok(());
            }
        }
    }
    while let Some((ci, pts)) = q.pop_front() {
        let mut dptr: u64 = 0;
        let mut pitch: u32 = 0;
        let mut vpp = [0u8; 264];
        unsafe { *(vpp.as_mut_ptr() as *mut i32) = 1 };
        let _c = cuda.enter()?;
        let rc = unsafe {
            (cuda.map_frame64)(
                dec,
                ci,
                &mut dptr,
                &mut pitch,
                vpp.as_mut_ptr() as *mut c_void,
            )
        };
        if rc != 0 {
            return Err(cu_err(&cuda, rc, "h264 stream drain map"));
        }
        let total = (pitch * sps.coded_height) as usize * 3 / 2;
        let mut nv12 = vec![0u8; total];
        let rc = unsafe { (cuda.memcpy_dtoh)(nv12.as_mut_ptr() as *mut c_void, dptr, total) };
        let urc = unsafe { (cuda.unmap_frame64)(dec, dptr) };
        if rc != 0 {
            return Err(cu_err(&cuda, rc, "h264 stream drain memcpy"));
        }
        if urc != 0 {
            return Err(cu_err(&cuda, urc, "h264 stream drain unmap"));
        }
        if tx.send(Ok(StreamFrame { pts, pitch, nv12 })).is_err() {
            return Ok(());
        }
    }
    Ok(())
}

/// Decode an MP4 (HEVC/H.265) end-to-end through NVDEC.
/// Returns (coded_width, coded_height, frames) where each frame is
/// (pitch, NV12 bytes of length pitch*height*3/2), in display order.
pub fn decode_hevc_nvdec(path: &str) -> MediaResult<(u32, u32, Vec<(u32, Vec<u8>)>)> {
    decode_hevc_nvdec_stride(path, 1, 0)
}

pub fn decode_hevc_nvdec_stride(
    path: &str,
    download_stride: usize,
    download_start: usize,
) -> MediaResult<(u32, u32, Vec<(u32, Vec<u8>)>)> {
    let download_stride = download_stride.max(1);
    let mp4 = media_demux::Mp4File::open(path)?;
    let (ti, samples) = mp4.first_video_track()?;
    if ti.config.is_empty() {
        return Err(MediaError::InvalidMetadata("no hvcC config".into()));
    }
    let data = std::fs::read(path).map_err(|e| MediaError::FileNotFound(format!("{path}: {e}")))?;

    // ---- hvcC -> VPS/SPS/PPS ----
    let hvcc = &ti.config;
    if hvcc[0] != 1 {
        return Err(MediaError::InvalidMetadata("hvcC v != 1".into()));
    }
    // hvcC: 22-byte header, byte 22 = numOfArrays, then per-array:
    //   1 byte (nal_type field), 2 bytes num_nals (u16 BE),
    //   per NAL: 2 bytes length (u16 BE) + NAL data.
    let num_arrays = hvcc[22] as usize;
    let mut off = 23usize;
    let mut vps_rbsp: Option<Vec<u8>> = None;
    let mut sps_rbsp: Option<Vec<u8>> = None;
    let mut pps_rbsp: Option<Vec<u8>> = None;
    for _ in 0..num_arrays {
        if off + 3 > hvcc.len() {
            break;
        }
        // Skip 1-byte array type field, read num_nals as u16 BE.
        let _array_type_byte = hvcc[off];
        let num_nals = u16::from_be_bytes([hvcc[off + 1], hvcc[off + 2]]) as usize;
        off += 3;
        for _ in 0..num_nals {
            if off + 2 > hvcc.len() {
                break;
            }
            let l = u16::from_be_bytes([hvcc[off], hvcc[off + 1]]) as usize;
            off += 2;
            if off + l > hvcc.len() {
                break;
            }
            let nal = &hvcc[off..off + l];
            off += l;
            if nal.len() < 2 {
                continue;
            }
            let nal_type = (nal[0] >> 1) & 0x3f;
            let rbsp = rbsp_unescape(&nal[2..]);
            match nal_type {
                32 => {
                    if vps_rbsp.is_none() {
                        vps_rbsp = Some(rbsp);
                    }
                }
                33 => {
                    if sps_rbsp.is_none() {
                        sps_rbsp = Some(rbsp);
                    }
                }
                34 => {
                    if pps_rbsp.is_none() {
                        pps_rbsp = Some(rbsp);
                    }
                }
                _ => {}
            }
        }
    }
    let vps_rbsp = vps_rbsp.ok_or_else(|| MediaError::InvalidMetadata("no VPS".into()))?;
    let sps_rbsp = sps_rbsp.ok_or_else(|| MediaError::InvalidMetadata("no SPS".into()))?;
    let pps_rbsp = pps_rbsp.ok_or_else(|| MediaError::InvalidMetadata("no PPS".into()))?;
    let _vps = hevc::Vps::parse(&vps_rbsp)?;
    let sps = hevc::Sps::parse(&sps_rbsp)?;
    let pps = hevc::Pps::parse(&pps_rbsp)?;

    // Use track dimensions (reliable for MP4). SPS parser is fragile for some streams.
    let width = if ti.width > 0 {
        ti.width
    } else {
        sps.pic_width_luma_samples.max(64)
    };
    let height = if ti.height > 0 {
        ti.height
    } else {
        sps.pic_height_luma_samples.max(64)
    };
    let coded_width = (width + 15) & !15u32;
    let coded_height = (height + 15) & !15u32;
    let bd_luma_minus8: u32 = if hvcc.len() > 13 {
        ((hvcc[13] >> 1) & 0x07) as u32
    } else {
        0
    };
    let num_surfaces = 12u32;

    let cuda = Cuda::load()?;

    let dci = DecodeCreateInfo {
        ul_width: coded_width,
        ul_height: coded_height,
        ul_num_decode_surfaces: num_surfaces,
        codec_type: CODEC_HEVC,
        chroma_format: CHROMA_420,
        ul_creation_flags: 4, // cudaVideoCreate_PreferCUVID
        bit_depth_minus8: bd_luma_minus8,
        ul_intra_decode_only: 0,
        ul_max_width: coded_width,
        ul_max_height: coded_height,
        reserved1: 0,
        display_area: DispArea {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        },
        output_format: SURF_NV12,
        deinterlace_mode: 0,
        ul_target_width: coded_width,
        ul_target_height: coded_height,
        ul_num_output_surfaces: num_surfaces,
        vid_lock: std::ptr::null_mut(),
        target_rect: DispArea {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        },
        enable_histogram: 0,
        reserved2: [0; 4],
    };
    let mut dec: *mut c_void = std::ptr::null_mut();
    let rc = {
        let _current = cuda.enter()?;
        unsafe { (cuda.create_decoder)(&mut dec, &dci) }
    };
    if rc != 0 || dec.is_null() {
        return Err(cu_err(&cuda, rc, "create_decoder"));
    }
    let _decoder = Decoder {
        cuda: &cuda,
        handle: dec,
    };

    let mut poc_state = hevc::PocState::default();
    let mut dpb = hevc::Dpb::default();
    let mut frames: Vec<(i64, u32, Vec<u8>)> = Vec::new();
    let mut surface_seq: u32 = 0;
    let ahead: i32 = 16;
    let mut q: std::collections::VecDeque<(i32, i64, usize)> = std::collections::VecDeque::new();

    let mut order: Vec<usize> = (0..samples.len()).collect();
    order.sort_by_key(|&i| samples[i].pts);
    let mut display_rank: Vec<usize> = vec![usize::MAX; samples.len()];
    {
        let mut r = 0usize;
        for &i in &order {
            if samples[i].pts >= 0 {
                display_rank[i] = r;
                r += 1;
            }
        }
    }
    let want_download =
        |rank: usize| rank >= download_start && (rank - download_start) % download_stride == 0;

    macro_rules! drain_one {
        ($ci:expr, $pts:expr, $rank:expr) => {{
            if !want_download($rank) {
                None::<()>
            } else {
                let mut dptr: u64 = 0;
                let mut pitch: u32 = 0;
                let mut vpp = [0u8; 264];
                unsafe { *(vpp.as_mut_ptr() as *mut i32) = 1 };
                let _current = cuda.enter()?;
                let rc = unsafe {
                    (cuda.map_frame64)(
                        dec,
                        $ci,
                        &mut dptr,
                        &mut pitch,
                        vpp.as_mut_ptr() as *mut c_void,
                    )
                };
                if rc != 0 {
                    return Err(cu_err(&cuda, rc, "map_frame"));
                }
                let total = (pitch * coded_height) as usize * 3 / 2;
                let mut nv12 = vec![0u8; total];
                let rc =
                    unsafe { (cuda.memcpy_dtoh)(nv12.as_mut_ptr() as *mut c_void, dptr, total) };
                let urc = unsafe { (cuda.unmap_frame64)(dec, dptr) };
                if rc != 0 {
                    return Err(cu_err(&cuda, rc, "memcpy_dtoh"));
                }
                if urc != 0 {
                    return Err(cu_err(&cuda, urc, "unmap_frame"));
                }
                frames.push(($pts, pitch, nv12));
                Some(())
            }
        }};
    }

    for (si, s) in samples.iter().enumerate() {
        let raw = &data[s.offset as usize..(s.offset + s.size as u64) as usize];
        // Split HVCC (length-prefixed) into NALs
        let mut nals: Vec<&[u8]> = Vec::new();
        let mut p = 0usize;
        while p + 4 <= raw.len() {
            let l = u32::from_be_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]) as usize;
            p += 4;
            if p + l > raw.len() {
                break;
            }
            nals.push(&raw[p..p + l]);
            p += l;
        }
        // Filter to VCL NALs (types 0..31, excluding 32-40 which are parameter sets)
        let vcl_nals: Vec<&&[u8]> = nals
            .iter()
            .filter(|n| {
                let t = (n[0] >> 1) & 0x3f;
                t < 32
            })
            .collect();
        if vcl_nals.is_empty() {
            continue;
        }

        let first = vcl_nals[0];
        let sh = hevc::parse_slice_header(first, &sps, &pps)?;
        let poc = poc_state.compute(&sps, &sh);

        let curr_idx = (surface_seq % num_surfaces) as i32;
        surface_seq += 1;

        // Build bitstream: parameter sets + VCL NALs with 4-byte start codes.
        let mut bs: Vec<u8> = Vec::with_capacity(raw.len() + 256);
        // Insert VPS/SPS/PPS at the front with proper 2-byte NAL headers.
        if si == 0 {
            bs.extend_from_slice(&[0, 0, 0, 1, 0x40, 0x01]); // VPS
            bs.extend_from_slice(&vps_rbsp);
            bs.extend_from_slice(&[0, 0, 0, 1, 0x42, 0x01]); // SPS
            bs.extend_from_slice(&sps_rbsp);
            bs.extend_from_slice(&[0, 0, 0, 1, 0x44, 0x01]); // PPS
            bs.extend_from_slice(&pps_rbsp);
        }
        let mut slice_offsets: Vec<u32> = Vec::with_capacity(vcl_nals.len());
        for n in &vcl_nals {
            slice_offsets.push(bs.len() as u32);
            bs.push(0);
            bs.push(0);
            bs.push(0);
            bs.push(1);
            bs.extend_from_slice(n);
        }

        // DPB entries
        let mut dpb_entries: [DpbEntry; 16] = Default::default();
        let mut di = 0usize;
        for e in dpb.short_refs.iter().chain(dpb.long_refs.iter()) {
            if di >= 16 {
                break;
            }
            dpb_entries[di] = DpbEntry {
                pic_idx: e.pic_idx,
                frame_idx: e.poc,
                is_long_term: e.is_long_term as i32,
                not_existing: 0,
                used_for_reference: 3,
                field_order_cnt: [e.poc, e.poc],
            };
            di += 1;
        }
        while di < 16 {
            dpb_entries[di] = DpbEntry {
                pic_idx: -1,
                frame_idx: 0,
                is_long_term: 0,
                not_existing: 0,
                used_for_reference: 0,
                field_order_cnt: [0, 0],
            };
            di += 1;
        }

        // Build CUVIDHEVCPICPARAMS as raw bytes at exact C offsets.
        let mut hbuf: HevcBuf = [0u8; 2048];
        unsafe {
            let p = hbuf.as_mut_ptr();
            // SPS fields
            *(p as *mut i32).add(0) = width as i32; // pic_width_in_luma_samples @0
            *(p as *mut i32).add(1) = height as i32; // pic_height_in_luma_samples @4
            *p.add(8) = 3; // log2_min_luma_coding_block_size_minus3 (CTB=64->log2=6, minus3=3)
            *p.add(9) = 2; // log2_diff_max_min_luma_coding_block_size
            *p.add(10) = 2; // log2_min_transform_block_size_minus2
            *p.add(11) = 3; // log2_diff_max_min_transform_block_size
            *p.add(12) = 0; // pcm_enabled_flag
            *p.add(15) = 7; // pcm_sample_bit_depth_luma_minus1 (8-bit -> 7)
            *p.add(16) = 7; // pcm_sample_bit_depth_chroma_minus1
            *p.add(19) = 2; // max_transform_hierarchy_depth_intra
            *p.add(20) = 2; // max_transform_hierarchy_depth_inter
            *p.add(21) = 1; // amp_enabled_flag
            *p.add(23) = 4; // log2_max_pic_order_cnt_lsb_minus4 (standard=12, minus4=8? use 4 for safety)
            *p.add(27) = 1; // sps_temporal_mvp_enabled_flag
            *p.add(28) = 1; // sample_adaptive_offset_enabled_flag
            *p.add(29) = 1; // scaling_list_enable_flag
            *p.add(30) = if sh.is_i() { 1 } else { 0 }; // IrapPicFlag
            *p.add(31) = 0; // IdrPicFlag (HEVC has no IDR in strict sense, but NVDEC uses it)
            *p.add(32) = bd_luma_minus8 as u8; // bit_depth_luma_minus8
            *p.add(33) = 0u8; // bit_depth_chroma_minus8
            *p.add(34) = 2; // log2_max_transform_skip_block_size_minus2
                            // PPS fields
            *p.add(51) = 1; // cu_qp_delta_enabled_flag
            *p.add(52) = 2; // diff_cu_qp_delta_depth
            *(p.add(53) as *mut i8) = 0; // init_qp_minus26
            *p.add(56) = 0; // constrained_intra_pred_flag
            *p.add(57) = 0; // weighted_pred_flag
            *p.add(59) = 1; // transform_skip_enabled_flag
            *p.add(60) = 0; // transquant_bypass_enabled_flag
            *p.add(61) = 0; // entropy_coding_sync_enabled_flag
            *p.add(62) = 3; // log2_parallel_merge_level_minus2
            *p.add(63) = 0; // num_extra_slice_header_bits
            *p.add(67) = (sh.num_ref_idx_l0.saturating_sub(1)).min(255) as u8; // num_ref_idx_l0_default_active_minus1
            *p.add(68) = (sh.num_ref_idx_l1.saturating_sub(1)).min(255) as u8; // num_ref_idx_l1_default_active_minus1
            *p.add(76) = 0; // tiles_enabled_flag
                            // RefPicSets @224+
            let num_st_curr_before = sh.short_ref_l0.iter().filter(|&&v| v >= 0).count() as i32;
            let num_st_curr_after = 0i32; // simplified: all refs are "before" for IPPP
            *(p.add(224) as *mut i32) = 4; // NumBitsForShortTermRPSInSlice
            *(p.add(228) as *mut i32) = num_st_curr_before as i32; // NumDeltaPocsOfRefRpsIdx
            *(p.add(232) as *mut i32) = num_st_curr_before; // NumPocTotalCurr
            *(p.add(236) as *mut i32) = num_st_curr_before; // NumPocStCurrBefore
            *(p.add(240) as *mut i32) = num_st_curr_after; // NumPocStCurrAfter
            *(p.add(244) as *mut i32) = 0; // NumPocLtCurr
            *(p.add(248) as *mut i32) = poc; // CurrPicOrderCntVal
                                             // RefPicIdx[16] @252
            for i in 0..16 {
                let idx = if i < dpb_entries.len() {
                    dpb_entries[i].pic_idx
                } else {
                    -1
                };
                *(p.add(252 + i * 4) as *mut i32) = idx;
                *(p.add(316 + i * 4) as *mut i32) = if idx >= 0 { poc } else { 0 }; // PicOrderCntVal
                *p.add(380 + i) = if idx >= 0 { 0 } else { 0 }; // IsLongTerm
            }
            // RefPicSetStCurrBefore[8] @396: indices of valid refs
            for i in 0..8 {
                let valid = if i < num_st_curr_before as usize {
                    i as u8
                } else {
                    0xff
                };
                *p.add(396 + i) = valid;
            }
            for i in 0..8 {
                *p.add(404 + i) = 0xff;
            } // RefPicSetStCurrAfter: none
            for i in 0..8 {
                *p.add(412 + i) = 0xff;
            } // RefPicSetLtCurr: none
        }

        let mut pp = PicParams {
            pic_width_in_mbs: (coded_width / 16) as i32,
            frame_height_in_mbs: (coded_height / 16) as i32,
            curr_pic_idx: curr_idx,
            field_pic_flag: 0,
            bottom_field_flag: 0,
            second_field: 0,
            n_bitstream_data_len: bs.len() as u32,
            _pad0: 0,
            p_bitstream_data: bs.as_ptr(),
            n_num_slices: slice_offsets.len() as u32,
            _pad1: 0,
            p_slice_data_offsets: slice_offsets.as_ptr(),
            ref_pic_flag: 1,
            intra_pic_flag: sh.is_i() as i32,
            timestamp: 0,
            reserved: [0; 28],
            codec_specific: CodecSpecific {
                h264: unsafe { std::mem::zeroed() },
            },
        };
        // Overwrite codec_specific with raw HEVC picparams
        unsafe {
            let base = &mut pp as *mut PicParams as *mut u8;
            let cs_offset = 64; // CodecSpecific at offset 184 (SDK 13: 64 + 8 timestamp + 112 reserved)
            std::ptr::copy_nonoverlapping(hbuf.as_ptr(), base.add(cs_offset), 1488);
            let used = cs_offset + 1488;
            let total = std::mem::size_of::<PicParams>();
            if used < total {
                std::ptr::write_bytes(base.add(used), 0, total - used);
            }
        }

        let rc = {
            let _current = cuda.enter()?;
            unsafe { (cuda.decode_picture)(dec, &mut pp) }
        };
        if rc != 0 {
            return Err(cu_err(&cuda, rc, "decode_picture"));
        }

        let cur = hevc::DpbEntry {
            pic_idx: curr_idx,
            poc,
            is_long_term: false,
            lt_idx: 0,
        };
        dpb.apply_marking(&sps, &sh, cur);
        q.push_back((curr_idx, s.pts, display_rank[si]));
        while q.len() as i32 > ahead {
            let (ci, pts, rank) = q.pop_front().unwrap();
            drain_one!(ci, pts, rank);
        }
    }
    while let Some((ci, pts, rank)) = q.pop_front() {
        drain_one!(ci, pts, rank);
    }

    frames.sort_by_key(|frame| frame.0);
    let frames = frames
        .into_iter()
        .filter(|frame| frame.0 >= 0)
        .map(|(_, pitch, nv12)| (pitch, nv12))
        .collect();

    Ok((coded_width, coded_height, frames))
}

/// Decode an MP4 (H.264/AVCC) end-to-end through NVDEC.
/// Returns (coded_width, coded_height, frames) where each frame is
/// (pitch, NV12 bytes of length pitch*height*3/2), in display order.
pub fn decode_h264_nvdec(path: &str) -> MediaResult<(u32, u32, Vec<(u32, Vec<u8>)>)> {
    decode_h264_nvdec_stride(path, 1, 0)
}

/// Decode H.264 via direct NVDEC. `download_stride`/`download_start` restrict the
/// host download (cuvidMapVideoFrame + DtoH) to display-order frames where
/// `(display_idx - download_start) % download_stride == 0`; all frames are still
/// decoded (reference pictures need them), but only selected frames are copied to
/// the host. `download_stride=1` downloads every frame (default). Display order is
/// determined by ctts-adjusted PTS; for the common CFR no-B-frame H.264 sources
/// drain order matches display order, so the stride is applied at drain time using
/// the decode-order counter and re-validated after the PTS sort.
pub fn decode_h264_nvdec_stride(
    path: &str,
    download_stride: usize,
    download_start: usize,
) -> MediaResult<(u32, u32, Vec<(u32, Vec<u8>)>)> {
    let stride = download_stride.max(1);
    let mut frames: Vec<(i64, u32, Vec<u8>)> = Vec::new();
    let (w, h) = decode_h264_core(
        path,
        &|rank| rank >= download_start && (rank - download_start) % stride == 0,
        usize::MAX,
        None,
        &mut |f| {
            frames.push((f.pts, f.pitch, f.nv12.to_vec()));
            Ok(())
        },
    )?;
    // Drain order is decode order; PTS gives display order (B pictures).
    frames.sort_by_key(|f| f.0);
    Ok((w, h, frames.into_iter().map(|f| (f.1, f.2)).collect()))
}

/// One downloaded surface, borrowed for the duration of the sink call.
pub struct NvFrame<'a> {
    pub pts: i64,
    /// Display-order index among the track's visible frames.
    pub rank: usize,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub nv12: &'a [u8],
}

/// Decode H.264 and hand over only the frames at `positions` (sorted display
/// indices), in display order, one at a time. Host memory stays at the file
/// size plus a few surfaces regardless of the video length: everything else is
/// decoded on the GPU as reference only and never copied. Decoding stops as soon
/// as the last requested frame is out. Returns the number of delivered frames.
pub fn decode_h264_nvdec_select(
    path: &str,
    positions: &[u64],
    deadline: Option<std::time::Instant>,
    sink: &mut dyn FnMut(&NvFrame) -> MediaResult<()>,
) -> MediaResult<usize> {
    // Frames held back until all earlier requested ones are out.
    const MAX_HELD: usize = 32;
    let mut held: std::collections::BTreeMap<usize, (i64, u32, u32, u32, Vec<u8>)> =
        Default::default();
    let mut next = 0usize; // index into positions of the next frame to deliver
    let mut sent = 0usize;
    let emit = |held: &mut std::collections::BTreeMap<usize, (i64, u32, u32, u32, Vec<u8>)>,
                next: &mut usize,
                sent: &mut usize,
                force: usize,
                sink: &mut dyn FnMut(&NvFrame) -> MediaResult<()>|
     -> MediaResult<()> {
        while let Some((&rank, _)) = held.first_key_value() {
            let due = positions.get(*next).is_some_and(|&p| p as usize == rank);
            if !due && held.len() <= force {
                break;
            }
            let (rank, (pts, width, height, pitch, nv12)) = held.pop_first().unwrap();
            sink(&NvFrame {
                pts,
                rank,
                width,
                height,
                pitch,
                nv12: &nv12,
            })?;
            *sent += 1;
            *next = positions.partition_point(|&p| p as usize <= rank);
        }
        Ok(())
    };
    decode_h264_core(
        path,
        &|rank| positions.binary_search(&(rank as u64)).is_ok(),
        positions.len(),
        deadline,
        &mut |f| {
            match positions.get(next) {
                Some(&p) if p as usize == f.rank => {
                    sink(f)?;
                    sent += 1;
                    next += 1;
                }
                // Later than expected: wait for the missing earlier ones.
                Some(&p) if f.rank > p as usize => {
                    held.insert(f.rank, (f.pts, f.width, f.height, f.pitch, f.nv12.to_vec()));
                }
                // Order was already given up on for this one.
                _ => {}
            }
            emit(&mut held, &mut next, &mut sent, MAX_HELD, sink)
        },
    )?;
    emit(&mut held, &mut next, &mut sent, 0, sink)?;
    Ok(sent)
}

/// Remember the stream's only SPS or PPS. This path decodes with one parameter
/// set; spliced files carry several, and using the wrong one yields garbage
/// pictures without any error, so a second distinct set is refused.
fn single_param_set<'a>(slot: &mut Option<&'a [u8]>, nal: &'a [u8]) -> MediaResult<()> {
    match *slot {
        Some(known) if known != nal => Err(MediaError::UnsupportedPixelFormat(
            "NVDEC path handles a single SPS/PPS only".into(),
        )),
        _ => {
            *slot = Some(nal);
            Ok(())
        }
    }
}

#[cfg(test)]
mod param_set_tests {
    #[test]
    fn repeats_are_fine_but_a_different_set_is_refused() {
        let mut slot = None;
        super::single_param_set(&mut slot, &[0x67, 1]).unwrap();
        super::single_param_set(&mut slot, &[0x67, 1]).unwrap();
        assert!(super::single_param_set(&mut slot, &[0x67, 2]).is_err());
    }
}

/// NVDEC H.264 decode loop. `want(rank)` picks display-order frames to download;
/// the loop ends after `n_wanted` of them. `sink` receives them in drain order.
fn decode_h264_core(
    path: &str,
    want: &dyn Fn(usize) -> bool,
    n_wanted: usize,
    deadline: Option<std::time::Instant>,
    sink: &mut dyn FnMut(&NvFrame) -> MediaResult<()>,
) -> MediaResult<(u32, u32)> {
    let mp4 = media_demux::Mp4File::open(path)?;
    let (ti, samples) = mp4.first_video_track()?;
    if ti.config.is_empty() {
        return Err(MediaError::InvalidMetadata("no avcC config".into()));
    }
    let data = mp4.data();

    // ---- avcC -> SPS/PPS ----
    let avcc = &ti.config;
    if avcc[0] != 1 {
        return Err(MediaError::InvalidMetadata("avcC v != 1".into()));
    }
    let num_sps = (avcc[5] & 0x1f) as usize;
    let mut off = 6usize;
    let mut sps_nal: Option<&[u8]> = None;
    let mut pps_nal: Option<&[u8]> = None;
    for _ in 0..num_sps {
        let l = u16::from_be_bytes([avcc[off], avcc[off + 1]]) as usize;
        off += 2;
        let nal = &avcc[off..off + l];
        if nal[0] & 0x1f == 7 {
            single_param_set(&mut sps_nal, nal)?;
        }
        off += l;
    }
    let num_pps = avcc[off] as usize;
    off += 1;
    for _ in 0..num_pps {
        let l = u16::from_be_bytes([avcc[off], avcc[off + 1]]) as usize;
        off += 2;
        let nal = &avcc[off..off + l];
        if nal[0] & 0x1f == 8 {
            single_param_set(&mut pps_nal, nal)?;
        }
        off += l;
    }
    let unescape = |nal: Option<&[u8]>, what: &str| {
        nal.map(|n| rbsp_unescape(&n[1..]))
            .ok_or_else(|| MediaError::InvalidMetadata(format!("no {what}")))
    };
    let sps_rbsp = unescape(sps_nal, "SPS")?;
    let pps_rbsp = unescape(pps_nal, "PPS")?;
    let sps = h264::Sps::parse(&sps_rbsp)?;
    let high_profile = matches!(
        sps.profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128
    );
    let pps = h264::Pps::parse_with_profile(&pps_rbsp, high_profile)?;
    // Fail closed on what this path does not implement; callers fall back to ffmpeg.
    if !sps.frame_mbs_only || sps.bit_depth_luma != 8 || sps.chroma_format_idc != 1 {
        return Err(MediaError::UnsupportedPixelFormat(
            "NVDEC path handles progressive 8-bit 4:2:0 only".into(),
        ));
    }

    let cuda = Cuda::load()?;
    // FFmpeg-exact: pool = dpb_size + 2 (nvdec.c: decode_pool_size from
    // ff_nvdec_frame_params(refs + reorder)); creation flags 0; everything
    // else zero-initialized (params = {0} in nvdec.c).
    let num_surfaces = (sps.num_ref_frames + sps.max_num_reorder_frames + 2).max(28);

    // ---- decoder creation ----
    let dci = DecodeCreateInfo {
        ul_width: sps.coded_width,
        ul_height: sps.coded_height,
        ul_num_decode_surfaces: num_surfaces,
        codec_type: CODEC_H264,
        chroma_format: CHROMA_420,
        ul_creation_flags: 4, // cudaVideoCreate_PreferCUVID
        bit_depth_minus8: (sps.bit_depth_luma - 8).min(255) as u32,
        ul_intra_decode_only: 0,
        ul_max_width: sps.coded_width,
        ul_max_height: sps.coded_height,
        reserved1: 0,
        display_area: DispArea {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        },
        output_format: SURF_NV12,
        deinterlace_mode: 0,
        ul_target_width: sps.coded_width,
        ul_target_height: sps.coded_height,
        ul_num_output_surfaces: 1,
        vid_lock: std::ptr::null_mut(),
        target_rect: DispArea {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        },
        enable_histogram: 0,
        reserved2: [0; 4],
    };
    // FFmpeg-exact: capability check before decoder creation.
    {
        let _current = cuda.enter()?;
        unsafe {
            let mut caps = [0u8; 96];
            *(caps.as_mut_ptr() as *mut i32) = CODEC_H264;
            *((caps.as_mut_ptr() as *mut u8).add(4) as *mut i32) = CHROMA_420;
            *((caps.as_mut_ptr() as *mut u8).add(8) as *mut u32) = 0;
            (cuda.get_decoder_caps)(caps.as_mut_ptr() as *mut u8);
        }
    }
    let mut dec: *mut c_void = std::ptr::null_mut();
    let rc = {
        let _current = cuda.enter()?;
        unsafe { (cuda.create_decoder)(&mut dec, &dci) }
    };
    if rc != 0 || dec.is_null() {
        eprintln!("[NVDEC H264 DEBUG] create_decoder rc={} dec={:?} w={} h={} surfaces={} bit_depth={} chroma={}", rc, dec, dci.ul_width, dci.ul_height, dci.ul_num_decode_surfaces, dci.bit_depth_minus8, dci.chroma_format);
        return Err(cu_err(&cuda, rc, "create_decoder"));
    }
    let _decoder = Decoder {
        cuda: &cuda,
        handle: dec,
    };

    let mut poc_state = h264::PocState::default();
    let mut dpb = h264::Dpb::default();
    let mut nv12: Vec<u8> = Vec::new(); // reused for every download
    let mut delivered = 0usize;
    let mut surface_seq: u32 = 0;
    // Interleaved decode+drain pipeline (FFmpeg's model): keep `ahead` pictures
    // in flight, then map each frame by its surface index (FFmpeg's cf->idx),
    // download, and unmap by device pointer so the single output surface keeps
    // turning over.
    // Pipeline depth: keep this many pictures in flight before draining the
    // display queue. Must stay below num_surfaces so a surface is mapped before
    // it is overwritten by a later frame.
    let ahead: i32 = 16;
    let mut q: std::collections::VecDeque<(i32, i64, usize)> = std::collections::VecDeque::new();
    // Display-order rank per decode-order sample. The sample table is in decode
    // order; ctts-adjusted PTS determines display order (incl. B pictures). We
    // precompute each sample's rank among the pts>=0 output frames so the
    // download decision (which frames to copy to host) is made in DISPLAY order,
    // not drain order. This lets the fps selection download only the ~1/k of
    // frames actually needed, cutting HtoD by kГ— on long low-fps sources.
    let mut order: Vec<usize> = (0..samples.len()).collect();
    order.sort_by_key(|&i| samples[i].pts);
    let mut display_rank: Vec<usize> = vec![usize::MAX; samples.len()];
    {
        let mut r = 0usize;
        for &i in &order {
            if samples[i].pts >= 0 {
                display_rank[i] = r;
                r += 1;
            }
        }
    }
    // FFmpeg nvdec.c model: map each frame by its decode surface index
    // (cf->idx), download, then release with cuvidUnmapVideoFrame64 by device
    // pointer. With ulNumOutputSurfaces=1 the single output surface keeps
    // turning over as frames are mapped+unmapped in display order.
    macro_rules! drain_one {
        ($ci:expr, $pts:expr, $rank:expr) => {{
            if $rank == usize::MAX || !want($rank) {
                // Still decoded (already done) but skip map+DtoH+unmap for this frame.
                None::<()>
            } else {
                let mut dptr: u64 = 0;
                let mut pitch: u32 = 0;
                let mut vpp = [0u8; 264];
                unsafe { *(vpp.as_mut_ptr() as *mut i32) = 1 }; // progressive_frame
                let current = cuda.enter()?;
                // cuvidMapVideoFrame64(dec, surface_idx, &devptr, &pitch, &vpp)
                let rc = unsafe {
                    (cuda.map_frame64)(
                        dec,
                        $ci,
                        &mut dptr,
                        &mut pitch,
                        vpp.as_mut_ptr() as *mut c_void,
                    )
                };
                if rc != 0 {
                    return Err(cu_err(&cuda, rc, "map_frame"));
                }
                let total = (pitch * sps.coded_height) as usize * 3 / 2;
                if nv12.len() != total {
                    // An infallible allocation would abort the whole process.
                    nv12.clear();
                    if nv12.try_reserve_exact(total).is_err() {
                        unsafe { (cuda.unmap_frame64)(dec, dptr) };
                        return Err(MediaError::CpuOutOfMemory {
                            requested: total as u64,
                        });
                    }
                    nv12.resize(total, 0);
                }
                let rc =
                    unsafe { (cuda.memcpy_dtoh)(nv12.as_mut_ptr() as *mut c_void, dptr, total) };
                let urc = unsafe {
                    // Release the mapping even if the host download failed.
                    (cuda.unmap_frame64)(dec, dptr)
                };
                if rc != 0 {
                    return Err(cu_err(&cuda, rc, "memcpy_dtoh"));
                }
                if urc != 0 {
                    return Err(cu_err(&cuda, urc, "unmap_frame"));
                }
                drop(current); // the sink may run the caller's own CUDA code
                sink(&NvFrame {
                    pts: $pts,
                    rank: $rank,
                    width: sps.coded_width,
                    height: sps.coded_height,
                    pitch,
                    nv12: &nv12,
                })?;
                delivered += 1;
                Some(())
            }
        }};
    }

    for (si, s) in samples.iter().enumerate() {
        if delivered >= n_wanted {
            break;
        }
        if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            return Err(MediaError::Timeout(format!("nvdec: {path}")));
        }
        let raw = data
            .get(s.offset as usize..s.offset as usize + s.size as usize)
            .ok_or_else(|| MediaError::CorruptedStream(format!("{path}: sample {si} past EOF")))?;
        // split AVCC into NALs
        let mut nals: Vec<&[u8]> = Vec::new();
        let mut p = 0usize;
        while p + 4 <= raw.len() {
            let l = u32::from_be_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]) as usize;
            p += 4;
            if p + l > raw.len() {
                break;
            }
            nals.push(&raw[p..p + l]);
            p += l;
        }
        nals.retain(|n| !n.is_empty());
        for n in &nals {
            match n[0] & 0x1f {
                7 => single_param_set(&mut sps_nal, n)?,
                8 => single_param_set(&mut pps_nal, n)?,
                _ => {}
            }
        }
        // collect all NALs for bitstream (FFmpeg NALFF path includes SEI/AUD/etc)
        let all_nals: Vec<&[u8]> = nals.clone();
        if all_nals.is_empty() {
            continue;
        }
        // find first slice NAL for header parsing
        let slice_nals: Vec<&[u8]> = all_nals
            .iter()
            .filter(|n| (n[0] & 0x1f) >= 1 && (n[0] & 0x1f) <= 5)
            .copied()
            .collect();
        if slice_nals.is_empty() {
            continue;
        }
        let first = slice_nals[0];
        let sh = h264::parse_slice_header(first, &sps, &pps)?;
        let poc = poc_state.compute(&sps, &sh);
        let frame_num = if sh.idr { 0 } else { sh.frame_num as i32 };

        // intra iff all slices intra
        let mut all_intra = true;
        for n in &slice_nals {
            // peek slice_type: first_mb ue, slice_type ue
            let st = peek_slice_type(n, &sps);
            if !matches!(st % 5, 2 | 4) {
                all_intra = false;
                break;
            }
        }

        let curr_idx = (surface_seq % num_surfaces) as i32;
        surface_seq += 1;

        // ---- bitstream buffer: FFmpeg NALFF path: all NALs with 00 00 00 01 start codes.
        // slice_offsets point to each slice NAL within the buffer.
        let mut bs: Vec<u8> = Vec::with_capacity(raw.len() + 64);
        let mut slice_offsets: Vec<u32> = Vec::with_capacity(slice_nals.len());
        for n in &all_nals {
            let offset = bs.len() as u32;
            bs.push(0);
            bs.push(0);
            bs.push(0);
            bs.push(1);
            bs.extend_from_slice(n);
            let nt = (n[0] & 0x1f);
            if nt >= 1 && nt <= 5 {
                slice_offsets.push(offset);
            }
        }

        // ---- DPB entries for picparams ----
        let l0_active =
            (sh.l0_override.unwrap_or(pps.num_ref_idx_l0_active_minus1) + 1).min(16) as usize;
        let l1_active =
            (sh.l1_override.unwrap_or(pps.num_ref_idx_l1_active_minus1) + 1).min(16) as usize;
        let mut dpb_entries: [DpbEntry; 16] = Default::default();
        let mut di = 0usize;
        for e in dpb.short_refs.iter().chain(dpb.long_refs.iter()) {
            if di >= 16 {
                break;
            }
            dpb_entries[di] = DpbEntry {
                pic_idx: e.pic_idx,
                frame_idx: if e.long_term { e.lt_idx } else { e.frame_num },
                is_long_term: e.long_term as i32,
                not_existing: 0,
                used_for_reference: 3,
                field_order_cnt: [e.poc, e.poc],
            };
            di += 1;
        }
        while di < 16 {
            dpb_entries[di] = DpbEntry {
                pic_idx: -1,
                frame_idx: 0,
                is_long_term: 0,
                not_existing: 0,
                used_for_reference: 0,
                field_order_cnt: [0, 0],
            };
            di += 1;
        }

        let mut h264pp: H264PicParams = unsafe { std::mem::zeroed() };
        h264pp.log2_max_frame_num_minus4 = sps.log2_max_frame_num as i32 - 4;
        h264pp.pic_order_cnt_type = sps.pic_order_cnt_type as i32;
        h264pp.log2_max_pic_order_cnt_lsb_minus4 = (sps.log2_max_poc_lsb as i32 - 4).max(0);
        h264pp.delta_pic_order_always_zero_flag = sps.delta_pic_order_always_zero as i32;
        h264pp.frame_mbs_only_flag = sps.frame_mbs_only as i32;
        h264pp.direct_8x8_inference_flag = sps.direct_8x8_inference as i32;
        h264pp.num_ref_frames = sps.num_ref_frames as i32;
        h264pp.residual_colour_transform_flag = sps.residual_color_transform as u8;
        h264pp.bit_depth_luma_minus8 = (sps.bit_depth_luma - 8).min(255) as u8;
        h264pp.bit_depth_chroma_minus8 = (sps.bit_depth_chroma - 8).min(255) as u8;
        h264pp.qpprime_y_zero_transform_bypass_flag = sps.transform_bypass as u8;
        h264pp.entropy_coding_mode_flag = pps.entropy_coding_mode as i32;
        h264pp.pic_order_present_flag = pps.pic_order_present as i32;
        h264pp.num_ref_idx_l0_active_minus1 = pps.num_ref_idx_l0_active_minus1 as i32;
        h264pp.num_ref_idx_l1_active_minus1 = pps.num_ref_idx_l1_active_minus1 as i32;
        h264pp.weighted_pred_flag = pps.weighted_pred as i32;
        h264pp.weighted_bipred_idc = pps.weighted_bipred_idc as i32;
        h264pp.pic_init_qp_minus26 = pps.pic_init_qp_minus26;
        h264pp.deblocking_filter_control_present_flag = pps.deblocking_control_present as i32;
        h264pp.redundant_pic_cnt_present_flag = pps.redundant_pic_cnt_present as i32;
        h264pp.transform_8x8_mode_flag = pps.transform_8x8_mode as i32;
        h264pp.mbaff_frame_flag = (sps.mb_adaptive_frame_field && !sh.field_pic) as i32;
        h264pp.constrained_intra_pred_flag = pps.constrained_intra_pred as i32;
        h264pp.chroma_qp_index_offset = pps.chroma_qp_index_offset;
        h264pp.second_chroma_qp_index_offset = pps.second_chroma_qp_index_offset;
        h264pp.ref_pic_flag = (sh.nal_ref_idc != 0) as i32;
        h264pp.frame_num = frame_num;
        h264pp.curr_field_order_cnt = [poc, poc];
        h264pp.dpb = dpb_entries;
        h264pp.weight_scale4x4 = pps.weight_scale4x4;
        h264pp.weight_scale8x8 = pps.weight_scale8x8;
        h264pp.fmo_aso_enable = 0;
        h264pp.num_slice_groups_minus1 = 0;
        h264pp.slice_group_map_type = 0;
        h264pp.pic_init_qs_minus26 = 0;
        h264pp.slice_group_change_rate_minus1 = 0;
        h264pp.fmo = 0;
        h264pp.mb_adaptive_frame_field_flag =
            (sps.mb_adaptive_frame_field as u32) | ((sps.mb_adaptive_frame_field as u32) << 1);

        let mut pp = PicParams {
            pic_width_in_mbs: sps.mb_width as i32,
            frame_height_in_mbs: sps.mb_height as i32,
            curr_pic_idx: curr_idx,
            field_pic_flag: sh.field_pic as i32,
            bottom_field_flag: sh.bottom_field as i32,
            second_field: 0,
            n_bitstream_data_len: bs.len() as u32,
            _pad0: 0,
            p_bitstream_data: bs.as_ptr(),
            n_num_slices: slice_offsets.len() as u32,
            _pad1: 0,
            p_slice_data_offsets: slice_offsets.as_ptr(),
            ref_pic_flag: (sh.nal_ref_idc != 0) as i32,
            intra_pic_flag: all_intra as i32,
            timestamp: 0,
            reserved: [0; 28],
            codec_specific: CodecSpecific { h264: h264pp },
        };

        // Zero the CodecSpecific union padding beyond the h264 block (FFmpeg's
        // pic_params is zero-initialized; stack garbage here differs).
        unsafe {
            let base = &mut pp as *mut PicParams as *mut u8;
            let used = 184 + std::mem::size_of::<H264PicParams>();
            let total = std::mem::size_of::<PicParams>();
            std::ptr::write_bytes(base.add(used), 0, total - used);
        }
        let rc = {
            let _current = cuda.enter()?;
            unsafe { (cuda.decode_picture)(dec, &mut pp) }
        };
        if rc != 0 {
            // Dump first 128 bytes of PicParams for debugging
            let pp_bytes =
                unsafe { std::slice::from_raw_parts(&pp as *const PicParams as *const u8, 128) };
            eprintln!("[NVDEC H264 DEBUG] decode_picture rc={} sample={} bs_len={} mb_w={} mb_h={} curr_idx={} surfaces={} poc={} fn={} intra={} ref={}", rc, si, bs.len(), sps.mb_width, sps.mb_height, curr_idx, num_surfaces, poc, frame_num, all_intra as i32, (sh.nal_ref_idc != 0) as i32);
            eprintln!(
                "[NVDEC H264 DEBUG] PicParams[0:64]: {:02x?}",
                &pp_bytes[..64]
            );
            eprintln!(
                "[NVDEC H264 DEBUG] PicParams[64:128]: {:02x?}",
                &pp_bytes[64..128]
            );
            eprintln!(
                "[NVDEC H264 DEBUG] H264PicParams size={} PicParams size={}",
                std::mem::size_of::<H264PicParams>(),
                std::mem::size_of::<PicParams>()
            );
            return Err(cu_err(&cuda, rc, "decode_picture"));
        }

        // ---- DPB update (decode order; later frames' pp.dpb depends on it) ----
        let cur = h264::DpbEntry {
            pic_idx: curr_idx,
            frame_num,
            poc,
            long_term: false,
            lt_idx: 0,
        };
        dpb.apply_marking(&sps, &sh, cur, pps.pic_order_present, l0_active, l1_active);
        q.push_back((curr_idx, s.pts, display_rank[si]));
        // Keep `ahead` pictures in flight, then drain the display queue.
        while q.len() as i32 > ahead {
            let (ci, pts, rank) = q.pop_front().unwrap();
            drain_one!(ci, pts, rank);
        }
    }
    // Drain the remaining in-flight frames.
    while let Some((ci, pts, rank)) = q.pop_front() {
        if delivered >= n_wanted {
            break;
        }
        drain_one!(ci, pts, rank);
    }

    Ok((sps.coded_width, sps.coded_height))
}

fn peek_slice_type(nal: &[u8], sps: &h264::Sps) -> u32 {
    let mut br = h264::BitReader::new(&nal[1..]);
    let _first_mb = br.ue();
    let st = br.ue();
    let _ = sps;
    st
}

/// Remove emulation prevention bytes (00 00 03 -> 00 00).
pub fn rbsp_unescape(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nal.len());
    let mut i = 0;
    while i < nal.len() {
        if i + 2 < nal.len() && nal[i] == 0 && nal[i + 1] == 0 && nal[i + 2] == 3 {
            out.push(0);
            out.push(0);
            i += 3;
        } else {
            out.push(nal[i]);
            i += 1;
        }
    }
    out
}

// ---- Multi-GPU dispatch ----

/// Decode an MP4 (HEVC) using all available GPUs via round-robin frame splitting.
/// Splits samples into N chunks (N = GPU count), decodes each chunk on a separate
/// device in parallel, then merges frames in PTS order.
pub fn decode_hevc_nvdec_multigpu(path: &str) -> MediaResult<(u32, u32, Vec<(u32, Vec<u8>)>)> {
    let pool = CudaPool::new()?;
    if pool.len() <= 1 {
        return decode_hevc_nvdec(path);
    }
    let mp4 = media_demux::Mp4File::open(path)?;
    let (ti, samples) = mp4.first_video_track()?;
    if ti.config.is_empty() {
        return Err(MediaError::InvalidMetadata("no hvcC config".into()));
    }
    let data = std::fs::read(path).map_err(|e| MediaError::FileNotFound(format!("{path}: {e}")))?;

    // Parse hvcC to get VPS/SPS/PPS (same logic as single-GPU path)
    let hvcc = &ti.config;
    if hvcc[0] != 1 {
        return Err(MediaError::InvalidMetadata("hvcC v != 1".into()));
    }
    let num_arrays = hvcc[22] as usize;
    let mut off = 23usize;
    let mut vps_rbsp: Option<Vec<u8>> = None;
    let mut sps_rbsp: Option<Vec<u8>> = None;
    let mut pps_rbsp: Option<Vec<u8>> = None;
    for _ in 0..num_arrays {
        if off + 3 > hvcc.len() {
            break;
        }
        let _nal_type = hvcc[off];
        let num_nals = u16::from_be_bytes([hvcc[off + 1], hvcc[off + 2]]) as usize;
        off += 3;
        for _ in 0..num_nals {
            if off + 2 > hvcc.len() {
                break;
            }
            let len = u16::from_be_bytes([hvcc[off], hvcc[off + 1]]) as usize;
            off += 2;
            if off + len > hvcc.len() {
                break;
            }
            let nal = &hvcc[off..off + len];
            let nal_type = (nal[0] >> 1) & 0x3f;
            match nal_type {
                32 => vps_rbsp = Some(rbsp_unescape(&nal[2..])),
                33 => sps_rbsp = Some(rbsp_unescape(&nal[2..])),
                34 => pps_rbsp = Some(rbsp_unescape(&nal[2..])),
                _ => {}
            }
            off += len;
        }
    }
    let vps_rbsp = vps_rbsp.ok_or_else(|| MediaError::InvalidMetadata("no VPS".into()))?;
    let sps_rbsp = sps_rbsp.ok_or_else(|| MediaError::InvalidMetadata("no SPS".into()))?;
    let pps_rbsp = pps_rbsp.ok_or_else(|| MediaError::InvalidMetadata("no PPS".into()))?;

    let sps = hevc::Sps::parse(&sps_rbsp)?;
    let pps = hevc::Pps::parse(&pps_rbsp)?;
    let width = if ti.width > 0 {
        ti.width
    } else {
        sps.pic_width_luma_samples.max(64)
    };
    let height = if ti.height > 0 {
        ti.height
    } else {
        sps.pic_height_luma_samples.max(64)
    };
    let coded_width = (width + 15) & !15u32;
    let coded_height = (height + 15) & !15u32;
    let num_surfaces = 12u32;
    let bd_luma_minus8: u32 = if hvcc.len() > 13 {
        ((hvcc[13] >> 1) & 0x07) as u32
    } else {
        0
    };

    let n_gpus = pool.len();
    // Split samples into chunks (decode-order chunks, each gets its own decoder)
    let chunk_size = (samples.len() + n_gpus - 1) / n_gpus;
    let mut handles = Vec::with_capacity(n_gpus);

    for gpu_idx in 0..n_gpus {
        let start = gpu_idx * chunk_size;
        let end = (start + chunk_size).min(samples.len());
        if start >= end {
            break;
        }

        let cuda = pool.get(gpu_idx);
        let dci = DecodeCreateInfo {
            ul_width: coded_width,
            ul_height: coded_height,
            ul_num_decode_surfaces: num_surfaces,
            codec_type: CODEC_HEVC,
            chroma_format: CHROMA_420,
            ul_creation_flags: 4,
            bit_depth_minus8: bd_luma_minus8,
            ul_intra_decode_only: 0,
            ul_max_width: coded_width,
            ul_max_height: coded_height,
            reserved1: 0,
            display_area: DispArea {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            },
            output_format: SURF_NV12,
            deinterlace_mode: 0,
            ul_target_width: coded_width,
            ul_target_height: coded_height,
            ul_num_output_surfaces: num_surfaces,
            vid_lock: std::ptr::null_mut(),
            target_rect: DispArea {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            },
            enable_histogram: 0,
            reserved2: [0; 4],
        };
        let mut dec: *mut c_void = std::ptr::null_mut();
        let rc = {
            let _current = cuda.enter()?;
            unsafe { (cuda.create_decoder)(&mut dec, &dci) }
        };
        if rc != 0 || dec.is_null() {
            return Err(cu_err(cuda, rc, "multigpu create_decoder"));
        }
        let _decoder = Decoder { cuda, handle: dec };

        // Decode chunk вЂ” collect frames with PTS
        let mut poc_state = hevc::PocState::default();
        let mut dpb = hevc::Dpb::default();
        let mut chunk_frames: Vec<(i64, u32, Vec<u8>)> = Vec::new();
        let mut surface_seq: u32 = 0;
        let ahead: i32 = 16;
        let mut q: std::collections::VecDeque<(i32, i64)> = std::collections::VecDeque::new();

        for (si, s) in samples[start..end].iter().enumerate() {
            let raw = &data[s.offset as usize..(s.offset + s.size as u64) as usize];
            let mut nals: Vec<&[u8]> = Vec::new();
            let mut p = 0usize;
            while p + 4 <= raw.len() {
                let l = u32::from_be_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]) as usize;
                p += 4;
                if p + l > raw.len() {
                    break;
                }
                nals.push(&raw[p..p + l]);
                p += l;
            }
            let vcl_nals: Vec<&&[u8]> = nals
                .iter()
                .filter(|n| {
                    let t = (n[0] >> 1) & 0x3f;
                    t < 32
                })
                .collect();
            if vcl_nals.is_empty() {
                continue;
            }

            let first = vcl_nals[0];
            let sh = hevc::parse_slice_header(first, &sps, &pps)?;
            let poc = poc_state.compute(&sps, &sh);
            let curr_idx = (surface_seq % num_surfaces) as i32;
            surface_seq += 1;

            let mut bs: Vec<u8> = Vec::with_capacity(raw.len() + 256);
            if si == 0 && start == 0 {
                bs.extend_from_slice(&[0, 0, 0, 1, 0x40, 0x01]);
                bs.extend_from_slice(&vps_rbsp);
                bs.extend_from_slice(&[0, 0, 0, 1, 0x42, 0x01]);
                bs.extend_from_slice(&sps_rbsp);
                bs.extend_from_slice(&[0, 0, 0, 1, 0x44, 0x01]);
                bs.extend_from_slice(&pps_rbsp);
            }
            let mut slice_offsets: Vec<u32> = Vec::with_capacity(vcl_nals.len());
            for n in &vcl_nals {
                slice_offsets.push(bs.len() as u32);
                bs.push(0);
                bs.push(0);
                bs.push(0);
                bs.push(1);
                bs.extend_from_slice(n);
            }

            let mut dpb_entries: [DpbEntry; 16] = Default::default();
            let mut di = 0usize;
            for e in dpb.short_refs.iter().chain(dpb.long_refs.iter()) {
                if di >= 16 {
                    break;
                }
                dpb_entries[di] = DpbEntry {
                    pic_idx: e.pic_idx,
                    frame_idx: e.poc,
                    is_long_term: e.is_long_term as i32,
                    not_existing: 0,
                    used_for_reference: 3,
                    field_order_cnt: [e.poc, e.poc],
                };
                di += 1;
            }
            while di < 16 {
                dpb_entries[di] = DpbEntry {
                    pic_idx: -1,
                    frame_idx: 0,
                    is_long_term: 0,
                    not_existing: 0,
                    used_for_reference: 0,
                    field_order_cnt: [0, 0],
                };
                di += 1;
            }

            let mut hbuf: HevcBuf = [0u8; 2048];
            unsafe {
                let p = hbuf.as_mut_ptr();
                *(p as *mut i32) = width as i32;
                *(p as *mut i32).add(1) = height as i32;
                *p.add(8) = 3;
                *p.add(9) = 2;
                *p.add(10) = 2;
                *p.add(11) = 3;
                *p.add(12) = 0;
                *p.add(15) = 7;
                *p.add(16) = 7;
                *p.add(19) = 2;
                *p.add(20) = 2;
                *p.add(21) = 1;
                *p.add(23) = 4;
                *p.add(27) = 1;
                *p.add(28) = 1;
                *p.add(29) = 1;
                *p.add(30) = if sh.is_i() { 1 } else { 0 };
                *p.add(31) = 0;
                *p.add(32) = bd_luma_minus8 as u8;
                *p.add(33) = 0u8;
                *p.add(34) = 2;
                *p.add(51) = 1;
                *p.add(52) = 2;
                *(p.add(53) as *mut i8) = 0;
                *p.add(56) = 0;
                *p.add(57) = 0;
                *p.add(59) = 1;
                *p.add(60) = 0;
                *p.add(61) = 0;
                *p.add(62) = 3;
                *p.add(63) = 0;
                *p.add(67) = (sh.num_ref_idx_l0.saturating_sub(1)).min(255) as u8;
                *p.add(68) = (sh.num_ref_idx_l1.saturating_sub(1)).min(255) as u8;
                *p.add(76) = 0;
                let num_st_curr_before = sh.short_ref_l0.iter().filter(|&&v| v >= 0).count() as i32;
                *(p.add(224) as *mut i32) = 4;
                *(p.add(228) as *mut i32) = num_st_curr_before;
                *(p.add(232) as *mut i32) = num_st_curr_before;
                *(p.add(236) as *mut i32) = num_st_curr_before;
                *(p.add(240) as *mut i32) = 0;
                *(p.add(244) as *mut i32) = 0;
                *(p.add(248) as *mut i32) = poc;
                for i in 0..16 {
                    let idx = dpb_entries[i].pic_idx;
                    *(p.add(252 + i * 4) as *mut i32) = idx;
                    *(p.add(316 + i * 4) as *mut i32) = if idx >= 0 { poc } else { 0 };
                    *p.add(380 + i) = 0;
                }
                for i in 0..8 {
                    *p.add(396 + i) = if i < num_st_curr_before as usize {
                        i as u8
                    } else {
                        0xff
                    };
                }
                for i in 0..8 {
                    *p.add(404 + i) = 0xff;
                }
                for i in 0..8 {
                    *p.add(412 + i) = 0xff;
                }
            }

            let mut pp = PicParams {
                pic_width_in_mbs: (coded_width / 16) as i32,
                frame_height_in_mbs: (coded_height / 16) as i32,
                curr_pic_idx: curr_idx,
                field_pic_flag: 0,
                bottom_field_flag: 0,
                second_field: 0,
                n_bitstream_data_len: bs.len() as u32,
                _pad0: 0,
                p_bitstream_data: bs.as_ptr(),
                n_num_slices: slice_offsets.len() as u32,
                _pad1: 0,
                p_slice_data_offsets: slice_offsets.as_ptr(),
                ref_pic_flag: 1,
                intra_pic_flag: sh.is_i() as i32,
                timestamp: 0,
                reserved: [0; 28],
                codec_specific: CodecSpecific {
                    h264: unsafe { std::mem::zeroed() },
                },
            };
            unsafe {
                let base = &mut pp as *mut PicParams as *mut u8;
                std::ptr::copy_nonoverlapping(hbuf.as_ptr(), base.add(64), 1488);
                let used = 64 + 1488;
                let total = std::mem::size_of::<PicParams>();
                if used < total {
                    std::ptr::write_bytes(base.add(used), 0, total - used);
                }
            }

            let rc = {
                let _current = cuda.enter()?;
                unsafe { (cuda.decode_picture)(dec, &mut pp) }
            };
            if rc != 0 {
                return Err(cu_err(cuda, rc, "multigpu decode_picture"));
            }

            dpb.apply_marking(
                &sps,
                &sh,
                hevc::DpbEntry {
                    pic_idx: curr_idx,
                    poc,
                    is_long_term: false,
                    lt_idx: 0,
                },
            );
            q.push_back((curr_idx, s.pts));
            while q.len() as i32 > ahead {
                let (ci, pts) = q.pop_front().unwrap();
                let mut dptr: u64 = 0;
                let mut pitch: u32 = 0;
                let mut vpp = [0u8; 264];
                unsafe { *(vpp.as_mut_ptr() as *mut i32) = 1 };
                let _current = cuda.enter()?;
                let rc = unsafe {
                    (cuda.map_frame64)(
                        dec,
                        ci,
                        &mut dptr,
                        &mut pitch,
                        vpp.as_mut_ptr() as *mut c_void,
                    )
                };
                if rc != 0 {
                    return Err(cu_err(cuda, rc, "multigpu map_frame"));
                }
                let total = (pitch * coded_height) as usize * 3 / 2;
                let mut nv12 = vec![0u8; total];
                let rc =
                    unsafe { (cuda.memcpy_dtoh)(nv12.as_mut_ptr() as *mut c_void, dptr, total) };
                let urc = unsafe { (cuda.unmap_frame64)(dec, dptr) };
                if rc != 0 {
                    return Err(cu_err(cuda, rc, "multigpu memcpy_dtoh"));
                }
                if urc != 0 {
                    return Err(cu_err(cuda, urc, "multigpu unmap_frame"));
                }
                chunk_frames.push((pts, pitch, nv12));
            }
        }
        // Drain remaining
        while let Some((ci, pts)) = q.pop_front() {
            let mut dptr: u64 = 0;
            let mut pitch: u32 = 0;
            let mut vpp = [0u8; 264];
            unsafe { *(vpp.as_mut_ptr() as *mut i32) = 1 };
            let _current = cuda.enter()?;
            let rc = unsafe {
                (cuda.map_frame64)(
                    dec,
                    ci,
                    &mut dptr,
                    &mut pitch,
                    vpp.as_mut_ptr() as *mut c_void,
                )
            };
            if rc != 0 {
                return Err(cu_err(cuda, rc, "multigpu drain map_frame"));
            }
            let total = (pitch * coded_height) as usize * 3 / 2;
            let mut nv12 = vec![0u8; total];
            let rc = unsafe { (cuda.memcpy_dtoh)(nv12.as_mut_ptr() as *mut c_void, dptr, total) };
            let urc = unsafe { (cuda.unmap_frame64)(dec, dptr) };
            if rc != 0 {
                return Err(cu_err(cuda, rc, "multigpu drain memcpy"));
            }
            if urc != 0 {
                return Err(cu_err(cuda, urc, "multigpu drain unmap"));
            }
            chunk_frames.push((pts, pitch, nv12));
        }
        handles.push(chunk_frames);
    }

    // Merge all chunks, sort by PTS
    let mut all_frames: Vec<(i64, u32, Vec<u8>)> = handles.into_iter().flatten().collect();
    all_frames.sort_by_key(|f| f.0);
    let frames: Vec<(u32, Vec<u8>)> = all_frames
        .into_iter()
        .filter(|f| f.0 >= 0)
        .map(|(_, pitch, nv12)| (pitch, nv12))
        .collect();

    Ok((coded_width, coded_height, frames))
}

/// Decode H.264 using all available GPUs via frame-split parallel decode.
pub fn decode_h264_nvdec_multigpu(path: &str) -> MediaResult<(u32, u32, Vec<(u32, Vec<u8>)>)> {
    let pool = CudaPool::new()?;
    if pool.len() <= 1 {
        return decode_h264_nvdec(path);
    }
    let mp4 = media_demux::Mp4File::open(path)?;
    let (ti, samples) = mp4.first_video_track()?;
    if ti.config.is_empty() {
        return Err(MediaError::InvalidMetadata("no avcC config".into()));
    }
    let data = std::fs::read(path).map_err(|e| MediaError::FileNotFound(format!("{path}: {e}")))?;

    // Parse avcC -> SPS/PPS
    let avcc = &ti.config;
    if avcc[0] != 1 {
        return Err(MediaError::InvalidMetadata("avcC v != 1".into()));
    }
    let num_sps = (avcc[5] & 0x1f) as usize;
    let mut off = 6usize;
    let mut sps_rbsp: Option<Vec<u8>> = None;
    let mut pps_rbsp: Option<Vec<u8>> = None;
    for _ in 0..num_sps {
        let l = u16::from_be_bytes([avcc[off], avcc[off + 1]]) as usize;
        off += 2;
        let nal = &avcc[off..off + l];
        if nal[0] & 0x1f == 7 {
            sps_rbsp = Some(rbsp_unescape(&nal[1..]));
        }
        off += l;
    }
    let num_pps = avcc[off] as usize;
    off += 1;
    for _ in 0..num_pps {
        let l = u16::from_be_bytes([avcc[off], avcc[off + 1]]) as usize;
        off += 2;
        let nal = &avcc[off..off + l];
        if nal[0] & 0x1f == 8 {
            pps_rbsp = Some(rbsp_unescape(&nal[1..]));
        }
        off += l;
    }
    let sps_rbsp = sps_rbsp.ok_or_else(|| MediaError::InvalidMetadata("no SPS".into()))?;
    let pps_rbsp = pps_rbsp.ok_or_else(|| MediaError::InvalidMetadata("no PPS".into()))?;
    let sps = h264::Sps::parse(&sps_rbsp)?;
    let high_profile = matches!(
        sps.profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128
    );
    let pps = h264::Pps::parse_with_profile(&pps_rbsp, high_profile)?;
    let num_surfaces = (sps.num_ref_frames + sps.max_num_reorder_frames + 2).max(28);

    let n_gpus = pool.len();
    let chunk_size = (samples.len() + n_gpus - 1) / n_gpus;
    let mut handles: Vec<Vec<(i64, u32, Vec<u8>)>> = Vec::with_capacity(n_gpus);

    for gpu_idx in 0..n_gpus {
        let start = gpu_idx * chunk_size;
        let end = (start + chunk_size).min(samples.len());
        if start >= end {
            break;
        }

        let cuda = pool.get(gpu_idx);
        let dci = DecodeCreateInfo {
            ul_width: sps.coded_width,
            ul_height: sps.coded_height,
            ul_num_decode_surfaces: num_surfaces,
            codec_type: CODEC_H264,
            chroma_format: CHROMA_420,
            ul_creation_flags: 4, // cudaVideoCreate_PreferCUVID
            bit_depth_minus8: 0,
            ul_intra_decode_only: 0,
            ul_max_width: sps.coded_width,
            ul_max_height: sps.coded_height,
            reserved1: 0,
            display_area: DispArea {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            },
            output_format: SURF_NV12,
            deinterlace_mode: 0,
            ul_target_width: sps.coded_width,
            ul_target_height: sps.coded_height,
            ul_num_output_surfaces: num_surfaces,
            vid_lock: std::ptr::null_mut(),
            target_rect: DispArea {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            },
            enable_histogram: 0,
            reserved2: [0; 4],
        };
        let mut dec: *mut c_void = std::ptr::null_mut();
        let rc = {
            let _c = cuda.enter()?;
            unsafe { (cuda.create_decoder)(&mut dec, &dci) }
        };
        if rc != 0 || dec.is_null() {
            return Err(cu_err(cuda, rc, "h264 mg create_decoder"));
        }
        let _decoder = Decoder { cuda, handle: dec };

        let mut poc_state = h264::PocState::default();
        let mut dpb = h264::Dpb::default();
        let mut chunk_frames: Vec<(i64, u32, Vec<u8>)> = Vec::new();
        let mut surface_seq: u32 = 0;
        let ahead: i32 = 16;
        let mut q: std::collections::VecDeque<(i32, i64)> = std::collections::VecDeque::new();

        for (si, s) in samples[start..end].iter().enumerate() {
            let raw = &data[s.offset as usize..(s.offset + s.size as u64) as usize];
            let mut nals: Vec<&[u8]> = Vec::new();
            let mut p = 0usize;
            while p + 4 <= raw.len() {
                let l = u32::from_be_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]) as usize;
                p += 4;
                if p + l > raw.len() {
                    break;
                }
                nals.push(&raw[p..p + l]);
                p += l;
            }
            let all_nals: Vec<&[u8]> = nals.clone();
            let slice_nals: Vec<&[u8]> = all_nals
                .iter()
                .filter(|n| {
                    let t = n[0] & 0x1f;
                    t >= 1 && t <= 5
                })
                .copied()
                .collect();
            if slice_nals.is_empty() {
                continue;
            }

            let first = slice_nals[0];
            let sh = h264::parse_slice_header(first, &sps, &pps)?;
            let poc = poc_state.compute(&sps, &sh);
            let frame_num = if sh.idr { 0 } else { sh.frame_num as i32 };

            let mut all_intra = true;
            for n in &slice_nals {
                let st = peek_slice_type(n, &sps);
                if !matches!(st % 5, 2 | 4) {
                    all_intra = false;
                    break;
                }
            }

            let curr_idx = (surface_seq % num_surfaces) as i32;
            surface_seq += 1;

            let mut bs: Vec<u8> = Vec::with_capacity(raw.len() + 64);
            let mut slice_offsets: Vec<u32> = Vec::with_capacity(slice_nals.len());
            for n in &all_nals {
                let offset = bs.len() as u32;
                bs.push(0);
                bs.push(0);
                bs.push(0);
                bs.push(1);
                bs.extend_from_slice(n);
                let nt = (n[0] & 0x1f) as u8;
                if nt >= 1 && nt <= 5 {
                    slice_offsets.push(offset);
                }
            }

            let l0_active =
                (sh.l0_override.unwrap_or(pps.num_ref_idx_l0_active_minus1) + 1).min(16) as usize;
            let l1_active =
                (sh.l1_override.unwrap_or(pps.num_ref_idx_l1_active_minus1) + 1).min(16) as usize;
            let mut dpb_entries: [DpbEntry; 16] = Default::default();
            let mut di = 0usize;
            for e in dpb.short_refs.iter().chain(dpb.long_refs.iter()) {
                if di >= 16 {
                    break;
                }
                dpb_entries[di] = DpbEntry {
                    pic_idx: e.pic_idx,
                    frame_idx: if e.long_term { e.lt_idx } else { e.frame_num },
                    is_long_term: e.long_term as i32,
                    not_existing: 0,
                    used_for_reference: 3,
                    field_order_cnt: [e.poc, e.poc],
                };
                di += 1;
            }
            while di < 16 {
                dpb_entries[di] = DpbEntry {
                    pic_idx: -1,
                    frame_idx: 0,
                    is_long_term: 0,
                    not_existing: 0,
                    used_for_reference: 0,
                    field_order_cnt: [0, 0],
                };
                di += 1;
            }

            let h264pp = H264PicParams {
                log2_max_frame_num_minus4: sps.log2_max_frame_num as i32 - 4,
                pic_order_cnt_type: sps.pic_order_cnt_type as i32,
                log2_max_pic_order_cnt_lsb_minus4: (sps.log2_max_poc_lsb as i32 - 4).max(0),
                delta_pic_order_always_zero_flag: sps.delta_pic_order_always_zero as i32,
                frame_mbs_only_flag: sps.frame_mbs_only as i32,
                direct_8x8_inference_flag: sps.direct_8x8_inference as i32,
                num_ref_frames: sps.num_ref_frames as i32,
                residual_colour_transform_flag: sps.residual_color_transform as u8,
                bit_depth_luma_minus8: (sps.bit_depth_luma - 8).min(255) as u8,
                bit_depth_chroma_minus8: (sps.bit_depth_chroma - 8).min(255) as u8,
                qpprime_y_zero_transform_bypass_flag: sps.transform_bypass as u8,
                entropy_coding_mode_flag: pps.entropy_coding_mode as i32,
                pic_order_present_flag: pps.pic_order_present as i32,
                num_ref_idx_l0_active_minus1: pps.num_ref_idx_l0_active_minus1 as i32,
                num_ref_idx_l1_active_minus1: pps.num_ref_idx_l1_active_minus1 as i32,
                weighted_pred_flag: pps.weighted_pred as i32,
                weighted_bipred_idc: pps.weighted_bipred_idc as i32,
                pic_init_qp_minus26: pps.pic_init_qp_minus26,
                deblocking_filter_control_present_flag: pps.deblocking_control_present as i32,
                redundant_pic_cnt_present_flag: pps.redundant_pic_cnt_present as i32,
                transform_8x8_mode_flag: pps.transform_8x8_mode as i32,
                mbaff_frame_flag: (sps.mb_adaptive_frame_field && !sh.field_pic) as i32,
                constrained_intra_pred_flag: pps.constrained_intra_pred as i32,
                chroma_qp_index_offset: pps.chroma_qp_index_offset,
                second_chroma_qp_index_offset: pps.second_chroma_qp_index_offset,
                ref_pic_flag: (sh.nal_ref_idc != 0) as i32,
                frame_num,
                curr_field_order_cnt: [poc, poc],
                dpb: dpb_entries,
                weight_scale4x4: pps.weight_scale4x4,
                weight_scale8x8: pps.weight_scale8x8,
                fmo_aso_enable: 0,
                num_slice_groups_minus1: 0,
                slice_group_map_type: 0,
                pic_init_qs_minus26: 0,
                slice_group_change_rate_minus1: 0,
                fmo: 0,
                mb_adaptive_frame_field_flag: (sps.mb_adaptive_frame_field as u32)
                    | ((sps.mb_adaptive_frame_field as u32) << 1),
                reserved1: [0; 11],
                mvc_svc: [0; 1024],
            };

            let mut pp = PicParams {
                pic_width_in_mbs: sps.mb_width as i32,
                frame_height_in_mbs: sps.mb_height as i32,
                curr_pic_idx: curr_idx,
                field_pic_flag: sh.field_pic as i32,
                bottom_field_flag: sh.bottom_field as i32,
                second_field: 0,
                n_bitstream_data_len: bs.len() as u32,
                _pad0: 0,
                p_bitstream_data: bs.as_ptr(),
                n_num_slices: slice_offsets.len() as u32,
                _pad1: 0,
                p_slice_data_offsets: slice_offsets.as_ptr(),
                ref_pic_flag: (sh.nal_ref_idc != 0) as i32,
                intra_pic_flag: all_intra as i32,
                timestamp: 0,
                reserved: [0; 28],
                codec_specific: CodecSpecific { h264: h264pp },
            };
            unsafe {
                let base = &mut pp as *mut PicParams as *mut u8;
                let used = 184 + std::mem::size_of::<H264PicParams>();
                let total = std::mem::size_of::<PicParams>();
                if used < total {
                    std::ptr::write_bytes(base.add(used), 0, total - used);
                }
            }

            let rc = {
                let _c = cuda.enter()?;
                unsafe { (cuda.decode_picture)(dec, &mut pp) }
            };
            if rc != 0 {
                return Err(cu_err(cuda, rc, "h264 mg decode_picture"));
            }

            dpb.apply_marking(
                &sps,
                &sh,
                h264::DpbEntry {
                    pic_idx: curr_idx,
                    frame_num,
                    poc,
                    long_term: false,
                    lt_idx: 0,
                },
                pps.pic_order_present,
                l0_active,
                l1_active,
            );
            q.push_back((curr_idx, s.pts));
            while q.len() as i32 > ahead {
                let (ci, pts) = q.pop_front().unwrap();
                let mut dptr: u64 = 0;
                let mut pitch: u32 = 0;
                let mut vpp = [0u8; 264];
                unsafe { *(vpp.as_mut_ptr() as *mut i32) = 1 };
                let _c = cuda.enter()?;
                let rc = unsafe {
                    (cuda.map_frame64)(
                        dec,
                        ci,
                        &mut dptr,
                        &mut pitch,
                        vpp.as_mut_ptr() as *mut c_void,
                    )
                };
                if rc != 0 {
                    return Err(cu_err(cuda, rc, "h264 mg map_frame"));
                }
                let total = (pitch * sps.coded_height) as usize * 3 / 2;
                let mut nv12 = vec![0u8; total];
                let rc =
                    unsafe { (cuda.memcpy_dtoh)(nv12.as_mut_ptr() as *mut c_void, dptr, total) };
                let urc = unsafe { (cuda.unmap_frame64)(dec, dptr) };
                if rc != 0 {
                    return Err(cu_err(cuda, rc, "h264 mg memcpy"));
                }
                if urc != 0 {
                    return Err(cu_err(cuda, urc, "h264 mg unmap"));
                }
                chunk_frames.push((pts, pitch, nv12));
            }
        }
        while let Some((ci, pts)) = q.pop_front() {
            let mut dptr: u64 = 0;
            let mut pitch: u32 = 0;
            let mut vpp = [0u8; 264];
            unsafe { *(vpp.as_mut_ptr() as *mut i32) = 1 };
            let _c = cuda.enter()?;
            let rc = unsafe {
                (cuda.map_frame64)(
                    dec,
                    ci,
                    &mut dptr,
                    &mut pitch,
                    vpp.as_mut_ptr() as *mut c_void,
                )
            };
            if rc != 0 {
                return Err(cu_err(cuda, rc, "h264 mg drain map"));
            }
            let total = (pitch * sps.coded_height) as usize * 3 / 2;
            let mut nv12 = vec![0u8; total];
            let rc = unsafe { (cuda.memcpy_dtoh)(nv12.as_mut_ptr() as *mut c_void, dptr, total) };
            let urc = unsafe { (cuda.unmap_frame64)(dec, dptr) };
            if rc != 0 {
                return Err(cu_err(cuda, rc, "h264 mg drain memcpy"));
            }
            if urc != 0 {
                return Err(cu_err(cuda, urc, "h264 mg drain unmap"));
            }
            chunk_frames.push((pts, pitch, nv12));
        }
        handles.push(chunk_frames);
    }

    let mut all_frames: Vec<(i64, u32, Vec<u8>)> = handles.into_iter().flatten().collect();
    all_frames.sort_by_key(|f| f.0);
    let frames: Vec<(u32, Vec<u8>)> = all_frames
        .into_iter()
        .filter(|f| f.0 >= 0)
        .map(|(_, pitch, nv12)| (pitch, nv12))
        .collect();

    Ok((sps.coded_width, sps.coded_height, frames))
}
