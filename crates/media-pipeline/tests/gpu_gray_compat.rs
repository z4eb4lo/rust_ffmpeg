//! NVDEC gray path must match the ffmpeg gray path byte-for-byte. We compare the
//! full decoded frame set (no fps filter) so the test isolates decode + resize +
//! colorspace correctness from the fps-filter PTS phase (which needs per-frame
//! PTS that NVDEC does not expose; the fps path is covered by the ffmpeg engine).

use media_pipeline::{Engine, EngineOptions};
use std::process::Command;

const FIXTURE: &str = r"bench/videos/50cda54c6dada90e.mp4";

#[test]
fn nvdec_gray_matches_ffmpeg_gray_all_frames() {
    // Reference: ffmpeg cuda hwdecode (matches NVDEC's hardware IDCT) -> nv12 on
    // host -> bt709-tagged -> scale=320:180,format=gray. Same hardware decode and
    // same CPU bicubic gray as our NVDEC path.
    let out = Command::new("ffmpeg")
        .args([
            "-nostdin", "-hide_banner", "-loglevel", "error",
            "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
            "-i", FIXTURE,
            "-vf", "hwdownload,format=nv12,setparams=colorspace=bt709:range=tv,scale=320:180,format=gray",
            "-f", "rawvideo", "pipe:1",
        ])
        .output()
        .expect("ffmpeg reference");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let reference = &out.stdout;
    assert!(!reference.is_empty());
    let frame_sz = 320 * 180;
    assert_eq!(reference.len() % frame_sz, 0);

    // Our NVDEC path: decode all frames (stride 1), bicubic gray with bt709 cascade.
    let mut e = Engine::new(EngineOptions::default());
    let gpu = e.load_gray_frames_nvdec_stride(FIXTURE, 1, 320, 180).expect("nvdec gray");
    assert_eq!(gpu.len(), reference.len(),
        "byte count: nvdec {} vs ffmpeg {}", gpu.len(), reference.len());

    if gpu.len() == reference.len() {
        if let Some(i) = gpu.iter().zip(reference).position(|(a, b)| a != b) {
            panic!("gray byte {i} (frame {}, row {}): nvdec {} != ffmpeg {}",
                i / frame_sz, (i % frame_sz) / 320, gpu[i], reference[i]);
        }
    }
    assert_eq!(gpu, reference.as_slice(), "nvdec gray == ffmpeg gray");
}

#[test]
fn nvdec_gpu_bicubic_gray_matches_ffmpeg_default_colorspace() {
    // 241f6d is unknown colorspace -> Default -> GPU bicubic gray path in the
    // engine. Compare the engine's NVDEC->GPU gray against ffmpeg cuda hwdecode
    // + CPU scale=320:180,format=gray (no bt709 tag -> default table).
    let src = r"bench/videos\241f6d324dd2cda3.mp4";
    let out = Command::new("ffmpeg")
        .args([
            "-nostdin", "-hide_banner", "-loglevel", "error",
            "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
            "-i", src,
            "-vf", "hwdownload,format=nv12,scale=320:180,format=gray",
            "-f", "rawvideo", "pipe:1",
        ])
        .output()
        .expect("ffmpeg reference");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let reference = &out.stdout;
    let frame_sz = 320 * 180;
    assert_eq!(reference.len() % frame_sz, 0);

    let mut e = Engine::new(EngineOptions::default());
    let gpu = e.load_gray_frames_nvdec_stride(src, 1, 320, 180).expect("nvdec gpu gray");
    assert_eq!(gpu.len(), reference.len(),
        "byte count: nvdec {} vs ffmpeg {}", gpu.len(), reference.len());
    if let Some(i) = gpu.iter().zip(reference).position(|(a, b)| a != b) {
        panic!("gpu bicubic gray byte {i}: nvdec {} != ffmpeg {}", gpu[i], reference[i]);
    }
    assert_eq!(gpu, reference.as_slice(), "nvdec GPU bicubic gray == ffmpeg gray");
}
