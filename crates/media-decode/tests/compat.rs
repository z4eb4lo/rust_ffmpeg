//! Byte-exact compatibility of FfmpegDecoder against the reference ffmpeg
//! commands used by pipeline. Read-only access to . fixtures.

use media_core::{frame::PixelFormat, selector::FrameSelection};
use media_decode::{ffmpeg::build_filter, probe_ffprobe, FfmpegDecoder, FfmpegOptions};
use std::process::{Command, Stdio};

const FIXTURE: &str = r"bench/videos/50cda54c6dada90e.mp4";
const FFMPEG: &str = "ffmpeg";

fn reference_raw(filter: &str, passthrough: bool, max_frames: u64) -> Vec<u8> {
    let mut cmd = Command::new(FFMPEG);
    cmd.args(["-nostdin", "-hide_banner", "-loglevel", "error", "-xerror", "-i", FIXTURE,
        "-map", "0:v:0", "-an", "-sn", "-dn"]);
    if passthrough {
        cmd.args(["-fps_mode", "passthrough"]);
    }
    cmd.args(["-vf", filter, "-f", "rawvideo", "pipe:1"]);
    if max_frames > 0 {
        // -frames:v must precede output; rebuild with it
        let mut cmd2 = Command::new(FFMPEG);
        cmd2.args(["-nostdin", "-hide_banner", "-loglevel", "error", "-xerror", "-i", FIXTURE,
            "-map", "0:v:0", "-an", "-sn", "-dn"]);
        if passthrough {
            cmd2.args(["-fps_mode", "passthrough"]);
        }
        cmd2.args(["-vf", filter, "-frames:v", &max_frames.to_string(), "-f", "rawvideo", "pipe:1"]);
        let out = cmd2.stdout(Stdio::piped()).stderr(Stdio::null()).output().expect("spawn");
        assert!(out.status.success(), "reference ffmpeg failed");
        return out.stdout;
    }
    let out = cmd.stdout(Stdio::piped()).stderr(Stdio::null()).output().expect("spawn");
    assert!(out.status.success(), "reference ffmpeg failed");
    out.stdout
}

#[test]
fn all_selection_byte_exact() {
    let meta = probe_ffprobe(FIXTURE).expect("probe");
    let filter = build_filter(&FrameSelection::All, meta.width, meta.height, None, false, PixelFormat::Rgb24, None).unwrap();
    let ref_bytes = reference_raw(&filter, true, 0);

    let mut dec = FfmpegDecoder::open(FIXTURE, &FfmpegOptions {
        selection: FrameSelection::All,
        format: PixelFormat::Rgb24,
        ..Default::default()
    }).expect("open");
    let mut got = Vec::new();
    loop {
        match dec.next_frame().expect("frame") {
            Some(f) => got.extend_from_slice(&f.data),
            None => break,
        }
    }
    dec.close().ok();
    assert_eq!(got.len(), ref_bytes.len(), "byte length mismatch: rust={} ref={}", got.len(), ref_bytes.len());
    assert_eq!(got, ref_bytes, "byte content mismatch");
}

#[test]
fn positions_byte_exact() {
    let meta = probe_ffprobe(FIXTURE).expect("probe");
    let n = meta.frame_count.unwrap_or(50).min(50) as u64;
    let positions = vec![0u64, n / 2, n.saturating_sub(1)];
    let filter = build_filter(&FrameSelection::Positions { indices: positions.clone() }, meta.width, meta.height, None, false, PixelFormat::Rgb24, None).unwrap();
    let ref_bytes = reference_raw(&filter, true, 0);

    let mut dec = FfmpegDecoder::open(FIXTURE, &FfmpegOptions {
        selection: FrameSelection::Positions { indices: positions },
        format: PixelFormat::Rgb24,
        ..Default::default()
    }).expect("open");
    let mut got = Vec::new();
    loop {
        match dec.next_frame().expect("frame") {
            Some(f) => got.extend_from_slice(&f.data),
            None => break,
        }
    }
    dec.close().ok();
    assert_eq!(got.len(), ref_bytes.len(), "rust={} ref={}", got.len(), ref_bytes.len());
    assert_eq!(got, ref_bytes);
}

#[test]
fn fps4_byte_exact() {
    let meta = probe_ffprobe(FIXTURE).expect("probe");
    let filter = build_filter(&FrameSelection::Fps { numerator: 4, denominator: 1, limit: None }, meta.width, meta.height, None, false, PixelFormat::Rgb24, None).unwrap();
    // fps filter: no passthrough (legacy wide path has no -fps_mode)
    let ref_bytes = reference_raw(&filter, false, 0);

    let mut dec = FfmpegDecoder::open(FIXTURE, &FfmpegOptions {
        selection: FrameSelection::Fps { numerator: 4, denominator: 1, limit: None },
        format: PixelFormat::Rgb24,
        ..Default::default()
    }).expect("open");
    let mut got = Vec::new();
    loop {
        match dec.next_frame().expect("frame") {
            Some(f) => got.extend_from_slice(&f.data),
            None => break,
        }
    }
    dec.close().ok();
    assert_eq!(got.len(), ref_bytes.len(), "rust={} ref={}", got.len(), ref_bytes.len());
    assert_eq!(got, ref_bytes);
}

#[test]
fn gray_wide_byte_exact() {
    let meta = probe_ffprobe(FIXTURE).expect("probe");
    let filter = format!("fps=5/1,scale=320:180,format=gray");
    let _ = meta;
    let ref_bytes = reference_raw(&filter, false, 400);

    let mut dec = FfmpegDecoder::open(FIXTURE, &FfmpegOptions {
        selection: FrameSelection::Fps { numerator: 5, denominator: 1, limit: Some(400) },
        size: None,
        out: Some((320, 180)),
        format: PixelFormat::Gray8,
        max_frames: 400,
        ..Default::default()
    }).expect("open");
    let mut got = Vec::new();
    loop {
        match dec.next_frame().expect("frame") {
            Some(f) => got.extend_from_slice(&f.data),
            None => break,
        }
    }
    dec.close().ok();
    assert_eq!(got.len(), ref_bytes.len(), "rust={} ref={}", got.len(), ref_bytes.len());
    assert_eq!(got, ref_bytes);
}
