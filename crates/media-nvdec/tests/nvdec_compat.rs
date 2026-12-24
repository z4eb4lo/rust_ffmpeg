//! NVDEC direct decode must produce the same frame count as the sample table
//! and NV12 luma bytes matching the reference ffmpeg NVDEC pipeline output.

use media_nvdec::{decode_h264_nvdec, decode_hevc_nvdec};
use std::process::{Command, Stdio};

const FIXTURE: &str = r"bench/videos/50cda54c6dada90e.mp4";

#[test]
fn nvdec_full_nv12_matches_ffmpeg_across_frame_num_wraps() {
    assert_full_nv12_matches_ffmpeg(FIXTURE, 1800);
}

#[test]
fn nvdec_b_frames_match_ffmpeg_in_display_order() {
    assert_full_nv12_matches_ffmpeg(r"bench/videos\241f6d324dd2cda3.mp4", 423);
}

#[test]
fn nvdec_other_h264_testset_match_ffmpeg() {
    let cases = [
        ("0d9738b8760e117e", 1500),
        ("31093255e2ab6ef6", 259),
        ("3b34003140d32252", 1500),
        ("5f67353ff4ad0aff", 1500),
    ];
    for (name, count) in cases {
        eprintln!("checking testset {name}");
        assert_full_nv12_matches_ffmpeg(&format!(r"bench/videos\{name}.mp4"), count);
    }
}

#[test]
fn nvdec_remaining_h264_testset_match_ffmpeg() {
    let cases = [
        ("68f58f6e61ee85e9", 1599),
        ("7b086d2c84283082", 1801),
        ("bd701afe2e5fe25b", 1502),
        ("f14c0ca22292e993", 1048),
    ];
    for (name, count) in cases {
        eprintln!("checking testset {name}");
        assert_full_nv12_matches_ffmpeg(&format!(r"bench/videos\{name}.mp4"), count);
    }
}

fn assert_full_nv12_matches_ffmpeg(path: &str, expected_frames: usize) {
    use std::io::Read;
    let reference = format!(
        r"artifacts/nvdec_test\full_reference_{}.nv12",
        std::process::id()
    );
    let result = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-xerror",
            "-y",
            "-hwaccel",
            "cuda",
            "-hwaccel_output_format",
            "cuda",
            "-i",
            path,
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-vf",
            "hwdownload,format=nv12",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            &reference,
        ])
        .output()
        .expect("spawn reference");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let (w, h, frames) = decode_h264_nvdec(path).expect("decode full stream");
    let frame_size = (w * h * 3 / 2) as usize;
    let mut input = std::fs::File::open(&reference).unwrap();
    assert_eq!(
        input.metadata().unwrap().len(),
        (frames.len() * frame_size) as u64
    );
    assert_eq!(frames.len(), expected_frames);
    let mut packed = vec![0; frame_size];
    for (fi, (pitch, bytes)) in frames.iter().enumerate() {
        input.read_exact(&mut packed).expect("reference frame");
        // Both Y and interleaved UV, excluding only device pitch padding.
        for row in 0..(h * 3 / 2) as usize {
            let actual = &bytes[row * *pitch as usize..row * *pitch as usize + w as usize];
            let expected = &packed[row * w as usize..(row + 1) * w as usize];
            if let Some(col) = actual.iter().zip(expected).position(|(a, b)| a != b) {
                panic!(
                    "NV12 mismatch frame {fi}, row {row}, column {col}: {} != {}",
                    actual[col], expected[col]
                );
            }
        }
    }
    drop(input);
    std::fs::remove_file(reference).unwrap();
}

#[test]
fn dump_fixtures_for_ctest() {
    let dir = r"artifacts/nvdec_test";
    std::fs::create_dir_all(dir).unwrap();
    let mp4 = media_demux::Mp4File::open(FIXTURE).unwrap();
    let (ti, samples) = mp4.first_video_track().unwrap();
    std::fs::write(format!(r"{dir}\seq.bin"), &ti.config).unwrap();
    let data = std::fs::read(FIXTURE).unwrap();
    let mut out = Vec::new();
    for s in &samples {
        let raw = &data[s.offset as usize..(s.offset + s.size as u64) as usize];
        out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        out.extend_from_slice(raw);
    }
    std::fs::write(format!(r"{dir}\samples.bin"), &out).unwrap();
    std::fs::write(
        format!(r"{dir}\meta.txt"),
        format!("{} {} {}", ti.width, ti.height, samples.len()),
    )
    .unwrap();
}

#[test]
fn nvdec_decodes_all_frames_nv12() {
    let (w, h, frames) = decode_h264_nvdec(FIXTURE).expect("nvdec decode");
    assert_eq!(w, 1152);
    assert_eq!(h, 720);
    // 1824 samples; the 24 edit-list pre-roll samples (pts < 0) are dropped by
    // FFmpeg's mov demuxer, so the NVDEC output matches at 1800.
    assert_eq!(frames.len(), 1800, "display order count");
    // First frame: non-trivial content.
    let (pitch, buf) = &frames[0];
    assert!(*pitch as usize >= w as usize);
    let ys = &buf[0..*pitch as usize * h as usize];
    let nonzero = ys.iter().filter(|&&b| b != 16 && b != 0).count();
    assert!(nonzero > ys.len() / 2, "luma looks blank");
}

#[test]
fn nvdec_synth_matches_ffmpeg() {
    // All-intra synthetic stream: isolates the manual picparams path from
    // reference/DPB logic.
    let dir = r"artifacts/nvdec_test";
    let mp4 = format!(r"{dir}\synth.mp4");
    let (w, h, frames) = decode_h264_nvdec(&mp4).expect("nvdec synth");
    assert_eq!((w, h), (320, 240));
    assert_eq!(frames.len(), 25, "1s @25fps all-intra");
    let refdata = std::fs::read(format!(r"{dir}\synth_ref.nv12")).unwrap();
    let frame_sz = (320 * 240 * 3 / 2) as usize;
    let n = refdata.len() / frame_sz;
    for fi in 0..n.min(frames.len()) {
        let (pitch, buf) = &frames[fi];
        let ref_y = &refdata[fi * frame_sz..fi * frame_sz + (320 * 240) as usize];
        let ours_y = &buf[0..(*pitch as usize) * 240];
        if *pitch as usize == w as usize {
            assert_eq!(ours_y, ref_y, "synth Y frame {fi}");
        } else {
            for row in 0..240usize {
                assert_eq!(
                    &ours_y[row * *pitch as usize..row * *pitch as usize + w as usize],
                    &ref_y[row * w as usize..(row + 1) * w as usize],
                    "synth Y frame {fi} row {row}"
                );
            }
        }
    }
}

#[test]
fn nvdec_reenc_matches_ffmpeg() {
    // Fixture re-encoded with x264 High/no-B: isolates fixture-encoder quirks.
    let dir = r"artifacts/nvdec_test";
    // Generated scratch fixture (x264 re-encode of 50cda54c6dada90e); skip when
    // absent rather than hard-fail — the engine's NVDEC byte-exactness is covered
    // by nvdec_full_nv12 / b_frames / testset tests against live ffmpeg cuda.
    if !std::path::Path::new(&format!(r"{dir}\reenc.mp4")).exists()
        || !std::path::Path::new(&format!(r"{dir}\reenc_ref.nv12")).exists()
    {
        eprintln!("nvdec_reenc: fixture reenc.mp4/reenc_ref.nv12 absent, skipping");
        return;
    }
    let (w, h, frames) = decode_h264_nvdec(&format!(r"{dir}\reenc.mp4")).expect("nvdec reenc");
    assert_eq!((w, h), (1152, 720));
    let refdata = std::fs::read(format!(r"{dir}\reenc_ref.nv12")).unwrap();
    let frame_sz = (1152 * 720 * 3 / 2) as usize;
    let n = refdata.len() / frame_sz;
    for fi in 0..n.min(frames.len()) {
        let (pitch, buf) = &frames[fi];
        let ref_y = &refdata[fi * frame_sz..fi * frame_sz + (1152 * 720) as usize];
        let ours_y = &buf[0..(*pitch as usize) * h as usize];
        for row in 0..h as usize {
            assert_eq!(
                &ours_y[row * *pitch as usize..row * *pitch as usize + w as usize],
                &ref_y[row * w as usize..(row + 1) * w as usize],
                "reenc Y frame {fi} row {row}"
            );
        }
    }
}

#[test]
fn nvdec_r1_matches_ffmpeg() {
    // x264 High/CABAC/refs=1/no-B (log2fn=4): isolates refs=1 from fixture log2fn=8.
    let dir = r"artifacts/nvdec_test";
    if !std::path::Path::new(&format!(r"{dir}\r1.mp4")).exists()
        || !std::path::Path::new(&format!(r"{dir}\r1_ref.nv12")).exists()
    {
        eprintln!("nvdec_r1: fixture r1.mp4/r1_ref.nv12 absent, skipping");
        return;
    }
    let (w, h, frames) = decode_h264_nvdec(&format!(r"{dir}\r1.mp4")).expect("nvdec r1");
    assert_eq!((w, h), (1152, 720));
    let refdata = std::fs::read(format!(r"{dir}\r1_ref.nv12")).unwrap();
    let frame_sz = (1152 * 720 * 3 / 2) as usize;
    let n = refdata.len() / frame_sz;
    for fi in 0..n.min(frames.len()) {
        let (pitch, buf) = &frames[fi];
        let ref_y = &refdata[fi * frame_sz..fi * frame_sz + (1152 * 720) as usize];
        let ours_y = &buf[0..(*pitch as usize) * h as usize];
        for row in 0..h as usize {
            assert_eq!(
                &ours_y[row * *pitch as usize..row * *pitch as usize + w as usize],
                &ref_y[row * w as usize..(row + 1) * w as usize],
                "r1 Y frame {fi} row {row}"
            );
        }
    }
}

#[test]
fn nvdec_fixture_l4_isolation() {
    // Fixture re-packed with log2fn=4 (SPS patched, slices repacked, CABAC
    // alignment rebuilt): isolates log2fn=8 as the NVDEC trigger.
    let dir = r"artifacts/nvdec_test";
    if !std::path::Path::new(&format!(r"{dir}\fixture_l4.mp4")).exists()
        || !std::path::Path::new(&format!(r"{dir}\fixture_l4_ref.nv12")).exists()
    {
        eprintln!("nvdec_fixture_l4: fixture fixture_l4.mp4/fixture_l4_ref.nv12 absent, skipping");
        return;
    }
    let (w, h, frames) = decode_h264_nvdec(&format!(r"{dir}\fixture_l4.mp4")).expect("nvdec l4");
    assert_eq!((w, h), (1152, 720));
    let refdata = std::fs::read(format!(r"{dir}\fixture_l4_ref.nv12")).unwrap();
    let frame_sz = (1152 * 720 * 3 / 2) as usize;
    let n = refdata.len() / frame_sz;
    for fi in 0..n.min(frames.len()) {
        let (p2, b2) = &frames[fi];
        let ref_y = &refdata[fi * frame_sz..fi * frame_sz + (1152 * 720) as usize];
        let ours_y = &b2[0..(*p2 as usize) * h as usize];
        for row in 0..h as usize {
            assert_eq!(
                &ours_y[row * *p2 as usize..row * *p2 as usize + w as usize],
                &ref_y[row * w as usize..(row + 1) * w as usize],
                "l4 Y frame {fi} row {row}"
            );
        }
    }
}

#[test]
fn nvdec_luma_matches_ffmpeg_nvdec() {
    // Reference: ffmpeg with -hwaccel cuda -hwaccel_output_format cuda,
    // scale_cuda none, hwdownload, format=nv12 -> rawvideo.
    let out = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-xerror",
            "-hwaccel",
            "cuda",
            "-hwaccel_output_format",
            "cuda",
            "-i",
            FIXTURE,
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-vf",
            "hwdownload,format=nv12",
            "-fps_mode",
            "passthrough",
            "-frames:v",
            "8",
            "-f",
            "rawvideo",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn");
    assert!(
        out.status.success(),
        "reference failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let frame_sz = 1152 * 720 * 3 / 2;
    assert_eq!(out.stdout.len() % frame_sz, 0);
    let n = out.stdout.len() / frame_sz;

    let (w, h, frames) = decode_h264_nvdec(FIXTURE).expect("nvdec");
    assert_eq!(n, 8);
    {
        let dir = r"artifacts/nvdec_test";
        let (p2, b2) = &frames[0];
        let mut row0 = Vec::new();
        for row in 0..4usize {
            row0.extend_from_slice(&b2[row * *p2 as usize..row * *p2 as usize + w as usize]);
        }
        std::fs::write(format!(r"{dir}\ours_f0_rows.bin"), &row0).unwrap();
        // full frame 0 NV12 (Y plane only, pitch-stripped)
        let mut y = Vec::with_capacity((w * h) as usize);
        for row in 0..h as usize {
            y.extend_from_slice(&b2[row * *p2 as usize..row * *p2 as usize + w as usize]);
        }
        std::fs::write(format!(r"{dir}\ours_f0_y.bin"), &y).unwrap();
        let mut ref_rows = Vec::new();
        for fi in 0..3usize {
            ref_rows.extend_from_slice(&out.stdout[fi * frame_sz..fi * frame_sz + w as usize]);
        }
        std::fs::write(format!(r"{dir}\ref_f0_rows.bin"), &ref_rows).unwrap();
        std::fs::write(format!(r"{dir}\ref_f0_full.nv12"), &out.stdout[0..frame_sz]).unwrap();
        // dump Y planes of first 8 frames for offline comparison
        let mut all_y = Vec::new();
        for fi in 0..8usize.min(frames.len()) {
            let (p2, b2) = &frames[fi];
            for row in 0..h as usize {
                all_y.extend_from_slice(&b2[row * *p2 as usize..row * *p2 as usize + w as usize]);
            }
        }
        std::fs::write(format!(r"{dir}\ours_all_y.bin"), &all_y).unwrap();
    }
    for fi in 0..n {
        let (_p2, b2) = &frames[fi];
        let ref_y = &out.stdout[fi * frame_sz..fi * frame_sz + 24];
        let ours_y = &b2[0..24];
        eprintln!("frame {fi}: ours={ours_y:02x?}\n          ref ={ref_y:02x?}");
    }
    let (_pitch, _buf) = &frames[0];
    // Compare Y plane of first frames: ffmpeg stride = w (rawvideo nv12 packed).
    let mut compared = 0;
    for fi in 0..n.min(frames.len()) {
        let (p2, b2) = &frames[fi];
        let ref_y = &out.stdout[fi * frame_sz..fi * frame_sz + 1152 * 720];
        let ours_y = &b2[0..(*p2 as usize) * h as usize];
        // If pitch == w, direct compare; else row-wise.
        if *p2 as usize == w as usize {
            assert_eq!(ours_y, ref_y, "Y plane frame {fi} mismatch");
            compared += 1;
        } else {
            for row in 0..h as usize {
                assert_eq!(
                    &ours_y[row * *p2 as usize..row * *p2 as usize + w as usize],
                    &ref_y[row * w as usize..(row + 1) * w as usize],
                    "Y row frame {fi} row {row} mismatch (pitch {p2})"
                );
            }
            compared += 1;
        }
    }
    assert_eq!(compared, n);
}

#[test]
fn nvdec_hevc_decodes_frames() {
    // HEVC decode smoke test: open a HEVC MP4, decode, verify frame count > 0
    // and NV12 output dimensions match. Skips if no HEVC fixture present.
    let hevc_fixtures = [
        "bench/videos/hevc_sample.mp4",
        r"bench/videos\hevc_sample.mp4",
        r"D:\rustmedia\bench\videos\hevc_sample.mp4",
    ];
    let path = hevc_fixtures
        .iter()
        .find(|p| std::path::Path::new(p).exists());
    let Some(path) = path else {
        eprintln!("no HEVC fixture found, skipping");
        return;
    };
    let (w, h, frames) = decode_hevc_nvdec(path).expect("hevc decode");
    assert!(w > 0 && h > 0, "coded dimensions must be positive");
    assert!(!frames.is_empty(), "must decode at least one frame");
    for (pitch, nv12) in &frames {
        assert_eq!(
            *pitch as usize * h as usize * 3 / 2,
            nv12.len(),
            "NV12 size mismatch: pitch={pitch} h={h} len={}",
            nv12.len()
        );
    }
    eprintln!("HEVC decode OK: {w}x{h}, {} frames", frames.len());
}

#[test]
fn nvdec_hevc_multigpu_decodes_frames() {
    use media_nvdec::decode_hevc_nvdec_multigpu;
    let hevc_fixtures = [
        "bench/videos/hevc_sample.mp4",
        r"bench/videos\hevc_sample.mp4",
        r"D:\rustmedia\bench\videos\hevc_sample.mp4",
    ];
    let path = hevc_fixtures
        .iter()
        .find(|p| std::path::Path::new(p).exists());
    let Some(path) = path else {
        eprintln!("no HEVC fixture found, skipping");
        return;
    };
    let (w, h, frames) = decode_hevc_nvdec_multigpu(path).expect("hevc multigpu decode");
    assert!(w > 0 && h > 0, "coded dimensions must be positive");
    assert!(!frames.is_empty(), "must decode at least one frame");
    for (pitch, nv12) in &frames {
        assert_eq!(
            *pitch as usize * h as usize * 3 / 2,
            nv12.len(),
            "NV12 size mismatch: pitch={pitch} h={h} len={}",
            nv12.len()
        );
    }
    eprintln!("HEVC multigpu decode OK: {w}x{h}, {} frames", frames.len());
}

#[test]
fn nvdec_hevc_streaming_decodes_frames() {
    use media_nvdec::HevcFrameStream;
    let hevc_fixtures = [
        "bench/videos/hevc_sample.mp4",
        r"bench/videos\hevc_sample.mp4",
        r"D:\rustmedia\bench\videos\hevc_sample.mp4",
    ];
    let path = hevc_fixtures
        .iter()
        .find(|p| std::path::Path::new(p).exists());
    let Some(path) = path else {
        eprintln!("no HEVC fixture found, skipping");
        return;
    };
    let stream = HevcFrameStream::open(path).expect("open hevc stream");
    let h = stream.height;
    let mut count = 0u32;
    let mut total_bytes = 0usize;
    while let Some(result) = stream.next() {
        let frame = result.expect("stream frame error");
        assert!(frame.nv12.len() > 0, "empty NV12 frame");
        count += 1;
        total_bytes += frame.nv12.len();
    }
    assert!(count > 0, "stream produced no frames");
    eprintln!(
        "HEVC streaming OK: {}x{h}, {count} frames, {total_bytes} bytes",
        stream.width
    );
}
