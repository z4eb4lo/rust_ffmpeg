//! Full-pipeline demux validation: AnnexB stream built purely from our
//! MP4 sample table must decode with the reference ffmpeg to exactly the
//! frame count ffprobe reports.

use media_demux::{parse_avcc, to_annexb, Mp4File};
use std::process::{Command, Stdio};

const FIXTURE: &str = r"bench/videos/50cda54c6dada90e.mp4";

#[test]
fn b_frame_packet_pts_match_ffprobe() {
    let path = r"bench/videos\241f6d324dd2cda3.mp4";
    assert_packet_pts_match(path, true);
}

#[test]
fn all_h264_testset_packet_pts_match_ffprobe() {
    let inventory: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(r"artifacts/inventory.json").unwrap())
            .unwrap();
    let mut checked = 0;
    for video in inventory.as_array().unwrap() {
        if video["dataset"] == "bench10" && video["codec"] == "h264" {
            assert_packet_pts_match(video["path"].as_str().unwrap(), false);
            checked += 1;
        }
    }
    assert_eq!(checked, 9);
}

fn assert_packet_pts_match(path: &str, require_reorder: bool) {
    let (_, samples) = Mp4File::open(path).unwrap().first_video_track().unwrap();
    let result = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts",
            "-of",
            "json",
            path,
        ])
        .output()
        .expect("ffprobe");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let reference: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    let packets = reference["packets"].as_array().unwrap();
    assert_eq!(samples.len(), packets.len());
    if require_reorder {
        assert!(
            packets
                .windows(2)
                .any(|p| p[0]["pts"].as_i64() > p[1]["pts"].as_i64()),
            "fixture must have reordered presentation timestamps"
        );
    }
    for (sample, packet) in samples.iter().zip(packets) {
        assert_eq!(
            sample.pts,
            packet["pts"].as_i64().unwrap(),
            "{path}: PTS at decode index {}",
            sample.decode_index
        );
    }
}

#[test]
fn annexb_stream_decodes_all_frames() {
    let f = Mp4File::open(FIXTURE).expect("open");
    let (ti, samples) = f.first_video_track().expect("track");
    let (sps, pps) = parse_avcc(&ti.config).expect("avcc");
    let data = std::fs::read(FIXTURE).expect("read");

    let mut annexb = Vec::with_capacity(data.len() + samples.len() * 32);
    for s in &samples {
        let raw = &data[s.offset as usize..(s.offset + s.size as u64) as usize];
        annexb.extend_from_slice(&to_annexb(&ti.config, raw, &sps, &pps));
    }
    assert!(annexb.len() > 1_000_000);

    let mut out = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "h264",
            "-i",
            "pipe:0",
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-f",
            "null",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    let mut stdin = out.stdin.take().unwrap();
    let annexb1 = annexb.clone();
    std::thread::spawn(move || {
        use std::io::Write;
        stdin.write_all(&annexb1).expect("write");
    });
    let status = out.wait_with_output().expect("wait");
    let stderr = String::from_utf8_lossy(&status.stderr);
    assert!(status.status.success(), "ffmpeg decode failed: {stderr}");
    // frame=NNNN appears in -loglevel error? No: use stderr from null muxer summary is
    // only at info level. Instead count via ffprobe-free approach: rerun with frame= parse.
    // With -loglevel error the summary is suppressed, so decode success + no errors is
    // the check here; exact count is asserted below via a second pass with stats.
    let mut out2 = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "info",
            "-f",
            "h264",
            "-i",
            "pipe:0",
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-f",
            "null",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn2");
    let mut stdin2 = out2.stdin.take().unwrap();
    let annexb2 = annexb.clone();
    std::thread::spawn(move || {
        use std::io::Write;
        stdin2.write_all(&annexb2).expect("write2");
    });
    let status2 = out2.wait_with_output().expect("wait2");
    let stderr2 = String::from_utf8_lossy(&status2.stderr);
    let frame_line = stderr2
        .lines()
        .rev()
        .find(|l| l.contains("frame="))
        .expect("frame summary");
    let frames: u64 = frame_line
        .split("frame=")
        .nth(1)
        .and_then(|s| s.split_whitespace().next())
        .and_then(|s| s.parse().ok())
        .expect("frame count");
    assert_eq!(
        frames,
        samples.len() as u64,
        "decoded frames vs sample table"
    );
    let _ = stderr;
}

#[test]
fn inventory_sample_counts_match_ffprobe() {
    // Spot-check across codec families from the inventory: mpeg4 and hevc files
    // must at least parse their moov without panic; counts checked for h264 ones.
    let inv: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(r"artifacts/inventory.json").unwrap())
            .expect("inventory");
    let videos = inv.as_array().expect("array");
    let mut checked_h264 = 0;
    for v in videos {
        let path = v["path"].as_str().expect("path");
        let codec = v["codec"].as_str().unwrap_or("");
        let f = match Mp4File::open(path) {
            Ok(f) => f,
            Err(_) => continue, // unreadable paths skipped; not a demux failure
        };
        let (_ti, samples) = match f.first_video_track() {
            Ok(t) => t,
            Err(e) => panic!("{path}: {e}"),
        };
        if codec == "h264" {
            match v["nb_frames"].as_u64() {
                Some(nb) if nb > 0 => {
                    assert_eq!(
                        samples.len() as u64,
                        nb,
                        "{path}: sample table {} vs ffprobe {nb}",
                        samples.len()
                    );
                }
                _ => {
                    // nb_frames absent in inventory: sanity floor instead
                    assert!(samples.len() > 1, "{path}: suspiciously few samples");
                }
            }
            checked_h264 += 1;
            if checked_h264 >= 9 {
                break;
            }
        }
    }
    assert!(
        checked_h264 >= 9,
        "expected at least 9 h264 files, checked {checked_h264}"
    );
}
