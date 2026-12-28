use media_core::{error::{MediaError, MediaResult}, metadata::VideoMetadata};
use serde_json::Value;
use std::io::Read;
use std::process::{Command, Stdio};
use std::time::Duration;

const PROBE_TIMEOUT: Duration = Duration::from_secs(60);

/// Run ffprobe with the legacy decode field set and map to VideoMetadata.
/// fps fallback 25.0 mirrors decode._probe.
pub fn probe_ffprobe(path: &str) -> MediaResult<VideoMetadata> {
    let mut child = Command::new("ffprobe")
        .args([
            "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,codec_name,pix_fmt,color_space,color_range",
            "-show_entries", "format=duration,format_name",
            "-of", "json", path,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| MediaError::InternalError(format!("ffprobe spawn: {e}")))?;
    let mut stdout = child.stdout.take().expect("piped");
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let res = stdout.read_to_end(&mut buf).map(|_| buf);
        tx.send(res).ok();
    });
    let out = match rx.recv_timeout(PROBE_TIMEOUT) {
        Ok(Ok(buf)) => buf,
        Ok(Err(e)) => return Err(MediaError::ProbeFailed(e.to_string())),
        Err(_) => {
            child.kill().ok();
            return Err(MediaError::Timeout(format!("ffprobe: {path}")));
        }
    };
    let status = child
        .wait()
        .map_err(|e| MediaError::InternalError(format!("ffprobe wait: {e}")))?;
    if !status.success() {
        return Err(MediaError::ProbeFailed(format!("ffprobe {status}: {path}")));
    }
    let v: Value = serde_json::from_slice(&out)
        .map_err(|e| MediaError::InvalidMetadata(e.to_string()))?;
    let st = &v["streams"][0];
    let fmt = &v["format"];
    let (fps_num, fps_den) = parse_rate(st["r_frame_rate"].as_str().unwrap_or("25/1"));
    let (avg_num, avg_den) = parse_rate(st["avg_frame_rate"].as_str().unwrap_or("25/1"));
    let (tb_num, tb_den) = parse_rate_i("1/25");
    Ok(VideoMetadata {
        width: st["width"].as_u64().unwrap_or(0) as u32,
        height: st["height"].as_u64().unwrap_or(0) as u32,
        codec: st["codec_name"].as_str().unwrap_or("").to_string(),
        pixel_format: st["pix_fmt"].as_str().unwrap_or("").to_string(),
        duration: fmt["duration"].as_str().and_then(|s| s.parse::<f64>().ok()),
        frame_count: st["nb_frames"].as_str().and_then(|s| s.parse::<u64>().ok()),
        fps_num,
        fps_den,
        avg_fps_num: avg_num,
        avg_fps_den: avg_den,
        time_base_num: tb_num,
        time_base_den: tb_den,
        container: fmt["format_name"].as_str().map(|s| s.to_string()),
        color_space: st["color_space"].as_str().unwrap_or("").to_string(),
        color_range: st["color_range"].as_str().unwrap_or("").to_string(),
    })
}

fn parse_rate(s: &str) -> (u32, u32) {
    let mut it = s.split('/');
    let n = it.next().and_then(|x| x.parse().ok()).unwrap_or(25);
    let d = it.next().and_then(|x| x.parse().ok()).unwrap_or(1);
    (n, if d == 0 { 1 } else { d })
}

fn parse_rate_i(s: &str) -> (i32, i32) {
    let mut it = s.split('/');
    let n = it.next().and_then(|x| x.parse().ok()).unwrap_or(1);
    let d = it.next().and_then(|x| x.parse().ok()).unwrap_or(25);
    (n, if d == 0 { 1 } else { d })
}
