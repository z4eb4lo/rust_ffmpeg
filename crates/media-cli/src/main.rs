//! rustmedia CLI: diagnostics and probe.

use media_core::{sample::sample_positions, version};
use std::process::Command;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = match args.as_slice() {
        [] => {
            usage();
            0
        }
        [cmd] if cmd == "version" || cmd == "--version" || cmd == "-V" => {
            println!("rustmedia {}", version());
            0
        }
        [cmd, path] if cmd == "probe" => probe(path),
        [cmd, path, step, limit]
            if cmd == "sample" =>
        {
            sample_cmd(path, step, limit)
        }
        _ => {
            eprintln!("unknown command");
            usage();
            2
        }
    };
    std::process::exit(code);
}

fn usage() {
    eprintln!(
        "rustmedia <command> [args]\n\
         commands:\n\
         \x20 version\n\
         \x20 probe <video>          ffprobe-backed metadata (json)\n\
         \x20 sample <video> <step> <limit>  decode sample_positions (json)"
    );
}

fn probe(path: &str) -> i32 {
    let out = Command::new("ffprobe")
        .args([
            "-v", "error", "-select_streams", "v:0",
            "-show_entries",
            "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames,duration,time_base",
            "-show_entries", "format=format_name,duration",
            "-of", "json", path,
        ])
        .output();
    match out {
        Ok(o) if o.status.success() => {
            println!("{}", String::from_utf8_lossy(&o.stdout));
            0
        }
        Ok(o) => {
            eprintln!("{}", String::from_utf8_lossy(&o.stderr));
            1
        }
        Err(e) => {
            eprintln!("ffprobe: {e}");
            1
        }
    }
}

fn sample_cmd(path: &str, step_s: &str, limit_s: &str) -> i32 {
    // Uses ffprobe duration/fps, then ports sample_positions.
    let out = Command::new("ffprobe")
        .args([
            "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=r_frame_rate",
            "-show_entries", "format=duration",
            "-of", "json", path,
        ])
        .output()
        .expect("ffprobe run");
    if !out.status.success() {
        eprintln!("{}", String::from_utf8_lossy(&out.stderr));
        return 1;
    }
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap_or_default();
    let duration = v["format"]["duration"].as_str().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
    let fps = v["streams"][0]["r_frame_rate"].as_str()
        .and_then(|s| s.split('/').collect::<Vec<_>>()[..2].try_into().ok())
        .and_then(|[n, d]: [&str; 2]| {
            let n: f64 = n.parse().ok()?;
            let d: f64 = d.parse().ok()?;
            if d > 0.0 { Some(n / d) } else { None }
        })
        .unwrap_or(25.0);
    let step: u64 = step_s.parse().unwrap_or(8);
    let limit: u64 = limit_s.parse().unwrap_or(500);
    let pos = sample_positions(duration, fps, step, limit);
    println!("{}", serde_json::to_string(&pos).unwrap());
    0
}
