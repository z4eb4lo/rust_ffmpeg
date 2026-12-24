//! Isolated AVX2 vs scalar timing for the planar luma hot path on real footage.
//! cargo run --release -p media-processing --example bench_avx2

use media_processing::{scale_planar, set_avx2_override, Plane, Yuv420};
use std::process::Command;
use std::time::Instant;

fn y400(src: &str) -> Vec<u8> {
    let out = Command::new("ffmpeg")
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-i", src,
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1"])
        .output().expect("ffmpeg");
    assert!(out.status.success());
    out.stdout
}

fn med(mut v: Vec<f64>) -> f64 { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] }

fn main() {
    let bench = r"bench/videos\241f6d324dd2cda3.mp4";
    let data = y400(bench);
    let (w, h) = (1920usize, 1080usize);
    let cw = w / 2; let ch = h / 2;
    let yl: &mut [u8] = Box::leak(data[..w * h].to_vec().into_boxed_slice());
    let ul: &mut [u8] = Box::leak(data[w * h..w * h + cw * ch].to_vec().into_boxed_slice());
    let vl: &mut [u8] = Box::leak(data[w * h + cw * ch..].to_vec().into_boxed_slice());
    let img = Yuv420::planar(w, h,
        Plane::new(yl, w, w, h).unwrap(),
        Plane::new(ul, cw, cw, ch).unwrap(),
        Plane::new(vl, cw, cw, ch).unwrap()).unwrap();

    for &(avx, name) in &[(true, "AVX2"), (false, "scalar"), (true, "AVX2"), (false, "scalar")] {
        set_avx2_override(Some(avx));
        for &(dw, dh) in &[(384usize, 240usize), (320, 180), (224, 224)] {
            for _ in 0..3 { std::hint::black_box(scale_planar(&img, dw, dh).unwrap()); }
            let mut ts = Vec::new();
            for _ in 0..9 {
                let t = Instant::now();
                std::hint::black_box(scale_planar(&img, dw, dh).unwrap());
                ts.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            println!("{name:7} {w}x{h}->{dw}x{dh}: median {:7.3} ms", med(ts));
        }
    }
}
