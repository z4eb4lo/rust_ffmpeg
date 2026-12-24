//! Stage-8 resize microbenchmark: scale_gray (direct + bt709 cascade) and
//! scale_planar on real decoded footage, AVX2 on vs off. Prints median of N
//! runs after warmup. Run: cargo run --release -p media-processing --example bench_resize

use media_processing::{scale_gray_cs, scale_planar, set_avx2_override, ColorRange, ColorSpace, Plane, Yuv420};
use std::process::Command;
use std::time::Instant;

fn ffmpeg_nv12(src: &str, seek: &str) -> Vec<u8> {
    let out = Command::new("ffmpeg")
        .args([
            "-nostdin", "-hide_banner", "-loglevel", "error", "-ss", seek, "-i", src,
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1",
        ])
        .output()
        .expect("ffmpeg");
    assert!(out.status.success());
    out.stdout
}

fn ffmpeg_y400(src: &str, seek: &str) -> Vec<u8> {
    let out = Command::new("ffmpeg")
        .args([
            "-nostdin", "-hide_banner", "-loglevel", "error", "-ss", seek, "-i", src,
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1",
        ])
        .output()
        .expect("ffmpeg");
    assert!(out.status.success());
    out.stdout
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn time_n(label: &str, n: usize, f: impl Fn()) -> f64 {
    for _ in 0..2 { f(); } // warmup
    let mut ts = Vec::with_capacity(n);
    for _ in 0..n {
        let t = Instant::now();
        f();
        ts.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let mn = ts.iter().cloned().fold(f64::INFINITY, f64::min);
    let mx = ts.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let m = median(ts.clone());
    println!("{label:42} median {m:8.3} ms  (min {mn:.3}, max {mx:.3})");
    m
}

fn main() {
    let fixture = r"bench/videos/50cda54c6dada90e.mp4"; // 1152x720 bt709 tv
    let bench = r"bench/videos\241f6d324dd2cda3.mp4"; // 1920x1080 default
    let N = 7;

    // bt709 fixture: nv12 + planar.
    let nv = ffmpeg_nv12(fixture, "2.0");
    let w = 1152usize; let h = 720usize; let cw = w / 2; let ch = h / 2;
    let yl = nv[..w * h].to_vec();
    let uv = nv[w * h..].to_vec();
    let y400 = ffmpeg_y400(fixture, "2.0");
    let py = y400[..w * h].to_vec();
    let pu = y400[w * h..w * h + cw * ch].to_vec();
    let pv = y400[w * h + cw * ch..].to_vec();

    for &(avx, name) in &[(true, "AVX2"), (false, "scalar")] {
        set_avx2_override(Some(avx));
        println!("== {name} ==");
        // direct gray (testset 1920x1080 -> 320x180)
        let bn = ffmpeg_nv12(bench, "5.0");
        let bw = 1920usize; let bh = 1080usize; let bcw = bw / 2; let bch = bh / 2;
        let byl = bn[..bw * bh].to_vec();
        let buv = bn[bw * bh..].to_vec();
        let byl: &mut [u8] = Box::leak(byl.into_boxed_slice());
        let buv: &mut [u8] = Box::leak(buv.into_boxed_slice());
        let bimg = Yuv420::nv12(bw, bh,
            Plane::new(byl, bw, bw, bh).unwrap(),
            Plane::new(buv, bcw * 2, bcw * 2, bch).unwrap()).unwrap();
        time_n("scale_gray direct 1920x1080->320x180", N, || {
            std::hint::black_box(scale_gray_cs(&bimg, 320, 180, ColorSpace::Default).unwrap());
        });

        // bt709 cascade gray 1152x720 -> 320x180 (nv12 input).
        let yl2: &mut [u8] = Box::leak(yl.clone().into_boxed_slice());
        let uv2: &mut [u8] = Box::leak(uv.clone().into_boxed_slice());
        let img = Yuv420::nv12(w, h,
            Plane::new(yl2, w, w, h).unwrap(),
            Plane::new(uv2, cw * 2, cw * 2, ch).unwrap()).unwrap();
        time_n("scale_gray bt709 cascade 1152x720->320x180", N, || {
            std::hint::black_box(scale_gray_cs(&img, 320, 180, ColorSpace::Bt709 { range: ColorRange::Limited }).unwrap());
        });

        // planar 1152x720 -> 320x180.
        let pyl: &mut [u8] = Box::leak(py.clone().into_boxed_slice());
        let pul: &mut [u8] = Box::leak(pu.clone().into_boxed_slice());
        let pvl: &mut [u8] = Box::leak(pv.clone().into_boxed_slice());
        let pimg = Yuv420::planar(w, h,
            Plane::new(pyl, w, w, h).unwrap(),
            Plane::new(pul, cw, cw, ch).unwrap(),
            Plane::new(pvl, cw, cw, ch).unwrap()).unwrap();
        time_n("scale_planar 1152x720->320x180", N, || {
            std::hint::black_box(scale_planar(&pimg, 320, 180).unwrap());
        });

        // planar 1920x1080 -> 384x240 (testset).
        let by400 = ffmpeg_y400(bench, "5.0");
        let byl2: &mut [u8] = Box::leak(by400[..bw * bh].to_vec().into_boxed_slice());
        let bul: &mut [u8] = Box::leak(by400[bw * bh..bw * bh + bcw * bch].to_vec().into_boxed_slice());
        let bvl: &mut [u8] = Box::leak(by400[bw * bh + bcw * bch..].to_vec().into_boxed_slice());
        let bimg2 = Yuv420::planar(bw, bh,
            Plane::new(byl2, bw, bw, bh).unwrap(),
            Plane::new(bul, bcw, bcw, bch).unwrap(),
            Plane::new(bvl, bcw, bcw, bch).unwrap()).unwrap();
        time_n("scale_planar 1920x1080->384x240", N, || {
            std::hint::black_box(scale_planar(&bimg2, 384, 240).unwrap());
        });
    }
}
