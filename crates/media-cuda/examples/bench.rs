use media_cuda::{nv12_to_gray, nv12_resize_luma, nv12_to_rgb24, nv12_resize_gray_bicubic, GpuPool};
use media_processing::{gray_plan, rgb24, scale_gray_cs, ColorMatrix, ColorRange, ColorSpace, Plane, Yuv420};
use std::process::Command;
use std::time::Instant;

fn nv12(src: &str, seek: &str) -> Vec<u8> {
    let out = Command::new("ffmpeg")
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-ss", seek, "-i", src,
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1"])
        .output().expect("ffmpeg");
    assert!(out.status.success());
    out.stdout
}

fn med(mut v: Vec<f64>) -> f64 { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] }

fn time_n(label: &str, n: usize, mut f: impl FnMut()) {
    for _ in 0..3 { f(); }
    let mut ts = Vec::new();
    for _ in 0..n {
        let t = Instant::now();
        f();
        ts.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    println!("{label:46} median {:8.3} ms", med(ts));
}

fn main() {
    let fixture = r"bench/videos/50cda54c6dada90e.mp4";
    let data = nv12(fixture, "2.0");
    let (w, h) = (1152usize, 720usize);
    let cw = w / 2; let ch = h / 2;

    // GPU vs CPU gray (full-range lumRangeToJpeg).
    time_n("GPU nv12_to_gray 1152x720", 20, || {
        std::hint::black_box(nv12_to_gray(&data, w, h, true).unwrap());
    });
    let yl: &mut [u8] = Box::leak(data[..w * h].to_vec().into_boxed_slice());
    let uvl: &mut [u8] = Box::leak(data[w * h..].to_vec().into_boxed_slice());
    let img = Yuv420::nv12(w, h,
        Plane::new(yl, w, w, h).unwrap(),
        Plane::new(uvl, cw * 2, cw * 2, ch).unwrap()).unwrap();
    time_n("CPU scale_gray direct 1152x720->320x180", 20, || {
        std::hint::black_box(scale_gray_cs(&img, 320, 180, ColorSpace::Default).unwrap());
    });

    // GPU vs CPU rgb24 (full frame).
    time_n("GPU nv12_to_rgb24 1152x720", 20, || {
        std::hint::black_box(nv12_to_rgb24(&data, w, h, [76309, 326, 400 * 65536, 100902, -12002, -29994, 118894]).unwrap());
    });
    time_n("CPU rgb24 1152x720", 20, || {
        std::hint::black_box(rgb24(&img, ColorMatrix::Bt709, ColorRange::Limited).unwrap());
    });

    // GPU resize sanity + timing.
    let r = nv12_resize_luma(&data, w, h, 320, 180).unwrap();
    println!("resize luma 1152x720->320x180 len {} first {:?}", r.len(), &r[..8]);
    time_n("GPU nv12_resize_luma 1152x720->320x180", 20, || {
        std::hint::black_box(nv12_resize_luma(&data, w, h, 320, 180).unwrap());
    });

    // Stage 10: GpuPool amortizes cuMemAlloc/cuMemFree across a batch. Measure
    // per-frame time for fused resize->RGB24 224x224, per-call vs pooled, over a
    // batch of frames (re-uploading each frame, as a decode->process loop would).
    const NFRAMES: usize = 32;
    let coeffs = [76309i32, 326, 400 * 65536, 100902, -12002, -29994, 118894];
    let pool = GpuPool::new_rgb24(w, h, 224, 224).unwrap();
    let mut out = vec![0u8; 224 * 224 * 3];

    time_n("GPU per-call nv12_resize_rgb24 224x224 (per frame)", 20, || {
        std::hint::black_box(nv12_to_rgb24(&data, w, h, coeffs).unwrap());
    });

    // Pooled: upload + launch + dtoh, no alloc/free.
    time_n("GPU pooled upload+resize_rgb24 224x224 (per frame)", 20, || {
        pool.upload(&data).unwrap();
        pool.frame_rgb24(coeffs, &mut out).unwrap();
        std::hint::black_box(&out);
    });

    // End-to-end batch of NFRAMES through the pool vs per-call free fn.
    let t = Instant::now();
    for _ in 0..NFRAMES {
        pool.upload(&data).unwrap();
        pool.frame_rgb24(coeffs, &mut out).unwrap();
    }
    let pooled_batch = t.elapsed().as_secs_f64() * 1000.0;
    let t = Instant::now();
    for _ in 0..NFRAMES {
        std::hint::black_box(nv12_to_rgb24(&data, w, h, coeffs).unwrap());
    }
    let percall_batch = t.elapsed().as_secs_f64() * 1000.0;
    println!("\nbatch of {NFRAMES} frames (1152x720):");
    println!("  pooled  upload+resize_rgb24: {:8.2} ms  ({:6.3} ms/frame)", pooled_batch, pooled_batch / NFRAMES as f64);
    println!("  per-call full-frame rgb24  : {:8.2} ms  ({:6.3} ms/frame)", percall_batch, percall_batch / NFRAMES as f64);

    // Stage 12: GPU bicubic gray (Default colorspace) vs CPU scale_gray_cs.
    let (hf, vf, lc, lo) = gray_plan(w, h, 320, 180).unwrap();
    time_n("GPU nv12_resize_gray_bicubic 1152x720->320x180", 20, || {
        std::hint::black_box(nv12_resize_gray_bicubic(&data, w, h, 320, 180, w, &hf, &vf, (lc, lo)).unwrap());
    });
    time_n("CPU scale_gray_cs direct 1152x720->320x180", 20, || {
        std::hint::black_box(scale_gray_cs(&img, 320, 180, ColorSpace::Default).unwrap());
    });
}
