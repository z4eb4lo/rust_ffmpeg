use media_processing::{
    letterbox_dims, pad_yuv420p_black, scale_gray, scale_gray_cs, scale_nv12, scale_planar,
    set_avx2_override, ColorRange, ColorSpace, Plane, Yuv420,
};
use std::io::Write;
use std::process::{Command, Stdio};

const FFMPEG: &str = "ffmpeg";

/// Deterministic pseudo-video: luma ramp + shifted rows, chroma gradients.
fn synthetic(w: usize, h: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let y: Vec<u8> = (0..w * h)
        .map(|i| ((i as u32 * 37 + (i / w) as u32 * 91) % 256) as u8)
        .collect();
    let (cw, ch) = ((w + 1) / 2, (h + 1) / 2);
    let u: Vec<u8> = (0..cw * ch).map(|i| ((i * 53 + 7) % 256) as u8).collect();
    let v: Vec<u8> = (0..cw * ch).map(|i| ((i * 91 + 255) % 256) as u8).collect();
    (y, u, v)
}

fn run_ffmpeg(args: &[&str], raw: &[u8]) -> Vec<u8> {
    let mut child = Command::new(FFMPEG)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let input = raw.to_vec();
    let writer = std::thread::spawn(move || stdin.write_all(&input));
    let out = child.wait_with_output().unwrap();
    writer.join().unwrap().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

fn raw_pack(y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
    let mut raw = y.to_vec();
    raw.extend_from_slice(u);
    raw.extend_from_slice(v);
    raw
}

/// Probe the source color fields with ffprobe and map to the cascade descriptor
/// (bt709 -> cascade; everything else -> default/direct), mirroring the engine.
fn probe_color_space(src: &str) -> ColorSpace {
    let st = probe_stream(src);
    let cs = st["color_space"].as_str().unwrap_or("");
    let range = st["color_range"].as_str().unwrap_or("");
    if cs.eq_ignore_ascii_case("bt709") {
        let r = if range == "pc" {
            ColorRange::Full
        } else {
            ColorRange::Limited
        };
        ColorSpace::Bt709 { range: r }
    } else {
        ColorSpace::Default
    }
}

/// Probe (width, height) of the first video stream.
fn probe_dimensions(src: &str) -> (usize, usize) {
    let st = probe_stream(src);
    (
        st["width"].as_u64().unwrap() as usize,
        st["height"].as_u64().unwrap() as usize,
    )
}

fn probe_stream(src: &str) -> serde_json::Value {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,color_space,color_range",
            "-of",
            "json",
            src,
        ])
        .output()
        .expect("ffprobe spawn");
    assert!(out.status.success());
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    json["streams"][0].clone()
}

fn view(w: usize, h: usize, y: &[u8], u: &[u8], v: &[u8]) -> Yuv420<'static> {
    let luma = Box::leak(y.to_vec().into_boxed_slice());
    let up = Box::leak(u.to_vec().into_boxed_slice());
    let vp = Box::leak(v.to_vec().into_boxed_slice());
    Yuv420::planar(
        w,
        h,
        Plane::new(luma, w, w, h).unwrap(),
        Plane::new(up, (w + 1) / 2, (w + 1) / 2, (h + 1) / 2).unwrap(),
        Plane::new(vp, (w + 1) / 2, (w + 1) / 2, (h + 1) / 2).unwrap(),
    )
    .unwrap()
}

fn check(w: usize, h: usize, dw: usize, dh: usize, vf: &str) {
    let (y, u, v) = synthetic(w, h);
    let raw = raw_pack(&y, &u, &v);
    let reference = run_ffmpeg(
        &[
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "yuv420p",
            "-video_size",
            &format!("{w}x{h}"),
            "-i",
            "pipe:0",
            "-vf",
            vf,
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        &raw,
    );
    let actual = scale_planar(&view(w, h, &y, &u, &v), dw, dh).unwrap();
    assert_eq!(actual.len(), reference.len(), "{w}x{h} -> {dw}x{dh} [{vf}]");
    if let Some(i) = actual.iter().zip(&reference).position(|(a, b)| a != b) {
        panic!(
            "{w}x{h} -> {dw}x{dh} [{vf}] byte {i}: {} != {}",
            actual[i], reference[i]
        );
    }
}

#[test]
fn planar_scale_matches_ffmpeg_bicubic() {
    check(1152, 720, 384, 240, "scale=384:240,format=yuv420p");
    check(1152, 720, 224, 224, "scale=224:224,format=yuv420p");
    check(1152, 720, 320, 180, "scale=320:180,format=yuv420p");
    check(320, 180, 384, 216, "scale=384:216,format=yuv420p");
    check(1151, 719, 223, 223, "scale=223:223,format=yuv420p");
    check(640, 480, 641, 481, "scale=641:481,format=yuv420p");
    check(1920, 1080, 160, 90, "scale=160:90,format=yuv420p");
}

#[test]
fn letterbox_dims_match_ffmpeg_rescale_semantics() {
    // ff_scale_adjust_dimensions: decrease, divisible_by=1, w_adj=1.
    assert_eq!(letterbox_dims(1152, 720, 384), (384, 240));
    assert_eq!(letterbox_dims(320, 180, 384), (384, 216));
    assert_eq!(letterbox_dims(1920, 1080, 384), (384, 216));
    assert_eq!(letterbox_dims(720, 1280, 384), (216, 384));
    assert_eq!(letterbox_dims(500, 500, 384), (384, 384));
    assert_eq!(letterbox_dims(384, 240, 384), (384, 240));
}

#[test]
fn letterbox_chain_matches_ffmpeg() {
    let (w, h) = (1152, 720);
    let (y, u, v) = synthetic(w, h);
    let raw = raw_pack(&y, &u, &v);
    let vf = "scale=384:384:force_original_aspect_ratio=decrease,\
              pad=384:384:(ow-iw)/2:(oh-ih)/2,format=yuv420p";
    let reference = run_ffmpeg(
        &[
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "yuv420p",
            "-video_size",
            &format!("{w}x{h}"),
            "-i",
            "pipe:0",
            "-vf",
            vf,
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        &raw,
    );
    let (iw, ih) = letterbox_dims(w, h, 384);
    let scaled = scale_planar(&view(w, h, &y, &u, &v), iw, ih).unwrap();
    let actual = pad_yuv420p_black(&scaled, iw, ih, 384).unwrap();
    assert_eq!(actual.len(), reference.len());
    if let Some(i) = actual.iter().zip(&reference).position(|(a, b)| a != b) {
        panic!("letterbox byte {i}: {} != {}", actual[i], reference[i]);
    }
}

#[test]
fn nv12_scale_matches_ffmpeg() {
    let (w, h) = (1152, 720);
    let (y, u, v) = synthetic(w, h);
    let cw = (w + 1) / 2;
    let ch = (h + 1) / 2;
    let mut uv = Vec::with_capacity(cw * ch * 2);
    for r in 0..ch {
        for i in 0..cw {
            uv.push(u[r * cw + i]);
            uv.push(v[r * cw + i]);
        }
    }
    let raw: Vec<u8> = y.iter().chain(uv.iter()).copied().collect();
    let reference = run_ffmpeg(
        &[
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "nv12",
            "-video_size",
            &format!("{w}x{h}"),
            "-i",
            "pipe:0",
            "-vf",
            "scale=384:240,format=nv12",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        &raw,
    );
    let yl = Box::leak(y.clone().into_boxed_slice());
    let uvl = Box::leak(uv.clone().into_boxed_slice());
    let image = Yuv420::nv12(
        w,
        h,
        Plane::new(yl, w, w, h).unwrap(),
        Plane::new(uvl, cw * 2, cw * 2, ch).unwrap(),
    )
    .unwrap();
    let actual = scale_nv12(&image, 384, 240).unwrap();
    assert_eq!(actual.len(), reference.len());
    if let Some(i) = actual.iter().zip(&reference).position(|(a, b)| a != b) {
        panic!("nv12 byte {i}: {} != {}", actual[i], reference[i]);
    }
}

const FIXTURE_NV12: &str = r"bench/videos/50cda54c6dada90e.mp4";
const TESTSET_NV12: &str = r"bench/videos\241f6d324dd2cda3.mp4";

/// Real decoded footage (NV12 from FFmpeg, read-only source): Rust resize vs
/// the same FFmpeg scale chain on identical bytes.
#[test]
fn real_footage_resize_matches_ffmpeg() {
    for (src, seek) in [
        (FIXTURE_NV12, "2.0"),
        (FIXTURE_NV12, "31.5"),
        (TESTSET_NV12, "5.0"),
    ] {
        let (w, h) = probe_dimensions(src);
        let cw = w / 2;
        let ch = h / 2;
        let nv12 = run_ffmpeg(
            &[
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                seek,
                "-i",
                src,
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "nv12",
                "pipe:1",
            ],
            &[],
        );
        assert_eq!(nv12.len(), w * h + 2 * cw * ch, "{src} @ {seek}");
        let yl = Box::leak(nv12[..w * h].to_vec().into_boxed_slice());
        let uvl = Box::leak(nv12[w * h..].to_vec().into_boxed_slice());
        let image = Yuv420::nv12(
            w,
            h,
            Plane::new(yl, w, w, h).unwrap(),
            Plane::new(uvl, cw * 2, cw * 2, ch).unwrap(),
        )
        .unwrap();

        // NV12 384x240.
        let ref_nv12 = run_ffmpeg(
            &[
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                seek,
                "-i",
                src,
                "-frames:v",
                "1",
                "-vf",
                "scale=384:240,format=nv12",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "nv12",
                "pipe:1",
            ],
            &[],
        );
        let got = scale_nv12(&image, 384, 240).unwrap();
        assert_eq!(got, ref_nv12, "nv12 384x240 {src} @ {seek}");

        // Gray 320x180 (limited->full range conversion on real content). The
        // bt709 source cascades through BGR24; probe the color fields and pick
        // the matching path, exactly as the pipeline engine does.
        let ref_gray = run_ffmpeg(
            &[
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                seek,
                "-i",
                src,
                "-frames:v",
                "1",
                "-vf",
                "scale=320:180,format=gray",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "pipe:1",
            ],
            &[],
        );
        let cs = probe_color_space(src);
        let got = scale_gray_cs(&image, 320, 180, cs).unwrap();
        assert_eq!(got, ref_gray, "gray 320x180 {src} @ {seek} (cs={cs:?})");

        // Planar 224x224 + letterbox 384x384 on the yuv420p conversion.
        let yuv420 = run_ffmpeg(
            &[
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                seek,
                "-i",
                src,
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                "pipe:1",
            ],
            &[],
        );
        let (y, u, v) = (
            &yuv420[..w * h],
            &yuv420[w * h..w * h + cw * ch],
            &yuv420[w * h + cw * ch..],
        );
        let view = view(w, h, y, u, v);
        let ref_planar = run_ffmpeg(
            &[
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                seek,
                "-i",
                src,
                "-frames:v",
                "1",
                "-vf",
                "scale=224:224,format=yuv420p",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                "pipe:1",
            ],
            &[],
        );
        assert_eq!(
            scale_planar(&view, 224, 224).unwrap(),
            ref_planar,
            "planar 224x224 {src} @ {seek}"
        );

        let (iw, ih) = letterbox_dims(w, h, 384);
        let ref_letterbox = run_ffmpeg(
            &[
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                seek,
                "-i",
                src,
                "-frames:v",
                "1",
                "-vf",
                "scale=384:384:force_original_aspect_ratio=decrease,\
                        pad=384:384:(ow-iw)/2:(oh-ih)/2,format=yuv420p",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                "pipe:1",
            ],
            &[],
        );
        let scaled = scale_planar(&view, iw, ih).unwrap();
        assert_eq!(
            pad_yuv420p_black(&scaled, iw, ih, 384).unwrap(),
            ref_letterbox,
            "letterbox 384x384 {src} @ {seek}"
        );
    }
}

#[test]
fn avx2_kernels_match_scalar_byte_for_byte() {
    // Same in-process inputs, AVX2 forced on vs off: identical bytes.
    let geoms = [
        (1152usize, 720usize, 384usize, 240usize),
        (1152, 720, 224, 224),
        (1152, 720, 320, 180),
        (320, 180, 384, 216),
        (1151, 719, 223, 223),
        (640, 480, 641, 481),
        (1920, 1080, 160, 90),
        (648, 488, 224, 224),
    ];
    for (w, h, dw, dh) in geoms {
        let (y, u, v) = synthetic(w, h);
        let view_on = view(w, h, &y, &u, &v);
        set_avx2_override(Some(true));
        let on = scale_planar(&view_on, dw, dh).unwrap();
        let nv12_on = scale_nv12(&view_on, dw, dh).unwrap();
        let gray_on = scale_gray(&view_on, dw, dh).unwrap();
        set_avx2_override(Some(false));
        let off = scale_planar(&view_on, dw, dh).unwrap();
        let nv12_off = scale_nv12(&view_on, dw, dh).unwrap();
        let gray_off = scale_gray(&view_on, dw, dh).unwrap();
        set_avx2_override(None);
        assert_eq!(on, off, "planar {w}x{h}->{dw}x{dh} avx2 != scalar");
        assert_eq!(nv12_on, nv12_off, "nv12 {w}x{h}->{dw}x{dh} avx2 != scalar");
        assert_eq!(gray_on, gray_off, "gray {w}x{h}->{dw}x{dh} avx2 != scalar");
    }
    // The machine under test must actually exercise the AVX2 path.
    assert!(std::arch::is_x86_feature_detected!("avx2"));
}

#[test]
fn gray_cascade_bt709_matches_ffmpeg() {
    // bt709 limited-range source: utils.c cascades yuv420p -> BGR24 -> gray.
    // Feed the exact decoded yuv420p bytes and compare to the CLI gray output.
    let w = 1152usize;
    let h = 720usize;
    let cw = w / 2;
    let ch = h / 2;
    let yuv420 = run_ffmpeg(
        &[
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            "2.0",
            "-i",
            FIXTURE_NV12,
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "pipe:1",
        ],
        &[],
    );
    let ref_gray = run_ffmpeg(
        &[
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            "2.0",
            "-i",
            FIXTURE_NV12,
            "-frames:v",
            "1",
            "-vf",
            "format=yuv420p,scale=320:180,format=bgr24,format=gray",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ],
        &[],
    );
    let yl = Box::leak(yuv420[..w * h].to_vec().into_boxed_slice());
    let up = Box::leak(yuv420[w * h..w * h + cw * ch].to_vec().into_boxed_slice());
    let vp = Box::leak(yuv420[w * h + cw * ch..].to_vec().into_boxed_slice());
    let image = Yuv420::planar(
        w,
        h,
        Plane::new(yl, w, w, h).unwrap(),
        Plane::new(up, cw, cw, ch).unwrap(),
        Plane::new(vp, cw, cw, ch).unwrap(),
    )
    .unwrap();
    let got = scale_gray_cs(
        &image,
        320,
        180,
        ColorSpace::Bt709 {
            range: ColorRange::Limited,
        },
    )
    .unwrap();
    assert_eq!(got.len(), ref_gray.len());
    if let Some(i) = got.iter().zip(&ref_gray).position(|(a, b)| a != b) {
        panic!("cascade gray byte {i}: {} != {}", got[i], ref_gray[i]);
    }
    assert_eq!(got, ref_gray, "bt709 cascade gray 320x180");
}

#[test]
fn gray_chain_scale_then_gray_matches_ffmpeg() {
    // Legacy gray path: scale=320:180 then format=gray, no range options.
    let (w, h) = (1152, 720);
    let (y, u, v) = synthetic(w, h);
    let raw = raw_pack(&y, &u, &v);
    let reference = run_ffmpeg(
        &[
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "yuv420p",
            "-video_size",
            &format!("{w}x{h}"),
            "-i",
            "pipe:0",
            "-vf",
            "scale=320:180,format=gray",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        &raw,
    );
    // format=gray on limited-range yuv420p converts the resized luma to
    // full-range (lumRangeToJpeg), not a plain plane copy.
    let actual = scale_gray(&view(w, h, &y, &u, &v), 320, 180).unwrap();
    assert_eq!(actual.len(), reference.len());
    if let Some(i) = actual.iter().zip(&reference).position(|(a, b)| a != b) {
        panic!("gray byte {i}: {} != {}", actual[i], reference[i]);
    }
}
