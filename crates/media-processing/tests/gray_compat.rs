use media_processing::{gray8, ColorRange, Plane, Yuv420};
use std::io::Write;
use std::process::{Command, Stdio};

#[test]
fn all_luma_values_match_ffmpeg_for_both_ranges_and_layouts() {
    let luma: Vec<u8> = (0..512).map(|i| (i % 256) as u8).collect();
    let chroma = [128u8; 256];
    let y = Plane::new(&luma, 256, 256, 2).unwrap();
    let nv12 = Yuv420::nv12(256, 2, y, Plane::new(&chroma, 256, 256, 1).unwrap()).unwrap();
    let planar = Yuv420::planar(256, 2, y,
        Plane::new(&chroma[..128], 128, 128, 1).unwrap(),
        Plane::new(&chroma[128..], 128, 128, 1).unwrap()).unwrap();
    let mut input = luma.clone();
    input.extend_from_slice(&chroma);
    for (range, name) in [(ColorRange::Limited, "tv"), (ColorRange::Full, "pc")] {
        for (format, image) in [("nv12", nv12), ("yuv420p", planar)] {
            let mut child = Command::new("ffmpeg").args([
                "-nostdin", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pixel_format", format, "-video_size", "256x2",
                "-i", "pipe:0", "-vf", &format!("scale=in_range={name}:out_range=pc,format=gray"),
                "-frames:v", "1", "-f", "rawvideo", "pipe:1",
            ])
                .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
                .spawn().unwrap();
            child.stdin.take().unwrap().write_all(&input).unwrap();
            let reference = child.wait_with_output().unwrap();
            assert!(reference.status.success(), "{}", String::from_utf8_lossy(&reference.stderr));
            let actual = gray8(&image, range).unwrap();
            assert_eq!(reference.stdout.len(), 512);
            for (i, (&a, &b)) in actual.iter().zip(&reference.stdout).enumerate() {
                assert_eq!(a, b, "{format}/{name} luma={}", luma[i]);
            }
            assert_eq!(actual.len(), 512);
        }
    }
}

#[test]
fn gray_output_excludes_input_stride_padding() {
    let y = [16, 235, 99, 99, 0, 255];
    let uv = [0, 255];
    let image = Yuv420::nv12(2, 2,
        Plane::new(&y, 4, 2, 2).unwrap(),
        Plane::new(&uv, 2, 2, 1).unwrap()).unwrap();
    assert_eq!(gray8(&image, ColorRange::Full).unwrap(), [16, 235, 0, 255]);
    assert_eq!(gray8(&image, ColorRange::Limited).unwrap(), [0, 255, 0, 255]);
}
