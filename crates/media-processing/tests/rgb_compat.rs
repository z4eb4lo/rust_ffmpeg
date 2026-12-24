use media_processing::{rgb24, ColorMatrix, ColorRange, Plane, Yuv420};
use std::io::Write;
use std::process::{Command, Stdio};

fn reference_rgb(width: usize, height: usize, format: &str, matrix: &str, range: &str, raw: &[u8]) -> Vec<u8> {
    let mut child = Command::new("ffmpeg").args([
        "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", format,
        "-video_size", &format!("{width}x{height}"),
        "-i", "pipe:0", "-vf",
        &format!("scale=in_color_matrix={matrix}:in_range={range}:out_range=pc,format=rgb24"),
        "-frames:v", "1", "-f", "rawvideo", "pipe:1",
    ]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
        .spawn().unwrap();
    // Keep draining stdout while larger inputs are written.
    let mut stdin = child.stdin.take().unwrap();
    let input = raw.to_vec();
    let writer = std::thread::spawn(move || stdin.write_all(&input));
    let reference = child.wait_with_output().unwrap();
    writer.join().unwrap().unwrap();
    assert!(reference.status.success(), "{}", String::from_utf8_lossy(&reference.stderr));
    reference.stdout
}

#[test]
fn rgb_matches_ffmpeg_layout_matrix_range_and_chroma_extremes() {
    let luma: Vec<u8> = (0..512).map(|i| (i % 256) as u8).collect();
    for (matrix, matrix_name) in [(ColorMatrix::Bt601, "bt601"), (ColorMatrix::Bt709, "bt709")] {
        for (range, range_name) in [(ColorRange::Limited, "tv"), (ColorRange::Full, "pc")] {
            for (u, v) in [(128, 128), (16, 240), (240, 16), (0, 0), (255, 255), (0, 255), (255, 0)] {
                for format in ["nv12", "yuv420p"] {
                    let mut chroma = Vec::new();
                    if format == "nv12" {
                        chroma.extend((0..128).flat_map(|_| [u, v]));
                    } else {
                        chroma.extend_from_slice(&[u; 128]);
                        chroma.extend_from_slice(&[v; 128]);
                    }
                    let y = Plane::new(&luma, 256, 256, 2).unwrap();
                    let image = if format == "nv12" {
                        Yuv420::nv12(256, 2, y, Plane::new(&chroma, 256, 256, 1).unwrap()).unwrap()
                    } else {
                        Yuv420::planar(256, 2, y,
                            Plane::new(&chroma[..128], 128, 128, 1).unwrap(),
                            Plane::new(&chroma[128..], 128, 128, 1).unwrap()).unwrap()
                    };
                    let mut raw = luma.clone();
                    raw.extend_from_slice(&chroma);
                    let reference = reference_rgb(256, 2, format, matrix_name, range_name, &raw);
                    let actual = rgb24(&image, matrix, range).unwrap();
                    assert_eq!(actual.len(), 1536);
                    assert_eq!(reference.len(), actual.len());
                    for (i, (&a, &b)) in actual.iter().zip(&reference).enumerate() {
                        assert_eq!(a, b,
                            "{format}/{matrix_name}/{range_name} Y={}, U={u}, V={v}, channel={}",
                            luma[i / 3], i % 3);
                    }
                }
            }
        }
    }
}

#[test]
fn rgb_matches_spatial_chroma_with_stride_padding() {
    for (width, height) in [(16, 2), (32, 4), (224, 6)] {
        let (cw, ch) = ((width + 1) / 2, (height + 1) / 2);
        let luma: Vec<_> = (0..width * height).map(|i| ((i * 37 + 19) % 256) as u8).collect();
        let u: Vec<_> = (0..cw * ch).map(|i| ((i * 53 + 7) % 256) as u8).collect();
        let v: Vec<_> = (0..cw * ch).map(|i| ((i * 91 + 255) % 256) as u8).collect();
        for format in ["nv12", "yuv420p"] {
            let mut raw = luma.clone();
            if format == "nv12" {
                for (&u, &v) in u.iter().zip(&v) { raw.extend_from_slice(&[u, v]); }
            } else {
                raw.extend_from_slice(&u);
                raw.extend_from_slice(&v);
            }
            let padded = |bytes: &[u8], row_bytes: usize| {
                bytes.chunks(row_bytes).flat_map(|row| row.iter().copied().chain([99; 5])).collect::<Vec<_>>()
            };
            let y_pad = padded(&luma, width);
            let u_pad = padded(&u, cw);
            let v_pad = padded(&v, cw);
            let uv_pad = padded(&raw[width * height..], cw * 2);
            let y_view = Plane::new(&y_pad, width + 5, width, height).unwrap();
            let image = if format == "nv12" {
                Yuv420::nv12(width, height, y_view,
                    Plane::new(&uv_pad, cw * 2 + 5, cw * 2, ch).unwrap()).unwrap()
            } else {
                Yuv420::planar(width, height, y_view,
                    Plane::new(&u_pad, cw + 5, cw, ch).unwrap(),
                    Plane::new(&v_pad, cw + 5, cw, ch).unwrap()).unwrap()
            };
            for (matrix, matrix_name) in [(ColorMatrix::Bt601, "bt601"), (ColorMatrix::Bt709, "bt709")] {
                for (range, range_name) in [(ColorRange::Limited, "tv"), (ColorRange::Full, "pc")] {
                    let actual = rgb24(&image, matrix, range).unwrap();
                    let reference = reference_rgb(width, height, format, matrix_name, range_name, &raw);
                    assert_eq!(actual.len(), reference.len());
                    if let Some(i) = actual.iter().zip(&reference).position(|(a, b)| a != b) {
                        panic!("{width}x{height} {format}/{matrix_name}/{range_name} byte {i}: {} != {}",
                            actual[i], reference[i]);
                    }
                }
            }
        }
    }
}

#[test]
fn generic_geometry_fails_closed_until_chroma_resampling_is_implemented() {
    use media_core::error::MediaError;
    for (width, height) in [(1, 1), (2, 2), (3, 3), (7, 4), (16, 3), (17, 2), (31, 4), (33, 6)] {
        let (cw, ch) = ((width + 1) / 2, (height + 1) / 2);
        let y = vec![19; width * height];
        let u = vec![7; cw * ch];
        let v = vec![255; cw * ch];
        let uv: Vec<_> = u.iter().zip(&v).flat_map(|(&u, &v)| [u, v]).collect();
        let luma = Plane::new(&y, width, width, height).unwrap();
        let nv12 = Yuv420::nv12(width, height, luma,
            Plane::new(&uv, cw * 2, cw * 2, ch).unwrap()).unwrap();
        let planar = Yuv420::planar(width, height, luma,
            Plane::new(&u, cw, cw, ch).unwrap(), Plane::new(&v, cw, cw, ch).unwrap()).unwrap();
        for image in [nv12, planar] {
            assert!(matches!(rgb24(&image, ColorMatrix::Bt601, ColorRange::Limited),
                Err(MediaError::UnsupportedPixelFormat(_))));
        }
    }
}
