use media_processing::{Plane, Yuv420};

#[test]
fn plane_rows_exclude_stride_padding_and_need_no_final_padding() {
    let bytes = [1, 2, 3, 99, 4, 5, 6];
    let plane = Plane::new(&bytes, 4, 3, 2).unwrap();
    assert_eq!(plane.row(0), Some(&bytes[0..3]));
    assert_eq!(plane.row(1), Some(&bytes[4..7]));
    assert_eq!(plane.row(2), None);
}

#[test]
fn plane_rejects_short_buffers_invalid_stride_zero_and_overflow() {
    assert!(Plane::new(&[0; 6], 4, 3, 2).is_err());
    assert!(Plane::new(&[0; 8], 2, 3, 2).is_err());
    assert!(Plane::new(&[], 0, 0, 1).is_err());
    assert!(Plane::new(&[], 1, 1, 0).is_err());
    assert!(Plane::new(&[], usize::MAX, 1, 3).is_err());
}

#[test]
fn odd_nv12_dimensions_have_ceil_chroma_geometry() {
    let y = [10, 11, 12, 90, 13, 14, 15, 90, 16, 17, 18];
    let uv = [20, 30, 21, 31, 99, 99, 22, 32, 23, 33];
    let image = Yuv420::nv12(3, 3,
        Plane::new(&y, 4, 3, 3).unwrap(),
        Plane::new(&uv, 6, 4, 2).unwrap()).unwrap();
    assert_eq!(image.sample(0, 0), Some((10, 20, 30)));
    assert_eq!(image.sample(1, 1), Some((14, 20, 30)));
    assert_eq!(image.sample(2, 2), Some((18, 23, 33)));
    assert_eq!(image.sample(3, 0), None);
    assert_eq!(image.sample(0, 3), None);
}

#[test]
fn planar_and_interleaved_views_sample_identically() {
    let y = [1, 2, 3, 4, 5, 6];
    let u = [10, 11];
    let v = [20, 21];
    let uv = [10, 20, 11, 21];
    let luma = Plane::new(&y, 3, 3, 2).unwrap();
    let planar = Yuv420::planar(3, 2, luma,
        Plane::new(&u, 2, 2, 1).unwrap(),
        Plane::new(&v, 2, 2, 1).unwrap()).unwrap();
    let nv12 = Yuv420::nv12(3, 2, luma, Plane::new(&uv, 4, 4, 1).unwrap()).unwrap();
    for row in 0..2 {
        for col in 0..3 {
            assert_eq!(planar.sample(col, row), nv12.sample(col, row));
        }
    }
}

#[test]
fn image_rejects_mismatched_planes_and_dimension_overflow() {
    let bytes = [0; 16];
    let plane = Plane::new(&bytes, 4, 4, 4).unwrap();
    assert!(Yuv420::nv12(4, 4, plane, plane).is_err());
    assert!(Yuv420::planar(4, 4, plane, plane, plane).is_err());
    assert!(Yuv420::nv12(0, 4, plane, plane).is_err());
    assert!(Yuv420::nv12(usize::MAX, 4, plane, plane).is_err());
}
