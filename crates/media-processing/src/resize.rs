//! Byte-exact port of the FFmpeg 9.0 swscale bicubic path used by the legacy
//! `scale` filter (default scaler, same-range 8-bit 4:2:0).
//!
//! Reference sources (release/9.0): libswscale/utils.c initFilter,
//! swscale.c hScale8To15_c, hscale.c lum_h_scale/chr_h_scale,
//! vscale.c lum_planar_vscale/chr_planar_vscale,
//! output.c yuv2plane1_8_c/yuv2planeX_8_c/yuv2nv12cX_c,
//! libavfilter/scale_eval.c ff_scale_adjust_dimensions.

use crate::planes::ChromaView;
use crate::swscale::cascade_gray;
use crate::{ColorSpace, Yuv420};
use media_core::error::{MediaError, MediaResult};
use std::cell::Cell;

const MAX_REDUCE_CUTOFF: f64 = 0.002;

thread_local! {
    /// -1 = auto (CPU feature detect + RUSTMEDIA_NO_AVX2 env), 0/1 = forced.
    static AVX2_OVERRIDE: Cell<i8> = const { Cell::new(-1) };
}

/// Force the AVX2 kernels on/off for this thread (tests); None restores auto.
pub fn set_avx2_override(v: Option<bool>) {
    AVX2_OVERRIDE.with(|c| c.set(match v { Some(true) => 1, Some(false) => 0, None => -1 }));
}

fn avx2_enabled() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let ovr = AVX2_OVERRIDE.with(|c| c.get());
        if ovr >= 0 {
            return ovr == 1;
        }
        std::arch::is_x86_feature_detected!("avx2")
            && std::env::var_os("RUSTMEDIA_NO_AVX2").is_none()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = AVX2_OVERRIDE;
        false
    }
}

/// One separable filter: per-output-tap source position and int16
/// coefficients normalized per row (initFilter step 3).
#[derive(Debug, Clone)]
pub struct Filter {
    pub pos: Vec<i32>,
    pub coeffs: Vec<i16>,
    pub size: usize,
}

/// Build the luma h/v filters + lumRangeToJpeg (coeff, offset) for a byte-exact
/// GPU gray resize. Mirrors `plan`/`scale_gray_cs` for the direct (Default
/// colorspace) path: h_lum (align 4, one=1<<14), v_lum (align 2, one=1<<12).
pub fn gray_plan(src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> MediaResult<(Filter, Filter, i32, i32)> {
    let lum_x_inc = (((src_w as i64) << 16) + (dst_w as i64 >> 1)) / dst_w as i64;
    let lum_y_inc = (((src_h as i64) << 16) + (dst_h as i64 >> 1)) / dst_h as i64;
    let h = init_filter(lum_x_inc, src_w, dst_w, 4, 1 << 14, 128, 128)?;
    let v = init_filter(lum_y_inc, src_h, dst_h, 2, 1 << 12, 128, 128)?;
    let (coeff, offset) = lum_range_jpeg();
    Ok((h, v, coeff, offset))
}

fn ff_log2(v: u32) -> i32 {
    31 - (v | 1).leading_zeros() as i32
}

fn rounded_div(a: i64, b: i64) -> i64 {
    if a >= 0 {
        (a + (b >> 1)) / b
    } else {
        (a - (b >> 1)) / b
    }
}

fn av_rescale(a: i64, b: i64, c: i64) -> i64 {
    // av_rescale_rnd(..., AV_ROUND_NEAR_INF); operands here are small.
    rounded_div(a * b, c)
}

/// ff_scale_adjust_dimensions: force_original_aspect_ratio=decrease with
/// force_divisible_by=1 and square pixels (the legacy filter setup).
pub fn letterbox_dims(src_w: usize, src_h: usize, s: usize) -> (usize, usize) {
    let tmp_w = av_rescale(s as i64, src_w as i64, src_h as i64);
    let tmp_h = av_rescale(s as i64, src_h as i64, src_w as i64);
    (tmp_w.min(s as i64) as usize, tmp_h.min(s as i64) as usize)
}

/// Port of initFilter for SWS_BICUBIC (B=0, C=0.6) in integer fixed point.
fn init_filter(x_inc: i64, src_w: usize, dst_w: usize, mut align: usize, one: i64,
               src_pos: i32, dst_pos: i32) -> MediaResult<Filter> {
    let fone = 1i64 << (54 - ff_log2((src_w / dst_w) as u32).min(8) as i64);

    if (x_inc - 0x10000).abs() < 10 && src_pos == dst_pos {
        // Unscaled single tap; goes through the same normalization as C.
        let sum = (fone + one / 2) / one;
        let coeff = rounded_div(fone, sum) as i16;
        let coeffs = vec![coeff; dst_w];
        return Ok(Filter { pos: (0..dst_w as i32).collect(), coeffs, size: 1 });
    }

    // Bicubic branch, sizeFactor = 4.
    let mut raw_size = if x_inc <= 1 << 16 {
        5usize
    } else {
        (1 + (4 * src_w as i64 + dst_w as i64 - 1) / dst_w as i64) as usize
    };
    raw_size = raw_size.min(src_w.saturating_sub(2)).max(1);

    let mut raw = vec![0i64; dst_w * raw_size];
    let mut pos = vec![0i32; dst_w];
    let mut x_dst_in_src = ((dst_pos as i64 * x_inc) >> 7) - ((src_pos as i64 * 0x10000i64) >> 7);
    let b: i64 = 0;
    let c: i64 = (0.6f64 * (1i64 << 24) as f64) as i64;
    for i in 0..dst_w {
        // C division truncates toward zero (differs from >> when the
        // numerator is negative and not divisible — e.g. 1152->224).
        let mut xx = ((x_dst_in_src - (raw_size as i64 - 2) * (1i64 << 16))
            / (1i64 << 17)) as i32;
        pos[i] = xx;
        for j in 0..raw_size {
            let mut d = (((xx as i64) << 17) - x_dst_in_src).abs() << 13;
            if x_inc > 1 << 16 {
                d = d * dst_w as i64 / src_w as i64;
            }
            let coeff = if d >= 1i64 << 31 {
                0
            } else {
                let dd = (d * d) >> 30;
                let ddd = (dd * d) >> 30;
                if d < 1i64 << 30 {
                    (12 * (1i64 << 24) - 9 * b - 6 * c) * ddd
                        + (-18 * (1i64 << 24) + 12 * b + 6 * c) * dd
                        + (6 * (1i64 << 24) - 2 * b) * (1i64 << 30)
                } else {
                    (-b - 6 * c) * ddd + (6 * b + 30 * c) * dd
                        + (-12 * b - 48 * c) * d + (8 * b + 24 * c) * (1i64 << 30)
                }
            };
            raw[i * raw_size + j] = coeff / ((1i64 << 54) / fone);
            xx += 1;
        }
        x_dst_in_src += 2 * x_inc;
    }

    // Step 1: trim near-zero taps. Left pass shifts coefficients left while
    // the accumulated absolute mass stays under the cutoff (monotonicity
    // guard), right pass counts trailing near-zeros.
    let mut trimmed = raw.clone();
    let mut min_filter_size = 0usize;
    let cutoff = MAX_REDUCE_CUTOFF * fone as f64;
    for i in (0..dst_w).rev() {
        let mut min = raw_size;
        let mut acc = 0.0f64;
        for _ in 0..raw_size {
            acc += trimmed[i * raw_size].abs() as f64;
            if acc > cutoff {
                break;
            }
            if i < dst_w - 1 && pos[i] >= pos[i + 1] {
                break;
            }
            for k in 1..raw_size {
                trimmed[i * raw_size + k - 1] = trimmed[i * raw_size + k];
            }
            trimmed[i * raw_size + raw_size - 1] = 0;
            pos[i] += 1;
        }
        let mut acc = 0.0f64;
        for j in (1..raw_size).rev() {
            acc += trimmed[i * raw_size + j].abs() as f64;
            if acc > cutoff {
                break;
            }
            min -= 1;
        }
        min_filter_size = min_filter_size.max(min);
    }

    // x86 MMX alignment; a single-tap vertical filter collapses to align 1.
    if min_filter_size == 1 && align == 2 {
        align = 1;
    }
    let size = (min_filter_size + align - 1) & !(align - 1);

    let mut filter = vec![0i64; dst_w * size];
    for i in 0..dst_w {
        for j in 0..size.min(raw_size) {
            filter[i * size + j] = trimmed[i * raw_size + j];
        }
    }

    // Border folding.
    let src_w_i = src_w as i64;
    for i in 0..dst_w {
        if pos[i] < 0 {
            for j in 1..size {
                let left = (j as i64 + pos[i] as i64).max(0) as usize;
                filter[i * size + left] += filter[i * size + j];
                filter[i * size + j] = 0;
            }
            pos[i] = 0;
        }
        if pos[i] as i64 + size as i64 > src_w_i {
            let shift = pos[i] as i64 + (size as i64 - src_w_i).min(0);
            let mut acc = 0i64;
            for j in (0..size).rev() {
                if pos[i] as i64 + j as i64 >= src_w_i {
                    acc += filter[i * size + j];
                    filter[i * size + j] = 0;
                }
            }
            for j in (0..size).rev() {
                filter[i * size + j] = if (j as i64) < shift {
                    0
                } else {
                    filter[i * size + (j as i64 - shift) as usize]
                };
            }
            pos[i] -= shift as i32;
            filter[i * size + (src_w_i - 1 - pos[i] as i64) as usize] += acc;
        }
    }

    let out_size = size.min((src_w + align - 1) / align * align);

    // Normalize to int16 with error diffusion.
    let mut coeffs = vec![0i16; dst_w * out_size];
    for i in 0..dst_w {
        let mut sum: i64 = 0;
        for j in 0..size {
            sum += filter[i * size + j];
        }
        sum = (sum + one / 2) / one;
        if sum == 0 {
            sum = 1;
        }
        let mut error = 0i64;
        for j in 0..out_size {
            let v = filter[i * size + j] + error;
            let int_v = rounded_div(v, sum);
            coeffs[i * out_size + j] = int_v as i16;
            error = v - int_v * sum;
        }
    }
    Ok(Filter { pos, coeffs, size: out_size })
}

/// hScale8To15 (ff_hscale8to15_X4_avx2 / _4_avx2): 8-bit source row ->
/// int16 15-bit destination row. The AVX2 shuffle swaps filterPos pairs
/// (2<->4, 3<->5, 10<->12, 11<->13) which compose with the kernel's vpermq
/// and cancel out: output pixel m uses pos[m] and coeff row m verbatim
/// (verified byte-exact against FFmpeg 9.0.2).
///
/// `ct` is the tap-transposed coefficient matrix (ct[j*dst_w + i]), used by
/// the AVX2 kernel; None forces the scalar path. Wrapping i32 accumulation
/// is associative, so the madd pairwise order cannot diverge from scalar.
fn hscale_row(dst: &mut [i16], src: &[u8], filter: &Filter, ct: Option<&[i16]>) {
    #[cfg(target_arch = "x86_64")]
    if let Some(ct) = ct {
        if avx2_enabled() {
            unsafe { hscale_row_avx2(dst, src, filter, ct) };
            return;
        }
    }
    for (i, out) in dst.iter_mut().enumerate() {
        let src_pos = filter.pos[i] as usize;
        let mut val: i32 = 0;
        for j in 0..filter.size {
            val = val.wrapping_add(
                (src[src_pos + j] as i32) * (filter.coeffs[i * filter.size + j] as i32),
            );
        }
        *out = (val >> 7).clamp(-32768, 32767) as i16;
    }
}

/// Transposed coefficient matrix for the AVX2 hscale kernel.
fn transpose_coeffs(filter: &Filter, dst_w: usize) -> Vec<i16> {
    let mut ct = vec![0i16; filter.size * dst_w];
    for i in 0..dst_w {
        for j in 0..filter.size {
            ct[j * dst_w + i] = filter.coeffs[i * filter.size + j];
        }
    }
    ct
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hscale_row_avx2(dst: &mut [i16], src: &[u8], filter: &Filter, ct: &[i16]) {
    use std::arch::x86_64::*;

    let size = filter.size;
    let pos = filter.pos.as_ptr();
    let n = dst.len();
    let mut i = 0usize;
    while i < n {
        // The gather reads dwords at src[pos+j .. pos+j+3]; keep the whole
        // block in-bounds, fall back to scalar near the right edge.
        let max_pos = (i..(i + 16).min(n))
            .map(|k| *pos.add(k))
            .max()
            .unwrap() as usize;
        if n - i >= 16 && max_pos + size + 4 <= src.len() {
            let p_lo = _mm256_loadu_si256(pos.add(i) as *const __m256i);
            let p_hi = _mm256_loadu_si256(pos.add(i + 8) as *const __m256i);
            let mut acc_lo = _mm256_setzero_si256();
            let mut acc_hi = _mm256_setzero_si256();
            let mask_ff = _mm256_set1_epi32(0xFF);
            for j in 0..size {
                let jj = _mm256_set1_epi32(j as i32);
                let g_lo = _mm256_and_si256(_mm256_i32gather_epi32(
                    src.as_ptr() as *const i32,
                    _mm256_add_epi32(p_lo, jj),
                    1,
                ), mask_ff);
                let g_hi = _mm256_and_si256(_mm256_i32gather_epi32(
                    src.as_ptr() as *const i32,
                    _mm256_add_epi32(p_hi, jj),
                    1,
                ), mask_ff);
                let c_lo = _mm256_cvtepi16_epi32(
                    _mm_loadu_si128(ct.as_ptr().add(j * n + i) as *const __m128i));
                let c_hi = _mm256_cvtepi16_epi32(
                    _mm_loadu_si128(ct.as_ptr().add(j * n + i + 8) as *const __m128i));
                acc_lo = _mm256_add_epi32(acc_lo, _mm256_mullo_epi32(c_lo, g_lo));
                acc_hi = _mm256_add_epi32(acc_hi, _mm256_mullo_epi32(c_hi, g_hi));
            }
            let lo = _mm256_srai_epi32(acc_lo, 7);
            let hi = _mm256_srai_epi32(acc_hi, 7);
            let lo = _mm256_min_epi32(_mm256_max_epi32(lo, _mm256_set1_epi32(-32768)),
                                      _mm256_set1_epi32(32767));
            let hi = _mm256_min_epi32(_mm256_max_epi32(hi, _mm256_set1_epi32(-32768)),
                                      _mm256_set1_epi32(32767));
            // packs(a, b) lane0 = [a0..3, b0..3]; pre-permute so the result
            // words are [lo0..7, hi0..7] = outputs i..i+15.
            let a = _mm256_permute2x128_si256(lo, hi, 0x20);
            let b = _mm256_permute2x128_si256(lo, hi, 0x31);
            let packed = _mm256_packs_epi32(a, b);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, packed);
            i += 16;
        } else {
            for k in i..n {
                let src_pos = *pos.add(k) as usize;
                let mut val: i32 = 0;
                for j in 0..size {
                    val = val.wrapping_add((src[src_pos + j] as i32)
                        * (ct[j * n + k] as i32));
                }
                *dst.get_unchecked_mut(k) = (val >> 7).clamp(-32768, 32767) as i16;
            }
            break;
        }
    }
}

/// pmulhw: signed 16x16 multiply, high 16 bits, result wrapped to int16.
#[inline]
fn pmulhw(a: i32, b: i32) -> i32 {
    (((a.wrapping_mul(b)) >> 16) as u16 as i16) as i32
}

#[inline]
fn wrap16(x: i32) -> i32 {
    (x as u16 as i16) as i32
}

/// yuv2yuvX_avx2 (+ sse2 remainder), the MMX vertical filter used for gray /
/// planar-Y destination rows below dst_h-2. Byte-exact model verified against
/// FFmpeg 9.0.2 for fs in {4..=14} and widths 224/480/648/1152.
fn vertical_row_mmx(dst: &mut [u8], rows: &[&[i16]], coeffs: &[i16], fs: usize, dst_w: usize) {
    let init = (((fs as i32 - 1) * 8 + 64) >> 4) as i32;
    let pp = (dst_w / 64) * 64;
    let mut off = 0usize;
    while off < pp {
        let mut m = [[init; 16]; 4];
        for k in 0..fs {
            let c = coeffs[k] as i32;
            for q in 0..4 {
                let base = off + 16 * q;
                for w in 0..16 {
                    m[q][w] = wrap16(m[q][w] + pmulhw(c, rows[k][base + w] as i32));
                }
            }
        }
        for q in 0..4 {
            for w in 0..16 {
                dst[off + 32 * (q / 2) + 16 * (q % 2) + w] = (m[q][w] >> 3).clamp(0, 255) as u8;
            }
        }
        off += 64;
    }
    if pp < dst_w {
        // sse2 remainder: 8 px per chunk, movq dither load -> all 8 words
        // get the same init value.
        let mut off = pp;
        while off < dst_w {
            let mut m = [init; 8];
            for k in 0..fs {
                let c = coeffs[k] as i32;
                for w in 0..8 {
                    m[w] = wrap16(m[w] + pmulhw(c, rows[k][off + w] as i32));
                }
            }
            for w in 0..8 {
                dst[off + w] = (m[w] >> 3).clamp(0, 255) as u8;
            }
            off += 8;
        }
    }
}

/// AVX2 mirror of yuv2yuvX_avx2 (+ the scalar sse2 remainder): identical
/// arithmetic to vertical_row_mmx (pmulhw = mulhi_epi16, wrapping i16 adds,
/// psraw 3, packuswb + vpermq 216 = permute4x64 0xD8).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vertical_row_mmx_avx2(dst: &mut [u8], rows: &[&[i16]], coeffs: &[i16],
                                fs: usize, dst_w: usize) {
    use std::arch::x86_64::*;

    let init = (((fs as i32) - 1) * 8 + 64) >> 4;
    let iv = _mm256_set1_epi16(init as i16);
    let pp = (dst_w / 64) * 64;
    let mut off = 0usize;
    while off < pp {
        let (mut m3, mut m4, mut m6, mut m7) = (iv, iv, iv, iv);
        for k in 0..fs {
            let c = _mm256_set1_epi16(coeffs[k]);
            let base = rows[k].as_ptr();
            m3 = _mm256_add_epi16(m3, _mm256_mulhi_epi16(
                c, _mm256_loadu_si256(base.add(off) as *const __m256i)));
            m4 = _mm256_add_epi16(m4, _mm256_mulhi_epi16(
                c, _mm256_loadu_si256(base.add(off + 16) as *const __m256i)));
            m6 = _mm256_add_epi16(m6, _mm256_mulhi_epi16(
                c, _mm256_loadu_si256(base.add(off + 32) as *const __m256i)));
            m7 = _mm256_add_epi16(m7, _mm256_mulhi_epi16(
                c, _mm256_loadu_si256(base.add(off + 48) as *const __m256i)));
        }
        let p34 = _mm256_permute4x64_epi64(
            _mm256_packus_epi16(_mm256_srai_epi16(m3, 3), _mm256_srai_epi16(m4, 3)), 0xD8);
        let p67 = _mm256_permute4x64_epi64(
            _mm256_packus_epi16(_mm256_srai_epi16(m6, 3), _mm256_srai_epi16(m7, 3)), 0xD8);
        _mm256_storeu_si256(dst.as_mut_ptr().add(off) as *mut __m256i, p34);
        _mm256_storeu_si256(dst.as_mut_ptr().add(off + 32) as *mut __m256i, p67);
        off += 64;
    }
    if pp < dst_w {
        let mut off = pp;
        while off < dst_w {
            let mut m = [init; 8];
            for k in 0..fs {
                let c = coeffs[k] as i32;
                for w in 0..8 {
                    m[w] = wrap16(m[w] + pmulhw(c, rows[k][off + w] as i32));
                }
            }
            for w in 0..8 {
                dst[off + w] = (m[w] >> 3).clamp(0, 255) as u8;
            }
            off += 8;
        }
    }
}

/// Dispatch: MMX yuv2yuvX for rows below the scalar cutoff, scalar
/// yuv2planeX_8_c for the tail. swscale.c drives the loop by LUMA dstY and
/// re-inits with use_mmx_vfilter=0 when dstY >= dst_h-2; chroma row dy is
/// produced at dstY = 2*dy / 2*dy+1, so its cutoff is ceil((dst_h-2)/2)
/// (verified: 384x240 chroma row 118 uses MMX, row 119 scalar).
fn vertical_row(dst: &mut [u8], rows: &[&[i16]], filter: &Filter, base: usize,
                dst_w: usize, scalar_from: usize, dy: usize) {
    let coeffs = &filter.coeffs[base..];
    #[cfg(target_arch = "x86_64")]
    if filter.size > 1 && dy < scalar_from && avx2_enabled() {
        unsafe { vertical_row_mmx_avx2(dst, rows, coeffs, filter.size, dst_w) };
        return;
    }
    if filter.size == 1 {
        for (i, out) in dst.iter_mut().enumerate() {
            *out = ((rows[0][i] as i32 + 64) >> 7).clamp(0, 255) as u8;
        }
    } else if dy < scalar_from {
        vertical_row_mmx(dst, rows, coeffs, filter.size, dst_w);
    } else {
        for (i, out) in dst.iter_mut().enumerate() {
            let mut val: i32 = 64 << 12;
            for j in 0..filter.size {
                let product = (rows[j][i] as i32).wrapping_mul(coeffs[j] as i32);
                val = val.wrapping_add(product as u32 as i32);
            }
            *out = (val >> 19).clamp(0, 255) as u8;
        }
    }
}



struct Plan {
    h_lum: Filter,
    h_chr: Filter,
    v_lum: Filter,
    v_chr: Filter,
    chr_src_w: usize,
    chr_src_h: usize,
    chr_dst_w: usize,
    chr_dst_h: usize,
}

fn plan(src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> MediaResult<Plan> {
    let chr_src_w = src_w.div_ceil(2);
    let chr_src_h = src_h.div_ceil(2);
    let chr_dst_w = dst_w.div_ceil(2);
    let chr_dst_h = dst_h.div_ceil(2);
    let lum_x_inc = (((src_w as i64) << 16) + (dst_w as i64 >> 1)) / dst_w as i64;
    let lum_y_inc = (((src_h as i64) << 16) + (dst_h as i64 >> 1)) / dst_h as i64;
    let chr_x_inc = (((chr_src_w as i64) << 16) + (chr_dst_w as i64 >> 1)) / chr_dst_w as i64;
    let chr_y_inc = (((chr_src_h as i64) << 16) + (chr_dst_h as i64 >> 1)) / chr_dst_h as i64;
    Ok(Plan {
        h_lum: init_filter(lum_x_inc, src_w, dst_w, 4, 1 << 14, 128, 128)?,
        // get_local_pos with default chr pos (-1) yields (128<<1)-128+128)>>1
        // = 128 for both subsampled axes (verified against FFmpeg 9.0.2).
        h_chr: init_filter(chr_x_inc, chr_src_w, chr_dst_w, 4, 1 << 14, 128, 128)?,
        v_lum: init_filter(lum_y_inc, src_h, dst_h, 2, 1 << 12, 128, 128)?,
        v_chr: init_filter(chr_y_inc, chr_src_h, chr_dst_h, 2, 1 << 12, 128, 128)?,
        chr_src_w,
        chr_src_h,
        chr_dst_w,
        chr_dst_h,
    })
}

/// Deinterleaved chroma source rows (U then V), one row per chroma line.
fn chroma_source(image: &Yuv420<'_>, p: &Plan) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let cw = p.chr_src_w;
    let mut u_rows = Vec::with_capacity(p.chr_src_h);
    let mut v_rows = Vec::with_capacity(p.chr_src_h);
    match image.chroma() {
        ChromaView::Planar { u, v } => {
            for r in 0..p.chr_src_h {
                u_rows.push(u.row(r).unwrap().to_vec());
                v_rows.push(v.row(r).unwrap().to_vec());
            }
        }
        ChromaView::Nv12 { uv } => {
            for r in 0..p.chr_src_h {
                let row = uv.row(r).unwrap();
                let mut u = vec![0u8; cw];
                let mut v = vec![0u8; cw];
                for i in 0..cw {
                    u[i] = row[2 * i];
                    v[i] = row[2 * i + 1];
                }
                u_rows.push(u);
                v_rows.push(v);
            }
        }
    }
    (u_rows, v_rows)
}

/// Scale to dst_w×dst_h producing packed yuv420p (Y, U, V planes).
pub fn scale_planar(image: &Yuv420<'_>, dst_w: usize, dst_h: usize) -> MediaResult<Vec<u8>> {
    let p = plan(image.width(), image.height(), dst_w, dst_h)?;
    let (u_rows, v_rows) = chroma_source(image, &p);
    let luma = image.luma();
    let cw = p.chr_dst_w;
    // The sse2 vertical remainder works in 8-px chunks and writes/reads up to
    // 7 px past the row end (FFmpeg relies on frame-buffer padding); give rows
    // 8 px of slack and compact afterwards.
    let hs = dst_w + 8;
    let cs = cw + 8;
    let luma_size = dst_h * hs;
    let mut out = vec![0u8; luma_size + 2 * cs * p.chr_dst_h];

    let ct_lum = avx2_enabled().then(|| transpose_coeffs(&p.h_lum, dst_w));
    let ct_chr = avx2_enabled().then(|| transpose_coeffs(&p.h_chr, cw));
    let mut hout = vec![0i16; p.v_lum.size * hs];
    for dy in 0..dst_h {
        let fp = p.v_lum.pos[dy] as usize;
        for (k, row) in hout.chunks_mut(hs).enumerate() {
            hscale_row(&mut row[..dst_w], luma.row(fp + k).unwrap(), &p.h_lum,
                       ct_lum.as_deref());
        }
        let rows: Vec<&[i16]> = hout.chunks(hs).collect();
        vertical_row(&mut out[dy * hs..dy * hs + hs], &rows, &p.v_lum,
                     dy * p.v_lum.size, dst_w, dst_h - 2, dy);
    }

    // Chroma scalar cutoff lives in luma dstY space: chroma row dy is emitted
    // at luma dstY = 2*dy with the kernel active at that moment, so it is MMX
    // iff 2*dy < dst_h-2 => scalar from ceil((dst_h-2)/2) = (dst_h-1)/2.
    // (Verified: dst_h=240 row 118 MMX / 119 scalar; dst_h=223 row 110 MMX.)
    let chr_scalar_from = (dst_h - 1) / 2;
    let mut hout_u = vec![0i16; p.v_chr.size * cs];
    let mut hout_v = vec![0i16; p.v_chr.size * cs];
    for dy in 0..p.chr_dst_h {
        let fp = p.v_chr.pos[dy] as usize;
        for (k, row) in hout_u.chunks_mut(cs).enumerate() {
            hscale_row(&mut row[..cw], &u_rows[fp + k], &p.h_chr, ct_chr.as_deref());
        }
        for (k, row) in hout_v.chunks_mut(cs).enumerate() {
            hscale_row(&mut row[..cw], &v_rows[fp + k], &p.h_chr, ct_chr.as_deref());
        }
        let ru: Vec<&[i16]> = hout_u.chunks(cs).collect();
        let rv: Vec<&[i16]> = hout_v.chunks(cs).collect();
        let base = dy * p.v_chr.size;
        vertical_row(&mut out[luma_size + dy * cs..luma_size + (dy + 1) * cs],
                     &ru, &p.v_chr, base, cw, chr_scalar_from, dy);
        vertical_row(&mut out[luma_size + cs * p.chr_dst_h + dy * cs
            ..luma_size + cs * p.chr_dst_h + (dy + 1) * cs],
            &rv, &p.v_chr, base, cw, chr_scalar_from, dy);
    }
    // Compact slack rows into tight packed yuv420p.
    let mut packed = vec![0u8; dst_w * dst_h + 2 * cw * p.chr_dst_h];
    for dy in 0..dst_h {
        packed[dy * dst_w..(dy + 1) * dst_w]
            .copy_from_slice(&out[dy * hs..dy * hs + dst_w]);
    }
    let u_off = dst_w * dst_h;
    let v_off = u_off + cw * p.chr_dst_h;
    for dy in 0..p.chr_dst_h {
        packed[u_off + dy * cw..u_off + (dy + 1) * cw]
            .copy_from_slice(&out[luma_size + dy * cs..luma_size + dy * cs + cw]);
        packed[v_off + dy * cw..v_off + (dy + 1) * cw]
            .copy_from_slice(&out[luma_size + cs * p.chr_dst_h + dy * cs
                ..luma_size + cs * p.chr_dst_h + dy * cs + cw]);
    }
    Ok(packed)
}

/// Scale to dst_w×dst_h producing packed NV12.
pub fn scale_nv12(image: &Yuv420<'_>, dst_w: usize, dst_h: usize) -> MediaResult<Vec<u8>> {
    let p = plan(image.width(), image.height(), dst_w, dst_h)?;
    let (u_rows, v_rows) = chroma_source(image, &p);
    let luma = image.luma();
    let cw = p.chr_dst_w;
    let hs = dst_w + 8;
    let cs = cw + 8;
    let luma_size = dst_h * hs;
    let mut out = vec![0u8; luma_size + 2 * cs * p.chr_dst_h];

    // NV12 destination is semiplanar => use_mmx_vfilter=0 in swscale.c:
    // EVERY luma row goes through ff_yuv2planeX_8_avx (scalar model below),
    // not the MMX yuv2yuvX path used for planar destinations.
    let ct_lum = avx2_enabled().then(|| transpose_coeffs(&p.h_lum, dst_w));
    let ct_chr = avx2_enabled().then(|| transpose_coeffs(&p.h_chr, cw));
    let mut hout = vec![0i16; p.v_lum.size * hs];
    for dy in 0..dst_h {
        let fp = p.v_lum.pos[dy] as usize;
        for (k, row) in hout.chunks_mut(hs).enumerate() {
            hscale_row(&mut row[..dst_w], luma.row(fp + k).unwrap(), &p.h_lum,
                       ct_lum.as_deref());
        }
        let rows: Vec<&[i16]> = hout.chunks(hs).collect();
        vertical_row(&mut out[dy * hs..dy * hs + hs], &rows, &p.v_lum,
                     dy * p.v_lum.size, dst_w, 0, dy);
    }

    // NV12 chroma always uses ff_yuv2nv12cX_avx2 (exact pmulld, dither 64<<12,
    // >>19) — the scalar model below — for every row; MMX yuv2yuvX is never
    // used for semiplanar destinations.
    let chr_scalar_from = 0;
    let mut hout_u = vec![0i16; p.v_chr.size * cs];
    let mut hout_v = vec![0i16; p.v_chr.size * cs];
    for dy in 0..p.chr_dst_h {
        let fp = p.v_chr.pos[dy] as usize;
        for (k, row) in hout_u.chunks_mut(cs).enumerate() {
            hscale_row(&mut row[..cw], &u_rows[fp + k], &p.h_chr, ct_chr.as_deref());
        }
        for (k, row) in hout_v.chunks_mut(cs).enumerate() {
            hscale_row(&mut row[..cw], &v_rows[fp + k], &p.h_chr, ct_chr.as_deref());
        }
        let ru: Vec<&[i16]> = hout_u.chunks(cs).collect();
        let rv: Vec<&[i16]> = hout_v.chunks(cs).collect();
        let base = dy * p.v_chr.size;
        vertical_row(&mut out[luma_size + dy * cs..luma_size + (dy + 1) * cs],
                     &ru, &p.v_chr, base, cw, chr_scalar_from, dy);
        vertical_row(&mut out[luma_size + cs * p.chr_dst_h + dy * cs
            ..luma_size + cs * p.chr_dst_h + (dy + 1) * cs],
            &rv, &p.v_chr, base, cw, chr_scalar_from, dy);
    }
    let mut packed = vec![0u8; dst_w * dst_h + 2 * cw * p.chr_dst_h];
    for dy in 0..dst_h {
        packed[dy * dst_w..(dy + 1) * dst_w]
            .copy_from_slice(&out[dy * hs..dy * hs + dst_w]);
    }
    // NV12 interleaved UV destination row.
    for dy in 0..p.chr_dst_h {
        let src_u = &out[luma_size + dy * cs..luma_size + dy * cs + cw];
        let src_v = &out[luma_size + cs * p.chr_dst_h + dy * cs
            ..luma_size + cs * p.chr_dst_h + dy * cs + cw];
        let dst = &mut packed[dst_w * dst_h + dy * cw * 2..dst_w * dst_h + (dy + 1) * cw * 2];
        for i in 0..cw {
            dst[2 * i] = src_u[i];
            dst[2 * i + 1] = src_v[i];
        }
    }
    Ok(packed)
}

/// Limited-range (mpeg) 8-bit luma -> full-range (jpeg), the exact
/// solve_range_convert constants for bit_depth=8 (coeff=19078,
/// offset=-39084288; verified byte-exact against FFmpeg 9.0.2 gray chain).
fn lum_range_jpeg() -> (i32, i32) {
    let coeff = ((((255u64 << 21) / 219) as i32) + 127) >> 7;
    let offset = ((255i64 << 21) - (235i64 << 7) * coeff as i64 + (1 << 13)) as i32;
    (coeff, offset)
}

/// Scale to dst_w×dst_h producing packed gray (full-range), matching
/// `scale=D:H,format=gray` on limited-range yuv420p input: hscale to 15-bit,
/// lumRangeToJpeg on the 15-bit rows (no lower clip, FFMIN 32767), then the
/// MMX vertical filter with the scalar tail.
pub fn scale_gray(image: &Yuv420<'_>, dst_w: usize, dst_h: usize) -> MediaResult<Vec<u8>> {
    scale_gray_cs(image, dst_w, dst_h, ColorSpace::Default)
}

/// Colorspace-aware gray scale. When the source table differs from the FFmpeg
/// default (BT.709), utils.c cascades yuv420p -> BGR24 -> gray through two
/// swscale contexts; we drive the same swscale-10.dll the reference uses, so the
/// result is byte-exact by construction. Otherwise the direct 15-bit path below.
pub fn scale_gray_cs(
    image: &Yuv420<'_>,
    dst_w: usize,
    dst_h: usize,
    cs: ColorSpace,
) -> MediaResult<Vec<u8>> {
    if cs.needs_cascade() {
        return scale_gray_cascade(image, dst_w, dst_h, cs);
    }
    let src_w = image.width();
    let src_h = image.height();
    let x_inc = (((src_w as i64) << 16) + (dst_w as i64 >> 1)) / dst_w as i64;
    let y_inc = (((src_h as i64) << 16) + (dst_h as i64 >> 1)) / dst_h as i64;
    let h = init_filter(x_inc, src_w, dst_w, 4, 1 << 14, 128, 128)?;
    let v = init_filter(y_inc, src_h, dst_h, 2, 1 << 12, 128, 128)?;
    let (coeff, offset) = lum_range_jpeg();
    let hs = dst_w + 8;
    let ct = avx2_enabled().then(|| transpose_coeffs(&h, dst_w));
    let mut hout = vec![0i16; v.size * hs];
    let mut out = vec![0u8; dst_h * hs];
    let luma = image.luma();
    for dy in 0..dst_h {
        let fp = v.pos[dy] as usize;
        for (k, row) in hout.chunks_mut(hs).enumerate() {
            let dst_row = &mut row[..dst_w];
            hscale_row(dst_row, luma.row(fp + k).unwrap(), &h, ct.as_deref());
            for x in dst_row.iter_mut() {
                let c15 = (((*x as i32) * coeff + offset) >> 14).min(32767);
                *x = c15 as i16;
            }
        }
        let rows: Vec<&[i16]> = hout.chunks(hs).collect();
        vertical_row(&mut out[dy * hs..dy * hs + hs], &rows, &v,
                     dy * v.size, dst_w, dst_h - 2, dy);
    }
    let mut packed = vec![0u8; dst_w * dst_h];
    for dy in 0..dst_h {
        packed[dy * dst_w..(dy + 1) * dst_w]
            .copy_from_slice(&out[dy * hs..dy * hs + dst_w]);
    }
    Ok(packed)
}

/// bt709 cascade: de-interleave the source into contiguous Y/U/V planes and run
/// the two-context swscale path (yuv420p -> BGR24 -> gray). The range is folded
/// into the colorspace details inside swscale.rs (srcRange tv=0, dstRange pc=1),
/// matching sws_harness5.c / utils.c.
fn scale_gray_cascade(
    image: &Yuv420<'_>,
    dst_w: usize,
    dst_h: usize,
    _cs: ColorSpace,
) -> MediaResult<Vec<u8>> {
    let src_w = image.width();
    let src_h = image.height();
    let cw = src_w.div_ceil(2);
    let ch = src_h.div_ceil(2);
    let luma = image.luma();
    let mut y = Vec::with_capacity(src_w * src_h);
    for r in 0..src_h {
        y.extend_from_slice(luma.row(r).unwrap());
    }
    let (mut u, mut v) = (vec![0u8; cw * ch], vec![0u8; cw * ch]);
    match image.chroma() {
        ChromaView::Planar { u: up, v: vp } => {
            for r in 0..ch {
                u[r * cw..(r + 1) * cw].copy_from_slice(up.row(r).unwrap());
                v[r * cw..(r + 1) * cw].copy_from_slice(vp.row(r).unwrap());
            }
        }
        ChromaView::Nv12 { uv } => {
            for r in 0..ch {
                let row = uv.row(r).unwrap();
                for i in 0..cw {
                    u[r * cw + i] = row[2 * i];
                    v[r * cw + i] = row[2 * i + 1];
                }
            }
        }
    }
    cascade_gray((&y, &u, &v), src_w, src_h, dst_w, dst_h)
}

/// Center-pad packed yuv420p into an s×s black frame, matching the legacy
/// `pad=s:s:(ow-iw)/2:(oh-ih)/2` on yuv420p. FFmpeg's pad filter fills black
/// as limited-range video black: Y=16, U=V=128 (verified against 9.0.2).
pub fn pad_yuv420p_black(scaled: &[u8], iw: usize, ih: usize, s: usize) -> MediaResult<Vec<u8>> {
    if iw > s || ih > s || iw == 0 || ih == 0 {
        return Err(MediaError::InvalidMetadata("pad target smaller than scaled frame".into()));
    }
    let (cw, ch) = (s.div_ceil(2), s.div_ceil(2));
    let (scw, sch) = (iw.div_ceil(2), ih.div_ceil(2));
    let mut out = vec![16u8; s * s + 2 * cw * ch];
    // Chroma borders are 128.
    for b in out[s * s..].iter_mut() {
        *b = 128;
    }
    let x0 = (s - iw) / 2;
    let y0 = (s - ih) / 2;
    let (cx0, cy0) = (x0 / 2, y0 / 2);
    for r in 0..ih {
        out[(y0 + r) * s + x0..(y0 + r) * s + x0 + iw]
            .copy_from_slice(&scaled[r * iw..(r + 1) * iw]);
    }
    for r in 0..sch {
        let src = &scaled[ih * iw + r * scw..ih * iw + (r + 1) * scw];
        out[s * s + (cy0 + r) * cw + cx0..s * s + (cy0 + r) * cw + cx0 + scw]
            .copy_from_slice(src);
        let vsrc = &scaled[ih * iw + sch * scw + r * scw..ih * iw + sch * scw + (r + 1) * scw];
        out[s * s + cw * ch + (cy0 + r) * cw + cx0
            ..s * s + cw * ch + (cy0 + r) * cw + cx0 + scw]
            .copy_from_slice(vsrc);
    }
    Ok(out)
}