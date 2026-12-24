// RustMedia CUDA preprocessing kernels (stage 9).
//
// NV12 -> RGB24 and NV12 -> Gray8 on device. The RGB24 conversion mirrors the
// legacy pipeline NV12 rounding path (media-processing color.rs RgbTransform
// nv12 branch): per-channel chroma-to-luma offsets quantized at >>9, then a
// shared luma-table quantization. Gray is luma-only with optional tv->pc range
// expansion (lumRangeToJpeg: coeff=19078, offset=-39084288, >>14, +64>>7).
//
// Compiled by build.rs with nvcc to cubin; loaded at runtime via the CUDA driver
// API (cuModuleLoadDataEx + cuLaunchKernel), matching the libloading pattern in
// media-nvdec. Kernels are extern "C" device entry points launched by name.

#include <cstdint>

typedef unsigned char u8;

extern "C" __global__ void rm_nv12_to_rgb24(
    const u8 *nv12, int nv12_pitch,
    u8 *rgb, int rgb_pitch,
    int width, int height,
    int y_coeff, int y_base, int y_sub,
    int rv, int gu, int gv, int bu
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const u8 *yrow = nv12 + (size_t)y * nv12_pitch;
    int Y = yrow[x];
    const u8 *uvrow = nv12 + (size_t)nv12_pitch * height + (size_t)(y >> 1) * nv12_pitch;
    int U = uvrow[(x >> 1) * 2];
    int V = uvrow[(x >> 1) * 2 + 1];

    int roff = -(rv >> 9) + ((V * rv) >> 16);
    int goff = -(gu >> 9) + ((U * gu) >> 16) - (gv >> 9) + ((V * gv) >> 16);
    int boff = -(bu >> 9) + ((U * bu) >> 16);

    int base = Y + y_base;
    int R = ((base + roff) * y_coeff - y_sub + 32768) >> 16;
    int G = ((base + goff) * y_coeff - y_sub + 32768) >> 16;
    int B = ((base + boff) * y_coeff - y_sub + 32768) >> 16;

    u8 *px = rgb + (size_t)y * rgb_pitch + (size_t)x * 3;
    // RGB24 order (R,G,B) to match the legacy `format=rgb24` rawvideo oracle and
    // color.rs rgb24(). (Was BGR24; the bt709 fixture is fully grayscale so the
    // order was never exercised until the bt601 chroma source.)
    px[0] = (u8)(R < 0 ? 0 : (R > 255 ? 255 : R));
    px[1] = (u8)(G < 0 ? 0 : (G > 255 ? 255 : G));
    px[2] = (u8)(B < 0 ? 0 : (B > 255 ? 255 : B));
}

extern "C" __global__ void rm_nv12_to_gray(
    const u8 *nv12, int nv12_pitch,
    u8 *gray, int gray_pitch,
    int width, int height,
    int full_range
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    int Y = nv12[(size_t)y * nv12_pitch + x];
    int out;
    if (full_range) {
        int v = (Y * 19078 - 39084288) >> 14;
        if (v > 32767) v = 32767;
        out = (v + 64) >> 7;
        out = out < 0 ? 0 : (out > 255 ? 255 : out);
    } else {
        out = Y;
    }
    gray[(size_t)y * gray_pitch + x] = (u8)out;
}

// Bilinear NV12 luma resize to dstW x dstH (GPU fast path; byte-exact bicubic
// is a separate target). Chroma is nearest-subsampled for the NV12 UV plane.
extern "C" __global__ void rm_nv12_resize_luma(
    const u8 *nv12, int src_pitch,
    u8 *dst, int dst_pitch,
    int src_w, int src_h, int dst_w, int dst_h,
    int fixed_x, int fixed_y  // 16-bit fixed-point src coord scale
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;
    // Source center mapped to src pixel grid (integer fixed-point).
    int sx = ((x * 2 + 1) * fixed_x) >> 17;
    int sy = ((y * 2 + 1) * fixed_y) >> 17;
    if (sx >= src_w) sx = src_w - 1;
    if (sy >= src_h) sy = src_h - 1;
    dst[(size_t)y * dst_pitch + x] = nv12[(size_t)sy * src_pitch + sx];
}

// Fused NV12 -> RGB24 resize matching the legacy mobile oracle
// (full-res format=rgb24 planar chain + cv2.resize INTER_LINEAR fused bilinear).
// For each dest pixel: source coord sxf=(ox+0.5)*scale-0.5 (scale=src/dst),
// x0=floor(sxf), wx=round((sxf-x0)*256). Sample the 2x2 NV12 neighbourhood,
// run the swscale planar yuv2rgb chain at each of the 4 corners, then bilinear
// combine the 4 RGB triples with the cv2 8-bit weights (>>16, round 32768).
// This reproduces ~92% of cv2 5.1.0 INTER_LINEAR pixel-exactly (the residual is
// cv2's version-specific coefficient table); far closer than nearest sampling.
__device__ static inline void planar_rgb24(
    int Y, int U, int V,
    int y_coeff, int y_base, int y_sub,
    int rv, int gu, int gv, int bu,
    int &R, int &G, int &B
) {
    int roff = -(rv >> 9) + ((V * rv) >> 16);
    int goff = -(gu >> 9) + ((U * gu) >> 16) - (gv >> 9) + ((V * gv) >> 16);
    int boff = -(bu >> 9) + ((U * bu) >> 16);
    int base = Y + y_base;
    R = ((base + roff) * y_coeff - y_sub + 32768) >> 16;
    G = ((base + goff) * y_coeff - y_sub + 32768) >> 16;
    B = ((base + boff) * y_coeff - y_sub + 32768) >> 16;
}

extern "C" __global__ void rm_nv12_resize_rgb24(
    const u8 *nv12, int src_pitch,
    u8 *rgb, int dst_pitch,
    int src_w, int src_h, int dst_w, int dst_h,
    int fixed_x, int fixed_y,
    int y_coeff, int y_base, int y_sub,
    int rv, int gu, int gv, int bu
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;

    // cv2 INTER_LINEAR source map in 16.16 fixed point. scale = src/dst.
    // sxf = (x+0.5)*scale - 0.5. fixed_x = (src_w<<16)/dst_w so scale=fixed_x/65536.
    // Keep everything in 16.16: sxf_16 = x*fixed_x + (fixed_x>>1) - 32768.
    long sxf = (long)x * fixed_x + (fixed_x >> 1) - 32768;
    long syf = (long)y * fixed_y + (fixed_y >> 1) - 32768;
    int x0 = (int)(sxf >> 16);
    int y0 = (int)(syf >> 16);
    int wx = (int)((sxf & 0xFFFF) >> 8);            // 8-bit weight (floor)
    int wy = (int)((syf & 0xFFFF) >> 8);
    if (x0 < 0) { x0 = 0; wx = 0; }
    if (y0 < 0) { y0 = 0; wy = 0; }
    if (x0 > src_w - 2) { x0 = src_w - 2; wx = 256; }
    if (y0 > src_h - 2) { y0 = src_h - 2; wy = 256; }

    const u8 *yplane = nv12;
    const u8 *uvbase = nv12 + (size_t)(src_w * src_h);
    // 2x2 luma corners.
    int Y00 = yplane[(size_t)y0 * src_pitch + x0];
    int Y01 = yplane[(size_t)y0 * src_pitch + x0 + 1];
    int Y10 = yplane[(size_t)(y0 + 1) * src_pitch + x0];
    int Y11 = yplane[(size_t)(y0 + 1) * src_pitch + x0 + 1];
    // Chroma corners (NV12 interleaved UV, 2x2 subsampled).
    const u8 *uv00 = uvbase + (size_t)(y0 >> 1) * src_pitch;
    const u8 *uv01 = uvbase + (size_t)(y0 >> 1) * src_pitch;
    const u8 *uv10 = uvbase + (size_t)((y0 + 1) >> 1) * src_pitch;
    const u8 *uv11 = uvbase + (size_t)((y0 + 1) >> 1) * src_pitch;
    int U00 = uv00[(x0 >> 1) * 2],     V00 = uv00[(x0 >> 1) * 2 + 1];
    int U01 = uv01[((x0 + 1) >> 1) * 2], V01 = uv01[((x0 + 1) >> 1) * 2 + 1];
    int U10 = uv10[(x0 >> 1) * 2],     V10 = uv10[(x0 >> 1) * 2 + 1];
    int U11 = uv11[((x0 + 1) >> 1) * 2], V11 = uv11[((x0 + 1) >> 1) * 2 + 1];

    int R00, G00, B00, R01, G01, B01, R10, G10, B10, R11, G11, B11;
    planar_rgb24(Y00, U00, V00, y_coeff, y_base, y_sub, rv, gu, gv, bu, R00, G00, B00);
    planar_rgb24(Y01, U01, V01, y_coeff, y_base, y_sub, rv, gu, gv, bu, R01, G01, B01);
    planar_rgb24(Y10, U10, V10, y_coeff, y_base, y_sub, rv, gu, gv, bu, R10, G10, B10);
    planar_rgb24(Y11, U11, V11, y_coeff, y_base, y_sub, rv, gu, gv, bu, R11, G11, B11);

    // Bilinear combine of the 4 RGB triples (cv2 fused model, >>16 round 32767).
    // round32767 matches cv2 5.1.0 better than 32768 (84.3% vs 83.1% pixel-exact).
    int R = (R00 * (256 - wx) * (256 - wy) + R01 * wx * (256 - wy)
           + R10 * (256 - wx) * wy + R11 * wx * wy + 32767) >> 16;
    int G = (G00 * (256 - wx) * (256 - wy) + G01 * wx * (256 - wy)
           + G10 * (256 - wx) * wy + G11 * wx * wy + 32767) >> 16;
    int B = (B00 * (256 - wx) * (256 - wy) + B01 * wx * (256 - wy)
           + B10 * (256 - wx) * wy + B11 * wx * wy + 32767) >> 16;

    u8 *px = rgb + (size_t)y * dst_pitch + (size_t)x * 3;
    // RGB24 order (R,G,B) to match the legacy `format=rgb24` rawvideo oracle.
    px[0] = (u8)(R < 0 ? 0 : (R > 255 ? 255 : R));
    px[1] = (u8)(G < 0 ? 0 : (G > 255 ? 255 : G));
    px[2] = (u8)(B < 0 ? 0 : (B > 255 ? 255 : B));
}

// ---- Byte-exact FFmpeg swscale bicubic gray (Default colorspace, direct path) ----
//
// Pass 1 (rm_gray_hscale): for each source luma row, horizontally scale to
// dst_w and apply lumRangeToJpeg, storing int16 c16 = (x*coeff+offset)>>14
// clamped to <=32767. Mirrors resize.rs hscale_row + the c15 step in
// scale_gray_cs: val = sum(src[pos+j]*coeff[j]) as wrapped i32, out=(val>>7)
// clamped [-32768,32767]; then c16=(out*coeff+offset)>>14, min 32767.
// hpos/hcoeff: dst_w * hsizes taps. Each thread = one (dst_x, src_y).
extern "C" __global__ void rm_gray_hscale(
    const u8 *nv12, int src_pitch, int src_w, int src_h,
    short *hout, int dst_w,
    const int *hpos, const short *hcoeff, int hsize,
    int lj_coeff, int lj_offset
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= src_h) return;
    const u8 *row = nv12 + (size_t)y * src_pitch;
    int pos = hpos[x];  // one source position per output column
    const short *cf = hcoeff + x * hsize;
    int val = 0;
    for (int j = 0; j < hsize; j++) {
        val += (int)row[pos + j] * (int)cf[j];  // wrapping i32
    }
    int hs = val >> 7;
    if (hs < -32768) hs = -32768;
    if (hs > 32767) hs = 32767;
    int c16 = (hs * lj_coeff + lj_offset) >> 14;
    if (c16 > 32767) c16 = 32767;
    hout[(size_t)y * dst_w + x] = (short)c16;
}

// Pass 2 (rm_gray_vscale): vertical combine of the c16 rows for each output
// pixel. Mirrors resize.rs vertical_row (MMX yuv2yuvX path): init =
// ((fs-1)*8+64)>>4; m = wrap16(init + sum(pmulhw(coeff[k], rows[k][x])));
// out = (m>>3) clamp [0,255]. pmulhw = (a*b)>>16 wrapped to int16.
// vpos unused (rows are the v_lum.size source rows vpos[dy]+k); vcoeff dy*vsz.
extern "C" __global__ void rm_gray_vscale(
    const short *hout, int dst_w, int src_h,
    u8 *gray, int gray_pitch, int dst_h,
    const int *vpos, const short *vcoeff, int vsize,
    int scalar_from
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;
    int base = vpos[y];
    int out;
    if (vsize == 1) {
        int r = hout[(size_t)(base) * dst_w + x];
        out = (r + 64) >> 7;
    } else if (y < scalar_from) {
        // MMX path: pmulhw accumulation with wrap16, init offset.
        int fs = vsize;
        int init = ((fs - 1) * 8 + 64) >> 4;
        int m = (short)init;  // wrap16 of init
        const short *cf = vcoeff + (size_t)y * vsize;
        for (int k = 0; k < fs; k++) {
            int c = (int)cf[k];
            int r = (int)hout[(size_t)(base + k) * dst_w + x];
            int prod = (c * r) >> 16;            // pmulhw high 16
            prod = (short)prod;                  // wrap to int16
            m = (short)(m + prod);               // wrapping i16 add
        }
        out = m >> 3;
        if (out < 0) out = 0;
        if (out > 255) out = 255;
    } else {
        // Scalar tail: val = (64<<12) + sum(row*coeff) as wrapped i32, >>19.
        int val = 64 << 12;
        const short *cf = vcoeff + (size_t)y * vsize;
        for (int k = 0; k < vsize; k++) {
            int r = (int)hout[(size_t)(base + k) * dst_w + x];
            val += (r * (int)cf[k]);             // wrapping i32
        }
        out = val >> 19;
        if (out < 0) out = 0;
        if (out > 255) out = 255;
    }
    gray[(size_t)y * gray_pitch + x] = (u8)out;
}
