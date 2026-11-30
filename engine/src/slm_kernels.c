#include "slm_kernels.h"

#include <math.h>
#include <string.h>

#include "../include/slm_format.h"

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

float slm_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = 0;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                e--;
            }
            mant &= 0x3FFu;
            e++;
            bits = sign | ((uint32_t)(e + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static inline float slm_fp16_to_f32_fast(uint16_t h) {
#if defined(__ARM_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 f;
    memcpy(&f, &h, 2);
    return (float)f;
#else
    return slm_fp16_to_f32(h);
#endif
}

void slm_quantize_q8_act(const float *x, int n, int8_t *q, float *scales) {
    const int nb = n / 32;
    for (int b = 0; b < nb; b++) {
        const float *src = x + (size_t)b * 32u;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float a = fabsf(src[i]);
            if (a > amax) {
                amax = a;
            }
        }
        float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
        float inv = 1.0f / scale;
        int8_t *dst = q + (size_t)b * 32u;
        for (int i = 0; i < 32; i++) {
            float v = rintf(src[i] * inv);
            if (v < -127.0f) {
                v = -127.0f;
            } else if (v > 127.0f) {
                v = 127.0f;
            }
            dst[i] = (int8_t)v;
        }
        scales[b] = amax > 0.0f ? scale : 0.0f;
    }
}

int32_t slm_dot_q4q8_scalar(const uint8_t *block, const int8_t *xq) {
    const uint8_t *qs = block + 2;
    int32_t sum = 0;
    for (int j = 0; j < 16; j++) {
        int lo = (int)(qs[j] & 0x0Fu) - 8;
        int hi = (int)(qs[j] >> 4) - 8;
        sum += lo * (int)xq[j];
        sum += hi * (int)xq[16 + j];
    }
    return sum;
}

int32_t slm_dot_q8q8_scalar(const uint8_t *block, const int8_t *xq) {
    const int8_t *qs = (const int8_t *)(block + 2);
    int32_t sum = 0;
    for (int j = 0; j < 32; j++) {
        sum += (int32_t)qs[j] * (int32_t)xq[j];
    }
    return sum;
}

int32_t slm_dot_tq2q8_scalar(const uint8_t *block, const int8_t *xq) {
    const uint8_t *qs = block + 2;
    int32_t sum = 0;
    for (int j = 0; j < 8; j++) {
        uint8_t b = qs[j];
        int w0 = (int)(b & 3u) - 1;
        int w1 = (int)((b >> 2) & 3u) - 1;
        int w2 = (int)((b >> 4) & 3u) - 1;
        int w3 = (int)((b >> 6) & 3u) - 1;
        sum += w0 * (int)xq[j];
        sum += w1 * (int)xq[8 + j];
        sum += w2 * (int)xq[16 + j];
        sum += w3 * (int)xq[24 + j];
    }
    return sum;
}

#ifdef __ARM_NEON

static inline int32_t slm_dot_q4q8_raw_neon(const uint8_t *block,
                                            int8x16_t xlo, int8x16_t xhi,
                                            uint8x16_t mask0f) {
    uint8x16_t w = vld1q_u8(block + 2);
    int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(w, mask0f));
    int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(w, 4));

    int16x8_t acc16 = vmull_s8(vget_low_s8(lo), vget_low_s8(xlo));
    acc16 = vmlal_s8(acc16, vget_high_s8(lo), vget_high_s8(xlo));
    acc16 = vmlal_s8(acc16, vget_low_s8(hi), vget_low_s8(xhi));
    acc16 = vmlal_s8(acc16, vget_high_s8(hi), vget_high_s8(xhi));

    int32x4_t acc32 = vpaddlq_s16(acc16);
    int32x2_t sum2 = vadd_s32(vget_low_s32(acc32), vget_high_s32(acc32));
    return vget_lane_s32(vpadd_s32(sum2, sum2), 0);
}

static inline int32_t slm_dot_q4q8_inline_neon(const uint8_t *block,
                                               const int8_t *xq) {
    uint8x16_t w = vld1q_u8(block + 2);
    const int8x16_t c8 = vdupq_n_s8(8);
    int8x16_t lo = vsubq_s8(
        vreinterpretq_s8_u8(vandq_u8(w, vdupq_n_u8(0x0Fu))), c8);
    int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(w, 4)), c8);
    int8x16_t xlo = vld1q_s8(xq);
    int8x16_t xhi = vld1q_s8(xq + 16);

    int16x8_t acc16 = vmull_s8(vget_low_s8(lo), vget_low_s8(xlo));
    acc16 = vmlal_s8(acc16, vget_high_s8(lo), vget_high_s8(xlo));
    acc16 = vmlal_s8(acc16, vget_low_s8(hi), vget_low_s8(xhi));
    acc16 = vmlal_s8(acc16, vget_high_s8(hi), vget_high_s8(xhi));

    int32x4_t acc32 = vpaddlq_s16(acc16);
    int32x2_t sum2 = vadd_s32(vget_low_s32(acc32), vget_high_s32(acc32));
    return vget_lane_s32(vpadd_s32(sum2, sum2), 0);
}

static inline int32_t slm_dot_q8q8_inline_neon(const uint8_t *block,
                                               int8x16_t x0, int8x16_t x1) {
    int8x16_t w0 = vld1q_s8((const int8_t *)(block + 2));
    int8x16_t w1 = vld1q_s8((const int8_t *)(block + 18));

    int16x8_t acc0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
    acc0 = vmlal_s8(acc0, vget_high_s8(w0), vget_high_s8(x0));
    int16x8_t acc1 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
    acc1 = vmlal_s8(acc1, vget_high_s8(w1), vget_high_s8(x1));

    int32x4_t acc32 = vpadalq_s16(vpaddlq_s16(acc0), acc1);
    int32x2_t sum2 = vadd_s32(vget_low_s32(acc32), vget_high_s32(acc32));
    return vget_lane_s32(vpadd_s32(sum2, sum2), 0);
}

static inline int32_t slm_dot_tq2q8_inline_neon(const uint8_t *block,
                                                int8x8_t x0, int8x8_t x1,
                                                int8x8_t x2, int8x8_t x3,
                                                uint8x8_t m3, int8x8_t c1) {
    uint8x8_t q = vld1_u8(block + 2);
    int8x8_t w0 = vsub_s8(vreinterpret_s8_u8(vand_u8(q, m3)), c1);
    int8x8_t w1 = vsub_s8(vreinterpret_s8_u8(vand_u8(vshr_n_u8(q, 2), m3)), c1);
    int8x8_t w2 = vsub_s8(vreinterpret_s8_u8(vand_u8(vshr_n_u8(q, 4), m3)), c1);
    int8x8_t w3 = vsub_s8(vreinterpret_s8_u8(vshr_n_u8(q, 6)), c1);

    int16x8_t acc = vmull_s8(w0, x0);
    acc = vmlal_s8(acc, w1, x1);
    acc = vmlal_s8(acc, w2, x2);
    acc = vmlal_s8(acc, w3, x3);

    int32x4_t acc32 = vpaddlq_s16(acc);
    int32x2_t sum2 = vadd_s32(vget_low_s32(acc32), vget_high_s32(acc32));
    return vget_lane_s32(vpadd_s32(sum2, sum2), 0);
}

int32_t slm_dot_q4q8_neon(const uint8_t *block, const int8_t *xq) {
    return slm_dot_q4q8_inline_neon(block, xq);
}

int32_t slm_dot_q8q8_neon(const uint8_t *block, const int8_t *xq) {
    return slm_dot_q8q8_inline_neon(block, vld1q_s8(xq), vld1q_s8(xq + 16));
}

int32_t slm_dot_tq2q8_neon(const uint8_t *block, const int8_t *xq) {
    return slm_dot_tq2q8_inline_neon(block, vld1_s8(xq), vld1_s8(xq + 8),
                                     vld1_s8(xq + 16), vld1_s8(xq + 24),
                                     vdup_n_u8(3), vdup_n_s8(1));
}

#endif

#if defined(__wasm_simd128__)

static inline int32_t slm_hsum_i32x4_wasm(v128_t v) {
    return wasm_i32x4_extract_lane(v, 0) + wasm_i32x4_extract_lane(v, 1) +
           wasm_i32x4_extract_lane(v, 2) + wasm_i32x4_extract_lane(v, 3);
}

/* Q4_0: 16 байт нибблов, младшие -> xq[0..15], старшие -> xq[16..31]. */
static inline int32_t slm_dot_q4q8_wasm(const uint8_t *block,
                                        const int8_t *xq) {
    v128_t w = wasm_v128_load(block + 2);
    const v128_t mask = wasm_i8x16_splat(0x0F);
    const v128_t c8 = wasm_i8x16_splat(8);
    v128_t lo = wasm_i8x16_sub(wasm_v128_and(w, mask), c8);
    v128_t hi = wasm_i8x16_sub(wasm_u8x16_shr(w, 4), c8);
    v128_t xlo = wasm_v128_load(xq);
    v128_t xhi = wasm_v128_load(xq + 16);

    v128_t acc = wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(lo),
                                        wasm_i16x8_extend_low_i8x16(xlo));
    acc = wasm_i32x4_add(
        acc, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(lo),
                                    wasm_i16x8_extend_high_i8x16(xlo)));
    acc = wasm_i32x4_add(
        acc, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(hi),
                                    wasm_i16x8_extend_low_i8x16(xhi)));
    acc = wasm_i32x4_add(
        acc, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(hi),
                                    wasm_i16x8_extend_high_i8x16(xhi)));
    return slm_hsum_i32x4_wasm(acc);
}

static inline int32_t slm_dot_q8q8_wasm(const uint8_t *block,
                                        const int8_t *xq) {
    v128_t w0 = wasm_v128_load(block + 2);
    v128_t w1 = wasm_v128_load(block + 18);
    v128_t x0 = wasm_v128_load(xq);
    v128_t x1 = wasm_v128_load(xq + 16);

    v128_t acc = wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w0),
                                        wasm_i16x8_extend_low_i8x16(x0));
    acc = wasm_i32x4_add(
        acc, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w0),
                                    wasm_i16x8_extend_high_i8x16(x0)));
    acc = wasm_i32x4_add(
        acc, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w1),
                                    wasm_i16x8_extend_low_i8x16(x1)));
    acc = wasm_i32x4_add(
        acc, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w1),
                                    wasm_i16x8_extend_high_i8x16(x1)));
    return slm_hsum_i32x4_wasm(acc);
}

/* TQ2: 8 байт, по 4 двухбитных веса (-1/0/+1) на байт. */
static inline int32_t slm_dot_tq2q8_wasm(const uint8_t *block,
                                         const int8_t *xq) {
    v128_t q = wasm_v128_load64_zero(block + 2);
    const v128_t m3 = wasm_i8x16_splat(3);
    const v128_t c1 = wasm_i8x16_splat(1);
    v128_t w0 = wasm_i8x16_sub(wasm_v128_and(q, m3), c1);
    v128_t w1 = wasm_i8x16_sub(wasm_v128_and(wasm_u8x16_shr(q, 2), m3), c1);
    v128_t w2 = wasm_i8x16_sub(wasm_v128_and(wasm_u8x16_shr(q, 4), m3), c1);
    v128_t w3 = wasm_i8x16_sub(wasm_u8x16_shr(q, 6), c1);

    v128_t x0 = wasm_v128_load64_zero(xq);
    v128_t x1 = wasm_v128_load64_zero(xq + 8);
    v128_t x2 = wasm_v128_load64_zero(xq + 16);
    v128_t x3 = wasm_v128_load64_zero(xq + 24);

    v128_t p0 = wasm_i16x8_mul(wasm_i16x8_extend_low_i8x16(w0),
                               wasm_i16x8_extend_low_i8x16(x0));
    v128_t p1 = wasm_i16x8_mul(wasm_i16x8_extend_low_i8x16(w1),
                               wasm_i16x8_extend_low_i8x16(x1));
    v128_t p2 = wasm_i16x8_mul(wasm_i16x8_extend_low_i8x16(w2),
                               wasm_i16x8_extend_low_i8x16(x2));
    v128_t p3 = wasm_i16x8_mul(wasm_i16x8_extend_low_i8x16(w3),
                               wasm_i16x8_extend_low_i8x16(x3));
    v128_t acc16 = wasm_i16x8_add(wasm_i16x8_add(p0, p1),
                                  wasm_i16x8_add(p2, p3));
    v128_t acc32 = wasm_i32x4_dot_i16x8(acc16, wasm_i16x8_splat(1));
    return slm_hsum_i32x4_wasm(acc32);
}

#endif /* __wasm_simd128__ */

static inline int32_t slm_dot_q4q8(const uint8_t *block, const int8_t *xq) {
#if defined(__ARM_NEON)
    return slm_dot_q4q8_inline_neon(block, xq);
#elif defined(__wasm_simd128__)
    return slm_dot_q4q8_wasm(block, xq);
#else
    return slm_dot_q4q8_scalar(block, xq);
#endif
}

static inline int32_t slm_dot_q8q8(const uint8_t *block, const int8_t *xq) {
#if defined(__ARM_NEON)
    return slm_dot_q8q8_inline_neon(block, vld1q_s8(xq), vld1q_s8(xq + 16));
#elif defined(__wasm_simd128__)
    return slm_dot_q8q8_wasm(block, xq);
#else
    return slm_dot_q8q8_scalar(block, xq);
#endif
}

static inline int32_t slm_dot_tq2q8(const uint8_t *block, const int8_t *xq) {
#if defined(__ARM_NEON)
    return slm_dot_tq2q8_neon(block, xq);
#elif defined(__wasm_simd128__)
    return slm_dot_tq2q8_wasm(block, xq);
#else
    return slm_dot_tq2q8_scalar(block, xq);
#endif
}

void slm_matmul_q4q8_rows(const uint8_t *w, int in_dim, int out_dim,
                          const int8_t *xq, const float *xscale, float *y,
                          int row_begin, int row_end) {
    (void)out_dim;
    const int nb = in_dim / 32;
    const size_t row_bytes = (size_t)nb * SLM_Q4_BLOCK_SIZE;
    int row = row_begin;

#ifdef __ARM_NEON
    int32_t xsum8[128];
    if (nb <= 128) {
        for (int b = 0; b < nb; b++) {
            const int8_t *xb = xq + (size_t)b * 32u;
            int16x8_t s0 = vpaddlq_s8(vld1q_s8(xb));
            int16x8_t s1 = vpaddlq_s8(vld1q_s8(xb + 16));
            int32x4_t s32 = vpadalq_s16(vpaddlq_s16(s0), s1);
            int32x2_t s2 = vadd_s32(vget_low_s32(s32), vget_high_s32(s32));
            xsum8[b] = vget_lane_s32(vpadd_s32(s2, s2), 0) * 8;
        }
        const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
        for (; row + 3 < row_end; row += 4) {
            const uint8_t *rp0 = w + (size_t)row * row_bytes;
            const uint8_t *rp1 = rp0 + row_bytes;
            const uint8_t *rp2 = rp1 + row_bytes;
            const uint8_t *rp3 = rp2 + row_bytes;
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            float sum2 = 0.0f;
            float sum3 = 0.0f;
            for (int b = 0; b < nb; b++) {
                const int8_t *xb = xq + (size_t)b * 32u;
                const int8x16_t xlo = vld1q_s8(xb);
                const int8x16_t xhi = vld1q_s8(xb + 16);
                const float xs = xscale[b];
                const int32_t xs8 = xsum8[b];
                const size_t boff = (size_t)b * SLM_Q4_BLOCK_SIZE;
                const uint8_t *blk0 = rp0 + boff;
                const uint8_t *blk1 = rp1 + boff;
                const uint8_t *blk2 = rp2 + boff;
                const uint8_t *blk3 = rp3 + boff;
                int32_t d0 = slm_dot_q4q8_raw_neon(blk0, xlo, xhi, mask0f) - xs8;
                int32_t d1 = slm_dot_q4q8_raw_neon(blk1, xlo, xhi, mask0f) - xs8;
                int32_t d2 = slm_dot_q4q8_raw_neon(blk2, xlo, xhi, mask0f) - xs8;
                int32_t d3 = slm_dot_q4q8_raw_neon(blk3, xlo, xhi, mask0f) - xs8;
                sum0 += (float)d0 * slm_fp16_to_f32_fast(slm_rd_u16(blk0)) * xs;
                sum1 += (float)d1 * slm_fp16_to_f32_fast(slm_rd_u16(blk1)) * xs;
                sum2 += (float)d2 * slm_fp16_to_f32_fast(slm_rd_u16(blk2)) * xs;
                sum3 += (float)d3 * slm_fp16_to_f32_fast(slm_rd_u16(blk3)) * xs;
            }
            y[row] = sum0;
            y[row + 1] = sum1;
            y[row + 2] = sum2;
            y[row + 3] = sum3;
        }
    }
#endif

    for (; row + 1 < row_end; row += 2) {
        const uint8_t *rp0 = w + (size_t)row * row_bytes;
        const uint8_t *rp1 = rp0 + row_bytes;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        for (int b = 0; b < nb; b++) {
            const int8_t *xb = xq + (size_t)b * 32u;
            const float xs = xscale[b];
            const uint8_t *blk0 = rp0 + (size_t)b * SLM_Q4_BLOCK_SIZE;
            const uint8_t *blk1 = rp1 + (size_t)b * SLM_Q4_BLOCK_SIZE;
            int32_t dot0 = slm_dot_q4q8(blk0, xb);
            int32_t dot1 = slm_dot_q4q8(blk1, xb);
            sum0 += (float)dot0 * slm_fp16_to_f32_fast(slm_rd_u16(blk0)) * xs;
            sum1 += (float)dot1 * slm_fp16_to_f32_fast(slm_rd_u16(blk1)) * xs;
        }
        y[row] = sum0;
        y[row + 1] = sum1;
    }
    for (; row < row_end; row++) {
        const uint8_t *rp = w + (size_t)row * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rp + (size_t)b * SLM_Q4_BLOCK_SIZE;
            int32_t dot = slm_dot_q4q8(blk, xq + (size_t)b * 32u);
            float dw = slm_fp16_to_f32_fast(slm_rd_u16(blk));
            sum += (float)dot * dw * xscale[b];
        }
        y[row] = sum;
    }
}

void slm_matmul_q8q8_rows(const uint8_t *w, int in_dim, int out_dim,
                          const int8_t *xq, const float *xscale, float *y,
                          int row_begin, int row_end) {
    (void)out_dim;
    const int nb = in_dim / 32;
    const size_t row_bytes = (size_t)nb * SLM_Q8_BLOCK_SIZE;
    int row = row_begin;

#ifdef __ARM_NEON
    for (; row + 3 < row_end; row += 4) {
        const uint8_t *rp0 = w + (size_t)row * row_bytes;
        const uint8_t *rp1 = rp0 + row_bytes;
        const uint8_t *rp2 = rp1 + row_bytes;
        const uint8_t *rp3 = rp2 + row_bytes;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        float sum2 = 0.0f;
        float sum3 = 0.0f;
        for (int b = 0; b < nb; b++) {
            const int8_t *xb = xq + (size_t)b * 32u;
            const int8x16_t x0 = vld1q_s8(xb);
            const int8x16_t x1 = vld1q_s8(xb + 16);
            const float xs = xscale[b];
            const size_t boff = (size_t)b * SLM_Q8_BLOCK_SIZE;
            const uint8_t *blk0 = rp0 + boff;
            const uint8_t *blk1 = rp1 + boff;
            const uint8_t *blk2 = rp2 + boff;
            const uint8_t *blk3 = rp3 + boff;
            int32_t d0 = slm_dot_q8q8_inline_neon(blk0, x0, x1);
            int32_t d1 = slm_dot_q8q8_inline_neon(blk1, x0, x1);
            int32_t d2 = slm_dot_q8q8_inline_neon(blk2, x0, x1);
            int32_t d3 = slm_dot_q8q8_inline_neon(blk3, x0, x1);
            sum0 += (float)d0 * slm_fp16_to_f32_fast(slm_rd_u16(blk0)) * xs;
            sum1 += (float)d1 * slm_fp16_to_f32_fast(slm_rd_u16(blk1)) * xs;
            sum2 += (float)d2 * slm_fp16_to_f32_fast(slm_rd_u16(blk2)) * xs;
            sum3 += (float)d3 * slm_fp16_to_f32_fast(slm_rd_u16(blk3)) * xs;
        }
        y[row] = sum0;
        y[row + 1] = sum1;
        y[row + 2] = sum2;
        y[row + 3] = sum3;
    }
#endif

    for (; row + 1 < row_end; row += 2) {
        const uint8_t *rp0 = w + (size_t)row * row_bytes;
        const uint8_t *rp1 = rp0 + row_bytes;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        for (int b = 0; b < nb; b++) {
            const int8_t *xb = xq + (size_t)b * 32u;
            const float xs = xscale[b];
            const uint8_t *blk0 = rp0 + (size_t)b * SLM_Q8_BLOCK_SIZE;
            const uint8_t *blk1 = rp1 + (size_t)b * SLM_Q8_BLOCK_SIZE;
            int32_t dot0 = slm_dot_q8q8(blk0, xb);
            int32_t dot1 = slm_dot_q8q8(blk1, xb);
            sum0 += (float)dot0 * slm_fp16_to_f32_fast(slm_rd_u16(blk0)) * xs;
            sum1 += (float)dot1 * slm_fp16_to_f32_fast(slm_rd_u16(blk1)) * xs;
        }
        y[row] = sum0;
        y[row + 1] = sum1;
    }
    for (; row < row_end; row++) {
        const uint8_t *rp = w + (size_t)row * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rp + (size_t)b * SLM_Q8_BLOCK_SIZE;
            int32_t dot = slm_dot_q8q8(blk, xq + (size_t)b * 32u);
            float dw = slm_fp16_to_f32_fast(slm_rd_u16(blk));
            sum += (float)dot * dw * xscale[b];
        }
        y[row] = sum;
    }
}

void slm_matmul_tq2q8_rows(const uint8_t *w, int in_dim, int out_dim,
                           const int8_t *xq, const float *xscale, float *y,
                           int row_begin, int row_end) {
    (void)out_dim;
    const int nb = in_dim / 32;
    const size_t row_bytes = (size_t)nb * SLM_TQ2_BLOCK_SIZE;
    int row = row_begin;

#ifdef __ARM_NEON
    const uint8x8_t m3 = vdup_n_u8(3);
    const int8x8_t c1 = vdup_n_s8(1);
    for (; row + 3 < row_end; row += 4) {
        const uint8_t *rp0 = w + (size_t)row * row_bytes;
        const uint8_t *rp1 = rp0 + row_bytes;
        const uint8_t *rp2 = rp1 + row_bytes;
        const uint8_t *rp3 = rp2 + row_bytes;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        float sum2 = 0.0f;
        float sum3 = 0.0f;
        for (int b = 0; b < nb; b++) {
            const int8_t *xb = xq + (size_t)b * 32u;
            const int8x8_t x0 = vld1_s8(xb);
            const int8x8_t x1 = vld1_s8(xb + 8);
            const int8x8_t x2 = vld1_s8(xb + 16);
            const int8x8_t x3 = vld1_s8(xb + 24);
            const float xs = xscale[b];
            const size_t boff = (size_t)b * SLM_TQ2_BLOCK_SIZE;
            const uint8_t *blk0 = rp0 + boff;
            const uint8_t *blk1 = rp1 + boff;
            const uint8_t *blk2 = rp2 + boff;
            const uint8_t *blk3 = rp3 + boff;
            int32_t d0 = slm_dot_tq2q8_inline_neon(blk0, x0, x1, x2, x3, m3, c1);
            int32_t d1 = slm_dot_tq2q8_inline_neon(blk1, x0, x1, x2, x3, m3, c1);
            int32_t d2 = slm_dot_tq2q8_inline_neon(blk2, x0, x1, x2, x3, m3, c1);
            int32_t d3 = slm_dot_tq2q8_inline_neon(blk3, x0, x1, x2, x3, m3, c1);
            sum0 += (float)d0 * slm_fp16_to_f32_fast(slm_rd_u16(blk0)) * xs;
            sum1 += (float)d1 * slm_fp16_to_f32_fast(slm_rd_u16(blk1)) * xs;
            sum2 += (float)d2 * slm_fp16_to_f32_fast(slm_rd_u16(blk2)) * xs;
            sum3 += (float)d3 * slm_fp16_to_f32_fast(slm_rd_u16(blk3)) * xs;
        }
        y[row] = sum0;
        y[row + 1] = sum1;
        y[row + 2] = sum2;
        y[row + 3] = sum3;
    }
#endif

    for (; row < row_end; row++) {
        const uint8_t *rp = w + (size_t)row * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rp + (size_t)b * SLM_TQ2_BLOCK_SIZE;
            int32_t dot = slm_dot_tq2q8(blk, xq + (size_t)b * 32u);
            sum += (float)dot * slm_fp16_to_f32_fast(slm_rd_u16(blk)) * xscale[b];
        }
        y[row] = sum;
    }
}

void slm_matmul_q4q8(const uint8_t *w, int in_dim, int out_dim,
                     const int8_t *xq, const float *xscale, float *y) {
    slm_matmul_q4q8_rows(w, in_dim, out_dim, xq, xscale, y, 0, out_dim);
}

void slm_matmul_q8q8(const uint8_t *w, int in_dim, int out_dim,
                     const int8_t *xq, const float *xscale, float *y) {
    slm_matmul_q8q8_rows(w, in_dim, out_dim, xq, xscale, y, 0, out_dim);
}

void slm_matmul_tq2q8(const uint8_t *w, int in_dim, int out_dim,
                      const int8_t *xq, const float *xscale, float *y) {
    slm_matmul_tq2q8_rows(w, in_dim, out_dim, xq, xscale, y, 0, out_dim);
}