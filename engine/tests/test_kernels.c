#include "slm_kernels.h"
#include "../include/slm_format.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int failures = 0;

static void check(int cond, const char *what) {
    if (!cond) {
        printf("FAIL: %s\n", what);
        failures++;
    } else {
        printf("ok: %s\n", what);
    }
}

static void write_fp16(uint8_t *p, float value) {
    uint16_t h;
    if (value == 1.0f) {
        h = 0x3C00;
    } else if (value == -1.0f) {
        h = 0xBC00;
    } else if (value == 2.0f) {
        h = 0x4000;
    } else if (value == 0.5f) {
        h = 0x3800;
    } else {
        h = 0;
    }
    memcpy(p, &h, 2);
}

int main(void) {
    check(fabsf(slm_fp16_to_f32(0x3C00) - 1.0f) < 1e-7f, "fp16 1.0");
    check(fabsf(slm_fp16_to_f32(0xBC00) + 1.0f) < 1e-7f, "fp16 -1.0");
    check(fabsf(slm_fp16_to_f32(0x4000) - 2.0f) < 1e-7f, "fp16 2.0");
    check(fabsf(slm_fp16_to_f32(0x0000) - 0.0f) < 1e-7f, "fp16 0.0");

    uint8_t q4[SLM_Q4_BLOCK_SIZE];
    write_fp16(q4, 1.0f);
    for (int i = 0; i < 16; i++) {
        /* low nibble -> вес 1, high nibble -> вес 2 */
        q4[2 + i] = (uint8_t)(0xA9u);
    }
    int8_t xq[32];
    for (int i = 0; i < 16; i++) {
        xq[i] = 3;
        xq[16 + i] = 5;
    }
    int32_t expect = 16 * 1 * 3 + 16 * 2 * 5;
    int32_t scalar = slm_dot_q4q8_scalar(q4, xq);
    check(scalar == expect, "Q4_0 low/high nibble layout, scalar");
#ifdef __ARM_NEON
    int32_t neon = slm_dot_q4q8_neon(q4, xq);
    check(neon == expect, "Q4_0 low/high nibble layout, NEON");
#endif

    uint8_t q8[SLM_Q8_BLOCK_SIZE];
    write_fp16(q8, 1.0f);
    for (int i = 0; i < 16; i++) {
        q8[2 + i] = 1;
        q8[18 + i] = 2;
    }
    scalar = slm_dot_q8q8_scalar(q8, xq);
    check(scalar == expect, "Q8_0 dot layout, scalar");
#ifdef __ARM_NEON
    neon = slm_dot_q8q8_neon(q8, xq);
    check(neon == expect, "Q8_0 dot layout, NEON");
#endif

    float act[32];
    int8_t quant[32];
    float scales[1];
    for (int i = 0; i < 32; i++) {
        act[i] = (float)(i - 16) * 0.5f;
    }
    slm_quantize_q8_act(act, 32, quant, scales);
    check(scales[0] > 0.0f && quant[0] == -127 && quant[31] > 0,
          "Q8 activation quantization range");

    uint8_t weights[2 * SLM_Q4_BLOCK_SIZE];
    memset(weights, 0, sizeof(weights));
    for (int r = 0; r < 2; r++) {
        write_fp16(weights + r * SLM_Q4_BLOCK_SIZE, 0.5f);
        for (int i = 0; i < 16; i++) {
            /* строка 0: низ=1 верх=1; строка 1: низ=-1 верх=2 */
            uint8_t low = (uint8_t)((r == 0 ? 1 : -1) + 8);
            uint8_t high = (uint8_t)((r == 0 ? 1 : 2) + 8);
            weights[r * SLM_Q4_BLOCK_SIZE + 2 + i] =
                (uint8_t)(low | (high << 4));
        }
    }
    float y[2];
    slm_matmul_q4q8_rows(weights, 32, 2, quant, scales, y, 0, 2);
    int32_t d0 = slm_dot_q4q8_scalar(weights, quant);
    int32_t d1 = slm_dot_q4q8_scalar(weights + SLM_Q4_BLOCK_SIZE, quant);
    float e0 = (float)d0 * 0.5f * scales[0];
    float e1 = (float)d1 * 0.5f * scales[0];
    check(fabsf(y[0] - e0) < 1e-4f && fabsf(y[1] - e1) < 1e-4f,
          "Q4_0 matmul rows");

    if (failures == 0) {
        printf("ALL KERNEL TESTS PASSED\n");
        return 0;
    }
    printf("%d FAILURES\n", failures);
    return 1;
}
