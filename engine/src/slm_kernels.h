#ifndef SLM_KERNELS_H
#define SLM_KERNELS_H

#include <stdint.h>

float slm_fp16_to_f32(uint16_t h);

void slm_quantize_q8_act(const float *x, int n, int8_t *q, float *scales);

int32_t slm_dot_q4q8_scalar(const uint8_t *block, const int8_t *xq);
int32_t slm_dot_q8q8_scalar(const uint8_t *block, const int8_t *xq);
int32_t slm_dot_tq2q8_scalar(const uint8_t *block, const int8_t *xq);

#ifdef __ARM_NEON
int32_t slm_dot_q4q8_neon(const uint8_t *block, const int8_t *xq);
int32_t slm_dot_q8q8_neon(const uint8_t *block, const int8_t *xq);
int32_t slm_dot_tq2q8_neon(const uint8_t *block, const int8_t *xq);
#endif

void slm_matmul_q4q8_rows(const uint8_t *w, int in_dim, int out_dim,
                          const int8_t *xq, const float *xscale, float *y,
                          int row_begin, int row_end);
void slm_matmul_q8q8_rows(const uint8_t *w, int in_dim, int out_dim,
                          const int8_t *xq, const float *xscale, float *y,
                          int row_begin, int row_end);
void slm_matmul_tq2q8_rows(const uint8_t *w, int in_dim, int out_dim,
                           const int8_t *xq, const float *xscale, float *y,
                           int row_begin, int row_end);

void slm_matmul_q4q8(const uint8_t *w, int in_dim, int out_dim,
                     const int8_t *xq, const float *xscale, float *y);
void slm_matmul_q8q8(const uint8_t *w, int in_dim, int out_dim,
                     const int8_t *xq, const float *xscale, float *y);
void slm_matmul_tq2q8(const uint8_t *w, int in_dim, int out_dim,
                      const int8_t *xq, const float *xscale, float *y);

#endif