#include "slm_internal.h"
#include "slm_kernels.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

typedef struct slm_matmul_job {
    const uint8_t *w;
    uint32_t dtype;
    int in_dim;
    int out_dim;
    const int8_t *xq;
    const float *xscale;
    float *y;
} slm_matmul_job;

typedef struct slm_qkv_job {
    const slm_tensor *wq;
    const slm_tensor *wk;
    const slm_tensor *wv;
    const int8_t *xq;
    const float *xscale;
    float *q;
    float *k;
    float *v;
} slm_qkv_job;

typedef struct slm_ffn_job {
    const slm_tensor *w1;
    const slm_tensor *w3;
    const int8_t *xq;
    const float *xscale;
    float *h1;
    float *h2;
} slm_ffn_job;

static inline void slm_matmul_rows_dispatch(const slm_tensor *t,
                                            const int8_t *xq,
                                            const float *xscale, float *y,
                                            int start, int end) {
    if (t->dtype == SLM_DTYPE_Q4_0) {
        slm_matmul_q4q8_rows(t->data, (int)t->ne0, (int)t->ne1, xq, xscale, y,
                             start, end);
    } else if (t->dtype == SLM_DTYPE_Q8_0) {
        slm_matmul_q8q8_rows(t->data, (int)t->ne0, (int)t->ne1, xq, xscale, y,
                             start, end);
    } else if (t->dtype == SLM_DTYPE_TQ2) {
        slm_matmul_tq2q8_rows(t->data, (int)t->ne0, (int)t->ne1, xq, xscale, y,
                              start, end);
    } else {
        for (int i = start; i < end; i++) {
            y[i] = 0.0f;
        }
    }
}

static void slm_matmul_job_fn(void *arg, int tid, int nthreads) {
    slm_matmul_job *j = (slm_matmul_job *)arg;
    int start = (int)((int64_t)j->out_dim * tid / nthreads);
    int end = (int)((int64_t)j->out_dim * (tid + 1) / nthreads);
    if (j->dtype == SLM_DTYPE_Q4_0) {
        slm_matmul_q4q8_rows(j->w, j->in_dim, j->out_dim, j->xq, j->xscale,
                             j->y, start, end);
    } else if (j->dtype == SLM_DTYPE_Q8_0) {
        slm_matmul_q8q8_rows(j->w, j->in_dim, j->out_dim, j->xq, j->xscale,
                             j->y, start, end);
    } else if (j->dtype == SLM_DTYPE_TQ2) {
        slm_matmul_tq2q8_rows(j->w, j->in_dim, j->out_dim, j->xq, j->xscale,
                              j->y, start, end);
    } else {
        for (int i = start; i < end; i++) {
            j->y[i] = 0.0f;
        }
    }
}

static void slm_qkv_job_fn(void *arg, int tid, int nthreads) {
    slm_qkv_job *j = (slm_qkv_job *)arg;
    int qs = (int)((int64_t)j->wq->ne1 * tid / nthreads);
    int qe = (int)((int64_t)j->wq->ne1 * (tid + 1) / nthreads);
    int ks = (int)((int64_t)j->wk->ne1 * tid / nthreads);
    int ke = (int)((int64_t)j->wk->ne1 * (tid + 1) / nthreads);
    int vs = (int)((int64_t)j->wv->ne1 * tid / nthreads);
    int ve = (int)((int64_t)j->wv->ne1 * (tid + 1) / nthreads);
    slm_matmul_rows_dispatch(j->wq, j->xq, j->xscale, j->q, qs, qe);
    slm_matmul_rows_dispatch(j->wk, j->xq, j->xscale, j->k, ks, ke);
    slm_matmul_rows_dispatch(j->wv, j->xq, j->xscale, j->v, vs, ve);
}

static void slm_ffn_job_fn(void *arg, int tid, int nthreads) {
    slm_ffn_job *j = (slm_ffn_job *)arg;
    int out_dim = (int)j->w1->ne1;
    int start = (int)((int64_t)out_dim * tid / nthreads);
    int end = (int)((int64_t)out_dim * (tid + 1) / nthreads);
    slm_matmul_rows_dispatch(j->w1, j->xq, j->xscale, j->h1, start, end);
    slm_matmul_rows_dispatch(j->w3, j->xq, j->xscale, j->h2, start, end);
    for (int i = start; i < end; i++) {
        float v = j->h1[i];
        float silu = v / (1.0f + expf(-v));
        j->h1[i] = silu * j->h2[i];
    }
}

static int slm_check_matmul_tensor(slm_engine *e, const slm_tensor *t) {
    int in_dim = (int)t->ne0;
    int out_dim = (int)t->ne1;
    if (in_dim <= 0 || out_dim <= 0 || in_dim > e->xq_cap ||
        (in_dim & 31) != 0) {
        snprintf(e->err, sizeof(e->err), "Некорректный matmul %ux%u", t->ne0,
                 t->ne1);
        return -1;
    }
    if (t->dtype != SLM_DTYPE_Q4_0 && t->dtype != SLM_DTYPE_Q8_0 &&
        t->dtype != SLM_DTYPE_TQ2) {
        snprintf(e->err, sizeof(e->err), "Неподдерживаемый dtype тензора");
        return -1;
    }
    return 0;
}

static int slm_matmul(slm_engine *e, const slm_tensor *t, const float *x,
                      float *y) {
    if (slm_check_matmul_tensor(e, t) != 0) {
        return -1;
    }
    int in_dim = (int)t->ne0;
    int out_dim = (int)t->ne1;
    slm_quantize_q8_act(x, in_dim, e->xq, e->xscale);
    slm_matmul_job job;
    job.w = t->data;
    job.dtype = t->dtype;
    job.in_dim = in_dim;
    job.out_dim = out_dim;
    job.xq = e->xq;
    job.xscale = e->xscale;
    job.y = y;
    slm_pool_run(&e->pool, slm_matmul_job_fn, &job);
    return 0;
}

static int slm_matmul_qkv(slm_engine *e, const slm_tensor *wq,
                          const slm_tensor *wk, const slm_tensor *wv,
                          const float *x, float *q, float *k, float *v) {
    if (slm_check_matmul_tensor(e, wq) != 0 ||
        slm_check_matmul_tensor(e, wk) != 0 ||
        slm_check_matmul_tensor(e, wv) != 0 ||
        wq->ne0 != wk->ne0 || wq->ne0 != wv->ne0) {
        return -1;
    }
    slm_quantize_q8_act(x, (int)wq->ne0, e->xq, e->xscale);
    slm_qkv_job job;
    job.wq = wq;
    job.wk = wk;
    job.wv = wv;
    job.xq = e->xq;
    job.xscale = e->xscale;
    job.q = q;
    job.k = k;
    job.v = v;
    slm_pool_run(&e->pool, slm_qkv_job_fn, &job);
    return 0;
}

static int slm_matmul_ffn_swiglu(slm_engine *e, const slm_tensor *w1,
                                 const slm_tensor *w3, const float *x,
                                 float *h1, float *h2) {
    if (slm_check_matmul_tensor(e, w1) != 0 ||
        slm_check_matmul_tensor(e, w3) != 0 ||
        w1->ne0 != w3->ne0 || w1->ne1 != w3->ne1) {
        return -1;
    }
    slm_quantize_q8_act(x, (int)w1->ne0, e->xq, e->xscale);
    slm_ffn_job job;
    job.w1 = w1;
    job.w3 = w3;
    job.xq = e->xq;
    job.xscale = e->xscale;
    job.h1 = h1;
    job.h2 = h2;
    slm_pool_run(&e->pool, slm_ffn_job_fn, &job);
    return 0;
}

static void slm_rmsnorm_vec(const float *x, const float *w, float *out, int n,
                            float eps) {
    float sum = 0.0f;
    int i = 0;
#if defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 3 < n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        acc = vmlaq_f32(acc, vx, vx);
    }
    float32x2_t s2 = vadd_f32(vget_low_f32(acc), vget_high_f32(acc));
    sum = vget_lane_f32(vpadd_f32(s2, s2), 0);
#elif defined(__wasm_simd128__)
    v128_t acc = wasm_f32x4_splat(0.0f);
    for (; i + 3 < n; i += 4) {
        v128_t vx = wasm_v128_load(x + i);
        acc = wasm_f32x4_add(acc, wasm_f32x4_mul(vx, vx));
    }
    sum = wasm_f32x4_extract_lane(acc, 0) + wasm_f32x4_extract_lane(acc, 1) +
          wasm_f32x4_extract_lane(acc, 2) + wasm_f32x4_extract_lane(acc, 3);
#endif
    for (; i < n; i++) {
        sum += x[i] * x[i];
    }
    float scale = 1.0f / sqrtf(sum / (float)n + eps);
    i = 0;
#if defined(__ARM_NEON)
    float32x4_t vscale = vdupq_n_f32(scale);
    for (; i + 3 < n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        float32x4_t vw = vld1q_f32(w + i);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(vx, vscale), vw));
    }
#elif defined(__wasm_simd128__)
    v128_t vscale = wasm_f32x4_splat(scale);
    for (; i + 3 < n; i += 4) {
        v128_t vx = wasm_v128_load(x + i);
        v128_t vw = wasm_v128_load(w + i);
        wasm_v128_store(out + i,
                        wasm_f32x4_mul(wasm_f32x4_mul(vx, vscale), vw));
    }
#endif
    for (; i < n; i++) {
        out[i] = x[i] * scale * w[i];
    }
}

static void slm_rmsnorm(const slm_engine *e, const float *x, const float *w,
                        float *out) {
    slm_rmsnorm_vec(x, w, out, (int)e->d_model, e->rms_eps);
}

static void slm_short_conv_apply(slm_engine *e, int layer, const float *w,
                                 float *xb, float *tmp) {
    const int d = (int)e->d_model;
    float *s0 = e->conv_state + (size_t)layer * 3u * (size_t)d;
    float *s1 = s0 + d;
    float *s2 = s1 + d;
    const float *w0 = w;
    const float *w1 = w + d;
    const float *w2 = w + 2 * d;
    const float *w3 = w + 3 * d;
    int i = 0;
#if defined(__ARM_NEON)
    for (; i + 3 < d; i += 4) {
        float32x4_t acc = vmulq_f32(vld1q_f32(w0 + i), vld1q_f32(s0 + i));
        acc = vmlaq_f32(acc, vld1q_f32(w1 + i), vld1q_f32(s1 + i));
        acc = vmlaq_f32(acc, vld1q_f32(w2 + i), vld1q_f32(s2 + i));
        acc = vmlaq_f32(acc, vld1q_f32(w3 + i), vld1q_f32(xb + i));
        vst1q_f32(tmp + i, acc);
    }
#elif defined(__wasm_simd128__)
    for (; i + 3 < d; i += 4) {
        v128_t acc = wasm_f32x4_mul(wasm_v128_load(w0 + i),
                                    wasm_v128_load(s0 + i));
        acc = wasm_f32x4_add(
            acc, wasm_f32x4_mul(wasm_v128_load(w1 + i), wasm_v128_load(s1 + i)));
        acc = wasm_f32x4_add(
            acc, wasm_f32x4_mul(wasm_v128_load(w2 + i), wasm_v128_load(s2 + i)));
        acc = wasm_f32x4_add(
            acc, wasm_f32x4_mul(wasm_v128_load(w3 + i), wasm_v128_load(xb + i)));
        wasm_v128_store(tmp + i, acc);
    }
#endif
    for (; i < d; i++) {
        tmp[i] = w0[i] * s0[i] + w1[i] * s1[i] + w2[i] * s2[i] + w3[i] * xb[i];
    }
    memcpy(s0, s1, (size_t)d * sizeof(float));
    memcpy(s1, s2, (size_t)d * sizeof(float));
    memcpy(s2, xb, (size_t)d * sizeof(float));
    memcpy(xb, tmp, (size_t)d * sizeof(float));
}

static void slm_rope_apply(slm_engine *e, float *vec, int n_heads, int pos) {
    const int D = (int)e->head_dim;
    const int half = D / 2;
    const float *cs = e->rope_cos + (size_t)pos * half;
    const float *sn = e->rope_sin + (size_t)pos * half;
    for (int h = 0; h < n_heads; h++) {
        float *v = vec + (size_t)h * D;
        for (int i = 0; i < half; i++) {
            float a = v[2 * i];
            float b = v[2 * i + 1];
            float c = cs[i];
            float s = sn[i];
            v[2 * i] = a * c - b * s;
            v[2 * i + 1] = a * s + b * c;
        }
    }
}

static void slm_embedding_row(const slm_engine *e, int token, float *out) {
    const int nb = (int)e->d_model / 32;
    const size_t row_bytes = (size_t)nb * SLM_Q8_BLOCK_SIZE;
    const uint8_t *row = e->tok_embd.data + (size_t)token * row_bytes;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * SLM_Q8_BLOCK_SIZE;
        float d = slm_fp16_to_f32(slm_rd_u16(blk));
        const int8_t *q = (const int8_t *)(blk + 2);
        for (int j = 0; j < 32; j++) {
            out[b * 32 + j] = (float)q[j] * d;
        }
    }
}

static inline float slm_dot_f32(const float *a, const float *b, int n) {
    float sum = 0.0f;
    int i = 0;
#if defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 3 < n; i += 4) {
        acc = vmlaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float32x2_t s2 = vadd_f32(vget_low_f32(acc), vget_high_f32(acc));
    sum = vget_lane_f32(vpadd_f32(s2, s2), 0);
#elif defined(__wasm_simd128__)
    v128_t acc = wasm_f32x4_splat(0.0f);
    for (; i + 3 < n; i += 4) {
        acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(a + i),
                                                 wasm_v128_load(b + i)));
    }
    sum = wasm_f32x4_extract_lane(acc, 0) + wasm_f32x4_extract_lane(acc, 1) +
          wasm_f32x4_extract_lane(acc, 2) + wasm_f32x4_extract_lane(acc, 3);
#endif
    for (; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

static inline void slm_axpy_f32(float *dst, const float *src, float w, int n) {
    int i = 0;
#if defined(__ARM_NEON)
    float32x4_t vw = vdupq_n_f32(w);
    for (; i + 3 < n; i += 4) {
        float32x4_t vd = vld1q_f32(dst + i);
        float32x4_t vs = vld1q_f32(src + i);
        vst1q_f32(dst + i, vmlaq_f32(vd, vs, vw));
    }
#elif defined(__wasm_simd128__)
    v128_t vw = wasm_f32x4_splat(w);
    for (; i + 3 < n; i += 4) {
        v128_t vd = wasm_v128_load(dst + i);
        v128_t vs = wasm_v128_load(src + i);
        wasm_v128_store(dst + i, wasm_f32x4_add(vd, wasm_f32x4_mul(vs, vw)));
    }
#endif
    for (; i < n; i++) {
        dst[i] += w * src[i];
    }
}

typedef struct slm_attn_job {
    slm_engine *e;
    int layer;
    int pos;
} slm_attn_job;

/* Обрабатывает диапазон голов. scores — локальный scratch вызывающего потока:
 * у каждой головы свой курсор по позициям, поэтому общий e->scores нельзя. */
static void slm_attention_heads(slm_engine *e, int layer, int pos, int h_start,
                                int h_end, float *scores) {
    const int KH = (int)e->n_kv_heads;
    const int D = (int)e->head_dim;
    const int KVD = (int)e->kv_dim;
    const int rep = (int)e->n_heads / KH;
    const size_t layer_off = (size_t)layer * e->max_seq_len * (size_t)KVD;
    float *kbase = e->kv;
    float *vbase = e->kv + (size_t)e->n_layers * e->max_seq_len * KVD;
    const float scale = 1.0f / sqrtf((float)D);

    for (int h = h_start; h < h_end; h++) {
        int kh = h / rep;
        const float *qh = e->qcur + (size_t)h * D;
        const float *kptr_base = kbase + layer_off + (size_t)kh * D;
        const float *vptr_base = vbase + layer_off + (size_t)kh * D;
        float max_score = -INFINITY;
        for (int t = 0; t <= pos; t++) {
            const float *kt = kptr_base + (size_t)t * KVD;
            float sc = slm_dot_f32(qh, kt, D) * scale;
            scores[t] = sc;
            if (sc > max_score) {
                max_score = sc;
            }
        }
        float sum = 0.0f;
        for (int t = 0; t <= pos; t++) {
            float ex = expf(scores[t] - max_score);
            scores[t] = ex;
            sum += ex;
        }
        float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        float *out = e->att_out + (size_t)h * D;
        for (int t = 0; t <= pos; t++) {
            float w = scores[t] * inv;
            const float *vt = vptr_base + (size_t)t * KVD;
            slm_axpy_f32(out, vt, w, D);
        }
    }
}

static void slm_attention_job_fn(void *arg, int tid, int nthreads) {
    slm_attn_job *j = (slm_attn_job *)arg;
    const int H = (int)j->e->n_heads;
    const int hs = (int)((int64_t)H * tid / nthreads);
    const int he = (int)((int64_t)H * (tid + 1) / nthreads);
    float scores[SLM_HARD_MAX_SEQ];
    slm_attention_heads(j->e, j->layer, j->pos, hs, he, scores);
}

static int slm_attention_layer(slm_engine *e, int layer, int pos) {
    const int H = (int)e->n_heads;
    const int KVD = (int)e->kv_dim;
    const size_t layer_off = (size_t)layer * e->max_seq_len * (size_t)KVD;
    float *kbase = e->kv;
    float *vbase = e->kv + (size_t)e->n_layers * e->max_seq_len * KVD;
    const size_t pos_off = (size_t)pos * (size_t)KVD;
    memcpy(kbase + layer_off + pos_off, e->kcur, (size_t)KVD * sizeof(float));
    memcpy(vbase + layer_off + pos_off, e->vcur, (size_t)KVD * sizeof(float));
    memset(e->att_out, 0, (size_t)e->d_model * sizeof(float));

    /* На коротком контексте синхронизация дороже самой работы, поэтому
     * параллелим головы только когда позиций уже достаточно много. */
    if (e->threads > 1 && pos >= 160 && H > 1) {
        slm_attn_job job;
        job.e = e;
        job.layer = layer;
        job.pos = pos;
        slm_pool_run(&e->pool, slm_attention_job_fn, &job);
    } else {
        float scores[SLM_HARD_MAX_SEQ];
        slm_attention_heads(e, layer, pos, 0, H, scores);
    }
    return 0;
}

void slm_forward_reset(slm_engine *e) {
    e->n_past = 0;
    if (e->conv_state != NULL && e->conv_floats > 0) {
        memset(e->conv_state, 0, e->conv_floats * sizeof(float));
    }
}

int slm_forward_token(slm_engine *e, int token, int pos, int want_logits) {
    if (e == NULL || token < 0 || (uint32_t)token >= e->vocab_size) {
        return -1;
    }
    if (pos < 0 || (uint32_t)pos >= e->max_seq_len) {
        snprintf(e->err, sizeof(e->err), "Позиция %d вне контекста", pos);
        return -1;
    }
    if (pos == 0 && e->conv_state != NULL && e->conv_floats > 0) {
        memset(e->conv_state, 0, e->conv_floats * sizeof(float));
    }
    slm_embedding_row(e, token, e->x);
    const int H = (int)e->n_heads;
    const int KH = (int)e->n_kv_heads;

    for (uint32_t l = 0; l < e->n_layers; l++) {
        slm_layer *L = &e->layers[l];
        slm_rmsnorm(e, e->x, (const float *)L->attn_norm.data, e->xb);
        if (e->flags & SLM_FLAG_SHORT_CONV) {
            slm_short_conv_apply(e, (int)l, (const float *)L->attn_conv.data,
                                 e->xb, e->res);
        }
        if (slm_matmul_qkv(e, &L->wq, &L->wk, &L->wv, e->xb, e->qcur, e->kcur,
                           e->vcur) != 0) {
            return -1;
        }
        if (e->flags & SLM_FLAG_V_RESID) {
            if (l == 0) {
                memcpy(e->v0, e->vcur, (size_t)e->kv_dim * sizeof(float));
            } else {
                float raw = *(const float *)L->v_resid_lambda.data;
                float lam = 1.0f / (1.0f + expf(-raw));
                float keep = 1.0f - lam;
                for (uint32_t i = 0; i < e->kv_dim; i++) {
                    e->vcur[i] = keep * e->vcur[i] + lam * e->v0[i];
                }
            }
        }
        if (e->flags & SLM_FLAG_QK_NORM) {
            const int D = (int)e->head_dim;
            const float *qw = (const float *)L->q_norm.data;
            const float *kw = (const float *)L->k_norm.data;
            for (int h = 0; h < H; h++) {
                float *qh = e->qcur + (size_t)h * D;
                slm_rmsnorm_vec(qh, qw, qh, D, e->rms_eps);
            }
            for (int kh = 0; kh < KH; kh++) {
                float *khh = e->kcur + (size_t)kh * D;
                slm_rmsnorm_vec(khh, kw, khh, D, e->rms_eps);
            }
        }
        slm_rope_apply(e, e->qcur, H, pos);
        slm_rope_apply(e, e->kcur, KH, pos);
        if (slm_attention_layer(e, (int)l, pos) != 0) {
            return -1;
        }
        if (e->flags & SLM_FLAG_SUB_LN) {
            slm_rmsnorm_vec(e->att_out, (const float *)L->attn_sub_norm.data,
                            e->att_out, (int)e->d_model, e->rms_eps);
        }
        if (slm_matmul(e, &L->wo, e->att_out, e->res) != 0) {
            return -1;
        }
        for (uint32_t i = 0; i < e->d_model; i++) {
            e->x[i] += e->res[i];
        }

        slm_rmsnorm(e, e->x, (const float *)L->ffn_norm.data, e->xb);
        if (slm_matmul_ffn_swiglu(e, &L->w1, &L->w3, e->xb, e->h1, e->h2) !=
            0) {
            return -1;
        }
        if (e->flags & SLM_FLAG_SUB_LN) {
            slm_rmsnorm_vec(e->h1, (const float *)L->ffn_sub_norm.data,
                            e->h1, (int)e->ffn_hidden, e->rms_eps);
        }
        if (slm_matmul(e, &L->w2, e->h1, e->res) != 0) {
            return -1;
        }
        for (uint32_t i = 0; i < e->d_model; i++) {
            e->x[i] += e->res[i];
        }
    }

    if (want_logits) {
        slm_rmsnorm(e, e->x, (const float *)e->final_norm.data, e->xb);
        if (slm_matmul(e, &e->tok_embd, e->xb, e->logits) != 0) {
            return -1;
        }
    }
    e->n_past = pos + 1;
    return 0;
}

int slm_forward_ids(slm_engine *e, const int *ids, int n_ids, float *logits_out) {
    if (e == NULL || ids == NULL || n_ids <= 0 ||
        (uint32_t)n_ids > e->max_seq_len) {
        return -1;
    }
    slm_forward_reset(e);
    for (int i = 0; i < n_ids; i++) {
        if (slm_forward_token(e, ids[i], i, i == n_ids - 1) != 0) {
            return -1;
        }
    }
    if (logits_out != NULL) {
        memcpy(logits_out, e->logits, (size_t)e->vocab_size * sizeof(float));
    }
    return 0;
}

int slm_debug_logits(slm_engine *e, const int *ids, int n_ids, float *logits) {
    return slm_forward_ids(e, ids, n_ids, logits);
}

int slm_chat_history_tokens(const slm_engine *e) {
    return e != NULL ? e->hist_len : 0;
}