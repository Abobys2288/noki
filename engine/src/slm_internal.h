#ifndef SLM_INTERNAL_H
#define SLM_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "slm_arena.h"
#include "slm_pool.h"
#include "slm_tokenizer.h"
#include "../include/slm.h"
#include "../include/slm_format.h"

#define SLM_MAX_LAYERS 64
#define SLM_MAX_MSGS 256
#define SLM_HARD_MAX_SEQ 1024
#define SLM_TRIM_SLACK 64

typedef struct slm_tensor {
    const uint8_t *data;
    uint32_t dtype;
    uint32_t ne0;
    uint32_t ne1;
} slm_tensor;

typedef struct slm_layer {
    slm_tensor attn_norm;
    slm_tensor attn_conv;
    slm_tensor q_norm;
    slm_tensor k_norm;
    slm_tensor attn_sub_norm;
    slm_tensor v_resid_lambda;
    slm_tensor wq;
    slm_tensor wk;
    slm_tensor wv;
    slm_tensor wo;
    slm_tensor ffn_norm;
    slm_tensor ffn_sub_norm;
    slm_tensor w1;
    slm_tensor w3;
    slm_tensor w2;
} slm_layer;

typedef struct slm_cand {
    float logit;
    int id;
} slm_cand;

#ifdef _WIN32
typedef struct slm_map {
    void *file;
    void *mapping;
    const uint8_t *data;
    size_t size;
} slm_map;
#else
typedef struct slm_map {
    int fd;
    const uint8_t *data;
    size_t size;
} slm_map;
#endif

struct slm_engine {
    char err[256];

    slm_map map;
    uint32_t flags;
    uint32_t vocab_size;
    uint32_t d_model;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t ffn_hidden;
    uint32_t max_seq_len;
    uint32_t kv_dim;
    float rope_theta;
    float rms_eps;
    int bos_id;
    int eos_id;
    int user_id;
    int bot_id;
    uint64_t n_params;

    slm_tokenizer tok;
    slm_tensor tok_embd;
    slm_tensor final_norm;
    slm_layer layers[SLM_MAX_LAYERS];

    slm_arena arena;
    float *kv; /* 2 * n_layers * max_seq * kv_dim */
    size_t kv_floats;
    float *conv_state; /* n_layers * 3 * d_model (если SLM_FLAG_SHORT_CONV) */
    size_t conv_floats;

    float *x;
    float *xb;
    float *res;
    float *qcur;
    float *kcur;
    float *vcur;
    float *v0;
    float *att_out;
    float *h1;
    float *h2;
    float *logits;
    float *scores;
    int8_t *xq;
    float *xscale;
    int xq_cap;

    float *rope_cos;
    float *rope_sin;

    int *tok_ids;
    int *tok_scratch;
    int tok_cap;

    int *hist;
    int hist_len;
    int msg_start[SLM_MAX_MSGS];
    int msg_count;
    int n_past;
    int need_replay;
    int pending_user;
    int last_trimmed;
    int last_max_new;
    volatile int cancel_requested;

    slm_cand *cands;
    uint8_t *seen;

    slm_pool pool;
    int threads;
    uint64_t rng;
};

/* loader.c */
int slm_map_file(const char *path, slm_map *map, char *err, size_t errlen);
void slm_unmap_file(slm_map *map);
void slm_set_error(char *buf, size_t len, const char *fmt, ...);
#if defined(__EMSCRIPTEN__)
int slm_load_memory(const uint8_t *base, size_t size, int threads,
                    slm_engine **out, char *errbuf, size_t errlen);
#endif

/* forward.c */
void slm_forward_reset(slm_engine *e);
int slm_forward_token(slm_engine *e, int token, int pos, int want_logits);
int slm_forward_ids(slm_engine *e, const int *ids, int n_ids, float *logits_out);

/* sampler.c */
void slm_rng_seed(slm_engine *e, uint64_t seed);
uint64_t slm_rng_next(slm_engine *e);
int slm_sample_token(slm_engine *e, const slm_params *p, const float *logits);

/* chat.c */
int slm_chat_replay(slm_engine *e);
int slm_chat_trim(slm_engine *e, int reserve, int keep_last_message);
int slm_chat_append_token(slm_engine *e, int token, int want_logits);

#endif