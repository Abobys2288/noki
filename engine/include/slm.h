#ifndef SLM_H
#define SLM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct slm_engine slm_engine;

/* Callback получает ТОЛЬКО завершённые валидные UTF-8 последовательности. */
typedef void (*slm_token_cb)(void *user, const char *utf8, int len);

/* Значение threads: 0 = автоматически по числу доступных ядер. */
#define SLM_THREADS_AUTO 0
/* Верхняя граница числа потоков matmul. */
#define SLM_MAX_THREADS 64

typedef struct slm_params {
    float temperature;        /* 0 = greedy */
    float top_p;              /* 1.0 = выключено */
    int top_k;                /* 0 = выключено */
    float repetition_penalty; /* 1.0 = выключено */
    int repetition_last_n;    /* окно истории, обычно 64 */
    int max_new_tokens;
    uint64_t seed;            /* 0 = случайный seed */
    int threads;              /* 0 = авто, иначе 1..SLM_MAX_THREADS */
    int print_tokens;         /* debug: печатать token_ids в stderr */
} slm_params;

typedef struct slm_result {
    int generated_tokens;
    int stopped_eos;
    int stopped_user;
    int hit_limit;
    int trimmed_history;
    int utf8_replacements;
    int context_tokens;
    int stopped_cancel;
    double seconds;
} slm_result;

typedef struct slm_model_info {
    uint32_t vocab_size;
    uint32_t d_model;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t ffn_hidden;
    uint32_t max_seq_len;
    uint64_t n_params;
    int threads;
} slm_model_info;

void slm_default_params(slm_params *p);

/* threads: 0 = авто по числу ядер (см. SLM_THREADS_AUTO). */
int slm_load(const char *path, int threads, slm_engine **out, char *errbuf,
             size_t errlen);
void slm_free(slm_engine *e);

const char *slm_error(const slm_engine *e);
int slm_model_info_get(const slm_engine *e, slm_model_info *info);

int slm_chat_reset(slm_engine *e);
int slm_chat_user(slm_engine *e, const char *utf8_text);
/* Добавить готовую реплику ассистента в историю (для API-сервера). */
int slm_chat_assistant(slm_engine *e, const char *utf8_text);
int slm_chat_generate(slm_engine *e, const slm_params *params, slm_token_cb cb,
                      void *user, slm_result *result);
void slm_chat_cancel(slm_engine *e);

/* Утилиты для тестов и JNI. */
int slm_encode(slm_engine *e, const char *utf8_text, int *out_ids, int max_ids);
int slm_decode(slm_engine *e, const int *ids, int n_ids, char *out_utf8,
               int out_cap);
int slm_debug_logits(slm_engine *e, const int *ids, int n_ids, float *logits);
int slm_chat_history_tokens(const slm_engine *e);

#ifdef __cplusplus
}
#endif

#endif
