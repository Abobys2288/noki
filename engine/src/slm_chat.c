#include "slm_internal.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#elif defined(_WIN32)
#include <windows.h>
#else
#include <time.h>
#endif

static double slm_now_seconds(void) {
#if defined(__EMSCRIPTEN__)
    return emscripten_get_now() * 0.001;
#elif defined(_WIN32)
    LARGE_INTEGER freq;
    LARGE_INTEGER now;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
#endif
}

void slm_default_params(slm_params *p) {
    if (p == NULL) {
        return;
    }
    memset(p, 0, sizeof(*p));
    p->temperature = 0.4f;
    p->top_p = 0.92f;
    p->top_k = 40;
    p->repetition_penalty = 1.15f;
    p->repetition_last_n = 64;
    p->max_new_tokens = 96;
    p->seed = 0;
    p->threads = SLM_THREADS_AUTO;
    p->print_tokens = 0;
}

void slm_chat_cancel(slm_engine *e) {
    if (e != NULL) {
        __atomic_store_n(&e->cancel_requested, 1, __ATOMIC_RELEASE);
    }
}

static int slm_cancel_requested(const slm_engine *e) {
    return __atomic_load_n(&e->cancel_requested, __ATOMIC_ACQUIRE);
}

int slm_chat_reset(slm_engine *e) {
    if (e == NULL) {
        return -1;
    }
    e->hist_len = 0;
    e->msg_count = 0;
    e->pending_user = 0;
    e->need_replay = 0;
    e->last_trimmed = 0;
    __atomic_store_n(&e->cancel_requested, 0, __ATOMIC_RELEASE);
    slm_forward_reset(e);
    e->hist[e->hist_len++] = e->bos_id;
    e->n_past = 0;
    /* BOS обязан пройти через forward: без него KV-позиция 0 пустая,
     * и первый реальный токен видит мусор вместо начала последовательности. */
    if (slm_forward_token(e, e->bos_id, 0, 0) != 0) {
        return -1;
    }
    e->n_past = 1;
    return 0;
}

int slm_chat_append_token(slm_engine *e, int token, int want_logits) {
    if (e == NULL || e->hist_len >= (int)e->max_seq_len) {
        return -1;
    }
    int pos = e->hist_len;
    if (slm_forward_token(e, token, pos, want_logits) != 0) {
        return -1;
    }
    e->hist[e->hist_len++] = token;
    e->n_past = pos + 1;
    return 0;
}

int slm_chat_replay(slm_engine *e) {
    if (e == NULL) {
        return -1;
    }
    slm_forward_reset(e);
    for (int i = 0; i < e->hist_len; i++) {
        if (slm_forward_token(e, e->hist[i], i, 0) != 0) {
            return -1;
        }
    }
    e->n_past = e->hist_len;
    e->need_replay = 0;
    return 0;
}

int slm_chat_trim(slm_engine *e, int reserve, int keep_last_message) {
    if (e == NULL) {
        return -1;
    }
    int trimmed = 0;
    if (e->hist_len + reserve <= (int)e->max_seq_len) {
        return 0;
    }
    int target = (int)e->max_seq_len - reserve - SLM_TRIM_SLACK;
    if (target < 1) {
        target = 1;
    }
    while (e->hist_len > target) {
        int min_msgs = keep_last_message ? 3 : 2;
        if (e->msg_count < min_msgs) {
            break;
        }
        int drop_end = (e->msg_count > 2) ? e->msg_start[2] : e->hist_len;
        if (drop_end <= 0 || drop_end > e->hist_len) {
            break;
        }
        int remain = e->hist_len - drop_end;
        memmove(e->hist + 1, e->hist + drop_end, (size_t)remain * sizeof(int));
        e->hist_len = 1 + remain;
        int old_count = e->msg_count;
        for (int i = 2; i < old_count; i++) {
            e->msg_start[i - 2] = e->msg_start[i] - drop_end + 1;
        }
        e->msg_count -= 2;
        e->need_replay = 1;
        e->last_trimmed = 1;
        trimmed = 1;
        if (e->msg_count == 0) {
            e->hist_len = 1;
            e->hist[0] = e->bos_id;
        }
    }
    if (e->hist_len + reserve > (int)e->max_seq_len) {
        snprintf(e->err, sizeof(e->err), "История не помещается в контекст");
        return -1;
    }
    return trimmed;
}

int slm_chat_user(slm_engine *e, const char *utf8_text) {
    if (e == NULL || utf8_text == NULL) {
        return -1;
    }
    if (e->pending_user) {
        snprintf(e->err, sizeof(e->err), "Сначала завершите генерацию ответа");
        return -1;
    }
    if (e->msg_count >= SLM_MAX_MSGS - 2) {
        if (slm_chat_trim(e, (int)e->max_seq_len, 0) < 0 ||
            e->msg_count >= SLM_MAX_MSGS - 2) {
            snprintf(e->err, sizeof(e->err), "Слишком много сообщений в истории");
            return -1;
        }
    }
    int len = (int)strlen(utf8_text);
    int n = slm_tok_encode(&e->tok, utf8_text, len, e->tok_ids, e->tok_cap,
                           e->tok_scratch, e->tok_cap);
    if (n < 0) {
        snprintf(e->err, sizeof(e->err), "Не удалось токенизировать реплику");
        return -1;
    }
    if (n == 0) {
        snprintf(e->err, sizeof(e->err), "Пустая реплика");
        return -1;
    }
    if (slm_chat_trim(e, n + 4 + e->last_max_new, 0) < 0) {
        return -1;
    }
    if (e->need_replay && slm_chat_replay(e) != 0) {
        return -1;
    }
    if (e->msg_count >= SLM_MAX_MSGS) {
        snprintf(e->err, sizeof(e->err), "Слишком много сообщений в истории");
        return -1;
    }
    int start = e->hist_len;
    if (slm_chat_append_token(e, e->user_id, 0) != 0) {
        return -1;
    }
    for (int i = 0; i < n; i++) {
        if (slm_chat_append_token(e, e->tok_ids[i], 0) != 0) {
            return -1;
        }
    }
    if (slm_chat_append_token(e, e->eos_id, 0) != 0) {
        return -1;
    }
    e->msg_start[e->msg_count++] = start;
    e->pending_user = 1;
    return 0;
}

int slm_chat_assistant(slm_engine *e, const char *utf8_text) {
    if (e == NULL || utf8_text == NULL) {
        return -1;
    }
    int len = (int)strlen(utf8_text);
    int n = slm_tok_encode(&e->tok, utf8_text, len, e->tok_ids, e->tok_cap,
                           e->tok_scratch, e->tok_cap);
    if (n < 0) {
        snprintf(e->err, sizeof(e->err), "Не удалось токенизировать реплику");
        return -1;
    }
    if (slm_chat_trim(e, n + 4 + 128, 0) < 0) {
        return -1;
    }
    if (e->need_replay && slm_chat_replay(e) != 0) {
        return -1;
    }
    if (e->msg_count >= SLM_MAX_MSGS) {
        snprintf(e->err, sizeof(e->err), "Слишком много сообщений в истории");
        return -1;
    }
    int start = e->hist_len;
    if (slm_chat_append_token(e, e->bot_id, 0) != 0) {
        return -1;
    }
    for (int i = 0; i < n; i++) {
        if (slm_chat_append_token(e, e->tok_ids[i], 0) != 0) {
            return -1;
        }
    }
    if (slm_chat_append_token(e, e->eos_id, 0) != 0) {
        return -1;
    }
    e->msg_start[e->msg_count++] = start;
    e->pending_user = 0;
    return 0;
}

int slm_chat_generate(slm_engine *e, const slm_params *params, slm_token_cb cb,
                      void *user, slm_result *result) {
    if (e == NULL || !e->pending_user) {
        return -1;
    }
    slm_params defaults;
    if (params == NULL) {
        slm_default_params(&defaults);
        params = &defaults;
    }
    slm_params cp = *params;
    if (!isfinite(cp.temperature) || cp.temperature < 0.0f) {
        cp.temperature = 0.4f;
    }
    if (!isfinite(cp.top_p) || cp.top_p <= 0.0f) {
        cp.top_p = 0.92f;
    } else if (cp.top_p > 1.0f) {
        cp.top_p = 1.0f;
    }
    if (cp.top_k < 0) {
        cp.top_k = 0;
    }
    if (!isfinite(cp.repetition_penalty) || cp.repetition_penalty <= 0.0f) {
        cp.repetition_penalty = 1.0f;
    }
    if (cp.repetition_last_n < 0) {
        cp.repetition_last_n = 0;
    } else if (cp.repetition_last_n > 128) {
        cp.repetition_last_n = 128;
    }
    params = &cp;
    if (e->msg_count >= SLM_MAX_MSGS) {
        snprintf(e->err, sizeof(e->err), "Слишком много сообщений в истории");
        return -1;
    }
    int max_new = params->max_new_tokens;
    if (max_new <= 0) {
        max_new = 96;
    }
    if (max_new > (int)e->max_seq_len - 2) {
        max_new = (int)e->max_seq_len - 2;
    }
    int trim_res = slm_chat_trim(e, max_new + 2, 1);
    if (trim_res < 0) {
        /* Если запрошенный ответ не помещается, пробуем освободить
         * хотя бы минимум места, затем урежем max_new по факту. */
        trim_res = slm_chat_trim(e, 2, 1);
        if (trim_res < 0) {
            return -1;
        }
    }
    int available = (int)e->max_seq_len - e->hist_len - 2;
    if (available < 1) {
        snprintf(e->err, sizeof(e->err), "Недостаточно места в контексте");
        return -1;
    }
    if (max_new > available) {
        max_new = available;
    }
    e->last_max_new = max_new;
    if (e->need_replay && slm_chat_replay(e) != 0) {
        return -1;
    }
    if (params->seed != 0) {
        slm_rng_seed(e, params->seed);
    }
    __atomic_store_n(&e->cancel_requested, 0, __ATOMIC_RELEASE);
    double started = slm_now_seconds();
    int bot_start = e->hist_len;
    if (slm_chat_append_token(e, e->bot_id, 1) != 0) {
        return -1;
    }


    slm_utf8_stream stream;
    slm_utf8_stream_init(&stream, cb, user);
    int generated = 0;
    int stopped_eos = 0;
    int stopped_user = 0;
    int hit_limit = 0;
    int stopped_cancel = 0;
    int need_eos = 1;

    for (int i = 0; i < max_new; i++) {
        if (slm_cancel_requested(e)) {
            if (slm_chat_append_token(e, e->eos_id, 0) != 0) {
                return -1;
            }
            stopped_cancel = 1;
            need_eos = 0;
            break;
        }
        int token = slm_sample_token(e, params, e->logits);
        if (params->print_tokens) {
            fprintf(stderr, "TOKEN %d\n", token);
        }
        if (token < 0) {
            snprintf(e->err, sizeof(e->err), "Ошибка сэмплирования");
            return -1;
        }
        if (token == e->eos_id) {
            if (slm_chat_append_token(e, e->eos_id, 0) != 0) {
                return -1;
            }
            stopped_eos = 1;
            need_eos = 0;
            break;
        }
        if (token == e->user_id) {
            if (slm_chat_append_token(e, e->eos_id, 0) != 0) {
                return -1;
            }
            stopped_user = 1;
            need_eos = 0;
            break;
        }
        int want_next = (i + 1 < max_new);
        if (slm_chat_append_token(e, token, want_next) != 0) {
            return -1;
        }
        slm_utf8_stream_feed_token(&stream, &e->tok, token);
        /* Отдаём UI уже завершённые UTF-8 последовательности сразу, а не
         * копим до 192 байт/конца генерации — иначе короткие ответы
         * появляются только post factum. */
        slm_utf8_stream_flush(&stream);
        generated++;
        if (!want_next) {
            hit_limit = 1;
            break;
        }
    }
    if (need_eos) {
        if (slm_chat_append_token(e, e->eos_id, 0) != 0) {
            return -1;
        }
    }
    slm_utf8_stream_finish(&stream);
    e->msg_start[e->msg_count++] = bot_start;
    e->pending_user = 0;

    if (result != NULL) {
        memset(result, 0, sizeof(*result));
        result->generated_tokens = generated;
        result->stopped_eos = stopped_eos;
        result->stopped_user = stopped_user;
        result->hit_limit = hit_limit;
        result->trimmed_history = e->last_trimmed;
        result->utf8_replacements = stream.replacements;
        result->context_tokens = e->hist_len;
        result->stopped_cancel = stopped_cancel;
        result->seconds = slm_now_seconds() - started;
    }
    e->last_trimmed = 0;
    __atomic_store_n(&e->cancel_requested, 0, __ATOMIC_RELEASE);
    return 0;
}

int slm_encode(slm_engine *e, const char *utf8_text, int *out_ids, int max_ids) {
    if (e == NULL || utf8_text == NULL || out_ids == NULL) {
        return -1;
    }
    int len = (int)strlen(utf8_text);
    return slm_tok_encode(&e->tok, utf8_text, len, out_ids, max_ids,
                          e->tok_scratch, e->tok_cap);
}

int slm_decode(slm_engine *e, const int *ids, int n_ids, char *out_utf8,
               int out_cap) {
    if (e == NULL) {
        return -1;
    }
    return slm_tok_decode(&e->tok, ids, n_ids, out_utf8, out_cap);
}
