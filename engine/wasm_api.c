/*
 * Тонкая C-обёртка для браузера: пошаговая генерация без stdin/stdout.
 *
 * Сборка: engine/build_wasm.ps1 (Emscripten, однопоточно, SIMD128).
 * Модель приходит указателем на буфер в wasm-heap и остаётся собственностью JS.
 *
 * Протокол для worker.js:
 *   noki_init(ptr, len, tok_json) -> 0
 *   noki_push_user("привет") -> 0
 *   chunk = noki_next_token(temp, top_p, rep)
 *       chunk == "<|eos|>"  — конец реплики
 *       chunk == "<|bot|>"  — модель сама начала ход пользователя
 *       chunk == "<|error|>" — смотреть noki_last_error()
 *       chunk == ""         — промежуточный токен без завершённых UTF-8 байт
 */

#include <emscripten/emscripten.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "slm_internal.h"

#define NOKI_WASM_OUT_CAP 2048
#define NOKI_WASM_DEFAULT_MAX_NEW 80

static slm_engine *g_engine = NULL;
static int g_max_new = NOKI_WASM_DEFAULT_MAX_NEW;
static int g_effective_max = NOKI_WASM_DEFAULT_MAX_NEW;
static int g_gen_active = 0;
static int g_gen_done = 0;
static int g_sentinel = 0; /* 1=eos, 2=bot, 3=error */
static int g_generated = 0;
static int g_hit_limit = 0;
static int g_trimmed = 0;
static int g_last_token = -1;
static uint64_t g_seed = 0;
static int g_bot_start = 0;
static double g_start_ms = 0.0;
static double g_last_ms = 0.0;
static slm_utf8_stream g_stream;
static char g_out[NOKI_WASM_OUT_CAP];
static int g_out_len = 0;
static char g_err[512];

static void noki_clear_state(void) {
    g_gen_active = 0;
    g_gen_done = 0;
    g_sentinel = 0;
    g_generated = 0;
    g_hit_limit = 0;
    g_last_token = -1;
    g_out_len = 0;
    g_out[0] = '\0';
    g_err[0] = '\0';
    memset(&g_stream, 0, sizeof(g_stream));
}

static void noki_stream_cb(void *user, const char *utf8, int len) {
    (void)user;
    if (len <= 0 || utf8 == NULL) {
        return;
    }
    if (g_out_len + len >= (int)sizeof(g_out)) {
        len = (int)sizeof(g_out) - g_out_len - 1;
    }
    if (len > 0) {
        memcpy(g_out + g_out_len, utf8, (size_t)len);
        g_out_len += len;
        g_out[g_out_len] = '\0';
    }
}

static void noki_set_err(const char *msg) {
    const char *src = msg;
    if (src == NULL && g_engine != NULL) {
        src = slm_error(g_engine);
    }
    if (src == NULL || src[0] == '\0') {
        src = "Неизвестная ошибка WASM-движка";
    }
    snprintf(g_err, sizeof(g_err), "%s", src);
}

static const char *noki_take_pending(void) {
    if (g_out_len > 0) {
        g_out_len = 0;
        return g_out;
    }
    if (g_sentinel != 0) {
        int s = g_sentinel;
        g_sentinel = 0;
        if (s == 1) {
            return "<|eos|>";
        }
        if (s == 2) {
            return "<|bot|>";
        }
        return "<|error|>";
    }
    return "";
}

static void noki_finish_turn(int sentinel) {
    slm_engine *e = g_engine;
    if (e == NULL) {
        g_sentinel = 3;
        g_gen_active = 0;
        g_gen_done = 1;
        return;
    }
    if (slm_chat_append_token(e, e->eos_id, 0) != 0) {
        noki_set_err(slm_error(e));
        g_sentinel = 3;
    } else {
        slm_utf8_stream_finish(&g_stream);
        if (e->msg_count < SLM_MAX_MSGS) {
            e->msg_start[e->msg_count++] = g_bot_start;
        }
        e->pending_user = 0;
        e->last_trimmed = 0;
        __atomic_store_n(&e->cancel_requested, 0, __ATOMIC_RELEASE);
        g_sentinel = sentinel;
    }
    g_last_ms = emscripten_get_now() - g_start_ms;
    g_gen_active = 0;
    g_gen_done = 1;
}

static void noki_fail_turn(const char *msg) {
    noki_set_err(msg);
    if (g_engine != NULL && g_engine->pending_user) {
        /* Пытаемся оставить историю валидной: закрываем ход EOS. */
        if (g_engine->hist_len < (int)g_engine->max_seq_len) {
            if (slm_chat_append_token(g_engine, g_engine->eos_id, 0) == 0) {
                if (g_engine->msg_count < SLM_MAX_MSGS) {
                    g_engine->msg_start[g_engine->msg_count++] = g_bot_start;
                }
                g_engine->pending_user = 0;
            } else {
                slm_chat_reset(g_engine);
            }
        } else {
            slm_chat_reset(g_engine);
        }
    }
    g_gen_active = 0;
    g_gen_done = 1;
    g_last_ms = emscripten_get_now() - g_start_ms;
    g_sentinel = 3;
}

static int noki_start_generation(float temp, float top_p, float rep) {
    slm_engine *e = g_engine;
    if (e == NULL) {
        noki_set_err("Модель ещё не загружена");
        g_sentinel = 3;
        g_gen_done = 1;
        return -1;
    }
    if (!e->pending_user) {
        noki_set_err("Нет реплики пользователя: сначала noki_push_user()");
        g_sentinel = 3;
        g_gen_done = 1;
        return -1;
    }
    int max_new = g_max_new;
    if (max_new < 1) {
        max_new = NOKI_WASM_DEFAULT_MAX_NEW;
    }
    if (max_new > (int)e->max_seq_len - 2) {
        max_new = (int)e->max_seq_len - 2;
    }
    int trim = slm_chat_trim(e, max_new + 2, 1);
    if (trim < 0) {
        trim = slm_chat_trim(e, 2, 1);
        if (trim < 0) {
            noki_fail_turn(slm_error(e));
            return -1;
        }
    }
    int available = (int)e->max_seq_len - e->hist_len - 2;
    if (available < 1) {
        noki_fail_turn("Недостаточно места в контексте 512");
        return -1;
    }
    if (max_new > available) {
        max_new = available;
    }
    g_effective_max = max_new;
    g_trimmed = e->last_trimmed ? 1 : 0;
    e->last_max_new = max_new;
    if (e->need_replay && slm_chat_replay(e) != 0) {
        noki_fail_turn(slm_error(e));
        return -1;
    }
    slm_rng_seed(e, g_seed);
    __atomic_store_n(&e->cancel_requested, 0, __ATOMIC_RELEASE);
    g_bot_start = e->hist_len;
    if (slm_chat_append_token(e, e->bot_id, 1) != 0) {
        noki_fail_turn(slm_error(e));
        return -1;
    }

    g_out_len = 0;
    g_out[0] = '\0';
    g_err[0] = '\0';
    g_generated = 0;
    g_hit_limit = 0;
    g_last_token = -1;
    g_sentinel = 0;
    g_gen_done = 0;
    g_gen_active = 1;
    g_start_ms = emscripten_get_now();
    g_last_ms = 0.0;
    slm_utf8_stream_init(&g_stream, noki_stream_cb, NULL);

    slm_params p;
    memset(&p, 0, sizeof(p));
    p.temperature = temp;
    p.top_p = top_p;
    p.top_k = 40;
    p.repetition_penalty = rep;
    p.repetition_last_n = 64;
    p.max_new_tokens = max_new;
    p.seed = g_seed;
    p.threads = 1;
    /* Параметры сэмплера передаются в каждый следующий шаг. */
    (void)p;
    return 0;
}

EMSCRIPTEN_KEEPALIVE
int noki_init(const uint8_t *model_buf, size_t model_len, const char *tok_json) {
    if (model_buf == NULL || model_len == 0) {
        noki_set_err("Пустой буфер модели");
        return -1;
    }
    /* Токенизатор уже встроен в .bin (blob TKN1), tok_json нужен для
     * совместимости API и проверки, что JS передал окружение. */
    if (tok_json == NULL) {
        noki_set_err("Не передан tok_json");
        return -2;
    }
    if (g_engine != NULL) {
        slm_free(g_engine);
        g_engine = NULL;
    }
    noki_clear_state();
    char err[512];
    err[0] = '\0';
    if (slm_load_memory(model_buf, model_len, 1, &g_engine, err,
                        sizeof(err)) != 0) {
        noki_set_err(err);
        g_engine = NULL;
        return -3;
    }
    g_max_new = NOKI_WASM_DEFAULT_MAX_NEW;
    g_effective_max = g_max_new;
    slm_chat_reset(g_engine);
    return 0;
}

EMSCRIPTEN_KEEPALIVE
void noki_free(void) {
    if (g_engine != NULL) {
        slm_free(g_engine);
        g_engine = NULL;
    }
    noki_clear_state();
}

EMSCRIPTEN_KEEPALIVE
int noki_reset(void) {
    if (g_engine == NULL) {
        return -1;
    }
    int rc = slm_chat_reset(g_engine);
    g_gen_active = 0;
    g_gen_done = 0;
    g_sentinel = 0;
    g_generated = 0;
    g_out_len = 0;
    g_out[0] = '\0';
    g_err[0] = '\0';
    g_last_ms = 0.0;
    return rc;
}

EMSCRIPTEN_KEEPALIVE
int noki_push_user(const char *text) {
    if (g_engine == NULL) {
        noki_set_err("Модель ещё не загружена");
        return -1;
    }
    if (text == NULL || text[0] == '\0') {
        noki_set_err("Пустая реплика пользователя");
        return -1;
    }
    if (g_gen_active) {
        noki_set_err("Дождись конца текущей генерации");
        return -1;
    }
    if (slm_chat_user(g_engine, text) != 0) {
        noki_set_err(slm_error(g_engine));
        return -1;
    }
    g_gen_active = 0;
    g_gen_done = 0;
    g_sentinel = 0;
    g_generated = 0;
    g_out_len = 0;
    g_out[0] = '\0';
    g_err[0] = '\0';
    return 0;
}

EMSCRIPTEN_KEEPALIVE
const char *noki_next_token(float temp, float top_p, float rep_penalty) {
    if (g_out_len > 0 || g_sentinel != 0) {
        return noki_take_pending();
    }
    if (g_gen_done && !g_gen_active) {
        return "";
    }
    if (g_engine == NULL) {
        noki_set_err("Модель ещё не загружена");
        g_sentinel = 3;
        g_gen_done = 1;
        return noki_take_pending();
    }

    if (!g_gen_active) {
        if (!isfinite(temp) || temp < 0.0f) {
            temp = 0.0f;
        }
        if (!isfinite(top_p) || top_p <= 0.0f) {
            top_p = 0.85f;
        } else if (top_p > 1.0f) {
            top_p = 1.0f;
        }
        if (!isfinite(rep_penalty) || rep_penalty <= 0.0f) {
            rep_penalty = 1.0f;
        }
        if (noki_start_generation(temp, top_p, rep_penalty) != 0) {
            return noki_take_pending();
        }
        if (g_out_len > 0 || g_sentinel != 0) {
            return noki_take_pending();
        }
    }

    slm_engine *e = g_engine;
    if (!e->pending_user) {
        noki_fail_turn("Внутреннее состояние: нет pending_user");
        return noki_take_pending();
    }

    if (g_generated >= g_effective_max) {
        g_hit_limit = 1;
        noki_finish_turn(1);
        return noki_take_pending();
    }

    slm_params p;
    memset(&p, 0, sizeof(p));
    p.temperature = temp;
    p.top_p = top_p;
    p.top_k = 40;
    p.repetition_penalty = rep_penalty;
    p.repetition_last_n = 64;
    p.max_new_tokens = g_effective_max;
    p.seed = g_seed;
    p.threads = 1;

    int token = slm_sample_token(e, &p, e->logits);
    if (token < 0) {
        noki_fail_turn("Ошибка сэмплирования");
        return noki_take_pending();
    }
    g_last_token = token;

    if (token == e->eos_id) {
        noki_finish_turn(1);
        return noki_take_pending();
    }
    if (token == e->user_id) {
        noki_finish_turn(2);
        return noki_take_pending();
    }

    int want_next = (g_generated + 1 < g_effective_max);
    if (slm_chat_append_token(e, token, want_next) != 0) {
        noki_fail_turn(slm_error(e));
        return noki_take_pending();
    }
    slm_utf8_stream_feed_token(&g_stream, &e->tok, token);
    slm_utf8_stream_flush(&g_stream);
    g_generated++;

    if (!want_next) {
        g_hit_limit = 1;
        noki_finish_turn(1);
    }

    return noki_take_pending();
}

EMSCRIPTEN_KEEPALIVE
void noki_abort(void) {
    if (g_engine == NULL || !g_gen_active) {
        return;
    }
    noki_finish_turn(0);
    g_sentinel = 0;
    g_out_len = 0;
    g_out[0] = '\0';
}

EMSCRIPTEN_KEEPALIVE
int noki_get_ctx_used(void) {
    return g_engine != NULL ? g_engine->hist_len : 0;
}

EMSCRIPTEN_KEEPALIVE
int noki_ctx_max(void) {
    return g_engine != NULL ? (int)g_engine->max_seq_len : 0;
}

EMSCRIPTEN_KEEPALIVE
int noki_tokens_generated(void) {
    return g_generated;
}

EMSCRIPTEN_KEEPALIVE
int noki_last_token(void) {
    return g_last_token;
}

EMSCRIPTEN_KEEPALIVE
double noki_last_ms(void) {
    return g_last_ms;
}

EMSCRIPTEN_KEEPALIVE
int noki_last_trimmed(void) {
    return g_trimmed;
}

EMSCRIPTEN_KEEPALIVE
int noki_is_generating(void) {
    return g_gen_active;
}

EMSCRIPTEN_KEEPALIVE
void noki_set_max_new(int value) {
    if (value < 1) {
        value = 1;
    }
    if (value > 256) {
        value = 256;
    }
    g_max_new = value;
}

EMSCRIPTEN_KEEPALIVE
void noki_set_seed(unsigned long long seed) {
    g_seed = (uint64_t)seed;
}

EMSCRIPTEN_KEEPALIVE
const char *noki_last_error(void) {
    if (g_err[0] == '\0' && g_engine != NULL) {
        const char *e = slm_error(g_engine);
        if (e != NULL && e[0] != '\0') {
            return e;
        }
    }
    return g_err[0] ? g_err : "";
}

EMSCRIPTEN_KEEPALIVE
const char *noki_info_json(void) {
    static char buf[768];
    if (g_engine == NULL) {
        return "{}";
    }
    slm_model_info info;
    if (slm_model_info_get(g_engine, &info) != 0) {
        return "{}";
    }
    snprintf(
        buf, sizeof(buf),
        "{\"vocab_size\":%u,\"d_model\":%u,\"n_layers\":%u,\"n_heads\":%u,"
        "\"n_kv_heads\":%u,\"head_dim\":%u,\"ffn_hidden\":%u,"
        "\"max_seq_len\":%u,\"n_params\":%llu,\"threads\":%d,"
        "\"simd\":%d,\"wasm\":true}",
        info.vocab_size, info.d_model, info.n_layers, info.n_heads,
        info.n_kv_heads, info.head_dim, info.ffn_hidden, info.max_seq_len,
        (unsigned long long)info.n_params, info.threads,
#if defined(__wasm_simd128__)
        1
#else
        0
#endif
    );
    return buf;
}
