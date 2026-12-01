/*
 * slm_server — OpenAI-совместимый HTTP API для движка Ноки.
 *
 * Эндпоинты:
 *   GET  /health
 *   GET  /v1/models
 *   GET  /v1/models/<id>
 *   POST /v1/chat/completions   (stream=true/false)
 *   POST /v1/completions
 *
 * Сборка (MinGW-w64):
 *   mingw32-make slm_server LDLIBS="-lm -pthread -static"
 *
 * Запуск:
 *   slm_server.exe --model ..\export\out\model.bin --port 8080 --threads 0
 */

#include "slm_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <time.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
typedef SOCKET sock_t;
#define sock_close closesocket
#define sock_invalid INVALID_SOCKET
#else
#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>
typedef int sock_t;
#define sock_close close
#define sock_invalid (-1)
#endif

#include <pthread.h>

#define REQ_HEADER_MAX (64 * 1024)
#define REQ_BODY_MAX (8 * 1024 * 1024)
#define MAX_MESSAGES 128
#define MAX_TEXT (256 * 1024)

/* ---------------------------------------------------------------- sbuf --- */

typedef struct sbuf {
    char *data;
    size_t len;
    size_t cap;
} sbuf;

static int sbuf_reserve(sbuf *b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) {
        return 0;
    }
    size_t cap = b->cap ? b->cap : 256;
    while (cap < b->len + extra + 1) {
        cap *= 2;
    }
    char *p = (char *)realloc(b->data, cap);
    if (p == NULL) {
        return -1;
    }
    b->data = p;
    b->cap = cap;
    return 0;
}

static int sbuf_add(sbuf *b, const char *s, size_t n) {
    if (sbuf_reserve(b, n) != 0) {
        return -1;
    }
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return 0;
}

static int sbuf_addc(sbuf *b, char c) { return sbuf_add(b, &c, 1); }

static int sbuf_adds(sbuf *b, const char *s) { return sbuf_add(b, s, strlen(s)); }

static int sbuf_printf(sbuf *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) {
        va_end(ap2);
        return -1;
    }
    if (sbuf_reserve(b, (size_t)need) != 0) {
        va_end(ap2);
        return -1;
    }
    vsnprintf(b->data + b->len, (size_t)need + 1, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)need;
    return 0;
}

static void sbuf_free(sbuf *b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

/* ------------------------------------------------------------ JSON парсер - */

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int sbuf_add_utf8(sbuf *b, unsigned cp) {
    char out[4];
    if (cp < 0x80) {
        out[0] = (char)cp;
        return sbuf_add(b, out, 1);
    }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return sbuf_add(b, out, 2);
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return sbuf_add(b, out, 3);
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    return sbuf_add(b, out, 4);
}

static const char *jskip_ws(const char *p, const char *end) {
    while (p < end &&
           (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) {
        p++;
    }
    return p;
}

static const char *jskip_string(const char *p, const char *end) {
    if (p >= end || *p != '"') {
        return p;
    }
    p++;
    while (p < end) {
        if (*p == '\\') {
            p += 2;
        } else if (*p == '"') {
            return p + 1;
        } else {
            p++;
        }
    }
    return end;
}

static const char *jskip_value(const char *p, const char *end) {
    p = jskip_ws(p, end);
    if (p >= end) {
        return end;
    }
    if (*p == '"') {
        return jskip_string(p, end);
    }
    if (*p == '{' || *p == '[') {
        int depth = 0;
        while (p < end) {
            if (*p == '"') {
                p = jskip_string(p, end);
                continue;
            }
            if (*p == '{' || *p == '[') {
                depth++;
            } else if (*p == '}' || *p == ']') {
                depth--;
                if (depth == 0) {
                    return p + 1;
                }
            }
            p++;
        }
        return end;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' &&
           *p != '\t' && *p != '\r' && *p != '\n') {
        p++;
    }
    return p;
}

/* Декодирует JSON-строку (p указывает на открывающую кавычку). */
static int jparse_string(const char **pp, const char *end, sbuf *out) {
    const char *p = *pp;
    if (p >= end || *p != '"') {
        return -1;
    }
    p++;
    while (p < end) {
        unsigned char c = (unsigned char)*p;
        if (c == '"') {
            *pp = p + 1;
            return 0;
        }
        if (c == '\\') {
            p++;
            if (p >= end) {
                return -1;
            }
            char e = *p++;
            switch (e) {
            case '"': sbuf_addc(out, '"'); break;
            case '\\': sbuf_addc(out, '\\'); break;
            case '/': sbuf_addc(out, '/'); break;
            case 'b': sbuf_addc(out, '\b'); break;
            case 'f': sbuf_addc(out, '\f'); break;
            case 'n': sbuf_addc(out, '\n'); break;
            case 'r': sbuf_addc(out, '\r'); break;
            case 't': sbuf_addc(out, '\t'); break;
            case 'u': {
                if (p + 4 > end) {
                    return -1;
                }
                unsigned cp = 0;
                for (int i = 0; i < 4; i++) {
                    int h = hexval(p[i]);
                    if (h < 0) {
                        return -1;
                    }
                    cp = (cp << 4) | (unsigned)h;
                }
                p += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= end &&
                    p[0] == '\\' && p[1] == 'u') {
                    unsigned lo = 0;
                    int ok = 1;
                    for (int i = 0; i < 4; i++) {
                        int h = hexval(p[2 + i]);
                        if (h < 0) {
                            ok = 0;
                            break;
                        }
                        lo = (lo << 4) | (unsigned)h;
                    }
                    if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        p += 6;
                    }
                }
                sbuf_add_utf8(out, cp);
                break;
            }
            default:
                return -1;
            }
            continue;
        }
        if (c < 0x20) {
            return -1;
        }
        sbuf_addc(out, (char)c);
        p++;
    }
    return -1;
}

static const char *jobj_get(const char *obj, const char *end, const char *key) {
    const char *p = jskip_ws(obj, end);
    if (p >= end || *p != '{') {
        return NULL;
    }
    p++;
    for (;;) {
        p = jskip_ws(p, end);
        if (p >= end || *p == '}') {
            return NULL;
        }
        if (*p == ',') {
            p++;
            continue;
        }
        if (*p != '"') {
            return NULL;
        }
        sbuf k = {0};
        const char *kp = p;
        if (jparse_string(&kp, end, &k) != 0) {
            sbuf_free(&k);
            return NULL;
        }
        p = jskip_ws(kp, end);
        if (p >= end || *p != ':') {
            sbuf_free(&k);
            return NULL;
        }
        p++;
        const char *v = jskip_ws(p, end);
        size_t klen = strlen(key);
        int match = (k.len == klen && memcmp(k.data, key, klen) == 0);
        sbuf_free(&k);
        if (match) {
            return v;
        }
        p = jskip_value(v, end);
    }
}

static int jget_string(const char *obj, const char *end, const char *key,
                       sbuf *out) {
    const char *v = jobj_get(obj, end, key);
    if (v == NULL || v >= end || *v != '"') {
        return -1;
    }
    return jparse_string(&v, end, out);
}

static int jget_number(const char *obj, const char *end, const char *key,
                       double *out) {
    const char *v = jobj_get(obj, end, key);
    if (v == NULL || v >= end) {
        return -1;
    }
    char tmp[64];
    size_t n = 0;
    while (v + n < end && n + 1 < sizeof(tmp) &&
           ((v[n] >= '0' && v[n] <= '9') || v[n] == '-' || v[n] == '+' ||
            v[n] == '.' || v[n] == 'e' || v[n] == 'E')) {
        tmp[n] = v[n];
        n++;
    }
    if (n == 0) {
        return -1;
    }
    tmp[n] = '\0';
    char *ep = NULL;
    double d = strtod(tmp, &ep);
    if (ep == tmp) {
        return -1;
    }
    *out = d;
    return 0;
}

static int jget_bool(const char *obj, const char *end, const char *key,
                     int *out) {
    const char *v = jobj_get(obj, end, key);
    if (v == NULL) {
        return -1;
    }
    if (v + 4 <= end && memcmp(v, "true", 4) == 0) {
        *out = 1;
        return 0;
    }
    if (v + 5 <= end && memcmp(v, "false", 5) == 0) {
        *out = 0;
        return 0;
    }
    return -1;
}

/* JSON-экранирование произвольного UTF-8 текста. */
static int json_escape(sbuf *b, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
        case '"': sbuf_adds(b, "\\\""); break;
        case '\\': sbuf_adds(b, "\\\\"); break;
        case '\n': sbuf_adds(b, "\\n"); break;
        case '\r': sbuf_adds(b, "\\r"); break;
        case '\t': sbuf_adds(b, "\\t"); break;
        case '\b': sbuf_adds(b, "\\b"); break;
        case '\f': sbuf_adds(b, "\\f"); break;
        default:
            if (c < 0x20) {
                sbuf_printf(b, "\\u%04x", c);
            } else {
                sbuf_addc(b, (char)c);
            }
        }
    }
    return 0;
}

/* ------------------------------------------------------------- сеть ------ */

static int send_all(sock_t fd, const void *data, size_t len) {
    const char *p = (const char *)data;
    while (len > 0) {
        int chunk = len > 65536 ? 65536 : (int)len;
#ifdef _WIN32
        int n = send(fd, p, chunk, 0);
#else
        ssize_t n = send(fd, p, (size_t)chunk, 0);
#endif
        if (n <= 0) {
            return -1;
        }
        p += n;
        len -= (size_t)n;
    }
    return 0;
}

static void send_http(sock_t fd, int code, const char *status,
                      const char *ctype, const char *body, size_t blen) {
    sbuf h = {0};
    sbuf_printf(&h,
                "HTTP/1.1 %d %s\r\n"
                "Content-Type: %s\r\n"
                "Content-Length: %zu\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Headers: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Connection: close\r\n\r\n",
                code, status, ctype, blen);
    if (h.data != NULL) {
        send_all(fd, h.data, h.len);
    }
    if (blen > 0) {
        send_all(fd, body, blen);
    }
    sbuf_free(&h);
}

static void send_error(sock_t fd, int code, const char *status,
                       const char *type, const char *fmt, ...) {
    sbuf msg = {0};
    va_list ap;
    va_start(ap, fmt);
    char tmp[1024];
    vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    json_escape(&msg, tmp, strlen(tmp));
    sbuf j = {0};
    sbuf_printf(&j,
                "{\"error\":{\"message\":\"%s\",\"type\":\"%s\","
                "\"code\":%d}}",
                msg.data ? msg.data : "", type, code);
    send_http(fd, code, status, "application/json", j.data ? j.data : "{}",
              j.len);
    sbuf_free(&msg);
    sbuf_free(&j);
}

/* ---------------------------------------------------------- глобальное --- */

static slm_engine *g_engine = NULL;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static slm_params g_defaults;
static char g_model[128] = "";
static int g_model_explicit = 0;
static volatile long g_counter = 0;

/* Если имя модели не задано через --model-name, берём его из имени файла:
 * так API не показывает устаревший захардкоженный размер модели. */
static void model_name_from_path(const char *path) {
    const char *base = path;
    for (const char *p = path; *p != '\0'; p++) {
        if (*p == '/' || *p == '\\') {
            base = p + 1;
        }
    }
    const char *dot = strrchr(base, '.');
    size_t len = (dot != NULL && dot != base) ? (size_t)(dot - base)
                                              : strlen(base);
    if (len == 0) {
        snprintf(g_model, sizeof(g_model), "noki");
        return;
    }
    if (len >= sizeof(g_model)) {
        len = sizeof(g_model) - 1u;
    }
    memcpy(g_model, base, len);
    g_model[len] = '\0';
}

static unsigned long long g_rng = 0x9E3779B97F4A7C15ULL;

static unsigned long long rng_next(void) {
    unsigned long long x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * 2685821657736338717ULL;
}

static void make_id(char *out, size_t cap, const char *prefix) {
    long n = __atomic_add_fetch(&g_counter, 1, __ATOMIC_RELAXED);
    snprintf(out, cap, "%s-%lld-%08llx", prefix, (long long)time(NULL),
             (rng_next() ^ (unsigned long long)n) & 0xFFFFFFFFULL);
}

/* ------------------------------------------------------------ сообщения -- */

typedef struct chat_msg {
    int is_assistant; /* 0 = user/system, 1 = assistant */
    sbuf text;
} chat_msg;

/* Извлекает текст из content: строка или массив частей {"type","text"}. */
static int content_to_text(const char *v, const char *end, sbuf *out) {
    v = jskip_ws(v, end);
    if (v >= end) {
        return -1;
    }
    if (*v == '"') {
        return jparse_string(&v, end, out);
    }
    if (*v == '[') {
        const char *p = v + 1;
        for (;;) {
            p = jskip_ws(p, end);
            if (p >= end) {
                return -1;
            }
            if (*p == ']') {
                return 0;
            }
            if (*p == ',') {
                p++;
                continue;
            }
            const char *elem_end = jskip_value(p, end);
            if (p < end && *p == '{') {
                const char *tv = jobj_get(p, elem_end, "text");
                if (tv != NULL && tv < elem_end && *tv == '"') {
                    if (out->len > 0) {
                        sbuf_addc(out, '\n');
                    }
                    if (jparse_string(&tv, elem_end, out) != 0) {
                        return -1;
                    }
                }
            }
            p = elem_end;
        }
    }
    return -1;
}

static void free_messages(chat_msg *msgs, int n) {
    for (int i = 0; i < n; i++) {
        sbuf_free(&msgs[i].text);
    }
}

/* Разбирает "messages":[...] в массив с объединением соседних ролей. */
static int parse_messages(const char *body, const char *end, chat_msg **out,
                          int *out_n, char *err, size_t errlen) {
    const char *v = jobj_get(body, end, "messages");
    if (v == NULL || v >= end || *v != '[') {
        snprintf(err, errlen, "Поле 'messages' должно быть массивом");
        return -1;
    }
    chat_msg *msgs = (chat_msg *)calloc((size_t)MAX_MESSAGES, sizeof(chat_msg));
    if (msgs == NULL) {
        snprintf(err, errlen, "Нет памяти");
        return -1;
    }
    int n = 0;
    size_t total = 0;
    const char *p = v + 1;
    for (;;) {
        p = jskip_ws(p, end);
        if (p >= end) {
            snprintf(err, errlen, "Повреждённый JSON массива messages");
            free_messages(msgs, n);
            free(msgs);
            return -1;
        }
        if (*p == ']') {
            break;
        }
        if (*p == ',') {
            p++;
            continue;
        }
        if (*p != '{') {
            p = jskip_value(p, end);
            continue;
        }
        const char *elem_end = jskip_value(p, end);
        sbuf role = {0};
        sbuf text = {0};
        if (jget_string(p, elem_end, "role", &role) != 0) {
            sbuf_free(&role);
            free_messages(msgs, n);
            free(msgs);
            snprintf(err, errlen, "У сообщения нет поля 'role'");
            return -1;
        }
        const char *cv = jobj_get(p, elem_end, "content");
        if (cv == NULL || content_to_text(cv, elem_end, &text) != 0) {
            sbuf_free(&role);
            sbuf_free(&text);
            free_messages(msgs, n);
            free(msgs);
            snprintf(err, errlen, "У сообщения нет корректного 'content'");
            return -1;
        }
        int is_asst = (role.len == 9 && memcmp(role.data, "assistant", 9) == 0);
        if (n > 0 && msgs[n - 1].is_assistant == is_asst) {
            sbuf_addc(&msgs[n - 1].text, '\n');
            sbuf_add(&msgs[n - 1].text, text.data ? text.data : "", text.len);
        } else {
            if (n >= MAX_MESSAGES) {
                sbuf_free(&role);
                sbuf_free(&text);
                free_messages(msgs, n);
                free(msgs);
                snprintf(err, errlen, "Слишком много сообщений");
                return -1;
            }
            msgs[n].is_assistant = is_asst;
            msgs[n].text = text;
            memset(&text, 0, sizeof(text));
            n++;
        }
        total += text.len;
        sbuf_free(&role);
        sbuf_free(&text);
        if (total > MAX_TEXT) {
            free_messages(msgs, n);
            free(msgs);
            snprintf(err, errlen, "Слишком длинный диалог");
            return -1;
        }
        p = elem_end;
    }
    if (n == 0) {
        free_messages(msgs, n);
        free(msgs);
        snprintf(err, errlen, "Список messages пуст");
        return -1;
    }
    if (msgs[n - 1].is_assistant) {
        free_messages(msgs, n);
        free(msgs);
        snprintf(err, errlen, "Последнее сообщение должно быть от пользователя");
        return -1;
    }
    *out = msgs;
    *out_n = n;
    return 0;
}

/* ------------------------------------------------------- генерация ------- */

typedef struct gen_ctx {
    sock_t fd;
    int stream;
    int failed;
    sbuf text;
    char id[80];
    long long created;
} gen_ctx;

static int send_chunked(sock_t fd, const char *data, size_t len);

static void gen_cb(void *user, const char *utf8, int len) {
    gen_ctx *g = (gen_ctx *)user;
    if (len <= 0 || g->failed) {
        return;
    }
    sbuf_add(&g->text, utf8, (size_t)len);
    if (g->stream) {
        sbuf j = {0};
        sbuf_printf(&j,
                    "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                    "\"created\":%lld,\"model\":\"%s\",\"choices\":[{\"index\":0,"
                    "\"delta\":{\"content\":\"",
                    g->id, g->created, g_model);
        json_escape(&j, utf8, (size_t)len);
        sbuf_adds(&j, "\"},\"finish_reason\":null}]}\n\n");
        if (send_chunked(g->fd, j.data, j.len) != 0) {
            g->failed = 1;
        }
        sbuf_free(&j);
    }
}

/* Отправка одного chunk в Transfer-Encoding: chunked. */
static int send_chunked(sock_t fd, const char *data, size_t len) {
    char hdr[32];
    int hn = snprintf(hdr, sizeof(hdr), "%zx\r\n", len);
    if (send_all(fd, hdr, (size_t)hn) != 0) {
        return -1;
    }
    if (send_all(fd, data, len) != 0) {
        return -1;
    }
    return send_all(fd, "\r\n", 2);
}

/* Прогревает историю движка из массива сообщений. Возвращает 0/-1. */
static int feed_messages(slm_engine *e, chat_msg *msgs, int n, char *err,
                         size_t errlen) {
    if (slm_chat_reset(e) != 0) {
        snprintf(err, errlen, "Не удалось сбросить контекст: %s", slm_error(e));
        return -1;
    }
    for (int i = 0; i < n; i++) {
        int rc;
        if (msgs[i].is_assistant) {
            rc = slm_chat_assistant(e, msgs[i].text.data ? msgs[i].text.data : "");
        } else {
            rc = slm_chat_user(e, msgs[i].text.data ? msgs[i].text.data : "");
        }
        if (rc != 0) {
            snprintf(err, errlen, "Не удалось добавить сообщение: %s",
                     slm_error(e));
            return -1;
        }
    }
    return 0;
}

static void fill_params(const char *body, const char *end, slm_params *p) {
    double d;
    *p = g_defaults;
    if (jget_number(body, end, "temperature", &d) == 0) {
        p->temperature = (float)d;
    }
    if (jget_number(body, end, "top_p", &d) == 0) {
        p->top_p = (float)d;
    }
    if (jget_number(body, end, "top_k", &d) == 0) {
        p->top_k = (int)d;
    }
    if (jget_number(body, end, "seed", &d) == 0) {
        p->seed = (uint64_t)d;
    }
    if (jget_number(body, end, "repetition_penalty", &d) == 0) {
        p->repetition_penalty = (float)d;
    }
    if (jget_number(body, end, "max_tokens", &d) == 0) {
        p->max_new_tokens = (int)d;
    } else if (jget_number(body, end, "max_completion_tokens", &d) == 0) {
        p->max_new_tokens = (int)d;
    }
    if (p->temperature < 0.0f) {
        p->temperature = 0.0f; /* 0 = greedy */
    }
}

/* --------------------------------------------------------- обработчики --- */

static void handle_chat(sock_t fd, const char *body, size_t blen, int is_chat) {
    const char *end = body + blen;
    slm_params params;
    fill_params(body, end, &params);
    int stream = 0;
    jget_bool(body, end, "stream", &stream);

    chat_msg *msgs = NULL;
    int nmsg = 0;
    char err[512];
    if (is_chat) {
        if (parse_messages(body, end, &msgs, &nmsg, err, sizeof(err)) != 0) {
            send_error(fd, 400, "Bad Request", "invalid_request_error",
                       "%s", err);
            return;
        }
    } else {
        sbuf prompt = {0};
        if (jget_string(body, end, "prompt", &prompt) != 0) {
            sbuf_free(&prompt);
            send_error(fd, 400, "Bad Request", "invalid_request_error",
                       "Поле 'prompt' обязательно");
            return;
        }
        msgs = (chat_msg *)calloc(1, sizeof(chat_msg));
        if (msgs == NULL) {
            sbuf_free(&prompt);
            send_error(fd, 500, "Internal Server Error", "server_error",
                       "Нет памяти");
            return;
        }
        msgs[0].is_assistant = 0;
        msgs[0].text = prompt;
        nmsg = 1;
    }

    char id[80];
    make_id(id, sizeof(id), is_chat ? "chatcmpl" : "cmpl");
    long long created = (long long)time(NULL);

    pthread_mutex_lock(&g_lock);

    if (feed_messages(g_engine, msgs, nmsg, err, sizeof(err)) != 0) {
        pthread_mutex_unlock(&g_lock);
        free_messages(msgs, nmsg);
        free(msgs);
        send_error(fd, 400, "Bad Request", "invalid_request_error", "%s", err);
        return;
    }
    int prompt_tokens = slm_chat_history_tokens(g_engine);

    gen_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.fd = fd;
    ctx.stream = stream;
    snprintf(ctx.id, sizeof(ctx.id), "%s", id);
    ctx.created = created;

    if (stream) {
        sbuf h = {0};
        sbuf_printf(&h,
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream; charset=utf-8\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Transfer-Encoding: chunked\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n");
        send_all(fd, h.data, h.len);
        sbuf_free(&h);
        sbuf role = {0};
        sbuf_printf(&role,
                    "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                    "\"created\":%lld,\"model\":\"%s\",\"choices\":[{\"index\":0,"
                    "\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}"
                    "\n\n",
                    id, created, g_model);
        send_chunked(fd, role.data, role.len);
        sbuf_free(&role);
    }

    slm_result res;
    int rc = slm_chat_generate(g_engine, &params, gen_cb, &ctx, &res);
    pthread_mutex_unlock(&g_lock);

    if (rc != 0) {
        if (!stream) {
            send_error(fd, 500, "Internal Server Error", "server_error",
                       "Ошибка генерации: %s", slm_error(g_engine));
        } else {
            send_chunked(fd, "data: [DONE]\n\n", 14);
            send_all(fd, "0\r\n\r\n", 5);
        }
        free_messages(msgs, nmsg);
        free(msgs);
        sbuf_free(&ctx.text);
        return;
    }

    const char *finish = res.hit_limit ? "length" : "stop";
    long long total = (long long)prompt_tokens + res.generated_tokens;

    if (stream) {
        sbuf fin = {0};
        sbuf_printf(&fin,
                    "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                    "\"created\":%lld,\"model\":\"%s\",\"choices\":[{\"index\":0,"
                    "\"delta\":{},\"finish_reason\":\"%s\"}],"
                    "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                    "\"total_tokens\":%lld}}\n\n",
                    id, created, g_model, finish, prompt_tokens,
                    res.generated_tokens, total);
        send_chunked(fd, fin.data, fin.len);
        sbuf_free(&fin);
        send_chunked(fd, "data: [DONE]\n\n", 14);
        send_all(fd, "0\r\n\r\n", 5);
    } else {
        sbuf j = {0};
        if (is_chat) {
            sbuf_printf(&j,
                        "{\"id\":\"%s\",\"object\":\"chat.completion\","
                        "\"created\":%lld,\"model\":\"%s\",\"choices\":[{\"index\":0,"
                        "\"message\":{\"role\":\"assistant\",\"content\":\"",
                        id, created, g_model);
            json_escape(&j, ctx.text.data ? ctx.text.data : "", ctx.text.len);
            sbuf_printf(&j,
                        "\"},\"finish_reason\":\"%s\"}],"
                        "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                        "\"total_tokens\":%lld}}",
                        finish, prompt_tokens, res.generated_tokens, total);
        } else {
            sbuf_printf(&j,
                        "{\"id\":\"%s\",\"object\":\"text_completion\","
                        "\"created\":%lld,\"model\":\"%s\",\"choices\":[{\"index\":0,"
                        "\"text\":\"",
                        id, created, g_model);
            json_escape(&j, ctx.text.data ? ctx.text.data : "", ctx.text.len);
            sbuf_printf(&j,
                        "\",\"finish_reason\":\"%s\"}],"
                        "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                        "\"total_tokens\":%lld}}",
                        finish, prompt_tokens, res.generated_tokens, total);
        }
        send_http(fd, 200, "OK", "application/json; charset=utf-8",
                  j.data ? j.data : "{}", j.len);
        sbuf_free(&j);
    }

    fprintf(stderr, "[api] %s prompt=%d gen=%d %.2fs\n", is_chat ? "chat" : "cmpl",
            prompt_tokens, res.generated_tokens, res.seconds);

    free_messages(msgs, nmsg);
    free(msgs);
    sbuf_free(&ctx.text);
}

static void handle_models_get(sock_t fd, const char *path) {
    sbuf j = {0};
    const char *prefix = "/v1/models/";
    size_t plen = strlen(prefix);
    if (strncmp(path, prefix, plen) == 0 && path[plen] != '\0') {
        sbuf_printf(&j,
                    "{\"id\":\"%s\",\"object\":\"model\",\"created\":1700000000,"
                    "\"owned_by\":\"noki\"}",
                    g_model);
        send_http(fd, 200, "OK", "application/json", j.data, j.len);
        sbuf_free(&j);
        return;
    }
    sbuf_printf(&j,
                "{\"object\":\"list\",\"data\":[{\"id\":\"%s\","
                "\"object\":\"model\",\"created\":1700000000,\"owned_by\":"
                "\"noki\"}]}",
                g_model);
    send_http(fd, 200, "OK", "application/json", j.data, j.len);
    sbuf_free(&j);
}

static void handle_client(sock_t fd) {
    size_t cap = 8192;
    size_t len = 0;
    char *buf = (char *)malloc(cap);
    if (buf == NULL) {
        sock_close(fd);
        return;
    }
    char *hdr_end = NULL;
    while (hdr_end == NULL) {
        if (len + 4096 + 1 > cap) {
            if (cap >= REQ_HEADER_MAX) {
                send_error(fd, 431, "Request Header Fields Too Large",
                           "invalid_request_error", "Заголовки слишком велики");
                free(buf);
                sock_close(fd);
                return;
            }
            cap *= 2;
            char *nb = (char *)realloc(buf, cap);
            if (nb == NULL) {
                free(buf);
                sock_close(fd);
                return;
            }
            buf = nb;
        }
        int r = recv(fd, buf + len, (int)(cap - len - 1), 0);
        if (r <= 0) {
            free(buf);
            sock_close(fd);
            return;
        }
        len += (size_t)r;
        buf[len] = '\0';
        hdr_end = strstr(buf, "\r\n\r\n");
    }

    size_t header_len = (size_t)(hdr_end - buf) + 4;
    char method[16] = {0};
    char path[1024] = {0};
    if (sscanf(buf, "%15s %1023s", method, path) != 2) {
        send_error(fd, 400, "Bad Request", "invalid_request_error",
                   "Плохая строка запроса");
        free(buf);
        sock_close(fd);
        return;
    }

    size_t body_len = 0;
    char *cl = NULL;
    for (char *p = buf; p < hdr_end; p++) {
        if ((p == buf || p[-1] == '\n') &&
            (p[0] == 'c' || p[0] == 'C') &&
            strncmp(p, "Content-Length:", 15) == 0) {
            cl = p + 15;
            break;
        }
    }
    if (cl != NULL) {
        body_len = (size_t)strtoul(cl, NULL, 10);
    }
    if (body_len > REQ_BODY_MAX) {
        send_error(fd, 413, "Payload Too Large", "invalid_request_error",
                   "Тело запроса больше %d байт", REQ_BODY_MAX);
        free(buf);
        sock_close(fd);
        return;
    }

    char *body = (char *)malloc(body_len + 1);
    if (body == NULL) {
        send_error(fd, 500, "Internal Server Error", "server_error",
                   "Нет памяти");
        free(buf);
        sock_close(fd);
        return;
    }
    size_t have = len - header_len;
    if (have > body_len) {
        have = body_len;
    }
    if (have > 0) {
        memcpy(body, buf + header_len, have);
    }
    size_t got = have;
    while (got < body_len) {
        int r = recv(fd, body + got, (int)(body_len - got), 0);
        if (r <= 0) {
            break;
        }
        got += (size_t)r;
    }
    body_len = got;
    body[body_len] = '\0';
    free(buf);

    if (strcmp(method, "OPTIONS") == 0) {
        send_http(fd, 204, "No Content", "text/plain", "", 0);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        const char *ok = "{\"status\":\"ok\"}";
        send_http(fd, 200, "OK", "application/json", ok, strlen(ok));
    } else if (strcmp(method, "GET") == 0 &&
               strncmp(path, "/v1/models", 10) == 0) {
        handle_models_get(fd, path);
    } else if (strcmp(method, "POST") == 0 &&
               strcmp(path, "/v1/chat/completions") == 0) {
        handle_chat(fd, body, body_len, 1);
    } else if (strcmp(method, "POST") == 0 &&
               strcmp(path, "/v1/completions") == 0) {
        handle_chat(fd, body, body_len, 0);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/") == 0) {
        slm_model_info info;
        double params_m = 0.0;
        int nthreads = 1;
        if (g_engine != NULL && slm_model_info_get(g_engine, &info) == 0) {
            params_m = (double)info.n_params / 1e6;
            nthreads = info.threads;
        }
        char html[1024];
        snprintf(html, sizeof(html),
                 "<!doctype html><meta charset=utf-8><title>%s API</title>"
                 "<h1>%s — OpenAI-compatible API</h1>"
                 "<p>%.2fM параметров, %d потоков</p>"
                 "<p>POST /v1/chat/completions | POST /v1/completions | "
                 "GET /v1/models | GET /health</p>",
                 g_model, g_model, params_m, nthreads);
        send_http(fd, 200, "OK", "text/html; charset=utf-8", html,
                  strlen(html));
    } else {
        send_error(fd, 404, "Not Found", "invalid_request_error",
                   "Неизвестный маршрут: %s %s", method, path);
    }
    free(body);
    sock_close(fd);
}

typedef struct client_arg {
    sock_t fd;
} client_arg;

static void *client_thread(void *arg) {
    client_arg *ca = (client_arg *)arg;
    sock_t fd = ca->fd;
    free(ca);
    handle_client(fd);
    return NULL;
}

/* --------------------------------------------------------------- main ---- */

static void usage(const char *argv0) {
    printf(
        "Использование: %s --model <model.bin> [параметры]\n"
        "  --host H           адрес (по умолчанию 127.0.0.1)\n"
        "  --port N           порт (по умолчанию 8080)\n"
        "  --model-name S     имя модели в API (по умолчанию — имя файла)\n"
        "  --threads N        потоков matmul (0 = авто по числу ядер)\n"
        "  --temp F           температура по умолчанию (0.4)\n"
        "  --top-k N          top-k по умолчанию (40, 0 = выкл)\n"
        "  --top-p F          nucleus по умолчанию (0.92)\n"
        "  --max-new N        максимум новых токенов (128)\n"
        "  --rep F            repetition penalty (1.15)\n",
        argv0);
}

int main(int argc, char **argv) {
#ifdef _WIN32
    SetConsoleOutputCP(65001);
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "WSAStartup не удался\n");
        return 1;
    }
#endif
    const char *model_path = "export/out/noki-53m-v3_1.bin";
    const char *host = "127.0.0.1";
    int port = 8080;
    int threads = SLM_THREADS_AUTO;
    slm_default_params(&g_defaults);
    g_defaults.max_new_tokens = 128;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            host = argv[++i];
        } else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            port = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--model-name") == 0 && i + 1 < argc) {
            snprintf(g_model, sizeof(g_model), "%s", argv[++i]);
            g_model_explicit = 1;
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) {
            g_defaults.temperature = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            g_defaults.top_k = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            g_defaults.top_p = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--max-new") == 0 && i + 1 < argc) {
            g_defaults.max_new_tokens = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--rep") == 0 && i + 1 < argc) {
            g_defaults.repetition_penalty = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--help") == 0 ||
                   strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Неизвестный аргумент: %s\n", argv[i]);
            usage(argv[0]);
            return 2;
        }
    }

    if (!g_model_explicit) {
        model_name_from_path(model_path);
    }

    char err[512];
    if (slm_load(model_path, threads, &g_engine, err, sizeof(err)) != 0) {
        fprintf(stderr, "Ошибка загрузки модели: %s\n", err);
        return 1;
    }
    slm_model_info info;
    slm_model_info_get(g_engine, &info);
    fprintf(stderr,
            "Ноки: %u слоёв, d_model=%u, vocab=%u, ctx=%u, параметров %.2fM "
            "(%llu), потоков %d\n",
            info.n_layers, info.d_model, info.vocab_size, info.max_seq_len,
            (double)info.n_params / 1e6, (unsigned long long)info.n_params,
            info.threads);
    if (slm_chat_reset(g_engine) != 0) {
        fprintf(stderr, "Не удалось инициализировать контекст\n");
        return 1;
    }

#ifdef _WIN32
    sock_t srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
#else
    sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
#endif
    if (srv == sock_invalid) {
        fprintf(stderr, "socket() не удался\n");
        return 1;
    }
    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char *)&yes, sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((unsigned short)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }
    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        fprintf(stderr, "bind(%s:%d) не удался\n", host, port);
        return 1;
    }
    if (listen(srv, 16) != 0) {
        fprintf(stderr, "listen() не удался\n");
        return 1;
    }
    fprintf(stderr, "OpenAI API: http://%s:%d/v1  (модель: %s, temp %.2f)\n",
            host, port, g_model, g_defaults.temperature);

    for (;;) {
        struct sockaddr_in peer;
#ifdef _WIN32
        int plen = (int)sizeof(peer);
#else
        socklen_t plen = sizeof(peer);
#endif
        sock_t fd = accept(srv, (struct sockaddr *)&peer, &plen);
        if (fd == sock_invalid) {
            continue;
        }
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, (const char *)&one,
                   sizeof(one));
        client_arg *ca = (client_arg *)malloc(sizeof(client_arg));
        if (ca == NULL) {
            sock_close(fd);
            continue;
        }
        ca->fd = fd;
        pthread_t th;
        if (pthread_create(&th, NULL, client_thread, ca) != 0) {
            sock_close(fd);
            free(ca);
            continue;
        }
        pthread_detach(th);
    }
    return 0;
}
