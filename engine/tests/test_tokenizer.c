#include "slm.h"
#include "slm_tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#endif

static int failures = 0;
static char captured[8192];
static int captured_len = 0;

static void check(int cond, const char *what) {
    if (!cond) {
        printf("FAIL: %s\n", what);
        failures++;
    } else {
        printf("ok: %s\n", what);
    }
}

static int utf8_complete(const uint8_t *s, int n) {
    int i = 0;
    while (i < n) {
        uint8_t b = s[i];
        int need;
        if (b < 0x80) {
            i++;
            continue;
        } else if (b >= 0xC2 && b <= 0xDF) {
            need = 2;
        } else if (b >= 0xE0 && b <= 0xEF) {
            need = 3;
        } else if (b >= 0xF0 && b <= 0xF4) {
            need = 4;
        } else {
            return 0;
        }
        if (i + need > n) {
            return 0;
        }
        for (int j = 1; j < need; j++) {
            if ((s[i + j] & 0xC0) != 0x80) {
                return 0;
            }
        }
        if (need == 3) {
            if (b == 0xE0 && s[i + 1] < 0xA0) {
                return 0;
            }
            if (b == 0xED && s[i + 1] > 0x9F) {
                return 0;
            }
        }
        if (need == 4) {
            if (b == 0xF0 && s[i + 1] < 0x90) {
                return 0;
            }
            if (b == 0xF4 && s[i + 1] > 0x8F) {
                return 0;
            }
        }
        i += need;
    }
    return 1;
}

static void capture_cb(void *user, const char *utf8, int len) {
    (void)user;
    if (!utf8_complete((const uint8_t *)utf8, len)) {
        printf("FAIL: callback получил неполный/невалидный UTF-8 (%d байт)\n",
               len);
        failures++;
        return;
    }
    if (captured_len + len < (int)sizeof(captured)) {
        memcpy(captured + captured_len, utf8, (size_t)len);
        captured_len += len;
        captured[captured_len] = '\0';
    }
}

static void reset_capture(void) {
    captured_len = 0;
    captured[0] = '\0';
}

static void stream_text(const char *text) {
    reset_capture();
    slm_utf8_stream s;
    slm_utf8_stream_init(&s, capture_cb, NULL);
    const uint8_t *p = (const uint8_t *)text;
    int n = (int)strlen(text);
    for (int i = 0; i < n; i++) {
        slm_utf8_stream_feed_byte(&s, p[i]);
    }
    slm_utf8_stream_finish(&s);
    check(strcmp(captured, text) == 0, "UTF-8 streaming roundtrip");
}

int main(int argc, char **argv) {
#ifdef _WIN32
    SetConsoleOutputCP(65001);
    SetConsoleCP(65001);
#endif
    const char *model = argc > 1 ? argv[1] : "../export/out/noki-26m.bin";
    char err[512];
    slm_engine *e = NULL;
    if (slm_load(model, 1, &e, err, sizeof(err)) != 0) {
        fprintf(stderr, "Не удалось загрузить модель: %s\n", err);
        return 2;
    }

    const char *samples[] = {
        "Привет, мир! 😺 >_<",
        "Н-не то чтобы я ждал... o///o",
        "Ёжик, съешь ещё этих мягких французских булок.",
        "Экран 240x320, T9 и змейка :3",
        "Привет! Как дела? Всё норм?",
        "😀😃😄😁😆😅😂🤣",
    };
    for (size_t i = 0; i < sizeof(samples) / sizeof(samples[0]); i++) {
        int ids[1024];
        int n = slm_encode(e, samples[i], ids, 1024);
        check(n > 0, "encode возвращает токены");
        if (n <= 0) {
            continue;
        }
        int has_special = 0;
        for (int j = 0; j < n; j++) {
            if (ids[j] < 4) {
                has_special = 1;
            }
        }
        check(!has_special, "encode не создаёт спецтокены из текста");
        char decoded[4096];
        int m = slm_decode(e, ids, n, decoded, (int)sizeof(decoded));
        check(m == (int)strlen(samples[i]) && strcmp(decoded, samples[i]) == 0,
              "tokenizer encode/decode roundtrip");
    }

    stream_text("Привет, мир! 😺 >_<");
    stream_text("Н-не то чтобы я ждал... o///o");

    /* Неполная последовательность на границе токена: финиш обязан
     * выдать U+FFFD и не отдать сырые байты в callback. */
    reset_capture();
    slm_utf8_stream s;
    slm_utf8_stream_init(&s, capture_cb, NULL);
    const uint8_t partial1[] = {0xE2, 0x82};
    slm_utf8_stream_feed_bytes(&s, partial1, 2);
    slm_utf8_stream_finish(&s);
    check(captured_len == 3 && (uint8_t)captured[0] == 0xEF &&
              (uint8_t)captured[1] == 0xBF && (uint8_t)captured[2] == 0xBD,
          "flush неполного UTF-8 -> U+FFFD");

    /* Битая последовательность: E2 28 -> U+FFFD + '(' */
    reset_capture();
    slm_utf8_stream_init(&s, capture_cb, NULL);
    const uint8_t broken[] = {0xE2, 0x28};
    slm_utf8_stream_feed_bytes(&s, broken, 2);
    slm_utf8_stream_finish(&s);
    check(captured_len == 4 && (uint8_t)captured[3] == '(' &&
              (uint8_t)captured[0] == 0xEF,
          "битый UTF-8 заменяется, ASCII продолжается");

    /* Проверка разделения кириллической буквы между двумя токенами:
     * байты идут в поток по одному, callback не должен получить половину. */
    reset_capture();
    slm_utf8_stream_init(&s, capture_cb, NULL);
    const uint8_t pr[] = {0xD0, 0x9F, 0xD1, 0x80, 0xD0, 0xB8, 0xD0, 0xB2,
                          0xD0, 0xB5, 0xD1, 0x82};
    for (size_t i = 0; i < sizeof(pr); i++) {
        slm_utf8_stream_feed_byte(&s, pr[i]);
    }
    slm_utf8_stream_finish(&s);
    check(strcmp(captured, "Привет") == 0, "кириллица по одному байту");

    slm_free(e);
    if (failures == 0) {
        printf("ALL TOKENIZER TESTS PASSED\n");
        return 0;
    }
    printf("%d FAILURES\n", failures);
    return 1;
}
