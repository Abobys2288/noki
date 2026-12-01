#include "slm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#endif

static void stream_to_stdout(void *user, const char *utf8, int len) {
    (void)user;
    if (len > 0) {
        fwrite(utf8, 1, (size_t)len, stdout);
        fflush(stdout);
    }
}

static void print_usage(const char *argv0) {
    printf(
        "Использование: %s --model <model.bin> [параметры]\n"
        "  --threads N      потоков matmul (0 = авто по числу ядер, по "
        "умолчанию 0)\n"
        "  --temp F         температура (0 = greedy, по умолчанию 0.4)\n"
        "  --top-k N        top-k (по умолчанию 40, 0 = выкл)\n"
        "  --top-p F        nucleus (по умолчанию 0.92)\n"
        "  --rep F          repetition penalty (по умолчанию 1.15)\n"
        "  --max-new N      максимум новых токенов (по умолчанию 96)\n"
        "  --seed N         seed сэмплирования\n"
        "  --greedy         эквивалент --temp 0\n"
        "  --print-ids      печатать token_ids в stderr\n"
        "Команды в чате: /reset, /quit\n",
        argv0);
}

static int parse_int(const char *s, int *out) {
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (end == s || *end != '\0') {
        return -1;
    }
    *out = (int)v;
    return 0;
}

static int parse_float(const char *s, float *out) {
    char *end = NULL;
    float v = strtof(s, &end);
    if (end == s || *end != '\0') {
        return -1;
    }
    *out = v;
    return 0;
}

int main(int argc, char **argv) {
#ifdef _WIN32
    SetConsoleOutputCP(65001);
    SetConsoleCP(65001);
#endif
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *model_path = "export/out/noki-53m-v3_1.bin";
    int threads = SLM_THREADS_AUTO;
    slm_params params;
    slm_default_params(&params);

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            if (parse_int(argv[++i], &threads) != 0) {
                fprintf(stderr, "Плохой --threads\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) {
            if (parse_float(argv[++i], &params.temperature) != 0) {
                fprintf(stderr, "Плохой --temp\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            if (parse_int(argv[++i], &params.top_k) != 0) {
                fprintf(stderr, "Плохой --top-k\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            if (parse_float(argv[++i], &params.top_p) != 0) {
                fprintf(stderr, "Плохой --top-p\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--rep") == 0 && i + 1 < argc) {
            if (parse_float(argv[++i], &params.repetition_penalty) != 0) {
                fprintf(stderr, "Плохой --rep\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--max-new") == 0 && i + 1 < argc) {
            if (parse_int(argv[++i], &params.max_new_tokens) != 0) {
                fprintf(stderr, "Плохой --max-new\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            char *end = NULL;
            unsigned long long v = strtoull(argv[++i], &end, 10);
            if (end == argv[i] || *end != '\0') {
                fprintf(stderr, "Плохой --seed\n");
                return 2;
            }
            params.seed = (uint64_t)v;
        } else if (strcmp(argv[i], "--greedy") == 0) {
            params.temperature = 0.0f;
        } else if (strcmp(argv[i], "--print-ids") == 0) {
            params.print_tokens = 1;
        } else if (strcmp(argv[i], "--help") == 0 ||
                   strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Неизвестный аргумент: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    char err[512];
    slm_engine *engine = NULL;
    if (slm_load(model_path, threads, &engine, err, sizeof(err)) != 0) {
        fprintf(stderr, "Ошибка загрузки модели: %s\n", err);
        return 1;
    }
    slm_model_info info;
    slm_model_info_get(engine, &info);
    printf(
        "Ноки: %u слоёв, d_model=%u, vocab=%u, ctx=%u, "
        "параметров %.2fM (%llu), потоков %d\n",
        info.n_layers, info.d_model, info.vocab_size, info.max_seq_len,
        (double)info.n_params / 1e6, (unsigned long long)info.n_params,
        info.threads);
    printf("Команды: /reset — сброс контекста, /quit — выход.\n\n");
    slm_chat_reset(engine);

    char line[2048];
    for (;;) {
        printf("Ты: ");
        fflush(stdout);
        if (fgets(line, sizeof(line), stdin) == NULL) {
            break;
        }
        size_t len = strlen(line);
        while (len > 0 &&
               (line[len - 1] == '\n' || line[len - 1] == '\r')) {
            line[--len] = '\0';
        }
        if (len == 0) {
            continue;
        }
        if (strcmp(line, "/quit") == 0 || strcmp(line, "/exit") == 0) {
            break;
        }
        if (strcmp(line, "/reset") == 0) {
            slm_chat_reset(engine);
            printf("[контекст сброшен]\n");
            continue;
        }
        if (slm_chat_user(engine, line) != 0) {
            fprintf(stderr, "Ошибка: %s\n", slm_error(engine));
            continue;
        }
        printf("Ноки: ");
        slm_result res;
        if (slm_chat_generate(engine, &params, stream_to_stdout, NULL, &res) !=
            0) {
            fprintf(stderr, "\nОшибка генерации: %s\n", slm_error(engine));
            slm_chat_reset(engine);
            continue;
        }
        double tps = res.seconds > 0 ? res.generated_tokens / res.seconds : 0.0;
        printf(
            "\n[%d токенов, %.2f с, %.1f ток/с, ctx %d%s]\n\n",
            res.generated_tokens, res.seconds, tps, res.context_tokens,
            res.trimmed_history ? ", история обрезана" : "");
    }
    slm_free(engine);
    return 0;
}
