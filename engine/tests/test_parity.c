#include "slm.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rd32(const unsigned char *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static int parse_args(int argc, char **argv, const char **model,
                      const char **ref, double *min_cos, double *max_diff) {
    *model = "../export/out/noki-26m.bin";
    *ref = "tests/ref.bin";
    *min_cos = 0.9999;
    *max_diff = 0.02;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            *model = argv[++i];
        } else if (strcmp(argv[i], "--ref") == 0 && i + 1 < argc) {
            *ref = argv[++i];
        } else if (strcmp(argv[i], "--min-cos") == 0 && i + 1 < argc) {
            *min_cos = atof(argv[++i]);
        } else if (strcmp(argv[i], "--max-diff") == 0 && i + 1 < argc) {
            *max_diff = atof(argv[++i]);
        } else {
            fprintf(stderr, "Неизвестный аргумент: %s\n", argv[i]);
            return -1;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *model_path;
    const char *ref_path;
    double min_cos;
    double max_diff;
    if (parse_args(argc, argv, &model_path, &ref_path, &min_cos, &max_diff) !=
        0) {
        return 2;
    }
    char err[512];
    slm_engine *e = NULL;
    if (slm_load(model_path, 1, &e, err, sizeof(err)) != 0) {
        fprintf(stderr, "Ошибка загрузки модели: %s\n", err);
        return 2;
    }
    slm_model_info info;
    slm_model_info_get(e, &info);

    FILE *f = fopen(ref_path, "rb");
    if (f == NULL) {
        fprintf(stderr, "Не открывается reference: %s\n", ref_path);
        slm_free(e);
        return 2;
    }
    unsigned char head[8 + 6 * 4];
    if (fread(head, 1, sizeof(head), f) != sizeof(head) ||
        memcmp(head, "NKIREF1\0", 8) != 0) {
        fprintf(stderr, "Неверный reference magic\n");
        fclose(f);
        slm_free(e);
        return 2;
    }
    uint32_t version = rd32(head + 8);
    uint32_t prompt_len = rd32(head + 12);
    uint32_t n_tokens = rd32(head + 16);
    uint32_t vocab = rd32(head + 20);
    uint32_t d_model = rd32(head + 24);
    uint32_t n_layers = rd32(head + 28);
    if (version != 1 || vocab != info.vocab_size || d_model != info.d_model ||
        n_layers != info.n_layers || prompt_len == 0 || prompt_len > 65536 ||
        n_tokens > 4096) {
        fprintf(stderr, "Reference не совпадает с моделью\n");
        fclose(f);
        slm_free(e);
        return 2;
    }
    char *prompt = (char *)malloc((size_t)prompt_len + 1);
    uint32_t *ref_tokens = (uint32_t *)malloc((size_t)n_tokens * 4);
    float *ref_logits = (float *)malloc((size_t)vocab * 4);
    if (prompt == NULL || ref_tokens == NULL || ref_logits == NULL) {
        fprintf(stderr, "Нет памяти\n");
        fclose(f);
        free(prompt);
        free(ref_tokens);
        free(ref_logits);
        slm_free(e);
        return 2;
    }
    if (fread(prompt, 1, prompt_len, f) != prompt_len ||
        fread(ref_tokens, 4, n_tokens, f) != n_tokens ||
        fread(ref_logits, 4, vocab, f) != vocab) {
        fprintf(stderr, "Обрезанный reference\n");
        fclose(f);
        free(prompt);
        free(ref_tokens);
        free(ref_logits);
        slm_free(e);
        return 2;
    }
    fclose(f);
    prompt[prompt_len] = '\0';

    int ids[8192];
    int text_n = slm_encode(e, prompt, ids, 8192);
    if (text_n < 0) {
        fprintf(stderr, "C tokenizer failed: %s\n", slm_error(e));
        free(prompt);
        free(ref_tokens);
        free(ref_logits);
        slm_free(e);
        return 2;
    }
    int full_n = text_n + 4;
    int full[8192];
    full[0] = 0;
    full[1] = 2;
    for (int i = 0; i < text_n; i++) {
        full[2 + i] = ids[i];
    }
    full[2 + text_n] = 1;
    full[3 + text_n] = 3;
    if ((uint32_t)full_n != n_tokens) {
        fprintf(stderr, "Длина токенов не совпала: C=%d ref=%u\n", full_n,
                n_tokens);
        free(prompt);
        free(ref_tokens);
        free(ref_logits);
        slm_free(e);
        return 1;
    }
    for (int i = 0; i < full_n; i++) {
        if ((uint32_t)full[i] != ref_tokens[i]) {
            fprintf(stderr, "Токен %d: C=%d ref=%u\n", i, full[i],
                    ref_tokens[i]);
            free(prompt);
            free(ref_tokens);
            free(ref_logits);
            slm_free(e);
            return 1;
        }
    }
    printf("Токенизатор: %d токенов совпали.\n", full_n);

    float *logits = (float *)malloc((size_t)vocab * 4);
    if (logits == NULL) {
        fprintf(stderr, "Нет памяти под логиты\n");
        free(prompt);
        free(ref_tokens);
        free(ref_logits);
        slm_free(e);
        return 2;
    }
    if (slm_debug_logits(e, full, full_n, logits) != 0) {
        fprintf(stderr, "C forward failed: %s\n", slm_error(e));
        free(prompt);
        free(ref_tokens);
        free(ref_logits);
        free(logits);
        slm_free(e);
        return 2;
    }

    double dot = 0.0, na = 0.0, nb = 0.0, maxd = 0.0;
    int top1 = 0;
    for (uint32_t i = 0; i < vocab; i++) {
        double a = ref_logits[i];
        double b = logits[i];
        dot += a * b;
        na += a * a;
        nb += b * b;
        double d = fabs(a - b);
        if (d > maxd) {
            maxd = d;
        }
        if (!isfinite(a) || !isfinite(b)) {
            fprintf(stderr, "NaN/Inf в логитах\n");
            free(prompt);
            free(ref_tokens);
            free(ref_logits);
            free(logits);
            slm_free(e);
            return 1;
        }
    }
    double cos = dot / (sqrt(na) * sqrt(nb) + 1e-30);
    int ref_top1 = 0;
    int c_top1 = 0;
    for (uint32_t i = 1; i < vocab; i++) {
        if (ref_logits[i] > ref_logits[ref_top1]) {
            ref_top1 = (int)i;
        }
        if (logits[i] > logits[c_top1]) {
            c_top1 = (int)i;
        }
    }
    if (ref_top1 == c_top1) {
        top1 = 1;
    }

    /* top-10 overlap */
    int rt[10], ct[10];
    for (int k = 0; k < 10; k++) {
        rt[k] = -1;
        ct[k] = -1;
        for (uint32_t i = 0; i < vocab; i++) {
            int used = 0;
            for (int j = 0; j < k; j++) {
                if (rt[j] == (int)i) {
                    used = 1;
                }
            }
            if (used) {
                continue;
            }
            if (rt[k] < 0 || ref_logits[i] > ref_logits[rt[k]]) {
                rt[k] = (int)i;
            }
        }
        for (uint32_t i = 0; i < vocab; i++) {
            int used = 0;
            for (int j = 0; j < k; j++) {
                if (ct[j] == (int)i) {
                    used = 1;
                }
            }
            if (used) {
                continue;
            }
            if (ct[k] < 0 || logits[i] > logits[ct[k]]) {
                ct[k] = (int)i;
            }
        }
    }
    int overlap = 0;
    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            if (rt[i] == ct[j]) {
                overlap++;
            }
        }
    }

    printf("cosine=%.8f  max_abs_diff=%.6f  top1=%d  top10_overlap=%d/10\n",
           cos, maxd, top1, overlap);
    printf("ref_top1=%d c_top1=%d\n", ref_top1, c_top1);
    for (uint32_t i = 0; i < 5; i++) {
        printf("  logit[%u]: ref=%.6f c=%.6f\n", i, ref_logits[i], logits[i]);
    }

    int ok = cos >= min_cos && maxd <= max_diff && top1;
    if (!ok) {
        fprintf(stderr,
                "PARITY FAILED (требуется cos>=%.6f, max_diff<=%.6f, top1)\n",
                min_cos, max_diff);
    } else {
        printf("PARITY PASSED\n");
    }

    free(prompt);
    free(ref_tokens);
    free(ref_logits);
    free(logits);
    slm_free(e);
    return ok ? 0 : 1;
}
