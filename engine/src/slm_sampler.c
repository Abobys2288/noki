#include "slm_internal.h"

#include <math.h>
#include <string.h>
#include <time.h>

static int slm_cand_greater(const slm_cand *a, const slm_cand *b) {
    if (a->logit > b->logit) {
        return 1;
    }
    if (a->logit < b->logit) {
        return 0;
    }
    return a->id < b->id;
}

static int slm_cand_worse(const slm_cand *a, const slm_cand *b) {
    if (a->logit < b->logit) {
        return 1;
    }
    if (a->logit > b->logit) {
        return 0;
    }
    return a->id > b->id;
}

static void slm_heap_sift(slm_cand *a, int start, int end) {
    int root = start;
    while (root * 2 + 1 < end) {
        int child = root * 2 + 1;
        if (child + 1 < end && slm_cand_greater(&a[child + 1], &a[child])) {
            child++;
        }
        if (slm_cand_greater(&a[child], &a[root])) {
            slm_cand tmp = a[root];
            a[root] = a[child];
            a[child] = tmp;
            root = child;
        } else {
            return;
        }
    }
}

static void slm_minheap_sift(slm_cand *a, int start, int end) {
    int root = start;
    while (root * 2 + 1 < end) {
        int child = root * 2 + 1;
        if (child + 1 < end && slm_cand_worse(&a[child + 1], &a[child])) {
            child++;
        }
        if (slm_cand_worse(&a[child], &a[root])) {
            slm_cand tmp = a[root];
            a[root] = a[child];
            a[child] = tmp;
            root = child;
        } else {
            return;
        }
    }
}

static void slm_sort_cands(slm_cand *a, int n) {
    for (int start = n / 2 - 1; start >= 0; start--) {
        slm_heap_sift(a, start, n);
    }
    for (int end = n - 1; end > 0; end--) {
        slm_cand tmp = a[0];
        a[0] = a[end];
        a[end] = tmp;
        slm_heap_sift(a, 0, end);
    }
    /* heapsort дал возрастание — разворачиваем в убывание */
    for (int i = 0, j = n - 1; i < j; i++, j--) {
        slm_cand tmp = a[i];
        a[i] = a[j];
        a[j] = tmp;
    }
}

void slm_rng_seed(slm_engine *e, uint64_t seed) {
    if (seed == 0) {
        uint64_t t = (uint64_t)time(NULL);
        uint64_t p = (uint64_t)(uintptr_t)e;
        seed = t * 0x9E3779B97F4A7C15ULL ^ p ^ ((uint64_t)clock() << 17);
    }
    if (seed == 0) {
        seed = 0x9E3779B97F4A7C15ULL;
    }
    e->rng = seed;
}

uint64_t slm_rng_next(slm_engine *e) {
    uint64_t x = e->rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    e->rng = x;
    return x * 2685821657736338717ULL;
}

static float slm_rng_float(slm_engine *e) {
    return (float)((slm_rng_next(e) >> 11) * (1.0 / 9007199254740992.0));
}

int slm_sample_token(slm_engine *e, const slm_params *p, const float *logits) {
    const int n = (int)e->vocab_size;
    int last_n = p->repetition_last_n;
    if (last_n < 0) {
        last_n = 0;
    }
    if (last_n > 128) {
        last_n = 128;
    }
    int touched[128];
    int n_touched = 0;
    if (p->repetition_penalty > 1.0001f && last_n > 0 && e->hist_len > 0) {
        int start = e->hist_len - last_n;
        if (start < 0) {
            start = 0;
        }
        for (int i = start; i < e->hist_len; i++) {
            int id = e->hist[i];
            if (id < 0 || id >= n || e->seen[id]) {
                continue;
            }
            e->seen[id] = 1;
            touched[n_touched++] = id;
            float v = ((float *)logits)[id];
            if (v > 0.0f) {
                ((float *)logits)[id] = v / p->repetition_penalty;
            } else {
                ((float *)logits)[id] = v * p->repetition_penalty;
            }
        }
    }

    int best_id = 0;
    if (p->temperature <= 0.0f) {
        float best = logits[0];
        for (int i = 1; i < n; i++) {
            if (logits[i] > best) {
                best = logits[i];
                best_id = i;
            }
        }
        for (int i = 0; i < n_touched; i++) {
            e->seen[touched[i]] = 0;
        }
        return best_id;
    }

    int k = p->top_k > 0 ? p->top_k : n;
    if (k > n) {
        k = n;
    }
    float inv_temp = 1.0f / p->temperature;
    if (k < n) {
        for (int i = 0; i < k; i++) {
            e->cands[i].id = i;
            e->cands[i].logit = logits[i];
        }
        for (int start = k / 2 - 1; start >= 0; start--) {
            slm_minheap_sift(e->cands, start, k);
        }
        for (int i = k; i < n; i++) {
            float v = logits[i];
            if (v > e->cands[0].logit) {
                e->cands[0].id = i;
                e->cands[0].logit = v;
                slm_minheap_sift(e->cands, 0, k);
            }
        }
        for (int i = 0; i < k; i++) {
            e->cands[i].logit *= inv_temp;
        }
        slm_sort_cands(e->cands, k);
    } else {
        for (int i = 0; i < n; i++) {
            e->cands[i].id = i;
            e->cands[i].logit = logits[i] * inv_temp;
        }
        slm_sort_cands(e->cands, n);
    }

    float maxv = e->cands[0].logit;
    float sum = 0.0f;
    for (int i = 0; i < k; i++) {
        float ex = expf(e->cands[i].logit - maxv);
        e->cands[i].logit = ex;
        sum += ex;
    }
    int keep = k;
    if (p->top_p > 0.0f && p->top_p < 1.0f && sum > 0.0f) {
        float acc = 0.0f;
        for (int i = 0; i < k; i++) {
            acc += e->cands[i].logit;
            if (acc >= p->top_p * sum) {
                keep = i + 1;
                break;
            }
        }
    }
    float total = 0.0f;
    for (int i = 0; i < keep; i++) {
        total += e->cands[i].logit;
    }
    if (total <= 0.0f) {
        for (int i = 0; i < n_touched; i++) {
            e->seen[touched[i]] = 0;
        }
        return e->cands[0].id;
    }
    float r = slm_rng_float(e) * total;
    float acc = 0.0f;
    int chosen = e->cands[keep - 1].id;
    for (int i = 0; i < keep; i++) {
        acc += e->cands[i].logit;
        if (r <= acc) {
            chosen = e->cands[i].id;
            break;
        }
    }
    for (int i = 0; i < n_touched; i++) {
        e->seen[touched[i]] = 0;
    }
    return chosen;
}