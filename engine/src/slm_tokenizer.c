#include "slm_tokenizer.h"

#include <limits.h>
#include <string.h>

#include "../include/slm_format.h"

static const char *SLM_SPECIALS[4] = {"<|bos|>", "<|eos|>", "<|user|>",
                                      "<|bot|>"};

static uint32_t slm_hash_pair(uint32_t left, uint32_t right) {
    uint32_t h = left * 2654435761u ^ right * 2246822519u;
    h ^= h >> 13;
    h *= 3266489917u;
    h ^= h >> 16;
    return h;
}

static int slm_tok_table_insert(slm_tokenizer *tok, uint32_t left,
                                uint32_t right, int32_t rank) {
    uint32_t key = ((left & 0xFFFu) << 12) | (right & 0xFFFu);
    uint32_t idx = slm_hash_pair(left, right) & tok->table_mask;
    for (uint32_t probe = 0; probe < tok->table_size; probe++) {
        if (tok->ht_keys[idx] == 0xFFFFFFFFu) {
            tok->ht_keys[idx] = key;
            tok->ht_vals[idx] = rank;
            return 0;
        }
        if (tok->ht_keys[idx] == key) {
            return -1;
        }
        idx = (idx + 1u) & tok->table_mask;
    }
    return -1;
}

static int slm_tok_table_find(const slm_tokenizer *tok, uint32_t left,
                              uint32_t right, int32_t *rank_out) {
    uint32_t key = ((left & 0xFFFu) << 12) | (right & 0xFFFu);
    uint32_t idx = slm_hash_pair(left, right) & tok->table_mask;
    for (uint32_t probe = 0; probe < tok->table_size; probe++) {
        uint32_t k = tok->ht_keys[idx];
        if (k == 0xFFFFFFFFu) {
            return 0;
        }
        if (k == key) {
            *rank_out = tok->ht_vals[idx];
            return 1;
        }
        idx = (idx + 1u) & tok->table_mask;
    }
    return 0;
}

int slm_tok_token_bytes(const slm_tokenizer *tok, int token_id,
                        const uint8_t **bytes, uint32_t *len) {
    if (tok == NULL || token_id < 0 || (uint32_t)token_id >= tok->n_tokens) {
        return -1;
    }
    uint32_t start = tok->offsets[token_id];
    uint32_t end = tok->offsets[token_id + 1];
    if (end < start || end > tok->strings_bytes) {
        return -1;
    }
    *bytes = tok->strings + start;
    *len = end - start;
    return 0;
}

int slm_tok_is_special(int token_id) {
    return token_id >= 0 && token_id < 4;
}

int slm_tok_init(slm_tokenizer *tok, const uint8_t *blob, size_t blob_size,
                 slm_arena *arena) {
    memset(tok, 0, sizeof(*tok));
    if (blob == NULL || blob_size < SLM_TOKENIZER_HEADER_SIZE) {
        return -1;
    }
    if (memcmp(blob + SLM_K_MAGIC, SLM_TOKENIZER_MAGIC, 4) != 0) {
        return -1;
    }
    if (slm_rd_u32(blob + SLM_K_VERSION) != SLM_TOKENIZER_VERSION) {
        return -1;
    }
    uint32_t n_tokens = slm_rd_u32(blob + SLM_K_NTOKENS);
    uint32_t n_merges = slm_rd_u32(blob + SLM_K_NMERGES);
    uint32_t offsets_bytes = slm_rd_u32(blob + SLM_K_OFFSETS_BYTES);
    uint32_t strings_bytes = slm_rd_u32(blob + SLM_K_STRINGS_BYTES);
    uint32_t merges_bytes = slm_rd_u32(blob + SLM_K_MERGES_BYTES);
    if (n_tokens != 4096 || n_merges + SLM_TOK_FIRST_MERGE != n_tokens) {
        return -1;
    }
    if (offsets_bytes != (n_tokens + 1u) * 4u ||
        merges_bytes != n_merges * 8u) {
        return -1;
    }
    size_t need = (size_t)SLM_K_BASE + offsets_bytes + strings_bytes +
                  merges_bytes;
    if (need > blob_size) {
        return -1;
    }

    tok->strings = blob + SLM_K_BASE + offsets_bytes;
    tok->strings_bytes = strings_bytes;
    tok->n_tokens = n_tokens;
    tok->n_merges = n_merges;

    tok->offsets = (uint32_t *)slm_arena_alloc(
        arena, ((size_t)n_tokens + 1u) * sizeof(uint32_t), 64);
    tok->merges = (uint32_t *)slm_arena_alloc(
        arena, (size_t)n_merges * 2u * sizeof(uint32_t), 64);
    if (tok->offsets == NULL || tok->merges == NULL) {
        return -1;
    }
    for (uint32_t i = 0; i <= n_tokens; i++) {
        tok->offsets[i] = slm_rd_u32(blob + SLM_K_BASE + (size_t)i * 4u);
    }
    if (tok->offsets[0] != 0 || tok->offsets[n_tokens] != strings_bytes) {
        return -1;
    }
    const uint8_t *merges_src = blob + SLM_K_BASE + offsets_bytes + strings_bytes;
    for (uint32_t i = 0; i < n_merges * 2u; i++) {
        tok->merges[i] = slm_rd_u32(merges_src + (size_t)i * 4u);
    }

    uint32_t table_size = 1024u;
    while (table_size < n_merges * 2u) {
        table_size <<= 1u;
    }
    tok->table_size = table_size;
    tok->table_mask = table_size - 1u;
    tok->ht_keys = (uint32_t *)slm_arena_alloc(
        arena, (size_t)table_size * sizeof(uint32_t), 64);
    tok->ht_vals = (int32_t *)slm_arena_alloc(
        arena, (size_t)table_size * sizeof(int32_t), 64);
    if (tok->ht_keys == NULL || tok->ht_vals == NULL) {
        return -1;
    }
    memset(tok->ht_keys, 0xFF, (size_t)table_size * sizeof(uint32_t));
    for (uint32_t i = 0; i < n_merges; i++) {
        uint32_t left = tok->merges[2u * i];
        uint32_t right = tok->merges[2u * i + 1u];
        if (left >= SLM_TOK_FIRST_MERGE + i || right >= SLM_TOK_FIRST_MERGE + i) {
            return -1;
        }
        if (slm_tok_table_insert(tok, left, right, (int32_t)i) != 0) {
            return -1;
        }
    }

    for (uint32_t i = 0; i < 4; i++) {
        const uint8_t *b;
        uint32_t len;
        if (slm_tok_token_bytes(tok, (int)i, &b, &len) != 0) {
            return -1;
        }
        if (len != strlen(SLM_SPECIALS[i]) ||
            memcmp(b, SLM_SPECIALS[i], len) != 0) {
            return -1;
        }
    }
    for (uint32_t b = 0; b < 256; b++) {
        const uint8_t *bytes;
        uint32_t len;
        if (slm_tok_token_bytes(tok, (int)(SLM_TOK_BASE + b), &bytes, &len) != 0) {
            return -1;
        }
        if (len != 1u || bytes[0] != (uint8_t)b) {
            return -1;
        }
    }
    for (uint32_t i = 0; i < n_merges; i++) {
        const uint8_t *lb;
        const uint8_t *rb;
        const uint8_t *mb;
        uint32_t ll, rl, ml;
        if (slm_tok_token_bytes(tok, (int)tok->merges[2u * i], &lb, &ll) != 0 ||
            slm_tok_token_bytes(tok, (int)tok->merges[2u * i + 1u], &rb, &rl) != 0 ||
            slm_tok_token_bytes(tok, (int)(SLM_TOK_FIRST_MERGE + i), &mb, &ml) != 0) {
            return -1;
        }
        if (ll + rl != ml || memcmp(lb, mb, ll) != 0 ||
            memcmp(rb, mb + ll, rl) != 0) {
            return -1;
        }
    }
    return 0;
}

int slm_tok_encode(const slm_tokenizer *tok, const char *text, int text_len,
                   int *out_ids, int max_ids, int *scratch, int scratch_cap) {
    if (tok == NULL || text == NULL || out_ids == NULL || scratch == NULL) {
        return -1;
    }
    if (text_len < 0 || text_len > scratch_cap || text_len > SLM_TOK_MAX_BYTES) {
        return -1;
    }
    for (int i = 0; i < text_len; i++) {
        scratch[i] = (int)SLM_TOK_BASE + (int)(uint8_t)text[i];
    }
    int n = text_len;
    while (n >= 2) {
        int best_rank = INT_MAX;
        uint32_t best_left = 0, best_right = 0;
        for (int i = 0; i + 1 < n; i++) {
            int32_t rank = 0;
            if (slm_tok_table_find(tok, (uint32_t)scratch[i],
                                   (uint32_t)scratch[i + 1], &rank)) {
                if ((int)rank < best_rank) {
                    best_rank = (int)rank;
                    best_left = (uint32_t)scratch[i];
                    best_right = (uint32_t)scratch[i + 1];
                }
            }
        }
        if (best_rank == INT_MAX) {
            break;
        }
        int w = 0;
        int i = 0;
        int new_id = (int)SLM_TOK_FIRST_MERGE + best_rank;
        while (i < n) {
            if (i + 1 < n && (uint32_t)scratch[i] == best_left &&
                (uint32_t)scratch[i + 1] == best_right) {
                scratch[w++] = new_id;
                i += 2;
            } else {
                scratch[w++] = scratch[i++];
            }
        }
        n = w;
    }
    if (n > max_ids) {
        return -1;
    }
    for (int i = 0; i < n; i++) {
        out_ids[i] = scratch[i];
    }
    return n;
}

int slm_tok_decode(const slm_tokenizer *tok, const int *ids, int n_ids,
                   char *out_utf8, int out_cap) {
    if (tok == NULL || ids == NULL || out_utf8 == NULL || out_cap <= 0) {
        return -1;
    }
    int used = 0;
    for (int i = 0; i < n_ids; i++) {
        int id = ids[i];
        if (id < 0 || (uint32_t)id >= tok->n_tokens) {
            return -1;
        }
        if (slm_tok_is_special(id)) {
            continue;
        }
        const uint8_t *b;
        uint32_t len;
        if (slm_tok_token_bytes(tok, id, &b, &len) != 0) {
            return -1;
        }
        if ((int)len > out_cap - used - 1) {
            return -1;
        }
        memcpy(out_utf8 + used, b, len);
        used += (int)len;
    }
    out_utf8[used] = '\0';
    return used;
}

static void slm_utf8_flush_out(slm_utf8_stream *s) {
    if (s->out_len > 0 && s->cb != NULL) {
        s->cb(s->user, s->out, s->out_len);
    }
    s->out_len = 0;
}

static void slm_utf8_emit(slm_utf8_stream *s, const uint8_t *bytes, int len) {
    if (len <= 0) {
        return;
    }
    if (s->out_len + len > (int)sizeof(s->out)) {
        slm_utf8_flush_out(s);
    }
    memcpy(s->out + s->out_len, bytes, (size_t)len);
    s->out_len += len;
    if (s->out_len >= 192) {
        slm_utf8_flush_out(s);
    }
}

static void slm_utf8_emit_replacement(slm_utf8_stream *s) {
    static const uint8_t repl[3] = {0xEF, 0xBF, 0xBD};
    s->replacements++;
    slm_utf8_emit(s, repl, 3);
}

void slm_utf8_stream_init(slm_utf8_stream *s, slm_token_cb cb, void *user) {
    memset(s, 0, sizeof(*s));
    s->cb = cb;
    s->user = user;
}

static int slm_utf8_cont_ok(const slm_utf8_stream *s, uint8_t b) {
    if ((b & 0xC0u) != 0x80u) {
        return 0;
    }
    if (s->pending_len == 1) {
        uint8_t lead = s->pending[0];
        if (lead == 0xE0u) {
            return b >= 0xA0u;
        }
        if (lead == 0xEDu) {
            return b <= 0x9Fu;
        }
        if (lead == 0xF0u) {
            return b >= 0x90u;
        }
        if (lead == 0xF4u) {
            return b <= 0x8Fu;
        }
    }
    return 1;
}

void slm_utf8_stream_feed_byte(slm_utf8_stream *s, uint8_t byte) {
    for (;;) {
        if (s->pending_len == 0) {
            if (byte < 0x80u) {
                slm_utf8_emit(s, &byte, 1);
                return;
            }
            if (byte >= 0xC2u && byte <= 0xDFu) {
                s->expected = 2;
            } else if (byte >= 0xE0u && byte <= 0xEFu) {
                s->expected = 3;
            } else if (byte >= 0xF0u && byte <= 0xF4u) {
                s->expected = 4;
            } else {
                slm_utf8_emit_replacement(s);
                return;
            }
            s->pending[0] = byte;
            s->pending_len = 1;
            return;
        }
        if (!slm_utf8_cont_ok(s, byte)) {
            slm_utf8_emit_replacement(s);
            s->pending_len = 0;
            continue;
        }
        s->pending[s->pending_len++] = byte;
        if (s->pending_len == s->expected) {
            slm_utf8_emit(s, s->pending, s->pending_len);
            s->pending_len = 0;
        }
        return;
    }
}

void slm_utf8_stream_feed_bytes(slm_utf8_stream *s, const uint8_t *data,
                                int len) {
    for (int i = 0; i < len; i++) {
        slm_utf8_stream_feed_byte(s, data[i]);
    }
}

void slm_utf8_stream_feed_token(slm_utf8_stream *s, const slm_tokenizer *tok,
                                int token_id) {
    if (slm_tok_is_special(token_id)) {
        return;
    }
    const uint8_t *bytes;
    uint32_t len;
    if (slm_tok_token_bytes(tok, token_id, &bytes, &len) != 0) {
        return;
    }
    slm_utf8_stream_feed_bytes(s, bytes, (int)len);
}

void slm_utf8_stream_flush(slm_utf8_stream *s) {
    slm_utf8_flush_out(s);
}

void slm_utf8_stream_finish(slm_utf8_stream *s) {
    if (s->pending_len > 0) {
        slm_utf8_emit_replacement(s);
        s->pending_len = 0;
    }
    slm_utf8_flush_out(s);
}
