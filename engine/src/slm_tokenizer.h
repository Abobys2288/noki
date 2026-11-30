#ifndef SLM_TOKENIZER_H
#define SLM_TOKENIZER_H

#include <stdint.h>

#include "slm_arena.h"
#include "../include/slm.h"

#define SLM_TOK_BASE 4u
#define SLM_TOK_FIRST_MERGE 260u
#define SLM_TOK_MAX_BYTES 4096
#define SLM_TOK_MAX_IDS 4096

typedef struct slm_tokenizer {
    const uint8_t *strings;
    uint32_t strings_bytes;
    uint32_t n_tokens;
    uint32_t n_merges;
    uint32_t *offsets; /* n_tokens + 1 */
    uint32_t *merges;  /* 2 * n_merges */
    uint32_t table_size;
    uint32_t table_mask;
    uint32_t *ht_keys;
    int32_t *ht_vals;
} slm_tokenizer;

typedef struct slm_utf8_stream {
    slm_token_cb cb;
    void *user;
    uint8_t pending[4];
    int pending_len;
    int expected;
    char out[256];
    int out_len;
    int replacements;
} slm_utf8_stream;

int slm_tok_init(slm_tokenizer *tok, const uint8_t *blob, size_t blob_size,
                 slm_arena *arena);
int slm_tok_encode(const slm_tokenizer *tok, const char *text, int text_len,
                   int *out_ids, int max_ids, int *scratch, int scratch_cap);
int slm_tok_token_bytes(const slm_tokenizer *tok, int token_id,
                        const uint8_t **bytes, uint32_t *len);
int slm_tok_decode(const slm_tokenizer *tok, const int *ids, int n_ids,
                   char *out_utf8, int out_cap);
int slm_tok_is_special(int token_id);

void slm_utf8_stream_init(slm_utf8_stream *s, slm_token_cb cb, void *user);
void slm_utf8_stream_feed_byte(slm_utf8_stream *s, uint8_t byte);
void slm_utf8_stream_feed_bytes(slm_utf8_stream *s, const uint8_t *data,
                                int len);
void slm_utf8_stream_feed_token(slm_utf8_stream *s, const slm_tokenizer *tok,
                                int token_id);
/* Сбросить наружу только уже завершённые UTF-8 последовательности
 * (незавершённый многобайтовый хвост остаётся до следующего токена). */
void slm_utf8_stream_flush(slm_utf8_stream *s);
void slm_utf8_stream_finish(slm_utf8_stream *s);

#endif
