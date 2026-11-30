#ifndef SLM_FORMAT_H
#define SLM_FORMAT_H

/*
 * Бинарный формат SLM4, version 1.
 * Все числа little-endian. Смещения — абсолютные от начала файла.
 *
 * [0,128)              SlmHeader
 * [128,128+64*N)       каталог тензоров
 * [tok_offset,+tok_size) tokenizer blob
 * [data_offset,EOF)    тензорные данные (4096-aligned)
 */

#include <stdint.h>
#include <string.h>

#define SLM_MAGIC "SLM4"
#define SLM_VERSION 1u
#define SLM_HEADER_SIZE 128u
#define SLM_DIR_ENTRY_SIZE 64u
#define SLM_TOKENIZER_MAGIC "TKN1"
#define SLM_TOKENIZER_VERSION 1u
#define SLM_TOKENIZER_HEADER_SIZE 32u

#define SLM_DTYPE_F32 0u
#define SLM_DTYPE_F16 1u
#define SLM_DTYPE_Q4_0 2u
#define SLM_DTYPE_Q8_0 3u
#define SLM_DTYPE_TQ2 4u

#define SLM_Q4_BLOCK_SIZE 18u
#define SLM_Q8_BLOCK_SIZE 34u
#define SLM_TQ2_BLOCK_SIZE 10u
#define SLM_QK 32u

#define SLM_FLAG_TIED 1u
#define SLM_FLAG_BYTE_BPE 2u
#define SLM_FLAG_QK_NORM 4u
#define SLM_FLAG_SHORT_CONV 8u
#define SLM_FLAG_SUB_LN 16u
#define SLM_FLAG_V_RESID 32u

/* Смещения полей заголовка. */
#define SLM_H_MAGIC 0u
#define SLM_H_VERSION 4u
#define SLM_H_FLAGS 8u
#define SLM_H_MODEL_TYPE 12u
#define SLM_H_VOCAB 16u
#define SLM_H_DMODEL 20u
#define SLM_H_NLAYERS 24u
#define SLM_H_NHEADS 28u
#define SLM_H_NKVHEADS 32u
#define SLM_H_HEADDIM 36u
#define SLM_H_FFN 40u
#define SLM_H_MAXSEQ 44u
#define SLM_H_ROPE_THETA 48u
#define SLM_H_RMS_EPS 52u
#define SLM_H_BOS 56u
#define SLM_H_EOS 60u
#define SLM_H_USER 64u
#define SLM_H_BOT 68u
#define SLM_H_TOK_OFFSET 72u
#define SLM_H_TOK_SIZE 80u
#define SLM_H_DIR_OFFSET 88u
#define SLM_H_TENSOR_COUNT 96u
#define SLM_H_RESERVED0 100u
#define SLM_H_DATA_OFFSET 104u
#define SLM_H_FILE_SIZE 112u
#define SLM_H_RESERVED1 120u

/* Поля записи каталога. */
#define SLM_T_NAME 0u
#define SLM_T_DTYPE 32u
#define SLM_T_NDIMS 33u
#define SLM_T_DIMS 36u
#define SLM_T_OFFSET 52u
#define SLM_T_NBYTES 60u

/* Поля tokenizer blob. */
#define SLM_K_MAGIC 0u
#define SLM_K_VERSION 4u
#define SLM_K_NTOKENS 8u
#define SLM_K_NMERGES 12u
#define SLM_K_OFFSETS_BYTES 16u
#define SLM_K_STRINGS_BYTES 20u
#define SLM_K_MERGES_BYTES 24u
#define SLM_K_FLAGS 28u
#define SLM_K_BASE 32u

static inline uint32_t slm_rd_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline uint64_t slm_rd_u64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static inline float slm_rd_f32(const uint8_t *p) {
    float v;
    memcpy(&v, p, 4);
    return v;
}

static inline uint16_t slm_rd_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static inline void slm_wr_u32(uint8_t *p, uint32_t v) {
    memcpy(p, &v, 4);
}

static inline size_t slm_align_up(size_t v, size_t a) {
    return (v + a - 1u) / a * a;
}

#endif