#include "slm_internal.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

typedef struct slm_dir_entry {
    char name[33];
    uint32_t dtype;
    uint32_t ne0;
    uint32_t ne1;
    uint32_t nbytes;
    uint64_t offset;
} slm_dir_entry;

/* 0 в slm_load() означает «все доступные ядра»; в WASM потоков всё равно
 * нет, поэтому там честно возвращаем 1. */
static int slm_detect_hw_threads(void) {
#if defined(__EMSCRIPTEN__)
    return 1;
#elif defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwNumberOfProcessors > 0 ? (int)si.dwNumberOfProcessors : 1;
#elif defined(_SC_NPROCESSORS_ONLN)
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
#else
    return 1;
#endif
}

void slm_set_error(char *buf, size_t len, const char *fmt, ...) {
    if (buf == NULL || len == 0) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, len, fmt, ap);
    va_end(ap);
}

#if defined(__EMSCRIPTEN__)
/* В браузере файлы не mmap-ятся: модель уже лежит в wasm-heap,
 * а slm_load_memory() подключает её напрямую. */
int slm_map_file(const char *path, slm_map *map, char *err, size_t errlen) {
    (void)path;
    memset(map, 0, sizeof(*map));
    slm_set_error(err, errlen, "Файловый ввод в WASM не используется");
    return -1;
}

void slm_unmap_file(slm_map *map) {
    if (map != NULL) {
        memset(map, 0, sizeof(*map));
    }
}
#elif defined(_WIN32)
int slm_map_file(const char *path, slm_map *map, char *err, size_t errlen) {
    memset(map, 0, sizeof(*map));
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path, -1, NULL, 0);
    if (wlen <= 0) {
        slm_set_error(err, errlen, "Не удалось преобразовать путь в UTF-16");
        return -1;
    }
    wchar_t *wpath = (wchar_t *)malloc((size_t)wlen * sizeof(wchar_t));
    if (wpath == NULL) {
        slm_set_error(err, errlen, "Нет памяти под путь");
        return -1;
    }
    MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, wlen);
    HANDLE file = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ, NULL,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    free(wpath);
    if (file == INVALID_HANDLE_VALUE) {
        slm_set_error(err, errlen, "Не удалось открыть файл модели: %s", path);
        return -1;
    }
    LARGE_INTEGER li;
    if (!GetFileSizeEx(file, &li) || li.QuadPart <= 0) {
        CloseHandle(file);
        slm_set_error(err, errlen, "Не удалось получить размер файла модели");
        return -1;
    }
    if ((uint64_t)li.QuadPart > (uint64_t)SIZE_MAX) {
        CloseHandle(file);
        slm_set_error(err, errlen, "Файл модели слишком большой для 32-bit");
        return -1;
    }
    HANDLE mapping =
        CreateFileMappingW(file, NULL, PAGE_READONLY, 0, 0, NULL);
    if (mapping == NULL) {
        CloseHandle(file);
        slm_set_error(err, errlen, "CreateFileMapping не удался");
        return -1;
    }
    void *data = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    if (data == NULL) {
        CloseHandle(mapping);
        CloseHandle(file);
        slm_set_error(err, errlen, "MapViewOfFile не удался");
        return -1;
    }
    map->file = file;
    map->mapping = mapping;
    map->data = (const uint8_t *)data;
    map->size = (size_t)li.QuadPart;
    return 0;
}

void slm_unmap_file(slm_map *map) {
    if (map == NULL) {
        return;
    }
    if (map->data != NULL) {
        UnmapViewOfFile((LPCVOID)map->data);
    }
    if (map->mapping != NULL) {
        CloseHandle((HANDLE)map->mapping);
    }
    if (map->file != NULL) {
        CloseHandle((HANDLE)map->file);
    }
    memset(map, 0, sizeof(*map));
}
#else
int slm_map_file(const char *path, slm_map *map, char *err, size_t errlen) {
    memset(map, 0, sizeof(*map));
    map->fd = -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        slm_set_error(err, errlen, "Не удалось открыть файл модели: %s", path);
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        slm_set_error(err, errlen, "Не удалось получить размер файла модели");
        return -1;
    }
    size_t size = (size_t)st.st_size;
    void *data = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (data == MAP_FAILED) {
        close(fd);
        slm_set_error(err, errlen, "mmap не удался");
        return -1;
    }
    map->fd = fd;
    map->data = (const uint8_t *)data;
    map->size = size;
    return 0;
}

void slm_unmap_file(slm_map *map) {
    if (map == NULL) {
        return;
    }
    if (map->data != NULL) {
        munmap((void *)map->data, map->size);
    }
    if (map->fd >= 0) {
        close(map->fd);
    }
    memset(map, 0, sizeof(*map));
    map->fd = -1;
}
#endif

static uint32_t slm_dtype_size_blocks(uint32_t dtype, uint32_t ne0,
                                      uint32_t ne1, uint32_t *out) {
    uint64_t nbytes = 0;
    if (dtype == SLM_DTYPE_F32) {
        nbytes = (uint64_t)ne0 * ne1 * 4u;
    } else if (dtype == SLM_DTYPE_F16) {
        nbytes = (uint64_t)ne0 * ne1 * 2u;
    } else if (dtype == SLM_DTYPE_Q4_0) {
        if (ne0 % 32u != 0) {
            return 0;
        }
        nbytes = (uint64_t)ne1 * (ne0 / 32u) * SLM_Q4_BLOCK_SIZE;
    } else if (dtype == SLM_DTYPE_Q8_0) {
        if (ne0 % 32u != 0) {
            return 0;
        }
        nbytes = (uint64_t)ne1 * (ne0 / 32u) * SLM_Q8_BLOCK_SIZE;
    } else if (dtype == SLM_DTYPE_TQ2) {
        if (ne0 % 32u != 0) {
            return 0;
        }
        nbytes = (uint64_t)ne1 * (ne0 / 32u) * SLM_TQ2_BLOCK_SIZE;
    } else {
        return 0;
    }
    if (nbytes > 0xFFFFFFFFu) {
        return 0;
    }
    *out = (uint32_t)nbytes;
    return 1;
}

static int slm_parse_directory(const uint8_t *base, size_t size,
                               uint64_t dir_offset, uint32_t count,
                               slm_dir_entry *entries, char *err,
                               size_t errlen) {
    if (count > 512) {
        slm_set_error(err, errlen, "Слишком много тензоров: %u", count);
        return -1;
    }
    if (dir_offset > size || (uint64_t)count * SLM_DIR_ENTRY_SIZE >
                                 (uint64_t)size - dir_offset) {
        slm_set_error(err, errlen, "Каталог тензоров выходит за файл");
        return -1;
    }
    for (uint32_t i = 0; i < count; i++) {
        const uint8_t *p = base + dir_offset + (size_t)i * SLM_DIR_ENTRY_SIZE;
        memcpy(entries[i].name, p + SLM_T_NAME, 32);
        entries[i].name[32] = '\0';
        entries[i].dtype = p[SLM_T_DTYPE];
        uint32_t ndims = p[SLM_T_NDIMS];
        if (ndims != 1 && ndims != 2) {
            slm_set_error(err, errlen, "Тензор %s: ndims=%u", entries[i].name,
                          ndims);
            return -1;
        }
        uint32_t d0 = slm_rd_u32(p + SLM_T_DIMS);
        uint32_t d1 = slm_rd_u32(p + SLM_T_DIMS + 4);
        if (ndims == 1) {
            d1 = 1;
        }
        entries[i].ne0 = d0;
        entries[i].ne1 = d1;
        entries[i].offset = slm_rd_u64(p + SLM_T_OFFSET);
        entries[i].nbytes = slm_rd_u32(p + SLM_T_NBYTES);
        uint32_t expected = 0;
        if (!slm_dtype_size_blocks(entries[i].dtype, d0, d1, &expected) ||
            expected != entries[i].nbytes) {
            slm_set_error(err, errlen, "Тензор %s: неверный nbytes",
                          entries[i].name);
            return -1;
        }
        if ((entries[i].offset & 63u) != 0 ||
            entries[i].offset > size ||
            (uint64_t)entries[i].nbytes > (uint64_t)size - entries[i].offset) {
            slm_set_error(err, errlen, "Тензор %s: неверное смещение",
                          entries[i].name);
            return -1;
        }
    }
    return 0;
}

static int slm_find_tensor(const slm_dir_entry *entries, uint32_t count,
                           const char *name, uint32_t dtype, uint32_t ne0,
                           uint32_t ne1, const uint8_t *base,
                           slm_tensor *out, char *err, size_t errlen) {
    for (uint32_t i = 0; i < count; i++) {
        if (strcmp(entries[i].name, name) != 0) {
            continue;
        }
        if (entries[i].dtype != dtype || entries[i].ne0 != ne0 ||
            entries[i].ne1 != ne1) {
            slm_set_error(err, errlen, "Тензор %s: неверные dtype/размеры",
                          name);
            return -1;
        }
        out->data = base + entries[i].offset;
        out->dtype = dtype;
        out->ne0 = ne0;
        out->ne1 = ne1;
        return 0;
    }
    slm_set_error(err, errlen, "В .bin отсутствует тензор %s", name);
    return -1;
}

static int slm_find_weight_tensor(const slm_dir_entry *entries, uint32_t count,
                                  const char *name, uint32_t ne0, uint32_t ne1,
                                  const uint8_t *base, slm_tensor *out,
                                  char *err, size_t errlen) {
    for (uint32_t i = 0; i < count; i++) {
        if (strcmp(entries[i].name, name) != 0) {
            continue;
        }
        if ((entries[i].dtype != SLM_DTYPE_Q4_0 &&
             entries[i].dtype != SLM_DTYPE_TQ2) ||
            entries[i].ne0 != ne0 || entries[i].ne1 != ne1) {
            slm_set_error(err, errlen, "Тензор %s: неверные dtype/размеры",
                          name);
            return -1;
        }
        out->data = base + entries[i].offset;
        out->dtype = entries[i].dtype;
        out->ne0 = ne0;
        out->ne1 = ne1;
        return 0;
    }
    slm_set_error(err, errlen, "В .bin отсутствует тензор %s", name);
    return -1;
}

static int slm_layer_tensor_names(uint32_t i, char *a, char *b, char *c,
                                  char *d, char *e, char *f, char *g, char *h,
                                  char *k, size_t cap) {
    int n1 = snprintf(a, cap, "blk.%u.attn_norm.weight", i);
    int n2 = snprintf(b, cap, "blk.%u.wq.weight", i);
    int n3 = snprintf(c, cap, "blk.%u.wk.weight", i);
    int n4 = snprintf(d, cap, "blk.%u.wv.weight", i);
    int n5 = snprintf(e, cap, "blk.%u.wo.weight", i);
    int n6 = snprintf(f, cap, "blk.%u.ffn_norm.weight", i);
    int n7 = snprintf(g, cap, "blk.%u.w1.weight", i);
    int n8 = snprintf(h, cap, "blk.%u.w3.weight", i);
    int n9 = snprintf(k, cap, "blk.%u.w2.weight", i);
    return (n1 > 0 && n2 > 0 && n3 > 0 && n4 > 0 && n5 > 0 && n6 > 0 &&
            n7 > 0 && n8 > 0 && n9 > 0)
               ? 0
               : -1;
}

/* Разбор модели из уже загруженного буфера. Общий код для нативного mmap
 * и для WASM, где .bin приходит из JS. Владелец буфера — вызывающая сторона. */
static int slm_load_core(slm_engine *e, const uint8_t *base, size_t size,
                         int threads, char *errbuf, size_t errlen) {
    e->threads = 1;
    if (size < SLM_HEADER_SIZE ||
        memcmp(base + SLM_H_MAGIC, SLM_MAGIC, 4) != 0) {
        slm_set_error(errbuf, errlen, "Неверная сигнатура SLM4");
        slm_unmap_file(&e->map);
        free(e);
        return -1;
    }
    if (slm_rd_u32(base + SLM_H_VERSION) != SLM_VERSION) {
        slm_set_error(errbuf, errlen, "Неподдерживаемая версия формата");
        slm_unmap_file(&e->map);
        free(e);
        return -1;
    }
    e->flags = slm_rd_u32(base + SLM_H_FLAGS);
    e->vocab_size = slm_rd_u32(base + SLM_H_VOCAB);
    e->d_model = slm_rd_u32(base + SLM_H_DMODEL);
    e->n_layers = slm_rd_u32(base + SLM_H_NLAYERS);
    e->n_heads = slm_rd_u32(base + SLM_H_NHEADS);
    e->n_kv_heads = slm_rd_u32(base + SLM_H_NKVHEADS);
    e->head_dim = slm_rd_u32(base + SLM_H_HEADDIM);
    e->ffn_hidden = slm_rd_u32(base + SLM_H_FFN);
    e->max_seq_len = slm_rd_u32(base + SLM_H_MAXSEQ);
    e->rope_theta = slm_rd_f32(base + SLM_H_ROPE_THETA);
    e->rms_eps = slm_rd_f32(base + SLM_H_RMS_EPS);
    e->bos_id = (int)slm_rd_u32(base + SLM_H_BOS);
    e->eos_id = (int)slm_rd_u32(base + SLM_H_EOS);
    e->user_id = (int)slm_rd_u32(base + SLM_H_USER);
    e->bot_id = (int)slm_rd_u32(base + SLM_H_BOT);
    uint64_t tok_offset = slm_rd_u64(base + SLM_H_TOK_OFFSET);
    uint64_t tok_size = slm_rd_u64(base + SLM_H_TOK_SIZE);
    uint64_t dir_offset = slm_rd_u64(base + SLM_H_DIR_OFFSET);
    uint32_t tensor_count = slm_rd_u32(base + SLM_H_TENSOR_COUNT);
    uint64_t data_offset = slm_rd_u64(base + SLM_H_DATA_OFFSET);
    uint64_t file_size = slm_rd_u64(base + SLM_H_FILE_SIZE);

    if (file_size != (uint64_t)size) {
        slm_set_error(errbuf, errlen, "file_size в заголовке не совпадает");
        goto fail;
    }
    if (!(e->flags & SLM_FLAG_TIED) || (e->flags & SLM_FLAG_BYTE_BPE) == 0) {
        slm_set_error(errbuf, errlen, "Флаги формата не поддержаны");
        goto fail;
    }
    if (e->vocab_size != 4096 || e->n_layers == 0 ||
        e->n_layers > SLM_MAX_LAYERS || e->n_heads == 0 ||
        e->n_kv_heads == 0 || e->head_dim == 0 ||
        e->d_model != e->n_heads * e->head_dim ||
        e->n_heads % e->n_kv_heads != 0 || e->ffn_hidden % 32u != 0 ||
        e->d_model % 32u != 0) {
        slm_set_error(errbuf, errlen, "Неверные гиперпараметры модели");
        goto fail;
    }
    if (e->max_seq_len < 64 || e->max_seq_len > SLM_HARD_MAX_SEQ) {
        slm_set_error(errbuf, errlen, "Недопустимый max_seq_len");
        goto fail;
    }
    if (e->bos_id != 0 || e->eos_id != 1 || e->user_id != 2 ||
        e->bot_id != 3) {
        slm_set_error(errbuf, errlen, "Неверные ID спецтокенов");
        goto fail;
    }
    e->kv_dim = e->n_kv_heads * e->head_dim;
    if (tok_offset > size || tok_size > size - tok_offset ||
        data_offset > size || tok_offset < SLM_HEADER_SIZE) {
        slm_set_error(errbuf, errlen, "Смещения tokenizer/данных вне файла");
        goto fail;
    }

    slm_dir_entry *entries =
        (slm_dir_entry *)calloc(tensor_count ? tensor_count : 1,
                                sizeof(slm_dir_entry));
    if (entries == NULL) {
        slm_set_error(errbuf, errlen, "Нет памяти под каталог тензоров");
        goto fail;
    }
    if (slm_parse_directory(base, size, dir_offset, tensor_count, entries,
                            e->err, sizeof(e->err)) != 0) {
        slm_set_error(errbuf, errlen, "%s", e->err);
        free(entries);
        goto fail;
    }

    if (slm_find_tensor(entries, tensor_count, "token_embd.weight",
                        SLM_DTYPE_Q8_0, e->d_model, e->vocab_size, base,
                        &e->tok_embd, e->err, sizeof(e->err)) != 0 ||
        slm_find_tensor(entries, tensor_count, "final_norm.weight",
                        SLM_DTYPE_F32, e->d_model, 1, base, &e->final_norm,
                        e->err, sizeof(e->err)) != 0) {
        slm_set_error(errbuf, errlen, "%s", e->err);
        free(entries);
        goto fail;
    }

    uint64_t n_params = (uint64_t)e->vocab_size * e->d_model + e->d_model;
    for (uint32_t i = 0; i < e->n_layers; i++) {
        char n1[48], n2[48], n3[48], n4[48], n5[48], n6[48], n7[48], n8[48],
            n9[48];
        if (slm_layer_tensor_names(i, n1, n2, n3, n4, n5, n6, n7, n8, n9,
                                   sizeof(n1)) != 0) {
            slm_set_error(errbuf, errlen, "Слишком длинное имя тензора");
            free(entries);
            goto fail;
        }
        slm_layer *L = &e->layers[i];
        if (slm_find_tensor(entries, tensor_count, n1, SLM_DTYPE_F32,
                            e->d_model, 1, base, &L->attn_norm, e->err,
                            sizeof(e->err)) != 0 ||
            slm_find_weight_tensor(entries, tensor_count, n2,
                                   e->d_model, e->d_model, base, &L->wq, e->err,
                                   sizeof(e->err)) != 0 ||
            slm_find_weight_tensor(entries, tensor_count, n3,
                                   e->d_model, e->kv_dim, base, &L->wk, e->err,
                                   sizeof(e->err)) != 0 ||
            slm_find_weight_tensor(entries, tensor_count, n4,
                                   e->d_model, e->kv_dim, base, &L->wv, e->err,
                                   sizeof(e->err)) != 0 ||
            slm_find_weight_tensor(entries, tensor_count, n5,
                                   e->d_model, e->d_model, base, &L->wo, e->err,
                                   sizeof(e->err)) != 0 ||
            slm_find_tensor(entries, tensor_count, n6, SLM_DTYPE_F32,
                            e->d_model, 1, base, &L->ffn_norm, e->err,
                            sizeof(e->err)) != 0 ||
            slm_find_weight_tensor(entries, tensor_count, n7,
                                   e->d_model, e->ffn_hidden, base, &L->w1,
                                   e->err, sizeof(e->err)) != 0 ||
            slm_find_weight_tensor(entries, tensor_count, n8,
                                   e->d_model, e->ffn_hidden, base, &L->w3,
                                   e->err, sizeof(e->err)) != 0 ||
            slm_find_weight_tensor(entries, tensor_count, n9,
                                   e->ffn_hidden, e->d_model, base, &L->w2,
                                   e->err, sizeof(e->err)) != 0) {
            slm_set_error(errbuf, errlen, "%s", e->err);
            free(entries);
            goto fail;
        }
        n_params += (uint64_t)e->d_model * e->d_model;
        n_params += (uint64_t)e->d_model * e->kv_dim * 2u;
        n_params += (uint64_t)e->d_model * e->d_model;
        n_params += (uint64_t)e->d_model * e->ffn_hidden * 3u;
        n_params += (uint64_t)e->d_model * 2u;

        if (e->flags & SLM_FLAG_SHORT_CONV) {
            char nc[48];
            snprintf(nc, sizeof(nc), "blk.%u.attn_conv.weight", i);
            if (slm_find_tensor(entries, tensor_count, nc, SLM_DTYPE_F32,
                                e->d_model, 4, base, &L->attn_conv, e->err,
                                sizeof(e->err)) != 0) {
                slm_set_error(errbuf, errlen, "%s", e->err);
                free(entries);
                goto fail;
            }
            n_params += (uint64_t)e->d_model * 4u;
        }
        if (e->flags & SLM_FLAG_QK_NORM) {
            char nq[48], nk[48];
            snprintf(nq, sizeof(nq), "blk.%u.q_norm.weight", i);
            snprintf(nk, sizeof(nk), "blk.%u.k_norm.weight", i);
            if (slm_find_tensor(entries, tensor_count, nq, SLM_DTYPE_F32,
                                e->head_dim, 1, base, &L->q_norm, e->err,
                                sizeof(e->err)) != 0 ||
                slm_find_tensor(entries, tensor_count, nk, SLM_DTYPE_F32,
                                e->head_dim, 1, base, &L->k_norm, e->err,
                                sizeof(e->err)) != 0) {
                slm_set_error(errbuf, errlen, "%s", e->err);
                free(entries);
                goto fail;
            }
            n_params += (uint64_t)e->head_dim * 2u;
        }
        if (e->flags & SLM_FLAG_SUB_LN) {
            char na[48], nf[48];
            snprintf(na, sizeof(na), "blk.%u.attn_sub_norm.weight", i);
            snprintf(nf, sizeof(nf), "blk.%u.ffn_sub_norm.weight", i);
            if (slm_find_tensor(entries, tensor_count, na, SLM_DTYPE_F32,
                                e->d_model, 1, base, &L->attn_sub_norm, e->err,
                                sizeof(e->err)) != 0 ||
                slm_find_tensor(entries, tensor_count, nf, SLM_DTYPE_F32,
                                e->ffn_hidden, 1, base, &L->ffn_sub_norm,
                                e->err, sizeof(e->err)) != 0) {
                slm_set_error(errbuf, errlen, "%s", e->err);
                free(entries);
                goto fail;
            }
            n_params += (uint64_t)e->d_model + e->ffn_hidden;
        }
        if (e->flags & SLM_FLAG_V_RESID) {
            char nv[48];
            snprintf(nv, sizeof(nv), "blk.%u.v_resid_lambda", i);
            if (slm_find_tensor(entries, tensor_count, nv, SLM_DTYPE_F32,
                                1, 1, base, &L->v_resid_lambda, e->err,
                                sizeof(e->err)) != 0) {
                slm_set_error(errbuf, errlen, "%s", e->err);
                free(entries);
                goto fail;
            }
            n_params += 1u;
        }
    }
    e->n_params = n_params;
    free(entries);

    /* Кириллический BPE: 4 special + 256 байт + merges. */
    uint32_t n_merges = e->vocab_size - SLM_TOK_FIRST_MERGE;
    uint32_t table_size = 1024u;
    while (table_size < n_merges * 2u) {
        table_size <<= 1u;
    }

    size_t max_in = e->d_model > e->ffn_hidden ? e->d_model : e->ffn_hidden;
    size_t arena_need = 0;
    arena_need += (size_t)e->d_model * 5u * sizeof(float);
    arena_need += (size_t)e->kv_dim * 3u * sizeof(float);
    arena_need += (size_t)e->ffn_hidden * 2u * sizeof(float);
    arena_need += (size_t)e->vocab_size * sizeof(float);
    arena_need += (size_t)e->max_seq_len * sizeof(float);
    arena_need += (size_t)e->vocab_size * sizeof(slm_cand);
    arena_need += (size_t)e->vocab_size;
    arena_need += (size_t)e->max_seq_len * sizeof(int);
    arena_need += 2u * SLM_TOK_MAX_IDS * sizeof(int);
    arena_need += max_in;
    arena_need += (max_in / 32u + 1u) * sizeof(float);
    arena_need += ((size_t)e->vocab_size + 1u) * sizeof(uint32_t);
    arena_need += (size_t)n_merges * 2u * sizeof(uint32_t);
    arena_need += (size_t)table_size * (sizeof(uint32_t) + sizeof(int32_t));
    arena_need += (size_t)e->max_seq_len * (e->head_dim / 2u) * 2u *
                  sizeof(float);
    arena_need += 65536u;
    if (slm_arena_init(&e->arena, arena_need) != 0) {
        slm_set_error(errbuf, errlen, "Нет памяти под арену активаций");
        goto fail;
    }

    if (slm_tok_init(&e->tok, base + tok_offset, (size_t)tok_size,
                     &e->arena) != 0) {
        slm_set_error(errbuf, errlen, "Повреждён tokenizer blob");
        goto fail;
    }
    if (e->tok.n_tokens != e->vocab_size) {
        slm_set_error(errbuf, errlen, "Vocab токенизатора не совпадает");
        goto fail;
    }

    e->x = (float *)slm_arena_alloc(&e->arena, (size_t)e->d_model * 4u, 64);
    e->xb = (float *)slm_arena_alloc(&e->arena, (size_t)e->d_model * 4u, 64);
    e->res = (float *)slm_arena_alloc(&e->arena, (size_t)e->d_model * 4u, 64);
    e->qcur = (float *)slm_arena_alloc(&e->arena, (size_t)e->d_model * 4u, 64);
    e->att_out =
        (float *)slm_arena_alloc(&e->arena, (size_t)e->d_model * 4u, 64);
    e->kcur = (float *)slm_arena_alloc(&e->arena, (size_t)e->kv_dim * 4u, 64);
    e->vcur = (float *)slm_arena_alloc(&e->arena, (size_t)e->kv_dim * 4u, 64);
    e->v0 = (float *)slm_arena_alloc(&e->arena, (size_t)e->kv_dim * 4u, 64);
    e->h1 =
        (float *)slm_arena_alloc(&e->arena, (size_t)e->ffn_hidden * 4u, 64);
    e->h2 =
        (float *)slm_arena_alloc(&e->arena, (size_t)e->ffn_hidden * 4u, 64);
    e->logits =
        (float *)slm_arena_alloc(&e->arena, (size_t)e->vocab_size * 4u, 64);
    e->scores =
        (float *)slm_arena_alloc(&e->arena, (size_t)e->max_seq_len * 4u, 64);
    e->xq = (int8_t *)slm_arena_alloc(&e->arena, max_in, 64);
    e->xscale = (float *)slm_arena_alloc(
        &e->arena, (max_in / 32u + 1u) * sizeof(float), 64);
    e->tok_ids = (int *)slm_arena_alloc(
        &e->arena, SLM_TOK_MAX_IDS * sizeof(int), 64);
    e->tok_scratch = (int *)slm_arena_alloc(
        &e->arena, SLM_TOK_MAX_IDS * sizeof(int), 64);
    e->hist = (int *)slm_arena_alloc(
        &e->arena, (size_t)e->max_seq_len * sizeof(int), 64);
    e->cands = (slm_cand *)slm_arena_alloc(
        &e->arena, (size_t)e->vocab_size * sizeof(slm_cand), 64);
    e->seen = (uint8_t *)slm_arena_alloc(&e->arena, e->vocab_size, 64);
    e->rope_cos = (float *)slm_arena_alloc(
        &e->arena,
        (size_t)e->max_seq_len * (e->head_dim / 2u) * sizeof(float), 64);
    e->rope_sin = (float *)slm_arena_alloc(
        &e->arena,
        (size_t)e->max_seq_len * (e->head_dim / 2u) * sizeof(float), 64);
    if (e->x == NULL || e->xb == NULL || e->res == NULL || e->qcur == NULL ||
        e->att_out == NULL || e->kcur == NULL || e->vcur == NULL ||
        e->v0 == NULL || e->h1 == NULL || e->h2 == NULL || e->logits == NULL ||
        e->scores == NULL || e->xq == NULL || e->xscale == NULL ||
        e->tok_ids == NULL || e->tok_scratch == NULL || e->hist == NULL ||
        e->cands == NULL || e->seen == NULL || e->rope_cos == NULL ||
        e->rope_sin == NULL) {
        slm_set_error(errbuf, errlen, "Арена активаций переполнена");
        goto fail;
    }
    e->xq_cap = (int)max_in;
    e->tok_cap = SLM_TOK_MAX_IDS;

    e->kv_floats = (size_t)2u * e->n_layers * e->max_seq_len * e->kv_dim;
    e->kv = (float *)slm_alloc_aligned(e->kv_floats * sizeof(float), 64);
    if (e->kv == NULL) {
        slm_set_error(errbuf, errlen, "Нет памяти под KV-кэш");
        goto fail;
    }

    if (e->flags & SLM_FLAG_SHORT_CONV) {
        e->conv_floats = (size_t)e->n_layers * 3u * e->d_model;
        e->conv_state =
            (float *)slm_alloc_aligned(e->conv_floats * sizeof(float), 64);
        if (e->conv_state == NULL) {
            slm_set_error(errbuf, errlen, "Нет памяти под conv_state");
            goto fail;
        }
        memset(e->conv_state, 0, e->conv_floats * sizeof(float));
    }

    const uint32_t half = e->head_dim / 2u;
    for (uint32_t pos = 0; pos < e->max_seq_len; pos++) {
        for (uint32_t i = 0; i < half; i++) {
            float exponent = -2.0f * (float)i / (float)e->head_dim;
            float freq = powf(e->rope_theta, exponent);
            float angle = (float)pos * freq;
            e->rope_cos[(size_t)pos * half + i] = cosf(angle);
            e->rope_sin[(size_t)pos * half + i] = sinf(angle);
        }
    }

    int nthreads = threads;
    if (nthreads <= SLM_THREADS_AUTO) {
        nthreads = slm_detect_hw_threads();
    }
    if (nthreads < 1) {
        nthreads = 1;
    }
    if (nthreads > SLM_MAX_THREADS) {
        nthreads = SLM_MAX_THREADS;
    }
    if (slm_pool_init(&e->pool, nthreads) != 0) {
        slm_set_error(errbuf, errlen, "Не удалось создать пул потоков");
        goto fail;
    }
    e->threads = slm_pool_threads(&e->pool);
    e->last_max_new = 96;
    slm_rng_seed(e, 0);
    if (slm_chat_reset(e) != 0) {
        slm_set_error(errbuf, errlen, "Не удалось прогреть BOS-позицию");
        goto fail;
    }
    e->err[0] = '\0';
    return 0;

fail:
    slm_set_error(errbuf, errlen, "%s", e->err[0] ? e->err : "Ошибка загрузки");
    slm_pool_destroy(&e->pool);
    slm_free_aligned(e->conv_state);
    slm_free_aligned(e->kv);
    slm_arena_destroy(&e->arena);
    memset(&e->map, 0, sizeof(e->map));
    return -1;
}

int slm_load(const char *path, int threads, slm_engine **out, char *errbuf,
             size_t errlen) {
    if (out == NULL) {
        return -1;
    }
    *out = NULL;
    slm_engine *e = (slm_engine *)calloc(1, sizeof(slm_engine));
    if (e == NULL) {
        slm_set_error(errbuf, errlen, "Нет памяти под slm_engine");
        return -1;
    }
    if (slm_map_file(path, &e->map, e->err, sizeof(e->err)) != 0) {
        slm_set_error(errbuf, errlen, "%s", e->err);
        free(e);
        return -1;
    }
    if (slm_load_core(e, e->map.data, e->map.size, threads, errbuf, errlen) !=
        0) {
        slm_unmap_file(&e->map);
        free(e);
        return -1;
    }
    *out = e;
    return 0;
}

#if defined(__EMSCRIPTEN__)
int slm_load_memory(const uint8_t *base, size_t size, int threads,
                    slm_engine **out, char *errbuf, size_t errlen) {
    if (out == NULL || base == NULL || size == 0) {
        return -1;
    }
    *out = NULL;
    slm_engine *e = (slm_engine *)calloc(1, sizeof(slm_engine));
    if (e == NULL) {
        slm_set_error(errbuf, errlen, "Нет памяти под slm_engine");
        return -1;
    }
    e->map.data = (const uint8_t *)base;
    e->map.size = size;
    if (slm_load_core(e, base, size, threads, errbuf, errlen) != 0) {
        free(e);
        return -1;
    }
    *out = e;
    return 0;
}
#endif

void slm_free(slm_engine *e) {
    if (e == NULL) {
        return;
    }
    slm_pool_destroy(&e->pool);
    slm_free_aligned(e->conv_state);
    slm_free_aligned(e->kv);
    slm_arena_destroy(&e->arena);
    slm_unmap_file(&e->map);
    free(e);
}

const char *slm_error(const slm_engine *e) {
    return e != NULL ? e->err : "null engine";
}

int slm_model_info_get(const slm_engine *e, slm_model_info *info) {
    if (e == NULL || info == NULL) {
        return -1;
    }
    info->vocab_size = e->vocab_size;
    info->d_model = e->d_model;
    info->n_layers = e->n_layers;
    info->n_heads = e->n_heads;
    info->n_kv_heads = e->n_kv_heads;
    info->head_dim = e->head_dim;
    info->ffn_hidden = e->ffn_hidden;
    info->max_seq_len = e->max_seq_len;
    info->n_params = e->n_params;
    info->threads = e->threads;
    return 0;
}