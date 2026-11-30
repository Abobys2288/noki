#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
/* musl/Emscripten прячет posix_memalign за POSIX-уровнем. */
#define _POSIX_C_SOURCE 200112L
#endif

#include "slm_arena.h"

#include <stdlib.h>
#include <string.h>

#include "../include/slm_format.h"

#ifdef _WIN32
#include <malloc.h>
#endif

void *slm_alloc_aligned(size_t size, size_t alignment) {
    if (size == 0) {
        size = 1;
    }
    if (alignment < sizeof(void *)) {
        alignment = sizeof(void *);
    }
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    void *ptr = NULL;
    if (posix_memalign(&ptr, alignment, size) != 0) {
        return NULL;
    }
    return ptr;
#endif
}

void slm_free_aligned(void *ptr) {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

int slm_arena_init(slm_arena *arena, size_t capacity) {
    memset(arena, 0, sizeof(*arena));
    arena->base = (uint8_t *)slm_alloc_aligned(capacity, 64);
    if (arena->base == NULL) {
        return -1;
    }
    arena->capacity = capacity;
    arena->used = 0;
    return 0;
}

void slm_arena_destroy(slm_arena *arena) {
    if (arena == NULL) {
        return;
    }
    slm_free_aligned(arena->base);
    memset(arena, 0, sizeof(*arena));
}

void *slm_arena_alloc(slm_arena *arena, size_t size, size_t alignment) {
    if (arena == NULL || arena->base == NULL || size == 0) {
        return NULL;
    }
    if (alignment < 8) {
        alignment = 8;
    }
    size_t off = slm_align_up(arena->used, alignment);
    if (off > arena->capacity || size > arena->capacity - off) {
        return NULL;
    }
    void *ptr = arena->base + off;
    arena->used = off + size;
    memset(ptr, 0, size);
    return ptr;
}

void *slm_arena_calloc(slm_arena *arena, size_t count, size_t size,
                       size_t alignment) {
    if (count != 0 && size > (size_t)-1 / count) {
        return NULL;
    }
    return slm_arena_alloc(arena, count * size, alignment);
}

size_t slm_arena_remaining(const slm_arena *arena) {
    if (arena == NULL) {
        return 0;
    }
    return arena->capacity - arena->used;
}
