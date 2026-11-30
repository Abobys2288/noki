#ifndef SLM_ARENA_H
#define SLM_ARENA_H

#include <stddef.h>
#include <stdint.h>

typedef struct slm_arena {
    uint8_t *base;
    size_t capacity;
    size_t used;
} slm_arena;

void *slm_alloc_aligned(size_t size, size_t alignment);
void slm_free_aligned(void *ptr);

int slm_arena_init(slm_arena *arena, size_t capacity);
void slm_arena_destroy(slm_arena *arena);
void *slm_arena_alloc(slm_arena *arena, size_t size, size_t alignment);
void *slm_arena_calloc(slm_arena *arena, size_t count, size_t size,
                       size_t alignment);
size_t slm_arena_remaining(const slm_arena *arena);

#endif
