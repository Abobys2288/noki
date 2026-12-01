#ifndef SLM_POOL_H
#define SLM_POOL_H

#include "../include/slm.h"

typedef void (*slm_job_fn)(void *arg, int tid, int nthreads);

struct slm_pool;

#if defined(__EMSCRIPTEN__)
/* WASM-сборка Ноки принципиально однопоточная: GitHub Pages не отдаёт
 * COOP/COEP, поэтому SharedArrayBuffer и pthreads недоступны. */
typedef struct slm_pool {
    int nthreads;
    slm_job_fn job;
    void *job_arg;
} slm_pool;
#else
#include <pthread.h>

struct slm_pool_worker {
    struct slm_pool *pool;
    int tid;
};

typedef struct slm_pool {
    int nthreads;
    int stop;
    pthread_t threads[SLM_MAX_THREADS];
    struct slm_pool_worker workers[SLM_MAX_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t cv_job;
    pthread_cond_t cv_done;
    slm_job_fn job;
    void *job_arg;
    unsigned long job_id;
    int active;
    int created;
} slm_pool;
#endif

int slm_pool_init(slm_pool *pool, int threads);
void slm_pool_destroy(slm_pool *pool);
void slm_pool_run(slm_pool *pool, slm_job_fn fn, void *arg);
int slm_pool_threads(const slm_pool *pool);

#endif
