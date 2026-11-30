#include "slm_pool.h"

#include <string.h>

#if defined(__EMSCRIPTEN__)

int slm_pool_init(slm_pool *pool, int threads) {
    if (pool == NULL) {
        return -1;
    }
    memset(pool, 0, sizeof(*pool));
    (void)threads;
    pool->nthreads = 1;
    return 0;
}

void slm_pool_destroy(slm_pool *pool) {
    if (pool != NULL) {
        memset(pool, 0, sizeof(*pool));
        pool->nthreads = 1;
    }
}

void slm_pool_run(slm_pool *pool, slm_job_fn fn, void *arg) {
    if (pool != NULL) {
        pool->job = fn;
        pool->job_arg = arg;
    }
    if (fn != NULL) {
        fn(arg, 0, 1);
    }
}

int slm_pool_threads(const slm_pool *pool) {
    (void)pool;
    return 1;
}

#else

static void *slm_pool_worker_main(void *arg) {
    struct slm_pool_worker *w = (struct slm_pool_worker *)arg;
    slm_pool *p = w->pool;
    const int tid = w->tid;
    unsigned long seen = 0;

    pthread_mutex_lock(&p->mu);
    for (;;) {
        while (!p->stop && p->job_id == seen) {
            pthread_cond_wait(&p->cv_job, &p->mu);
        }
        if (p->stop) {
            break;
        }
        seen = p->job_id;
        slm_job_fn fn = p->job;
        void *job_arg = p->job_arg;
        const int nthreads = p->nthreads;

        pthread_mutex_unlock(&p->mu);
        if (fn != NULL) {
            fn(job_arg, tid, nthreads);
        }
        pthread_mutex_lock(&p->mu);
        p->active--;
        if (p->active == 0) {
            pthread_cond_signal(&p->cv_done);
        }
    }
    pthread_mutex_unlock(&p->mu);
    return NULL;
}

int slm_pool_init(slm_pool *pool, int threads) {
    memset(pool, 0, sizeof(*pool));
    if (threads < 1) {
        threads = 1;
    }
    if (threads > SLM_MAX_THREADS) {
        threads = SLM_MAX_THREADS;
    }
    pool->nthreads = threads;
    if (threads == 1) {
        return 0;
    }
    if (pthread_mutex_init(&pool->mu, NULL) != 0) {
        pool->nthreads = 1;
        return 0;
    }
    if (pthread_cond_init(&pool->cv_job, NULL) != 0) {
        pthread_mutex_destroy(&pool->mu);
        pool->nthreads = 1;
        return 0;
    }
    if (pthread_cond_init(&pool->cv_done, NULL) != 0) {
        pthread_cond_destroy(&pool->cv_job);
        pthread_mutex_destroy(&pool->mu);
        pool->nthreads = 1;
        return 0;
    }

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 256u * 1024u);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_JOINABLE);

    /* Главный поток выполняет tid = 0, создаём только (threads - 1) воркеров */
    const int nworkers = threads - 1;
    for (int i = 0; i < nworkers; i++) {
        pool->workers[i].pool = pool;
        pool->workers[i].tid = i + 1;
        if (pthread_create(&pool->threads[i], &attr, slm_pool_worker_main,
                           &pool->workers[i]) != 0) {
            pool->stop = 1;
            pthread_cond_broadcast(&pool->cv_job);
            for (int j = 0; j < pool->created; j++) {
                pthread_join(pool->threads[j], NULL);
            }
            pthread_attr_destroy(&attr);
            pthread_cond_destroy(&pool->cv_done);
            pthread_cond_destroy(&pool->cv_job);
            pthread_mutex_destroy(&pool->mu);
            memset(pool, 0, sizeof(*pool));
            pool->nthreads = 1;
            return 0;
        }
        pool->created++;
    }
    pthread_attr_destroy(&attr);
    return 0;
}

void slm_pool_destroy(slm_pool *pool) {
    if (pool == NULL || pool->created <= 0) {
        pool->nthreads = 1;
        return;
    }
    pthread_mutex_lock(&pool->mu);
    pool->stop = 1;
    pthread_cond_broadcast(&pool->cv_job);
    pthread_mutex_unlock(&pool->mu);
    for (int i = 0; i < pool->created; i++) {
        pthread_join(pool->threads[i], NULL);
    }
    pthread_cond_destroy(&pool->cv_done);
    pthread_cond_destroy(&pool->cv_job);
    pthread_mutex_destroy(&pool->mu);
    memset(pool, 0, sizeof(*pool));
    pool->nthreads = 1;
}

void slm_pool_run(slm_pool *pool, slm_job_fn fn, void *arg) {
    if (pool == NULL || pool->nthreads <= 1 || pool->created <= 0) {
        fn(arg, 0, 1);
        return;
    }
    pthread_mutex_lock(&pool->mu);
    pool->job = fn;
    pool->job_arg = arg;
    pool->active = pool->created;
    pool->job_id++;
    if (pool->created == 1) {
        pthread_cond_signal(&pool->cv_job);
    } else {
        pthread_cond_broadcast(&pool->cv_job);
    }
    pthread_mutex_unlock(&pool->mu);

    /* Главный поток сам считает свою долю работы */
    fn(arg, 0, pool->nthreads);

    pthread_mutex_lock(&pool->mu);
    while (pool->active > 0) {
        pthread_cond_wait(&pool->cv_done, &pool->mu);
    }
    pthread_mutex_unlock(&pool->mu);
}

int slm_pool_threads(const slm_pool *pool) {
    return pool != NULL ? pool->nthreads : 1;
}

#endif /* __EMSCRIPTEN__ */