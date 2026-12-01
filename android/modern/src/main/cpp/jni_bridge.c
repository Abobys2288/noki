#include <jni.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <android/log.h>

#include "slm.h"

#define LOG_TAG "NokiJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

static void throw_state(JNIEnv *env, const char *message) {
    jclass cls = (*env)->FindClass(env, "java/lang/IllegalStateException");
    if (cls != NULL) {
        (*env)->ThrowNew(env, cls, message != NULL ? message : "native error");
        (*env)->DeleteLocalRef(env, cls);
    }
}

/*
 * Java String -> стандартный UTF-8 (не modified UTF-8!).
 * Суррогатные пары превращаются в 4-байтовые последовательности,
 * одиночный суррогат — в U+FFFD. Возвращённый буфер освобождает caller.
 */
static char *jstring_to_utf8(JNIEnv *env, jstring value, int *out_len) {
    if (out_len != NULL) {
        *out_len = 0;
    }
    if (value == NULL) {
        return NULL;
    }
    jsize n = (*env)->GetStringLength(env, value);
    const jchar *units = (*env)->GetStringChars(env, value, NULL);
    if (units == NULL) {
        throw_state(env, "GetStringChars failed");
        return NULL;
    }
    size_t cap = (size_t)n * 3u + 1u;
    char *out = (char *)malloc(cap);
    if (out == NULL) {
        (*env)->ReleaseStringChars(env, value, units);
        throw_state(env, "out of memory for UTF-8");
        return NULL;
    }
    size_t used = 0;
    for (jsize i = 0; i < n; i++) {
        uint32_t cp = units[i];
        if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (i + 1 < n && units[i + 1] >= 0xDC00u && units[i + 1] <= 0xDFFFu) {
                cp = 0x10000u + ((cp - 0xD800u) << 10) + (units[i + 1] - 0xDC00u);
                i++;
            } else {
                cp = 0xFFFDu;
            }
        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            cp = 0xFFFDu;
        }
        if (cp < 0x80u) {
            out[used++] = (char)cp;
        } else if (cp < 0x800u) {
            out[used++] = (char)(0xC0u | (cp >> 6));
            out[used++] = (char)(0x80u | (cp & 0x3Fu));
        } else if (cp < 0x10000u) {
            out[used++] = (char)(0xE0u | (cp >> 12));
            out[used++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
            out[used++] = (char)(0x80u | (cp & 0x3Fu));
        } else {
            out[used++] = (char)(0xF0u | (cp >> 18));
            out[used++] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
            out[used++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
            out[used++] = (char)(0x80u | (cp & 0x3Fu));
        }
    }
    out[used] = '\0';
    (*env)->ReleaseStringChars(env, value, units);
    if (out_len != NULL) {
        *out_len = (int)used;
    }
    return out;
}

typedef struct jni_sink {
    JNIEnv *env;
    jobject callback;
    jmethodID method;
    slm_engine *engine;
    int failed;
} jni_sink;

static void jni_stream_cb(void *user, const char *utf8, int len) {
    jni_sink *sink = (jni_sink *)user;
    if (sink == NULL || sink->failed || sink->callback == NULL || len <= 0) {
        return;
    }
    JNIEnv *env = sink->env;
    jbyteArray arr = (*env)->NewByteArray(env, len);
    if (arr == NULL) {
        sink->failed = 1;
        (*env)->ExceptionClear(env);
        slm_chat_cancel(sink->engine);
        return;
    }
    (*env)->SetByteArrayRegion(env, arr, 0, len, (const jbyte *)utf8);
    (*env)->CallVoidMethod(env, sink->callback, sink->method, arr);
    (*env)->DeleteLocalRef(env, arr);
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
        sink->failed = 1;
        slm_chat_cancel(sink->engine);
    }
}

JNIEXPORT jlong JNICALL
Java_com_particle_nokiachat_SlmEngine_nativeCreate(JNIEnv *env, jclass cls,
                                                   jstring path, jint threads) {
    (void)cls;
    char *utf8_path = jstring_to_utf8(env, path, NULL);
    if (utf8_path == NULL) {
        return 0L;
    }
    slm_engine *engine = NULL;
    char err[512];
    int rc = slm_load(utf8_path, (int)threads, &engine, err, sizeof(err));
    LOGI("slm_load(%s, threads=%d) -> %d", utf8_path, (int)threads, rc);
    free(utf8_path);
    if (rc != 0) {
        LOGE("slm_load failed: %s", err);
        throw_state(env, err);
        return 0L;
    }
    return (jlong)(intptr_t)engine;
}

JNIEXPORT void JNICALL
Java_com_particle_nokiachat_SlmEngine_nativeDestroy(JNIEnv *env, jclass cls,
                                                    jlong handle) {
    (void)env;
    (void)cls;
    if (handle != 0L) {
        slm_free((slm_engine *)(intptr_t)handle);
    }
}

JNIEXPORT jint JNICALL
Java_com_particle_nokiachat_SlmEngine_nativeReset(JNIEnv *env, jclass cls,
                                                  jlong handle) {
    (void)env;
    (void)cls;
    if (handle == 0L) {
        return -1;
    }
    return slm_chat_reset((slm_engine *)(intptr_t)handle);
}

JNIEXPORT jint JNICALL
Java_com_particle_nokiachat_SlmEngine_nativeSetUser(JNIEnv *env, jclass cls,
                                                    jlong handle,
                                                    jstring text) {
    (void)cls;
    if (handle == 0L) {
        throw_state(env, "engine is closed");
        return -1;
    }
    int len = 0;
    char *utf8 = jstring_to_utf8(env, text, &len);
    if (utf8 == NULL) {
        return -1;
    }
    slm_engine *engine = (slm_engine *)(intptr_t)handle;
    LOGI("T9 user UTF-8 (%d bytes): %s", len, utf8);
    int ids[512];
    int n_ids = slm_encode(engine, utf8, ids, 512);
    if (n_ids >= 0) {
        char idbuf[1024];
        int pos = 0;
        for (int i = 0; i < n_ids && i < 64 && pos < (int)sizeof(idbuf) - 8; i++) {
            pos += snprintf(idbuf + pos, sizeof(idbuf) - (size_t)pos, "%s%d",
                            i == 0 ? "" : ",", ids[i]);
        }
        idbuf[pos < (int)sizeof(idbuf) ? pos : (int)sizeof(idbuf) - 1] = '\0';
        LOGI("token_ids (%d): [%s%s]", n_ids, idbuf, n_ids > 64 ? ",..." : "");
    } else {
        LOGE("slm_encode failed for T9 input");
    }
    int rc = slm_chat_user(engine, utf8);
    free(utf8);
    if (rc != 0) {
        throw_state(env, slm_error(engine));
    }
    return rc;
}

JNIEXPORT jint JNICALL
Java_com_particle_nokiachat_SlmEngine_nativeSetAssistant(JNIEnv *env, jclass cls,
                                                         jlong handle,
                                                         jstring text) {
    (void)cls;
    if (handle == 0L) {
        throw_state(env, "engine is closed");
        return -1;
    }
    char *utf8 = jstring_to_utf8(env, text, NULL);
    if (utf8 == NULL) {
        return -1;
    }
    slm_engine *engine = (slm_engine *)(intptr_t)handle;
    int rc = slm_chat_assistant(engine, utf8);
    free(utf8);
    if (rc != 0) {
        throw_state(env, slm_error(engine));
    }
    return rc;
}

JNIEXPORT jintArray JNICALL
Java_com_particle_nokiachat_SlmEngine_nativeGenerate(JNIEnv *env, jclass cls,
                                                     jlong handle,
                                                     jfloat temperature,
                                                     jint top_k, jfloat top_p,
                                                     jfloat repetition_penalty,
                                                     jint max_new, jlong seed,
                                                     jobject callback) {
    (void)cls;
    if (handle == 0L) {
        throw_state(env, "engine is closed");
        return NULL;
    }
    slm_engine *engine = (slm_engine *)(intptr_t)handle;
    jni_sink sink;
    memset(&sink, 0, sizeof(sink));
    sink.env = env;
    sink.callback = callback;
    sink.engine = engine;
    if (callback != NULL) {
        jclass cb_cls = (*env)->GetObjectClass(env, callback);
        sink.method = (*env)->GetMethodID(env, cb_cls, "onNativeToken", "([B)V");
        (*env)->DeleteLocalRef(env, cb_cls);
        if (sink.method == NULL) {
            (*env)->ExceptionClear(env);
            throw_state(env, "onNativeToken([B)V not found");
            return NULL;
        }
    }

    LOGI("sampler: temp=%.3f top_k=%d top_p=%.3f rep=%.3f max_new=%d seed=%lld",
         (double)temperature, (int)top_k, (double)top_p,
         (double)repetition_penalty, (int)max_new, (long long)seed);
    slm_params params;
    slm_default_params(&params);
    params.temperature = temperature;
    params.top_k = top_k;
    params.top_p = top_p;
    params.repetition_penalty = repetition_penalty;
    params.max_new_tokens = max_new;
    params.seed = (uint64_t)seed;

    slm_result result;
    memset(&result, 0, sizeof(result));
    int rc = slm_chat_generate(engine, &params, jni_stream_cb, &sink, &result);
    if (rc != 0) {
        throw_state(env, slm_error(engine));
        return NULL;
    }

    jint values[8];
    values[0] = result.generated_tokens;
    values[1] = result.stopped_eos;
    values[2] = result.stopped_user;
    values[3] = result.hit_limit;
    values[4] = result.trimmed_history;
    values[5] = result.utf8_replacements;
    values[6] = result.context_tokens;
    values[7] = result.stopped_cancel;
    jintArray out = (*env)->NewIntArray(env, 8);
    if (out != NULL) {
        (*env)->SetIntArrayRegion(env, out, 0, 8, values);
    }
    if (sink.failed) {
        LOGE("Java stream callback failed; generation cancelled");
    }
    return out;
}

JNIEXPORT void JNICALL
Java_com_particle_nokiachat_SlmEngine_nativeCancel(JNIEnv *env, jclass cls,
                                                   jlong handle) {
    (void)env;
    (void)cls;
    if (handle != 0L) {
        slm_chat_cancel((slm_engine *)(intptr_t)handle);
    }
}

JNIEXPORT jlongArray JNICALL
Java_com_particle_nokiachat_SlmEngine_nativeModelInfo(JNIEnv *env, jclass cls,
                                                      jlong handle) {
    (void)cls;
    if (handle == 0L) {
        return NULL;
    }
    slm_model_info info;
    if (slm_model_info_get((slm_engine *)(intptr_t)handle, &info) != 0) {
        return NULL;
    }
    jlong values[10];
    values[0] = info.vocab_size;
    values[1] = info.d_model;
    values[2] = info.n_layers;
    values[3] = info.n_heads;
    values[4] = info.n_kv_heads;
    values[5] = info.head_dim;
    values[6] = info.ffn_hidden;
    values[7] = info.max_seq_len;
    values[8] = (jlong)info.n_params;
    values[9] = info.threads;
    jlongArray out = (*env)->NewLongArray(env, 10);
    if (out != NULL) {
        (*env)->SetLongArrayRegion(env, out, 0, 10, values);
    }
    return out;
}

JNIEXPORT jint JNICALL
Java_com_particle_nokiachat_SlmEngine_nativeHistoryTokens(JNIEnv *env, jclass cls,
                                                          jlong handle) {
    (void)env;
    (void)cls;
    if (handle == 0L) {
        return 0;
    }
    return slm_chat_history_tokens((slm_engine *)(intptr_t)handle);
}
