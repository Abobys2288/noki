package com.particle.nokiachat;

import android.os.Handler;
import android.os.Looper;
import android.os.Process;

import java.nio.charset.StandardCharsets;
import java.util.concurrent.atomic.AtomicBoolean;

/** JNI-обёртка движка. Генерация всегда идёт в отдельном потоке. */
final class SlmEngine implements AutoCloseable {
    static {
        System.loadLibrary("noki");
    }

    interface Listener {
        void onToken(String chunk);

        void onDone(Stats stats);

        void onError(String message);
    }

    static final class Stats {
        int generated;
        int stoppedEos;
        int stoppedUser;
        int hitLimit;
        int trimmedHistory;
        int utf8Replacements;
        int contextTokens;
        int stoppedCancel;
        double seconds;
    }

    static final class ModelInfo {
        int vocab;
        int dModel;
        int layers;
        int heads;
        int kvHeads;
        int headDim;
        int ffn;
        int maxSeq;
        long params;
        int threads;
    }

    volatile float temperature = 0.65f;
    volatile int topK = 40;
    volatile float topP = 0.88f;
    volatile float repetitionPenalty = 1.15f;
    volatile int maxNewTokens = 96;

    private final Handler ui = new Handler(Looper.getMainLooper());
    private final AtomicBoolean generating = new AtomicBoolean(false);
    private volatile Listener listener;
    private volatile Thread worker;
    private volatile boolean resetPending;
    private volatile int cachedHistoryTokens;
    private long handle;

    private SlmEngine(long handle) {
        this.handle = handle;
        this.cachedHistoryTokens = nativeHistoryTokens(handle);
    }

    static SlmEngine load(String path, int threads) {
        long handle = nativeCreate(path, threads);
        if (handle == 0L) {
            throw new IllegalStateException("nativeCreate вернул 0");
        }
        return new SlmEngine(handle);
    }

    boolean isGenerating() {
        return generating.get();
    }

    void setTemperature(float t) {
        if (t < 0.05f) {
            t = 0.05f;
        } else if (t > 2.0f) {
            t = 2.0f;
        }
        this.temperature = t;
    }

    float getTemperature() {
        return temperature;
    }

    void setTopK(int value) {
        topK = Math.max(1, Math.min(200, value));
    }

    void setTopP(float value) {
        if (value < 0.05f) {
            value = 0.05f;
        } else if (value > 1.0f) {
            value = 1.0f;
        }
        topP = value;
    }

    void setRepetitionPenalty(float value) {
        if (value < 0.8f) {
            value = 0.8f;
        } else if (value > 2.0f) {
            value = 2.0f;
        }
        repetitionPenalty = value;
    }

    void setMaxNewTokens(int value) {
        maxNewTokens = Math.max(8, Math.min(256, value));
    }

    /**
     * Добавляет готовую пару в нативную историю без генерации.
     * Нужно для восстановления переписки после перезапуска приложения.
     */
    boolean seedTurn(String user, String assistant) {
        if (handle == 0L || user == null || user.length() == 0) {
            return false;
        }
        try {
            nativeSetUser(handle, user);
            if (assistant != null && assistant.length() > 0) {
                nativeSetAssistant(handle, assistant);
            }
            cachedHistoryTokens = nativeHistoryTokens(handle);
            return true;
        } catch (Throwable t) {
            return false;
        }
    }

    ModelInfo getModelInfo() {
        long[] v = nativeModelInfo(handle);
        ModelInfo info = new ModelInfo();
        if (v != null && v.length >= 10) {
            info.vocab = (int) v[0];
            info.dModel = (int) v[1];
            info.layers = (int) v[2];
            info.heads = (int) v[3];
            info.kvHeads = (int) v[4];
            info.headDim = (int) v[5];
            info.ffn = (int) v[6];
            info.maxSeq = (int) v[7];
            info.params = v[8];
            info.threads = (int) v[9];
        }
        return info;
    }

    int historyTokens() {
        if (handle == 0L) {
            return 0;
        }
        // Во время генерации не лезем в JNI из UI-потока, чтобы не блокировать onDraw()
        if (generating.get()) {
            return cachedHistoryTokens;
        }
        int cur = nativeHistoryTokens(handle);
        cachedHistoryTokens = cur;
        return cur;
    }

    boolean send(final String text, final Listener target) {
        if (handle == 0L || text == null || text.length() == 0) {
            return false;
        }
        if (!generating.compareAndSet(false, true)) {
            return false;
        }
        listener = target;
        final long start = System.nanoTime();
        Thread t = new Thread(new Runnable() {
            @Override
            public void run() {
                Process.setThreadPriority(Process.THREAD_PRIORITY_DEFAULT);
                try {
                    nativeSetUser(handle, text);
                    int[] raw = nativeGenerate(handle, temperature, topK, topP,
                            repetitionPenalty, maxNewTokens, 0L, SlmEngine.this);
                    final Stats stats = new Stats();
                    if (raw != null && raw.length >= 8) {
                        stats.generated = raw[0];
                        stats.stoppedEos = raw[1];
                        stats.stoppedUser = raw[2];
                        stats.hitLimit = raw[3];
                        stats.trimmedHistory = raw[4];
                        stats.utf8Replacements = raw[5];
                        stats.contextTokens = raw[6];
                        stats.stoppedCancel = raw[7];
                        cachedHistoryTokens = stats.contextTokens;
                    }
                    stats.seconds = (System.nanoTime() - start) / 1_000_000_000.0;
                    final Listener l = listener;
                    if (l != null) {
                        ui.post(new Runnable() {
                            @Override
                            public void run() {
                                l.onDone(stats);
                            }
                        });
                    }
                } catch (final Throwable t) {
                    final Listener l = listener;
                    if (l != null) {
                        ui.post(new Runnable() {
                            @Override
                            public void run() {
                                l.onError(t.getMessage() != null
                                        ? t.getMessage()
                                        : t.getClass().getSimpleName());
                            }
                        });
                    }
                } finally {
                    if (resetPending) {
                        resetPending = false;
                        if (handle != 0L) {
                            nativeReset(handle);
                            cachedHistoryTokens = 0;
                        }
                    }
                    generating.set(false);
                    worker = null;
                    listener = null;
                }
            }
        }, "NokiGenerate");
        worker = t;
        t.start();
        return true;
    }

    void cancel() {
        if (handle != 0L && generating.get()) {
            nativeCancel(handle);
        }
    }

    void reset() {
        if (handle == 0L) {
            return;
        }
        if (generating.get()) {
            resetPending = true;
            nativeCancel(handle);
        } else {
            nativeReset(handle);
            cachedHistoryTokens = 0;
        }
    }

    /** Вызывается JNI из фонового потока. */
    public void onNativeToken(byte[] utf8) {
        if (utf8 == null || utf8.length == 0) {
            return;
        }
        final String chunk = new String(utf8, StandardCharsets.UTF_8);
        final Listener l = listener;
        if (l != null) {
            ui.post(new Runnable() {
                @Override
                public void run() {
                    l.onToken(chunk);
                }
            });
        }
    }

    @Override
    public void close() {
        long h = handle;
        if (h == 0L) {
            return;
        }
        if (generating.get()) {
            nativeCancel(h);
            Thread t = worker;
            if (t != null) {
                try {
                    t.join(4000L);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            }
        }
        if (!generating.get()) {
            handle = 0L;
            nativeDestroy(h);
        }
        listener = null;
    }

    private static native long nativeCreate(String modelPath, int threads);

    private static native void nativeDestroy(long handle);

    private static native int nativeReset(long handle);

    private static native int nativeSetUser(long handle, String utf8Text);

    private static native int nativeSetAssistant(long handle, String utf8Text);

    private static native int[] nativeGenerate(long handle, float temperature,
                                               int topK, float topP,
                                               float repetitionPenalty,
                                               int maxNewTokens, long seed,
                                               Object callback);

    private static native void nativeCancel(long handle);

    private static native long[] nativeModelInfo(long handle);

    private static native int nativeHistoryTokens(long handle);
}