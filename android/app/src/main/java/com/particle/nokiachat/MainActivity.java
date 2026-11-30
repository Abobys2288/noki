package com.particle.nokiachat;

import android.Manifest;
import android.app.Activity;
import android.content.pm.PackageManager;
import android.os.Bundle;
import android.util.Log;
import android.view.Window;
import android.view.WindowManager;

import java.io.File;
import java.util.List;

public final class MainActivity extends Activity implements ChatView.Host {
    private static final String TAG = "Noki";
    private static final int REQ_STORAGE = 1001;
    private static final float DEFAULT_TEMP = 0.65f;

    private ChatView chatView;
    private SlmEngine engine;
    private File currentModel;
    private float currentTemp = DEFAULT_TEMP;
    private boolean loading;
    private String overrideModelPath;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        requestWindowFeature(Window.FEATURE_NO_TITLE);
        getWindow().setFlags(WindowManager.LayoutParams.FLAG_FULLSCREEN,
                WindowManager.LayoutParams.FLAG_FULLSCREEN);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);

        currentTemp = ModelStore.getSavedTemperature(this, DEFAULT_TEMP);
        overrideModelPath = getIntent() != null
                ? getIntent().getStringExtra("model_path") : null;

        chatView = new ChatView(this);
        chatView.setHost(this);
        setContentView(chatView);
        MemoryInfo.log("activity_create");
        retryModel();
    }

    @Override
    public void onRetryModel() {
        if (loading) {
            return;
        }
        if (engine != null) {
            String name = currentModel != null ? currentModel.getName() : "";
            chatView.onEngineReady(engine, engine.getModelInfo(), name);
            return;
        }
        retryModel();
    }

    @Override
    public List<File> onListModels() {
        return ModelStore.listAll(this);
    }

    @Override
    public File onGetCurrentModel() {
        return currentModel;
    }

    @Override
    public void onSelectModel(File model) {
        if (loading || model == null) {
            return;
        }
        if (currentModel != null
                && currentModel.getAbsolutePath().equals(model.getAbsolutePath())
                && engine != null) {
            return;
        }
        loadModelAsync(model);
    }

    @Override
    public float onGetTemperature() {
        return currentTemp;
    }

    @Override
    public void onSetTemperature(float temp) {
        currentTemp = temp;
        ModelStore.saveTemperature(this, temp);
        if (engine != null) {
            engine.setTemperature(temp);
        }
    }

    private void retryModel() {
        if (loading) {
            return;
        }
        if (overrideModelPath != null) {
            File override = new File(overrideModelPath);
            if (override.isFile() && override.canRead()) {
                loadModelAsync(override);
                return;
            }
        }
        ModelStore.Result result = ModelStore.find(this);
        if (result.file != null) {
            loadModelAsync(result.file);
            return;
        }
        chatView.showModelMissing(result.hint);
        if (result.needPermission) {
            requestPermissions(new String[]{Manifest.permission.READ_EXTERNAL_STORAGE},
                    REQ_STORAGE);
        }
    }

    private void loadModelAsync(final File model) {
        loading = true;
        final SlmEngine oldEngine = engine;
        engine = null;
        chatView.showLoading(model.getName());
        Log.i(TAG, "loading model from " + model.getAbsolutePath());
        new Thread(new Runnable() {
            @Override
            public void run() {
                if (oldEngine != null) {
                    try {
                        oldEngine.close();
                    } catch (Throwable ignored) {
                    }
                }
                try {
                    final SlmEngine loaded = SlmEngine.load(model.getAbsolutePath(), 2);
                    loaded.setTemperature(currentTemp);
                    final SlmEngine.ModelInfo info = loaded.getModelInfo();
                    ModelStore.saveSelected(MainActivity.this, model);
                    runOnUiThread(new Runnable() {
                        @Override
                        public void run() {
                            loading = false;
                            engine = loaded;
                            currentModel = model;
                            chatView.onEngineReady(engine, info, model.getName());
                        }
                    });
                } catch (final Throwable t) {
                    Log.e(TAG, "model load failed", t);
                    runOnUiThread(new Runnable() {
                        @Override
                        public void run() {
                            loading = false;
                            currentModel = null;
                            chatView.showError(t.getMessage() != null
                                    ? t.getMessage()
                                    : t.getClass().getSimpleName());
                        }
                    });
                }
            }
        }, "NokiLoad").start();
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions,
                                           int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == REQ_STORAGE) {
            if (grantResults.length > 0
                    && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                retryModel();
            } else {
                chatView.showError("Нет доступа к /sdcard для запасного пути. "
                        + "Используйте Android/data/" + getPackageName()
                        + "/files/noki-26m.bin — там разрешение не нужно.");
            }
        }
    }

    @Override
    public void onBackPressed() {
        if (chatView != null && chatView.isMenuOpen()) {
            chatView.closeMenu();
            return;
        }
        if (chatView != null && chatView.isGenerating()) {
            if (engine != null) {
                engine.cancel();
            }
            return;
        }
        super.onBackPressed();
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (chatView != null) {
            chatView.requestFocus();
        }
    }

    @Override
    protected void onDestroy() {
        if (engine != null) {
            engine.close();
            engine = null;
        }
        super.onDestroy();
    }
}