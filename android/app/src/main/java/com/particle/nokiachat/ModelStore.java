package com.particle.nokiachat;

import android.Manifest;
import android.content.Context;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.os.Environment;
import android.util.Log;

import java.io.File;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;

/** Поиск и перечень *.bin моделей без SAF и без лишних разрешений. */
final class ModelStore {
    private static final String TAG = "NokiModel";
	private static final String PREFS = "noki_prefs";
    private static final String KEY_SELECTED = "selected_model";
    private static final String KEY_TEMP = "sampling_temp";
    static final String MODEL_NAME = "noki-26m.bin";
    static final String LEGACY_NAME = "noki-chan-26m.bin";


    static final class Result {
        File file;
        boolean needPermission;
        String hint;
    }

    private ModelStore() {
    }

    static void saveSelected(Context context, File file) {
        if (context == null || file == null) {
            return;
        }
        SharedPreferences sp = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        sp.edit().putString(KEY_SELECTED, file.getAbsolutePath()).apply();
    }

    static File getSaved(Context context) {
        if (context == null) {
            return null;
        }
        SharedPreferences sp = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        String path = sp.getString(KEY_SELECTED, null);
        if (path == null || path.length() == 0) {
            return null;
        }
        File f = new File(path);
        return isUsable(f) ? f : null;
    }
	
	static void saveTemperature(Context context, float temp) {
        if (context == null) {
            return;
        }
        SharedPreferences sp = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        sp.edit().putFloat(KEY_TEMP, temp).apply();
    }

    static float getSavedTemperature(Context context, float defValue) {
        if (context == null) {
            return defValue;
        }
        SharedPreferences sp = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        return sp.getFloat(KEY_TEMP, defValue);
    }

    static List<File> listAll(Context context) {
        ArrayList<File> out = new ArrayList<File>();
        HashSet<String> seen = new HashSet<String>();

        File primaryDir = context.getExternalFilesDir(null);
        collectBinFiles(primaryDir, out, seen);

        boolean granted = context.checkSelfPermission(
                Manifest.permission.READ_EXTERNAL_STORAGE)
                == PackageManager.PERMISSION_GRANTED;
        if (granted) {
            File fallbackDir = new File(Environment.getExternalStorageDirectory(), "nokiachat");
            collectBinFiles(fallbackDir, out, seen);
        }

        Collections.sort(out, new Comparator<File>() {
            @Override
            public int compare(File a, File b) {
                return a.getName().compareToIgnoreCase(b.getName());
            }
        });
        return out;
    }

    private static void collectBinFiles(File dir, List<File> out, HashSet<String> seen) {
        if (dir == null || !dir.isDirectory()) {
            return;
        }
        File[] files = dir.listFiles();
        if (files == null) {
            return;
        }
        for (File f : files) {
            if (!isUsable(f)) {
                continue;
            }
            String name = f.getName().toLowerCase(Locale.US);
            if (!name.endsWith(".bin")) {
                continue;
            }
            String abs = f.getAbsolutePath();
            if (seen.add(abs)) {
                out.add(f);
            }
        }
    }

    static Result find(Context context) {
        Result result = new Result();

        File saved = getSaved(context);
        if (saved != null) {
            Log.i(TAG, "Загружаем сохранённую модель: " + saved.getAbsolutePath());
            result.file = saved;
            return result;
        }

        File primaryDir = context.getExternalFilesDir(null);
        File primary = findInDir(primaryDir);
        if (primary != null) {
            Log.i(TAG, "Модель найдена в external files: " + primary.getAbsolutePath());
            result.file = primary;
            return result;
        }

        File fallbackDir = new File(Environment.getExternalStorageDirectory(), "nokiachat");
        boolean granted = context.checkSelfPermission(
                Manifest.permission.READ_EXTERNAL_STORAGE)
                == PackageManager.PERMISSION_GRANTED;
        if (granted) {
            File fallback = findInDir(fallbackDir);
            if (fallback != null) {
                Log.i(TAG, "Модель найдена в /sdcard/nokiachat: " + fallback.getAbsolutePath());
                result.file = fallback;
                return result;
            }
        } else if (fallbackDir.exists()) {
            result.needPermission = true;
        }

        String primaryPath = primaryDir != null
                ? new File(primaryDir, MODEL_NAME).getAbsolutePath()
                : "/sdcard/Android/data/" + context.getPackageName() + "/files/" + MODEL_NAME;
        String fallbackPath = new File(fallbackDir, MODEL_NAME).getAbsolutePath();
        result.hint = "Модель не найдена.\n\n"
                + "Основной путь (без разрешений):\n" + primaryPath + "\n\n"
                + "Запасной путь:\n" + fallbackPath + "\n\n"
                + "Залить через adb:\n"
                + "adb push " + MODEL_NAME + " " + primaryPath + "\n\n"
                + "Затем нажмите Центр/Отправить для повтора.";
        return result;
    }

    static File findInDir(File dir) {
        if (dir == null || !dir.isDirectory()) {
            return null;
        }
        File f = new File(dir, MODEL_NAME);
        if (isUsable(f)) {
            return f;
        }
        f = new File(dir, LEGACY_NAME);
        if (isUsable(f)) {
            return f;
        }
        File[] files = dir.listFiles();
        if (files != null) {
            ArrayList<File> bins = new ArrayList<File>();
            for (File item : files) {
                if (isUsable(item) && item.getName().toLowerCase(Locale.US).endsWith(".bin")) {
                    bins.add(item);
                }
            }
            if (!bins.isEmpty()) {
                Collections.sort(bins, new Comparator<File>() {
                    @Override
                    public int compare(File a, File b) {
                        return a.getName().compareToIgnoreCase(b.getName());
                    }
                });
                return bins.get(0);
            }
        }
        return null;
    }

    private static boolean isUsable(File f) {
        return f != null && f.isFile() && f.canRead() && f.length() > 1024L * 1024L;
    }

    static String primaryPath(Context context) {
        File dir = context.getExternalFilesDir(null);
        return dir != null
                ? new File(dir, MODEL_NAME).getAbsolutePath()
                : "/sdcard/Android/data/" + context.getPackageName() + "/files/" + MODEL_NAME;
    }
}