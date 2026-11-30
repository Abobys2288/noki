package com.particle.nokiachat;

import android.util.Log;

import java.io.BufferedReader;
import java.io.FileReader;

/** Чтение реального RSS/HWM процесса из /proc/self/status. */
final class MemoryInfo {
    private static final String TAG = "NokiMem";

    static final class Snapshot {
        final float rssMb;
        final float hwmMb;

        Snapshot(float rssMb, float hwmMb) {
            this.rssMb = rssMb;
            this.hwmMb = hwmMb;
        }
    }

    private MemoryInfo() {
    }

    static Snapshot read() {
        long rssKb = -1;
        long hwmKb = -1;
        BufferedReader reader = null;
        try {
            reader = new BufferedReader(new FileReader("/proc/self/status"));
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.startsWith("VmRSS:")) {
                    rssKb = parseKb(line);
                } else if (line.startsWith("VmHWM:")) {
                    hwmKb = parseKb(line);
                }
                if (rssKb >= 0 && hwmKb >= 0) {
                    break;
                }
            }
        } catch (Throwable ignored) {
            // /proc может быть недоступен в песочнице — просто не показываем.
        } finally {
            if (reader != null) {
                try {
                    reader.close();
                } catch (Throwable ignored) {
                }
            }
        }
        if (rssKb < 0 && hwmKb < 0) {
            return null;
        }
        float rss = rssKb > 0 ? rssKb / 1024.0f : 0.0f;
        float hwm = hwmKb > 0 ? hwmKb / 1024.0f : 0.0f;
        return new Snapshot(rss, hwm);
    }

    private static long parseKb(String line) {
        int i = line.indexOf(':');
        if (i < 0) {
            return -1;
        }
        StringBuilder digits = new StringBuilder();
        for (int p = i + 1; p < line.length(); p++) {
            char c = line.charAt(p);
            if (c >= '0' && c <= '9') {
                digits.append(c);
            } else if (digits.length() > 0) {
                break;
            }
        }
        if (digits.length() == 0) {
            return -1;
        }
        try {
            return Long.parseLong(digits.toString());
        } catch (NumberFormatException e) {
            return -1;
        }
    }

    static void log(String where) {
        Snapshot s = read();
        if (s != null) {
            Log.i(TAG, where + ": VmRSS=" + String.format(java.util.Locale.US, "%.2f", s.rssMb)
                    + " MiB, VmHWM=" + String.format(java.util.Locale.US, "%.2f", s.hwmMb)
                    + " MiB");
        }
    }
}
