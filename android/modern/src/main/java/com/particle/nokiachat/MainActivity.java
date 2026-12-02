package com.particle.nokiachat;

import android.app.Activity;
import android.app.Dialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.database.Cursor;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.ColorDrawable;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.OpenableColumns;
import android.text.InputType;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.Spinner;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.Date;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;

/**
 * Noki Modern — touch-клиент для Android 11+.
 *
 * Модель импортируется через системный SAF-пикер и копируется в приватную
 * память приложения. Root и доступ к /sdcard/Android/data не нужны.
 */
public final class MainActivity extends Activity implements SlmEngine.Listener {
    private static final int REQ_IMPORT = 1001;

    private static final String PREFS = "noki_modern";
    private static final String KEY_MODEL = "selected_model";
    private static final String KEY_TEMP = "temperature";
    private static final String KEY_TOPP = "top_p";
    private static final String KEY_MAXNEW = "max_new";
    private static final String KEY_REP = "repetition";
    private static final String KEY_HISTORY = "history";

    private static final int COL_BG = 0xFF0D0D13;
    private static final int COL_HEADER_A = 0xFF2A1730;
    private static final int COL_HEADER_B = 0xFF14141E;
    private static final int COL_SURFACE = 0xFF1A1A26;
    private static final int COL_SURFACE_2 = 0xFF222232;
    private static final int COL_BORDER = 0xFF303044;
    private static final int COL_ACCENT = 0xFFFF7AA8;
    private static final int COL_ACCENT_2 = 0xFF9C7CFF;
    private static final int COL_TEXT = 0xFFF4F0F8;
    private static final int COL_MUTED = 0xFF9A9AAF;
    private static final int COL_BOT_BUBBLE = 0xFF1C1C2A;
    private static final int COL_USER_BUBBLE = 0xFFFF7AA8;

    private final ArrayList<File> models = new ArrayList<File>();
    private final ArrayList<ChatMessage> history = new ArrayList<ChatMessage>();

    private SlmEngine engine;
    private File modelDir;
    private SharedPreferences prefs;
    private String loadedModel = "";

    private LinearLayout messagesContainer;
    private ScrollView scroll;
    private EditText input;
    private TextView statusView;
    private TextView modelChip;
    private TextView typingView;
    private Button sendButton;
    private ArrayAdapter<String> modelAdapter;

    private TextView currentBotBubble;
    private StringBuilder currentBotText;
    private boolean generating;

    private float temperature = 0.65f;
    private float topP = 0.90f;
    private float repetition = 1.15f;
    private int maxNew = 96;

    private int basePadLeft;
    private int basePadTop;
    private int basePadRight;
    private int basePadBottom;

    private static final class ChatMessage {
        final int role; // 0 = user, 1 = bot, 2 = system
        final String text;

        ChatMessage(int role, String text) {
            this.role = role;
            this.text = text;
        }
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        prefs = getSharedPreferences(PREFS, MODE_PRIVATE);
        temperature = prefs.getFloat(KEY_TEMP, 0.65f);
        topP = prefs.getFloat(KEY_TOPP, 0.90f);
        repetition = prefs.getFloat(KEY_REP, 1.15f);
        maxNew = prefs.getInt(KEY_MAXNEW, 96);

        modelDir = new File(getFilesDir(), "models");
        if (!modelDir.exists()) {
            modelDir.mkdirs();
        }

        buildUi();
        loadHistory();
        refreshModels();

        String saved = prefs.getString(KEY_MODEL, null);
        File savedFile = saved == null ? null : new File(saved);
        if (savedFile != null && isModel(savedFile)) {
            loadModel(savedFile);
        } else if (!models.isEmpty()) {
            loadModel(models.get(0));
        } else {
            addSystem("Модель не загружена.\nНажми ⚙ → «Импорт .bin».");
        }
    }

    private int dp(float value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }

    private GradientDrawable rounded(int color, float radiusDp) {
        GradientDrawable g = new GradientDrawable();
        g.setColor(color);
        g.setCornerRadius(dp(radiusDp));
        return g;
    }

    private GradientDrawable roundedStroke(int color, float radiusDp, int strokeColor) {
        GradientDrawable g = rounded(color, radiusDp);
        g.setStroke(dp(1), strokeColor);
        return g;
    }

    private void buildUi() {
        if (Build.VERSION.SDK_INT >= 30) {
            getWindow().setDecorFitsSystemWindows(false);
        }
        getWindow().setStatusBarColor(Color.TRANSPARENT);
        getWindow().setNavigationBarColor(COL_BG);
        getWindow().setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE
                | WindowManager.LayoutParams.SOFT_INPUT_STATE_UNSPECIFIED);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(COL_BG);
        basePadLeft = dp(12);
        basePadRight = dp(12);
        basePadTop = dp(8);
        basePadBottom = dp(8);
        root.setPadding(basePadLeft, basePadTop, basePadRight, basePadBottom);
        if (Build.VERSION.SDK_INT >= 30) {
            root.setOnApplyWindowInsetsListener(new View.OnApplyWindowInsetsListener() {
                @Override
                public WindowInsets onApplyWindowInsets(View v, WindowInsets insets) {
                    android.graphics.Insets bars = insets.getInsets(WindowInsets.Type.systemBars());
                    android.graphics.Insets ime = insets.getInsets(WindowInsets.Type.ime());
                    int bottom = Math.max(bars.bottom, ime.bottom);
                    v.setPadding(basePadLeft, basePadTop + bars.top,
                            basePadRight, basePadBottom + bottom);
                    scrollToBottom();
                    return insets;
                }
            });
        }

        LinearLayout header = new LinearLayout(this);
        header.setOrientation(LinearLayout.HORIZONTAL);
        header.setGravity(Gravity.CENTER_VERTICAL);
        header.setPadding(dp(14), dp(12), dp(10), dp(12));
        GradientDrawable headerBg = new GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                new int[]{COL_HEADER_A, COL_HEADER_B});
        float[] radii = new float[]{0, 0, 0, 0, dp(24), dp(24), dp(24), dp(24)};
        headerBg.setCornerRadii(radii);
        header.setBackground(headerBg);

        TextView avatar = new TextView(this);
        avatar.setText("N");
        avatar.setTextColor(Color.WHITE);
        avatar.setTextSize(TypedValue.COMPLEX_UNIT_SP, 22);
        avatar.setTypeface(Typeface.create("sans-serif-black", Typeface.BOLD));
        avatar.setGravity(Gravity.CENTER);
        avatar.setBackground(rounded(COL_ACCENT, 15));
        header.addView(avatar, new LinearLayout.LayoutParams(dp(46), dp(46)));

        LinearLayout titleBox = new LinearLayout(this);
        titleBox.setOrientation(LinearLayout.VERTICAL);
        titleBox.setPadding(dp(12), 0, 0, 0);
        TextView title = new TextView(this);
        title.setText("Noki");
        title.setTextColor(COL_TEXT);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 24);
        title.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));
        statusView = new TextView(this);
        statusView.setTextColor(COL_MUTED);
        statusView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        statusView.setText("загрузка...");
        titleBox.addView(title);
        titleBox.addView(statusView);
        header.addView(titleBox, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        modelChip = new TextView(this);
        modelChip.setTextColor(COL_TEXT);
        modelChip.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        modelChip.setGravity(Gravity.CENTER);
        modelChip.setPadding(dp(10), dp(6), dp(10), dp(6));
        modelChip.setBackground(roundedStroke(COL_SURFACE_2, 14, COL_BORDER));
        modelChip.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { showSettings(); }
        });
        header.addView(modelChip);

        TextView settings = new TextView(this);
        settings.setText("⚙");
        settings.setTextColor(COL_TEXT);
        settings.setTextSize(TypedValue.COMPLEX_UNIT_SP, 25);
        settings.setGravity(Gravity.CENTER);
        settings.setPadding(dp(10), 0, dp(4), 0);
        settings.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { showSettings(); }
        });
        header.addView(settings);

        root.addView(header, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setClipToPadding(false);
        messagesContainer = new LinearLayout(this);
        messagesContainer.setOrientation(LinearLayout.VERTICAL);
        messagesContainer.setPadding(dp(10), dp(10), dp(10), dp(10));
        scroll.addView(messagesContainer, new ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        root.addView(scroll, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        typingView = new TextView(this);
        typingView.setTextColor(COL_MUTED);
        typingView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        typingView.setPadding(dp(18), 0, dp(18), dp(4));
        typingView.setVisibility(View.GONE);
        root.addView(typingView);

        LinearLayout inputBar = new LinearLayout(this);
        inputBar.setOrientation(LinearLayout.HORIZONTAL);
        inputBar.setGravity(Gravity.BOTTOM);
        inputBar.setPadding(dp(10), dp(4), dp(10), dp(2));

        LinearLayout inputShell = new LinearLayout(this);
        inputShell.setOrientation(LinearLayout.HORIZONTAL);
        inputShell.setGravity(Gravity.CENTER_VERTICAL);
        inputShell.setPadding(dp(12), dp(2), dp(6), dp(2));
        inputShell.setBackground(roundedStroke(COL_SURFACE, 22, COL_BORDER));

        input = new EditText(this);
        input.setHint("Сообщение...");
        input.setHintTextColor(COL_MUTED);
        input.setTextColor(COL_TEXT);
        input.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16);
        input.setBackground(null);
        input.setInputType(InputType.TYPE_CLASS_TEXT
                | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
                | InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        input.setMinLines(1);
        input.setMaxLines(4);
        input.setPadding(dp(4), dp(8), dp(4), dp(8));
        input.setOnFocusChangeListener(new View.OnFocusChangeListener() {
            @Override public void onFocusChange(View v, boolean hasFocus) {
                if (hasFocus) {
                    scrollToBottom();
                }
            }
        });
        inputShell.addView(input, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        sendButton = new Button(this);
        sendButton.setText("➤");
        sendButton.setTextSize(TypedValue.COMPLEX_UNIT_SP, 19);
        sendButton.setTextColor(Color.WHITE);
        sendButton.setAllCaps(false);
        sendButton.setPadding(0, 0, 0, 0);
        GradientDrawable sendBg = new GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                new int[]{COL_ACCENT, COL_ACCENT_2});
        sendBg.setCornerRadius(dp(20));
        sendButton.setBackground(sendBg);
        sendButton.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { sendCurrent(); }
        });
        inputShell.addView(sendButton, new LinearLayout.LayoutParams(dp(42), dp(42)));
        inputBar.addView(inputShell, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        root.addView(inputBar, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        setContentView(root);
    }

    private void refreshModels() {
        models.clear();
        HashSet<String> seen = new HashSet<String>();
        collectModels(modelDir, seen);
        collectModels(getExternalFilesDir(null), seen);
        Collections.sort(models, new Comparator<File>() {
            @Override public int compare(File a, File b) {
                return a.getName().compareToIgnoreCase(b.getName());
            }
        });
        ArrayList<String> names = new ArrayList<String>();
        for (File f : models) {
            names.add(f.getName());
        }
        if (names.isEmpty()) {
            names.add("нет моделей");
        }
        if (modelAdapter != null) {
            modelAdapter.clear();
            modelAdapter.addAll(names);
            modelAdapter.notifyDataSetChanged();
        }
        if (loadedModel.length() > 0) {
            modelChip.setText(loadedModel);
        } else {
            modelChip.setText(models.isEmpty() ? "модель" : "выбрать");
        }
    }

    private void collectModels(File dir, HashSet<String> seen) {
        if (dir == null || !dir.isDirectory()) {
            return;
        }
        File[] files = dir.listFiles();
        if (files == null) {
            return;
        }
        for (File f : files) {
            if (isModel(f) && f.getName().toLowerCase(Locale.US).endsWith(".bin")
                    && seen.add(f.getAbsolutePath())) {
                models.add(f);
            }
        }
    }

    private boolean isModel(File f) {
        return f != null && f.isFile() && f.canRead() && f.length() > 1024L * 1024L;
    }

    private CharSequence timeNow() {
        return new SimpleDateFormat("HH:mm", Locale.getDefault()).format(new Date());
    }

    private TextView addBubble(boolean user, String text) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(user ? Gravity.END : Gravity.START);
        row.setPadding(0, dp(3), 0, dp(3));

        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        col.setGravity(user ? Gravity.END : Gravity.START);

        if (!user) {
            TextView name = new TextView(this);
            name.setText("Ноки");
            name.setTextColor(COL_ACCENT);
            name.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
            name.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));
            name.setPadding(dp(4), 0, 0, dp(2));
            col.addView(name);
        }

        TextView bubble = new TextView(this);
        bubble.setText(text);
        bubble.setTextColor(user ? Color.WHITE : COL_TEXT);
        bubble.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        bubble.setLineSpacing(dp(2), 1.0f);
        bubble.setPadding(dp(14), dp(9), dp(14), dp(9));
        bubble.setTextIsSelectable(true);
        bubble.setMaxWidth((int) (getResources().getDisplayMetrics().widthPixels * 0.82f));
        GradientDrawable bg;
        if (user) {
            bg = new GradientDrawable(GradientDrawable.Orientation.TL_BR,
                    new int[]{COL_USER_BUBBLE, COL_ACCENT_2});
            bg.setCornerRadii(new float[]{dp(18), dp(18), dp(18), dp(18), dp(6), dp(6), dp(18), dp(18)});
        } else {
            bg = new GradientDrawable();
            bg.setColor(COL_BOT_BUBBLE);
            bg.setStroke(dp(1), COL_BORDER);
            bg.setCornerRadii(new float[]{dp(18), dp(18), dp(18), dp(18), dp(18), dp(18), dp(6), dp(6)});
        }
        bubble.setBackground(bg);
        col.addView(bubble);

        TextView time = new TextView(this);
        time.setText(timeNow());
        time.setTextColor(COL_MUTED);
        time.setTextSize(TypedValue.COMPLEX_UNIT_SP, 9);
        time.setPadding(dp(8), dp(1), dp(8), 0);
        time.setGravity(user ? Gravity.END : Gravity.START);
        col.addView(time);

        LinearLayout.LayoutParams colParams = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        row.addView(col, colParams);
        messagesContainer.addView(row, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        scrollToBottom();
        return bubble;
    }

    private void addSystem(String text) {
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(COL_MUTED);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        tv.setGravity(Gravity.CENTER);
        tv.setPadding(dp(20), dp(8), dp(20), dp(8));
        messagesContainer.addView(tv, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        scrollToBottom();
    }

    private void scrollToBottom() {
        if (scroll == null) {
            return;
        }
        scroll.post(new Runnable() {
            @Override public void run() {
                // Scroll to the bottom WITHOUT moving focus. fullScroll(FOCUS_DOWN)
                // would pull focus off the EditText onto selectable chat bubbles,
                // dismissing the keyboard and making the input unusable after the
                // first reply. smoothScrollTo only moves the viewport.
                View child = scroll.getChildAt(0);
                int bottom = child == null ? 0 : child.getHeight();
                scroll.smoothScrollTo(0, bottom);
            }
        });
    }

    private void setStatus(String text) {
        statusView.setText(text);
    }

    private void sendCurrent() {
        if (engine == null) {
            addSystem("Сначала загрузи модель .bin (⚙ → «Импорт .bin»).");
            return;
        }
        if (generating) {
            return;
        }
        String text = input.getText().toString().trim();
        if (text.length() == 0) {
            return;
        }
        input.setText("");
        addBubble(true, text);
        history.add(new ChatMessage(0, text));
        saveHistory();
        currentBotText = new StringBuilder();
        currentBotBubble = addBubble(false, "…");
        generating = true;
        setStatus("печатает...");
        typingView.setText("Ноки печатает…");
        typingView.setVisibility(View.VISIBLE);
        if (!engine.send(text, this)) {
            generating = false;
            typingView.setVisibility(View.GONE);
            currentBotBubble.setText("[движок занят]");
        }
        scrollToBottom();
    }

    @Override
    public void onToken(String chunk) {
        if (chunk == null || chunk.length() == 0 || currentBotBubble == null) {
            return;
        }
        if (currentBotText == null) {
            currentBotText = new StringBuilder();
        }
        if (currentBotText.length() == 0) {
            currentBotBubble.setText("");
        }
        currentBotText.append(chunk);
        currentBotBubble.append(chunk);
        scrollToBottom();
    }

    @Override
    public void onDone(SlmEngine.Stats stats) {
        generating = false;
        typingView.setVisibility(View.GONE);
        if (currentBotBubble != null) {
            if (currentBotText == null || currentBotText.length() == 0) {
                currentBotBubble.setText("[пусто]");
            } else {
                history.add(new ChatMessage(1, currentBotText.toString()));
                saveHistory();
            }
        }
        setStatus(String.format(Locale.US, "готова · %d ток · %.1f с",
                stats.generated, stats.seconds));
        currentBotBubble = null;
        currentBotText = null;
        scrollToBottom();
    }

    @Override
    public void onError(String message) {
        generating = false;
        typingView.setVisibility(View.GONE);
        if (currentBotBubble != null) {
            currentBotBubble.setText("[ошибка: " + message + "]");
        } else {
            addSystem("Ошибка: " + message);
        }
        currentBotBubble = null;
        currentBotText = null;
        setStatus("ошибка");
    }

    private void loadModel(final File file) {
        if (!isModel(file)) {
            addSystem("Файл модели не найден.");
            return;
        }
        if (engine != null) {
            engine.close();
            engine = null;
        }
        loadedModel = file.getName();
        modelChip.setText(loadedModel);
        setStatus("загрузка модели...");
        final int threads = Math.max(1, Math.min(4,
                Runtime.getRuntime().availableProcessors()));
        new Thread(new Runnable() {
            @Override public void run() {
                try {
                    final SlmEngine loaded = SlmEngine.load(file.getAbsolutePath(), threads);
                    loaded.setTemperature(temperature);
                    loaded.setTopP(topP);
                    loaded.setRepetitionPenalty(repetition);
                    loaded.setMaxNewTokens(maxNew);
                    loaded.reset();
                    seedHistory(loaded);
                    final SlmEngine.ModelInfo info = loaded.getModelInfo();
                    runOnUiThread(new Runnable() {
                        @Override public void run() {
                            engine = loaded;
                            prefs.edit().putString(KEY_MODEL, file.getAbsolutePath()).apply();
                            setStatus(String.format(Locale.US,
                                    "онлайн · %d слоёв · %d потока · ctx %d",
                                    info.layers, info.threads, info.maxSeq));
                            addSystem("Модель: " + file.getName());
                        }
                    });
                } catch (final Throwable t) {
                    runOnUiThread(new Runnable() {
                        @Override public void run() {
                            setStatus("ошибка загрузки");
                            addSystem("Не удалось загрузить модель: " + t.getMessage());
                        }
                    });
                }
            }
        }, "NokiLoad").start();
    }

    private void seedHistory(SlmEngine target) {
        for (int i = 0; i < history.size(); i++) {
            ChatMessage m = history.get(i);
            if (m.role != 0) {
                continue;
            }
            String user = m.text;
            String bot = "";
            if (i + 1 < history.size() && history.get(i + 1).role == 1) {
                bot = history.get(i + 1).text;
                i++;
            }
            target.seedTurn(user, bot);
        }
    }

    private void saveHistory() {
        try {
            JSONArray arr = new JSONArray();
            int start = Math.max(0, history.size() - 100);
            for (int i = start; i < history.size(); i++) {
                ChatMessage m = history.get(i);
                JSONObject o = new JSONObject();
                o.put("r", m.role);
                o.put("t", m.text);
                arr.put(o);
            }
            prefs.edit().putString(KEY_HISTORY, arr.toString()).apply();
        } catch (Exception ignored) {
        }
    }

    private void loadHistory() {
        String raw = prefs.getString(KEY_HISTORY, null);
        if (raw == null || raw.length() == 0) {
            addSystem("Привет. Я Ноки. Напиши что-нибудь.");
            return;
        }
        try {
            JSONArray arr = new JSONArray(raw);
            for (int i = 0; i < arr.length(); i++) {
                JSONObject o = arr.getJSONObject(i);
                int role = o.optInt("r", 0);
                String text = o.optString("t", "");
                if (text.length() == 0) {
                    continue;
                }
                history.add(new ChatMessage(role, text));
                if (role == 0) {
                    addBubble(true, text);
                } else if (role == 1) {
                    addBubble(false, text);
                } else {
                    addSystem(text);
                }
            }
        } catch (Exception ignored) {
        }
        if (history.isEmpty()) {
            addSystem("Привет. Я Ноки. Напиши что-нибудь.");
        }
    }

    private void newChat() {
        if (engine != null) {
            engine.reset();
        }
        history.clear();
        saveHistory();
        messagesContainer.removeAllViews();
        addSystem("Новый чат.");
        setStatus(engine == null ? "нет модели" : "онлайн");
    }

    private void exportChat() {
        StringBuilder sb = new StringBuilder();
        for (ChatMessage m : history) {
            if (m.role == 0) {
                sb.append("Ты: ").append(m.text).append("\n");
            } else if (m.role == 1) {
                sb.append("Ноки: ").append(m.text).append("\n");
            }
            sb.append("\n");
        }
        if (sb.length() == 0) {
            Toast.makeText(this, "История пуста", Toast.LENGTH_SHORT).show();
            return;
        }
        Intent intent = new Intent(Intent.ACTION_SEND);
        intent.setType("text/plain");
        intent.putExtra(Intent.EXTRA_SUBJECT, "Noki chat");
        intent.putExtra(Intent.EXTRA_TEXT, sb.toString());
        startActivity(Intent.createChooser(intent, "Экспорт переписки"));
    }

    private void showSettings() {
        final Dialog dialog = new Dialog(this);
        dialog.requestWindowFeature(Window.FEATURE_NO_TITLE);
        dialog.setCanceledOnTouchOutside(true);

        ScrollView scrollView = new ScrollView(this);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(dp(20), dp(18), dp(20), dp(16));
        GradientDrawable bg = new GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                new int[]{COL_HEADER_A, COL_BG});
        bg.setCornerRadius(dp(26));
        root.setBackground(bg);
        scrollView.addView(root);

        TextView title = new TextView(this);
        title.setText("Настройки");
        title.setTextColor(COL_TEXT);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 22);
        title.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));
        root.addView(title);

        TextView modelLabel = new TextView(this);
        modelLabel.setText("Модель");
        modelLabel.setTextColor(COL_MUTED);
        modelLabel.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        modelLabel.setPadding(0, dp(14), 0, dp(4));
        root.addView(modelLabel);

        LinearLayout modelRow = new LinearLayout(this);
        modelRow.setOrientation(LinearLayout.HORIZONTAL);
        modelRow.setGravity(Gravity.CENTER_VERTICAL);
        final Spinner spinner = new Spinner(this);
        modelAdapter = new ArrayAdapter<String>(this,
                android.R.layout.simple_spinner_item, new ArrayList<String>());
        modelAdapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        spinner.setAdapter(modelAdapter);
        modelRow.addView(spinner, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        refreshModels();
        Button load = new Button(this);
        load.setText("Загрузить");
        load.setAllCaps(false);
        load.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) {
                int pos = spinner.getSelectedItemPosition();
                if (pos >= 0 && pos < models.size()) {
                    dialog.dismiss();
                    loadModel(models.get(pos));
                }
            }
        });
        modelRow.addView(load);
        root.addView(modelRow);

        Button importButton = new Button(this);
        importButton.setText("Импорт .bin через файлы");
        importButton.setAllCaps(false);
        importButton.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) {
                dialog.dismiss();
                Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                intent.addCategory(Intent.CATEGORY_OPENABLE);
                intent.setType("*/*");
                startActivityForResult(intent, REQ_IMPORT);
            }
        });
        root.addView(importButton, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        TextView presetLabel = new TextView(this);
        presetLabel.setText("Пресеты");
        presetLabel.setTextColor(COL_MUTED);
        presetLabel.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        presetLabel.setPadding(0, dp(14), 0, dp(4));
        root.addView(presetLabel);

        LinearLayout presetRow = new LinearLayout(this);
        presetRow.setOrientation(LinearLayout.HORIZONTAL);
        final Button canon = new Button(this);
        canon.setText("Канон");
        canon.setAllCaps(false);
        final Button strict = new Button(this);
        strict.setText("Строго");
        strict.setAllCaps(false);
        final Button alive = new Button(this);
        alive.setText("Живо");
        alive.setAllCaps(false);
        presetRow.addView(canon, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        presetRow.addView(strict, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        presetRow.addView(alive, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        root.addView(presetRow);

        final TextView tempLabel = new TextView(this);
        final SeekBar tempBar = new SeekBar(this);
        tempBar.setMax(140);
        tempBar.setProgress(Math.round((temperature - 0.1f) / 1.4f * 140f));
        tempLabel.setTextColor(COL_MUTED);
        tempLabel.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        tempLabel.setPadding(0, dp(10), 0, 0);
        tempLabel.setText(String.format(Locale.US, "Температура: %.2f", temperature));
        tempBar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                temperature = 0.1f + (progress / 140f) * 1.4f;
                tempLabel.setText(String.format(Locale.US, "Температура: %.2f", temperature));
                if (engine != null) {
                    engine.setTemperature(temperature);
                }
                prefs.edit().putFloat(KEY_TEMP, temperature).apply();
            }
            @Override public void onStartTrackingTouch(SeekBar seekBar) { }
            @Override public void onStopTrackingTouch(SeekBar seekBar) { }
        });
        root.addView(tempLabel);
        root.addView(tempBar);

        final TextView maxLabel = new TextView(this);
        final SeekBar maxBar = new SeekBar(this);
        maxBar.setMax(152);
        maxBar.setProgress(Math.max(0, Math.min(152, maxNew - 8)));
        maxLabel.setTextColor(COL_MUTED);
        maxLabel.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        maxLabel.setPadding(0, dp(10), 0, 0);
        maxLabel.setText("Максимум токенов: " + maxNew);
        maxBar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                maxNew = 8 + progress;
                maxLabel.setText("Максимум токенов: " + maxNew);
                if (engine != null) {
                    engine.setMaxNewTokens(maxNew);
                }
                prefs.edit().putInt(KEY_MAXNEW, maxNew).apply();
            }
            @Override public void onStartTrackingTouch(SeekBar seekBar) { }
            @Override public void onStopTrackingTouch(SeekBar seekBar) { }
        });
        root.addView(maxLabel);
        root.addView(maxBar);

        final TextView topPLabel = new TextView(this);
        final SeekBar topPBar = new SeekBar(this);
        topPBar.setMax(95);
        topPBar.setProgress(Math.round((topP - 0.05f) / 0.95f * 95f));
        topPLabel.setTextColor(COL_MUTED);
        topPLabel.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        topPLabel.setPadding(0, dp(10), 0, 0);
        topPLabel.setText(String.format(Locale.US, "Top-p: %.2f", topP));
        topPBar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                topP = 0.05f + (progress / 95f) * 0.95f;
                topPLabel.setText(String.format(Locale.US, "Top-p: %.2f", topP));
                if (engine != null) {
                    engine.setTopP(topP);
                }
                prefs.edit().putFloat(KEY_TOPP, topP).apply();
            }
            @Override public void onStartTrackingTouch(SeekBar seekBar) { }
            @Override public void onStopTrackingTouch(SeekBar seekBar) { }
        });
        root.addView(topPLabel);
        root.addView(topPBar);

        final TextView repLabel = new TextView(this);
        final SeekBar repBar = new SeekBar(this);
        repBar.setMax(100);
        repBar.setProgress(Math.round((repetition - 1.0f) / 1.0f * 100f));
        repLabel.setTextColor(COL_MUTED);
        repLabel.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        repLabel.setPadding(0, dp(10), 0, 0);
        repLabel.setText(String.format(Locale.US, "Repetition penalty: %.2f", repetition));
        repBar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                repetition = 1.0f + progress / 100f;
                repLabel.setText(String.format(Locale.US, "Repetition penalty: %.2f", repetition));
                if (engine != null) {
                    engine.setRepetitionPenalty(repetition);
                }
                prefs.edit().putFloat(KEY_REP, repetition).apply();
            }
            @Override public void onStartTrackingTouch(SeekBar seekBar) { }
            @Override public void onStopTrackingTouch(SeekBar seekBar) { }
        });
        root.addView(repLabel);
        root.addView(repBar);

        View.OnClickListener presetClick = new View.OnClickListener() {
            @Override public void onClick(View v) {
                if (v == canon) {
                    temperature = 0.52f; topP = 0.88f; repetition = 1.15f; maxNew = 80;
                } else if (v == strict) {
                    temperature = 0.38f; topP = 0.80f; repetition = 1.18f; maxNew = 64;
                } else {
                    temperature = 0.75f; topP = 0.92f; repetition = 1.10f; maxNew = 120;
                }
                tempBar.setProgress(Math.round((temperature - 0.1f) / 1.4f * 140f));
                topPBar.setProgress(Math.round((topP - 0.05f) / 0.95f * 95f));
                repBar.setProgress(Math.round((repetition - 1.0f) / 1.0f * 100f));
                maxBar.setProgress(maxNew - 8);
            }
        };
        canon.setOnClickListener(presetClick);
        strict.setOnClickListener(presetClick);
        alive.setOnClickListener(presetClick);

        LinearLayout actions = new LinearLayout(this);
        actions.setOrientation(LinearLayout.HORIZONTAL);
        Button newChat = new Button(this);
        newChat.setText("Новый чат");
        newChat.setAllCaps(false);
        newChat.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) {
                dialog.dismiss();
                newChat();
            }
        });
        Button export = new Button(this);
        export.setText("Экспорт");
        export.setAllCaps(false);
        export.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { exportChat(); }
        });
        Button close = new Button(this);
        close.setText("Готово");
        close.setAllCaps(false);
        close.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { dialog.dismiss(); }
        });
        actions.addView(newChat, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        actions.addView(export, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        actions.addView(close, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        root.addView(actions);

        dialog.setContentView(scrollView);
        Window window = dialog.getWindow();
        if (window != null) {
            window.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
            int width = (int) (getResources().getDisplayMetrics().widthPixels * 0.92f);
            int height = (int) (getResources().getDisplayMetrics().heightPixels * 0.86f);
            window.setLayout(width, height);
        }
        dialog.show();
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != REQ_IMPORT || resultCode != RESULT_OK || data == null) {
            return;
        }
        final Uri uri = data.getData();
        if (uri == null) {
            return;
        }
        addSystem("Импорт модели...");
        new Thread(new Runnable() {
            @Override public void run() {
                try {
                    String name = queryDisplayName(uri);
                    if (name == null || name.length() == 0) {
                        name = "noki-model.bin";
                    }
                    if (!name.toLowerCase(Locale.US).endsWith(".bin")) {
                        name += ".bin";
                    }
                    name = name.replaceAll("[^A-Za-z0-9._-]", "_");
                    final File dst = new File(modelDir, name);
                    File tmp = new File(modelDir, name + ".part");
                    InputStream in = getContentResolver().openInputStream(uri);
                    if (in == null) {
                        throw new Exception("не открывается файл");
                    }
                    FileOutputStream out = new FileOutputStream(tmp);
                    try {
                        byte[] buf = new byte[256 * 1024];
                        int n;
                        long total = 0;
                        while ((n = in.read(buf)) > 0) {
                            out.write(buf, 0, n);
                            total += n;
                            if (total > 512L * 1024L * 1024L) {
                                throw new Exception("файл слишком большой");
                            }
                        }
                    } finally {
                        try { out.close(); } catch (Exception ignored) { }
                        try { in.close(); } catch (Exception ignored) { }
                    }
                    if (tmp.length() < 1024L * 1024L) {
                        tmp.delete();
                        throw new Exception("файл меньше 1 МБ");
                    }
                    if (dst.exists() && !dst.delete()) {
                        throw new Exception("не удалось заменить старую модель");
                    }
                    if (!tmp.renameTo(dst)) {
                        throw new Exception("не удалось сохранить модель");
                    }
                    runOnUiThread(new Runnable() {
                        @Override public void run() {
                            refreshModels();
                            loadModel(dst);
                        }
                    });
                } catch (final Exception exc) {
                    runOnUiThread(new Runnable() {
                        @Override public void run() {
                            addSystem("Ошибка импорта: " + exc.getMessage());
                        }
                    });
                }
            }
        }, "NokiImport").start();
    }

    private String queryDisplayName(Uri uri) {
        Cursor cursor = null;
        try {
            cursor = getContentResolver().query(uri,
                    new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null);
            if (cursor != null && cursor.moveToFirst()) {
                int idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (idx >= 0) {
                    return cursor.getString(idx);
                }
            }
        } catch (Exception ignored) {
        } finally {
            if (cursor != null) {
                cursor.close();
            }
        }
        return null;
    }

    @Override
    public void onBackPressed() {
        if (generating && engine != null) {
            engine.cancel();
            setStatus("отмена...");
            return;
        }
        super.onBackPressed();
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
