package com.particle.nokiachat;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.Typeface;
import android.util.AttributeSet;
import android.util.Log;
import android.view.KeyEvent;
import android.view.View;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/** Софтверный Canvas-чат под 240x320, без touch и без HWUI. */
final class ChatView extends View implements SlmEngine.Listener {
    interface Host {
        void onRetryModel();

        List<File> onListModels();

        File onGetCurrentModel();

        void onSelectModel(File model);

        float onGetTemperature();

        void onSetTemperature(float temp);
    }

    private static final String TAG = "NokiUI";
    private static final int HEADER_H = 40;
    private static final int INPUT_H = 44;
    private static final int BOTTOM_H = 34;
    private static final int PAD = 8;

    private static final int KIND_USER = 0;
    private static final int KIND_BOT = 1;
    private static final int KIND_SYSTEM = 2;

    private static final int MENU_NONE = 0;
    private static final int MENU_MAIN = 1;
    private static final int MENU_MODELS = 2;
    private static final int MENU_TEMP = 3;

    private static final int ACT_RESET = 1;
    private static final int ACT_MODELS = 2;
    private static final int ACT_TEMP = 3;
    private static final int ACT_PICK_MODEL = 100;
    private static final int ACT_RETRY_MODEL = 101;
    private static final int ACT_PICK_TEMP = 200;

    private static final float[] TEMP_PRESETS = {0.40f, 0.55f, 0.65f, 0.80f, 0.95f};
    private static final String[] TEMP_DESCS = {
            "строгая, минимум фантазии",
            "спокойная, чёткая речь",
            "баланс (рекомендуется)",
            "живая, более свободная",
            "хаос и эксперименты"
    };

    private static final int COL_BG = 0xFF0B0B10;
    private static final int COL_HEADER = 0xFF1B1B26;
    private static final int COL_HEADER_LINE = 0xFF34344A;
    private static final int COL_NAME = 0xFFFF80AB;
    private static final int COL_STATUS = 0xFFB8B8CC;
    private static final int COL_USER = 0xFF9CDCFE;
    private static final int COL_BOT = 0xFFFFDCE8;
    private static final int COL_SYSTEM = 0xFF9A9AAA;
    private static final int COL_INPUT_BG = 0xFF181822;
    private static final int COL_INPUT = 0xFFFFFFFF;
    private static final int COL_KEY = 0xFFFF80AB;
    private static final int COL_KEY_DIM = 0xFF7A7A90;
    private static final int COL_DIM = 0xCC06060A;
    private static final int COL_MENU_BG = 0xFF161622;
    private static final int COL_MENU_SEL = 0xFF2B2B42;

    private static final class Msg {
        final int kind;
        final StringBuilder text = new StringBuilder();

        Msg(int kind, String initial) {
            this.kind = kind;
            if (initial != null) {
                text.append(initial);
            }
        }
    }

    private static final class MenuItem {
        final int action;
        final String title;
        final String subtitle;
        final File file;
        final float value;

        MenuItem(int action, String title, String subtitle, File file) {
            this(action, title, subtitle, file, 0.0f);
        }

        MenuItem(int action, String title, String subtitle, File file, float value) {
            this.action = action;
            this.title = title;
            this.subtitle = subtitle;
            this.file = file;
            this.value = value;
        }
    }

    private final Paint pName = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint pStatus = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint pMsg = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint pSmall = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint pInput = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint pKey = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint pBg = new Paint();
    private final ArrayList<Msg> messages = new ArrayList<Msg>();
    private final ArrayList<MenuItem> menuItems = new ArrayList<MenuItem>();
    private final T9Input t9 = new T9Input();

    private Host host;
    private SlmEngine engine;
    private SlmEngine.ModelInfo info;
    private String modelName = "";
    private Msg currentBot;
    private boolean generating;
    private String status = "загрузка...";
    private String modelHint;
    private int scrollPx;
    private float rssMb = -1.0f;
    private float hwmMb = -1.0f;
    private long lastMemoryRead;

    private int menuMode = MENU_NONE;
    private int menuCursor = 0;

    ChatView(Context context) {
        this(context, null);
    }

    ChatView(Context context, AttributeSet attrs) {
        super(context, attrs);
        setBackgroundColor(COL_BG);
        setFocusable(true);
        setFocusableInTouchMode(true);
        setClickable(false);
        setLongClickable(false);

        pName.setColor(COL_NAME);
        pName.setTextSize(18.0f);
        pName.setTypeface(Typeface.create(Typeface.DEFAULT, Typeface.BOLD));

        pStatus.setColor(COL_STATUS);
        pStatus.setTextSize(9.0f);
        pStatus.setTypeface(Typeface.DEFAULT);

        pMsg.setColor(COL_BOT);
        pMsg.setTextSize(11.0f);
        pMsg.setTypeface(Typeface.DEFAULT);

        pSmall.setColor(COL_SYSTEM);
        pSmall.setTextSize(9.0f);

        pInput.setColor(COL_INPUT);
        pInput.setTextSize(12.0f);

        pKey.setColor(COL_KEY);
        pKey.setTextSize(9.0f);
        pKey.setTypeface(Typeface.create(Typeface.DEFAULT, Typeface.BOLD));

        pBg.setColor(COL_HEADER);
    }

    void setHost(Host host) {
        this.host = host;
    }

    void showLoading(String name) {
        engine = null;
        info = null;
        generating = false;
        currentBot = null;
        menuMode = MENU_NONE;
        status = name != null && name.length() > 0
                ? "загрузка " + name + "..."
                : "загрузка модели...";
        invalidate();
    }

    void onEngineReady(SlmEngine e, SlmEngine.ModelInfo modelInfo, String name) {
        engine = e;
        info = modelInfo;
        modelName = name != null ? name : "";
        generating = false;
        currentBot = null;
        menuMode = MENU_NONE;
        scrollPx = 0;
        status = "на связи :3";
        messages.clear();
        String label = modelName.length() > 0 ? modelName + "\n" : "";
        addSystem("Модель загружена: " + label
                + info.layers + " слоёв, ctx " + info.maxSeq
                + ", " + info.threads + " потока.");
        Log.i(TAG, "engine ready: " + modelName + " params=" + info.params);
        MemoryInfo.log("after_model_load");
        requestFocus();
        invalidate();
    }

    void showModelMissing(String hint) {
        engine = null;
        info = null;
        modelName = "";
        modelHint = hint;
        generating = false;
        menuMode = MENU_NONE;
        status = "нет модели";
        messages.clear();
        addSystem(hint);
        invalidate();
    }

    void showError(String message) {
        generating = false;
        currentBot = null;
        menuMode = MENU_NONE;
        status = "ошибка";
        addSystem("Ошибка: " + message);
        invalidate();
    }

    boolean isGenerating() {
        return generating;
    }

    boolean isMenuOpen() {
        return menuMode != MENU_NONE;
    }

    void closeMenu() {
        if (menuMode != MENU_NONE) {
            menuMode = MENU_NONE;
            menuItems.clear();
            invalidate();
        }
    }

    SlmEngine getEngine() {
        return engine;
    }

    private void openMainMenu() {
        menuItems.clear();
        String curLabel = modelName.length() > 0 ? modelName : "не выбрана";
        float curTemp = host != null ? host.onGetTemperature() : 0.65f;
        menuItems.add(new MenuItem(ACT_MODELS, "Выбор модели", curLabel, null));
        menuItems.add(new MenuItem(ACT_TEMP, "Температура",
                String.format(Locale.US, "сейчас %.2f", curTemp), null));
        menuItems.add(new MenuItem(ACT_RESET, "Сброс контекста", "очистить чат и память", null));
        menuMode = MENU_MAIN;
        menuCursor = 0;
        invalidate();
    }

    private void openModelsMenu() {
        menuItems.clear();
        List<File> files = host != null ? host.onListModels() : null;
        File cur = host != null ? host.onGetCurrentModel() : null;
        String curPath = cur != null ? cur.getAbsolutePath() : "";
        int activeIdx = 0;
        if (files != null && !files.isEmpty()) {
            for (int i = 0; i < files.size(); i++) {
                File f = files.get(i);
                boolean active = f.getAbsolutePath().equals(curPath);
                if (active) {
                    activeIdx = i;
                }
                String title = (active ? "● " : "  ") + f.getName();
                String sub = String.format(Locale.US, "%.1f МБ%s",
                        f.length() / (1024.0 * 1024.0),
                        active ? " · активна" : "");
                menuItems.add(new MenuItem(ACT_PICK_MODEL, title, sub, f));
            }
        } else {
            menuItems.add(new MenuItem(ACT_RETRY_MODEL, "Файлы .bin не найдены",
                    "OK — проверить снова", null));
        }
        menuMode = MENU_MODELS;
        menuCursor = activeIdx;
        invalidate();
    }

    private void openTempMenu() {
        menuItems.clear();
        float cur = host != null ? host.onGetTemperature() : 0.65f;
        int activeIdx = 0;
        float bestDiff = 999.0f;
        for (int i = 0; i < TEMP_PRESETS.length; i++) {
            float t = TEMP_PRESETS[i];
            float diff = Math.abs(t - cur);
            if (diff < bestDiff) {
                bestDiff = diff;
                activeIdx = i;
            }
        }
        for (int i = 0; i < TEMP_PRESETS.length; i++) {
            float t = TEMP_PRESETS[i];
            boolean active = (i == activeIdx);
            String title = String.format(Locale.US, "%s%.2f", active ? "● " : "  ", t);
            menuItems.add(new MenuItem(ACT_PICK_TEMP, title, TEMP_DESCS[i], null, t));
        }
        menuMode = MENU_TEMP;
        menuCursor = activeIdx;
        invalidate();
    }

    private void executeMenuItem() {
        if (menuItems.isEmpty() || menuCursor < 0 || menuCursor >= menuItems.size()) {
            closeMenu();
            return;
        }
        MenuItem item = menuItems.get(menuCursor);
        switch (item.action) {
            case ACT_RESET:
                closeMenu();
                resetConversation();
                break;
            case ACT_MODELS:
                openModelsMenu();
                break;
            case ACT_TEMP:
                openTempMenu();
                break;
            case ACT_PICK_TEMP:
                closeMenu();
                if (host != null) {
                    host.onSetTemperature(item.value);
                }
                status = String.format(Locale.US, "temp %.2f", item.value);
                invalidate();
                break;
            case ACT_PICK_MODEL:
                closeMenu();
                if (host != null && item.file != null) {
                    File cur = host.onGetCurrentModel();
                    if (cur != null && cur.getAbsolutePath().equals(item.file.getAbsolutePath())
                            && engine != null) {
                        status = "уже активна";
                        invalidate();
                    } else {
                        host.onSelectModel(item.file);
                    }
                }
                break;
            case ACT_RETRY_MODEL:
                closeMenu();
                if (host != null) {
                    host.onRetryModel();
                }
                break;
            default:
                closeMenu();
                break;
        }
    }

    private boolean handleMenuKey(int keyCode, int repeat) {
        switch (keyCode) {
            case KeyEvent.KEYCODE_DPAD_UP:
                if (!menuItems.isEmpty()) {
                    menuCursor = (menuCursor - 1 + menuItems.size()) % menuItems.size();
                    invalidate();
                }
                return true;
            case KeyEvent.KEYCODE_DPAD_DOWN:
                if (!menuItems.isEmpty()) {
                    menuCursor = (menuCursor + 1) % menuItems.size();
                    invalidate();
                }
                return true;
            case KeyEvent.KEYCODE_DPAD_CENTER:
            case KeyEvent.KEYCODE_ENTER:
            case KeyEvent.KEYCODE_NUMPAD_ENTER:
                if (repeat == 0) {
                    executeMenuItem();
                }
                return true;
            case KeyEvent.KEYCODE_SOFT_LEFT:
            case KeyEvent.KEYCODE_MENU:
                if (repeat == 0) {
                    closeMenu();
                }
                return true;
            case KeyEvent.KEYCODE_SOFT_RIGHT:
            case KeyEvent.KEYCODE_BACK:
                if (repeat == 0) {
                    if (menuMode == MENU_MODELS || menuMode == MENU_TEMP) {
                        openMainMenu();
                    } else {
                        closeMenu();
                    }
                }
                return true;
            default:
                return true;
        }
    }

    private void addSystem(String text) {
        messages.add(new Msg(KIND_SYSTEM, text));
        trimMessages();
    }

    private void trimMessages() {
        while (messages.size() > 80) {
            messages.remove(0);
        }
    }

    private void sendCurrent() {
        if (engine == null) {
            if (host != null) {
                host.onRetryModel();
            }
            return;
        }
        if (generating) {
            status = "не так быстро >_<";
            invalidate();
            return;
        }
        String text = t9.getText().trim();
        if (text.length() == 0) {
            return;
        }
        Log.i(TAG, "user: " + text);
        messages.add(new Msg(KIND_USER, text));
        trimMessages();
        t9.clear();
        scrollPx = 0;
        currentBot = new Msg(KIND_BOT, "");
        messages.add(currentBot);
        generating = true;
        status = "печатает... o///o";
        invalidate();
        if (!engine.send(text, this)) {
            generating = false;
            currentBot = null;
            status = "движок занят";
            invalidate();
        }
    }

    private void resetConversation() {
        if (engine != null) {
            engine.reset();
        }
        messages.clear();
        currentBot = null;
        generating = false;
        scrollPx = 0;
        t9.clear();
        status = "контекст сброшен";
        addSystem("[контекст сброшен]");
        invalidate();
    }

    private void cancelGeneration() {
        if (engine != null) {
            engine.cancel();
            status = "отмена...";
            invalidate();
        }
    }

    @Override
    public void onToken(String chunk) {
        if (!generating || currentBot == null) {
            return;
        }
        currentBot.text.append(chunk);
        invalidate();
    }

    @Override
    public void onDone(SlmEngine.Stats stats) {
        if (!generating) {
            return;
        }
        generating = false;
        if (currentBot != null && currentBot.text.length() == 0) {
            currentBot.text.append(stats.stoppedCancel != 0 ? "[отменено]" : "…");
        }
        StringBuilder s = new StringBuilder();
        if (stats.stoppedCancel != 0) {
            s.append("отменено");
        } else if (stats.trimmedHistory != 0) {
            s.append("окно обрезано");
        } else if (stats.hitLimit != 0) {
            s.append("лимит токенов");
        } else {
            s.append("на связи :3");
        }
        s.append(" · ").append(stats.generated).append(" т.");
        status = s.toString();
        Log.i(TAG, "done: gen=" + stats.generated + " eos=" + stats.stoppedEos
                + " user=" + stats.stoppedUser + " limit=" + stats.hitLimit
                + " trim=" + stats.trimmedHistory + " cancel=" + stats.stoppedCancel
                + " ctx=" + stats.contextTokens + " sec=" + stats.seconds);
        if (currentBot != null) {
            Log.i(TAG, "bot: " + currentBot.text);
        }
        MemoryInfo.log("after_reply");
        currentBot = null;
        invalidate();
    }

    @Override
    public void onError(String message) {
        generating = false;
        currentBot = null;
        status = "ошибка";
        addSystem("Ошибка: " + message);
        invalidate();
    }

    @Override
    public boolean onKeyDown(int keyCode, KeyEvent event) {
        int repeat = event.getRepeatCount();
        if (menuMode != MENU_NONE) {
            return handleMenuKey(keyCode, repeat);
        }
        switch (keyCode) {
            case KeyEvent.KEYCODE_DPAD_UP:
                scrollPx += 22;
                invalidate();
                return true;
            case KeyEvent.KEYCODE_DPAD_DOWN:
                scrollPx = Math.max(0, scrollPx - 22);
                invalidate();
                return true;
            case KeyEvent.KEYCODE_DPAD_CENTER:
            case KeyEvent.KEYCODE_ENTER:
            case KeyEvent.KEYCODE_NUMPAD_ENTER:
                if (repeat == 0) {
                    sendCurrent();
                }
                return true;
            case KeyEvent.KEYCODE_SOFT_LEFT:
            case KeyEvent.KEYCODE_MENU:
                if (repeat == 0) {
                    openMainMenu();
                }
                return true;
            case KeyEvent.KEYCODE_SOFT_RIGHT:
                if (repeat == 0) {
                    if (generating) {
                        cancelGeneration();
                    } else {
                        t9.backspace();
                        invalidate();
                    }
                }
                return true;
            case KeyEvent.KEYCODE_BACK:
                if (generating) {
                    cancelGeneration();
                    return true;
                }
                if (t9.length() > 0) {
                    t9.backspace();
                    invalidate();
                    return true;
                }
                return false;
            case KeyEvent.KEYCODE_DEL:
            case KeyEvent.KEYCODE_FORWARD_DEL:
                if (repeat == 0) {
                    t9.backspace();
                    invalidate();
                }
                return true;
            case KeyEvent.KEYCODE_STAR:
                if (repeat == 0) {
                    t9.star();
                    invalidate();
                }
                return true;
            case KeyEvent.KEYCODE_POUND:
                if (repeat == 0) {
                    t9.toggleLayout();
                    invalidate();
                }
                return true;
            case KeyEvent.KEYCODE_SPACE:
                if (repeat == 0) {
                    t9.space();
                    invalidate();
                }
                return true;
            default:
                break;
        }

        if (keyCode >= KeyEvent.KEYCODE_0 && keyCode <= KeyEvent.KEYCODE_9) {
            if (repeat == 0) {
                t9.onDigit(keyCode - KeyEvent.KEYCODE_0, System.currentTimeMillis());
                invalidate();
            }
            return true;
        }
        if (keyCode >= KeyEvent.KEYCODE_A && keyCode <= KeyEvent.KEYCODE_Z) {
            if (repeat == 0) {
                t9.insertChar((char) ('a' + (keyCode - KeyEvent.KEYCODE_A)));
                invalidate();
            }
            return true;
        }
        int unicode = event.getUnicodeChar();
        if (unicode >= 0x0400 && unicode <= 0x04FF) {
            t9.insertChar((char) unicode);
            invalidate();
        }
        return super.onKeyDown(keyCode, event);
    }

    @Override
    protected void onAttachedToWindow() {
        super.onAttachedToWindow();
        requestFocus();
    }

    @Override
    public void onWindowFocusChanged(boolean hasWindowFocus) {
        super.onWindowFocusChanged(hasWindowFocus);
        if (hasWindowFocus) {
            requestFocus();
        }
    }

    @Override
    public boolean onTouchEvent(android.view.MotionEvent event) {
        return false; // сенсора нет
    }

    private void updateMemory() {
        long now = System.currentTimeMillis();
        if (now - lastMemoryRead < 1000L) {
            return;
        }
        lastMemoryRead = now;
        MemoryInfo.Snapshot s = MemoryInfo.read();
        if (s != null) {
            rssMb = s.rssMb;
            hwmMb = s.hwmMb;
        }
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        int w = getWidth();
        int h = getHeight();
        if (w <= 0 || h <= 0) {
            return;
        }
        updateMemory();
        int histTop = HEADER_H;
        int histBottom = h - INPUT_H - BOTTOM_H;
        int histH = histBottom - histTop;
        if (histH < 30) {
            histH = 30;
            histBottom = histTop + histH;
        }

        canvas.drawColor(COL_BG);
        drawHeader(canvas, w);
        drawHistory(canvas, w, histTop, histBottom, histH);
        drawInput(canvas, w, histBottom);
        if (menuMode != MENU_NONE) {
            drawMenuOverlay(canvas, w, h - BOTTOM_H);
        }
        drawBottom(canvas, w, h);
    }

    private void drawHeader(Canvas canvas, int w) {
        pBg.setColor(COL_HEADER);
        canvas.drawRect(0, 0, w, HEADER_H, pBg);
        pBg.setColor(COL_HEADER_LINE);
        canvas.drawRect(0, HEADER_H - 1, w, HEADER_H, pBg);

        canvas.drawText("Ноки", PAD, 21.0f, pName);
        String mem = String.format(Locale.US, "RSS %.0f/%.0fM", rssMb, hwmMb);
        if (rssMb < 0) {
            mem = "RSS --/--M";
        }
        pStatus.setTextAlign(Paint.Align.RIGHT);
        canvas.drawText(mem, w - PAD, 14.0f, pStatus);
        pStatus.setTextAlign(Paint.Align.LEFT);

        String line2 = status;
        if (engine != null) {
            line2 += " · ctx " + engine.historyTokens() + " · " + t9.layoutName();
        } else if (modelHint != null) {
            line2 += " · центр = повтор";
        }
        canvas.drawText(line2, PAD, 33.0f, pStatus);
    }

    private void drawMenuOverlay(Canvas canvas, int w, int availH) {
        pBg.setColor(COL_DIM);
        canvas.drawRect(0, HEADER_H, w, availH, pBg);

        int padX = 12;
        int boxW = w - 2 * padX;
        int titleH = 24;
        int rowH = 32;
        int maxRows = Math.max(1, (availH - HEADER_H - 24 - titleH) / rowH);
        int visibleRows = Math.min(Math.max(1, menuItems.size()), maxRows);
        int boxH = titleH + visibleRows * rowH + 6;
        int boxTop = HEADER_H + Math.max(8, (availH - HEADER_H - boxH) / 2);

        pBg.setColor(COL_HEADER_LINE);
        canvas.drawRect(padX - 1, boxTop - 1, padX + boxW + 1, boxTop + boxH + 1, pBg);
        pBg.setColor(COL_MENU_BG);
        canvas.drawRect(padX, boxTop, padX + boxW, boxTop + boxH, pBg);

        pBg.setColor(COL_HEADER);
        canvas.drawRect(padX, boxTop, padX + boxW, boxTop + titleH, pBg);
        pBg.setColor(COL_HEADER_LINE);
        canvas.drawRect(padX, boxTop + titleH - 1, padX + boxW, boxTop + titleH, pBg);

        String heading;
        if (menuMode == MENU_MODELS) {
            heading = "Модели (" + menuItems.size() + ")";
        } else if (menuMode == MENU_TEMP) {
            heading = "Температура";
        } else {
            heading = "Меню";
        }
        pMsg.setColor(COL_NAME);
        canvas.drawText(heading, padX + 8, boxTop + 16, pMsg);

        int firstIdx = 0;
        if (menuCursor >= visibleRows) {
            firstIdx = menuCursor - visibleRows + 1;
        }
        int listTop = boxTop + titleH + 3;
        int textMaxW = boxW - 18;
        for (int i = 0; i < visibleRows && firstIdx + i < menuItems.size(); i++) {
            int idx = firstIdx + i;
            MenuItem item = menuItems.get(idx);
            int ry = listTop + i * rowH;
            boolean sel = (idx == menuCursor);
            if (sel) {
                pBg.setColor(COL_MENU_SEL);
                canvas.drawRect(padX + 2, ry, padX + boxW - 2, ry + rowH - 2, pBg);
                pBg.setColor(COL_NAME);
                canvas.drawRect(padX + 2, ry, padX + 5, ry + rowH - 2, pBg);
            }
            pMsg.setColor(sel ? COL_INPUT : COL_BOT);
            canvas.drawText(ellipsize(item.title, pMsg, textMaxW),
                    padX + 10, ry + 13, pMsg);
            if (item.subtitle != null && item.subtitle.length() > 0) {
                pSmall.setColor(sel ? COL_STATUS : COL_SYSTEM);
                canvas.drawText(ellipsize(item.subtitle, pSmall, textMaxW),
                        padX + 10, ry + 25, pSmall);
            }
        }
    }

    private String ellipsize(String text, Paint paint, int maxWidth) {
        if (text == null) {
            return "";
        }
        if (paint.measureText(text) <= maxWidth) {
            return text;
        }
        int count = paint.breakText(text, true, maxWidth - paint.measureText("…"), null);
        if (count < 1) {
            count = 1;
        }
        return text.substring(0, count) + "…";
    }

    private void drawHistory(Canvas canvas, int w, int top, int bottom, int histH) {
        ArrayList<String> lines = new ArrayList<String>();
        ArrayList<Integer> colors = new ArrayList<Integer>();
        for (Msg m : messages) {
            String prefix = m.kind == KIND_USER ? "Ты: "
                    : (m.kind == KIND_BOT ? "Ноки: " : "");
            int color = m.kind == KIND_USER ? COL_USER
                    : (m.kind == KIND_BOT ? COL_BOT : COL_SYSTEM);
            String body = m.text.toString();
            if (body.length() == 0) {
                body = " ";
            }
            String[] paragraphs = body.split("\n", -1);
            boolean first = true;
            for (String paragraph : paragraphs) {
                String source = first ? prefix + paragraph : paragraph;
                first = false;
                wrap(source, pMsg, w - 2 * PAD, lines, colors, color);
            }
            lines.add("");
            colors.add(COL_SYSTEM);
        }
        int lineH = 13;
        int total = lines.size() * lineH;
        int maxScroll = Math.max(0, total - histH);
        if (scrollPx > maxScroll) {
            scrollPx = maxScroll;
        }
        if (scrollPx < 0) {
            scrollPx = 0;
        }
        int y = total < histH ? top : bottom - total + scrollPx;
        canvas.save();
        canvas.clipRect(0, top, w, bottom);
        for (int i = 0; i < lines.size(); i++) {
            int ly = y + i * lineH;
            if (ly >= top - lineH && ly <= bottom) {
                pMsg.setColor(colors.get(i));
                canvas.drawText(lines.get(i), PAD, ly + 10, pMsg);
            }
        }
        canvas.restore();
    }

    private void wrap(String text, Paint paint, int width, ArrayList<String> out,
                      ArrayList<Integer> colors, int color) {
        if (text.length() == 0) {
            out.add("");
            colors.add(color);
            return;
        }
        int pos = 0;
        while (pos < text.length()) {
            int count = paint.breakText(text, pos, text.length(), true, width, null);
            if (count <= 0) {
                count = 1;
            }
            out.add(text.substring(pos, pos + count));
            colors.add(color);
            pos += count;
        }
    }

    private void drawInput(Canvas canvas, int w, int top) {
        pBg.setColor(COL_INPUT_BG);
        canvas.drawRect(0, top, w, top + INPUT_H, pBg);
        pBg.setColor(COL_HEADER_LINE);
        canvas.drawRect(0, top, w, top + 1, pBg);

        String text = "> " + t9.getText() + "_";
        int maxWidth = w - 2 * PAD - 34;
        while (text.length() > 1 && pInput.measureText(text) > maxWidth) {
            text = text.substring(1);
        }
        canvas.drawText(text, PAD, top + 26, pInput);

        pSmall.setColor(COL_STATUS);
        pSmall.setTextAlign(Paint.Align.RIGHT);
        canvas.drawText(t9.layoutName(), w - PAD, top + 26, pSmall);
        pSmall.setTextAlign(Paint.Align.LEFT);
    }

    private void drawBottom(Canvas canvas, int w, int h) {
        int top = h - BOTTOM_H;
        pBg.setColor(COL_HEADER);
        canvas.drawRect(0, top, w, h, pBg);
        pBg.setColor(COL_HEADER_LINE);
        canvas.drawRect(0, top, w, top + 1, pBg);

        if (menuMode != MENU_NONE) {
            pKey.setColor(COL_KEY);
            canvas.drawText("ЗАКР", PAD, top + 13, pKey);
            pKey.setTextAlign(Paint.Align.CENTER);
            canvas.drawText("ВЫБОР", w / 2.0f, top + 13, pKey);
            pKey.setTextAlign(Paint.Align.RIGHT);
            pKey.setColor(COL_KEY_DIM);
            canvas.drawText("НАЗАД", w - PAD, top + 13, pKey);
            pKey.setTextAlign(Paint.Align.LEFT);

            pSmall.setColor(COL_KEY_DIM);
            pSmall.setTextAlign(Paint.Align.CENTER);
            canvas.drawText("↑↓ выбор · OK открыть · BACK назад", w / 2.0f, top + 26, pSmall);
            pSmall.setTextAlign(Paint.Align.LEFT);
            return;
        }

        pKey.setColor(COL_KEY);
        canvas.drawText("МЕНЮ", PAD, top + 13, pKey);
        pKey.setTextAlign(Paint.Align.CENTER);
        canvas.drawText("ОТПР", w / 2.0f, top + 13, pKey);
        pKey.setTextAlign(Paint.Align.RIGHT);
        pKey.setColor(generating ? COL_KEY : COL_KEY_DIM);
        canvas.drawText(generating ? "ОТМЕНА" : "СТЕРЕТЬ", w - PAD, top + 13, pKey);
        pKey.setTextAlign(Paint.Align.LEFT);

        pSmall.setColor(COL_KEY_DIM);
        pSmall.setTextAlign(Paint.Align.CENTER);
        canvas.drawText("↑↓ история · * символ · # раскладка", w / 2.0f, top + 26, pSmall);
        pSmall.setTextAlign(Paint.Align.LEFT);
    }
}