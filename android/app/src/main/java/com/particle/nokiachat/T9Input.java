package com.particle.nokiachat;

/** Мультитап-T9 для физической клавиатуры Nokia 2720 Flip. */
final class T9Input {
    static final int LAYOUT_RU_CAP = 0;   // Абв (авто-заглавная)
    static final int LAYOUT_RU_UPPER = 1; // АБВ (все заглавные)
    static final int LAYOUT_RU_LOWER = 2; // абв (строчные)
    static final int LAYOUT_EN_LOWER = 3; // abc
    static final int LAYOUT_EN_UPPER = 4; // ABC
    static final int LAYOUT_NUM = 5;      // 123
    private static final int LAYOUT_COUNT = 6;

    private static final int MAX_LEN = 180;
    private static final long MULTITAP_MS = 850L;
    private static final int KEY_STAR = -2;

    private static final String[] RU = {
            " ", ".,!?-", "абвг", "деёжз", "ийкл", "мноп",
            "рсту", "фхцч", "шщъы", "ьэюя"
    };
    private static final String[] EN = {
            " ", ".,!?-", "abc", "def", "ghi", "jkl",
            "mno", "pqrs", "tuv", "wxyz"
    };
    private static final String STAR_SYMBOLS = ".,!?;:-()=+/@#%&*";

    private final StringBuilder text = new StringBuilder();
    private int layout = LAYOUT_RU_CAP;
    private int pendingKey = -1;
    private int pendingIndex = 0;
    private long lastKeyTime = 0L;
    private int starIndex = 0;

    void onDigit(int digit, long now) {
        if (digit < 0 || digit > 9) {
            return;
        }
        if (layout == LAYOUT_NUM) {
            appendChar((char) ('0' + digit));
            resetPending();
            return;
        }
        if (digit == 0) {
            appendChar(' ');
            resetPending();
            return;
        }
        boolean isRu = (layout == LAYOUT_RU_CAP
                || layout == LAYOUT_RU_UPPER
                || layout == LAYOUT_RU_LOWER);
        String[] table = isRu ? RU : EN;
        String seq = table[digit];
        if (seq == null || seq.length() == 0) {
            return;
        }

        boolean sameTap = (pendingKey == digit
                && now - lastKeyTime <= MULTITAP_MS
                && text.length() > 0);
        if (sameTap) {
            text.deleteCharAt(text.length() - 1);
            pendingIndex = (pendingIndex + 1) % seq.length();
        } else {
            pendingKey = digit;
            pendingIndex = 0;
        }

        if (text.length() < MAX_LEN) {
            char ch = seq.charAt(pendingIndex);
            if (isUpperForCurrentPos()) {
                ch = Character.toUpperCase(ch);
            }
            text.append(ch);
        }
        lastKeyTime = now;
    }

    private boolean isUpperForCurrentPos() {
        if (layout == LAYOUT_RU_UPPER || layout == LAYOUT_EN_UPPER) {
            return true;
        }
        if (layout == LAYOUT_RU_CAP) {
            int i = text.length() - 1;
            while (i >= 0 && text.charAt(i) == ' ') {
                i--;
            }
            if (i < 0) {
                return true;
            }
            char prev = text.charAt(i);
            return prev == '.' || prev == '!' || prev == '?';
        }
        return false;
    }

    void insertChar(char c) {
        if (c >= 32 && c != 127) {
            appendChar(c);
            resetPending();
        }
    }

    void space() {
        appendChar(' ');
        resetPending();
    }

    void star() {
        long now = System.currentTimeMillis();
        if (pendingKey == KEY_STAR
                && now - lastKeyTime <= MULTITAP_MS
                && text.length() > 0) {
            text.deleteCharAt(text.length() - 1);
            starIndex = (starIndex + 1) % STAR_SYMBOLS.length();
            text.append(STAR_SYMBOLS.charAt(starIndex));
        } else {
            pendingKey = KEY_STAR;
            starIndex = 0;
            appendChar(STAR_SYMBOLS.charAt(0));
        }
        lastKeyTime = now;
    }

    void backspace() {
        if (text.length() > 0) {
            text.deleteCharAt(text.length() - 1);
        }
        resetPending();
    }

    void toggleLayout() {
        layout = (layout + 1) % LAYOUT_COUNT;
        resetPending();
        starIndex = 0;
    }

    void clear() {
        text.setLength(0);
        resetPending();
        starIndex = 0;
    }

    String getText() {
        return text.toString();
    }

    int length() {
        return text.length();
    }

    String layoutName() {
        switch (layout) {
            case LAYOUT_RU_UPPER:
                return "АБВ";
            case LAYOUT_RU_LOWER:
                return "абв";
            case LAYOUT_EN_LOWER:
                return "abc";
            case LAYOUT_EN_UPPER:
                return "ABC";
            case LAYOUT_NUM:
                return "123";
            default:
                return "Абв";
        }
    }

    private void appendChar(char c) {
        if (text.length() < MAX_LEN) {
            text.append(c);
        }
    }

    private void resetPending() {
        pendingKey = -1;
        pendingIndex = 0;
        lastKeyTime = 0L;
    }
}