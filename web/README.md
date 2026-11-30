# Ноки в браузере

Чистый мобильный мессенджер с Ноки: 53M-модель работает локально через WebAssembly в Web Worker. После первой загрузки `.bin` и `.wasm` кэшируются (IndexedDB + Cache API), и чат работает офлайн. UI не блокируется даже в слабом Android WebView.

```
web/
  index.html      чат, шапка, настройки, инфо/датасеты
  styles.css      минималистичный тёмный messenger
  app.js          чат, 👍/👎, DPO/SFT-очередь, вебхук
  worker.js       WASM-движок вне главного потока (не менять)
  config.js       ссылка на донат и WEBHOOK_URL
  sw.js           офлайн-оболочка
  wasm/           noki.js/.wasm + веса + токенизатор
```

## 1. Настройка `web/config.js`

- **`donation.url`** — ссылка Tribute (уже прописана). Меняется в одном месте; баннер `Закинуть мне монетки` открывает её в новой вкладке.
- **`webhookUrl`** — куда тихо отправлять каждый 👍/👎. Пустая строка = оценки остаются только в браузере и доступны через `sft_likes.jsonl` / `dpo_dislikes.jsonl`.
- **`model.version`** — подними строку после замены весов или пересборки WASM, чтобы браузер не взял старый кэш. Для обновления оболочки подними `VERSION` в `sw.js`.
- **`presets`** — три пресета в настройках: `Канон 0.52`, `Строгий 0.38`, `Дерзкий 0.68`.

### Что уходит на вебхук

`fetch(WEBHOOK_URL, { method: "POST", keepalive: true, ... })`, тело:

```json
{
  "source": "noki-web",
  "kind": "like",
  "model": "v3_1-2026-11",
  "createdAt": "2026-11-30T18:00:00.000Z",
  "record": { "turns": [{ "user": "привет", "bot": "О, живой. Чего хотел? -_-" }] }
}
```

Для `kind: "dislike"`:

```json
{
  "source": "noki-web",
  "kind": "dislike",
  "record": {
    "messages": [{ "role": "user", "content": "привет" }],
    "rejected": "Плохой ответ Ноки",
    "timestamp": 1764520800000
  }
}
```

CORS должен разрешать `Content-Type: application/json`. Для Cloudflare Worker добавь `Access-Control-Allow-Origin: *` и обработку `OPTIONS`.

## 2. Локальный запуск

```powershell
python -m http.server 8000 --directory web
# http://localhost:8000
```

WASM-воркер не работает через `file://` — нужен http(s).

## 3. Сборка WASM

Инференс не трогается этим фронтендом. Если нужно пересобрать движок:

```powershell
git clone https://github.com/emscripten-core/emsdk.git C:\emsdk
cd C:\emsdk
python emsdk.py install latest
python emsdk.py activate latest

cd <repo>
powershell -NoProfile -ExecutionPolicy Bypass -File engine\build_wasm.ps1 -EmsdkPath C:\emsdk
```

Скрипт собирает SIMD128 и scalar-фолбэк, копирует веса и токенизатор в `web/wasm/`. Сборка однопоточная, без pthreads/SharedArrayBuffer — совместима с GitHub Pages.

## 4. GitHub Pages

1. Запушь в `main`.
2. **Settings → Pages → Source: GitHub Actions**.
3. Workflow `.github/workflows/deploy-pages.yml` выложит `web/`.

Все пути относительные, поэтому сайт работает и на `https://user.github.io/repo/`, и на своём домене.

## 5. Форматы файлов

`👍` → `sft_likes.jsonl`, формат `train/dataset.py`:

```json
{"turns":[{"user":"привет","bot":"О, живой. Чего хотел? -_-"}]}
```

`👎` → `dpo_dislikes.jsonl`, заготовка для модели-учителя (`chosen` генерируется позже):

```json
{"messages":[{"role":"user","content":"привет"}],"rejected":"Плохой ответ Ноки","timestamp":1764520800000}
```

Оценки хранятся в `localStorage` (`noki.feedback.v1`). Одна оценка на сообщение: повторный клик по той же кнопке ничего не меняет, клик по другой — заменяет запись.

## 6. Приватность

- Ничего не отправляется, если `webhookUrl` пуст.
- Модель и диалог считаются на устройстве.
- Первая загрузка ~18.5 МБ, повторная — из IndexedDB.
- Старые Android WebView без SIMD автоматически получат scalar-сборку.
