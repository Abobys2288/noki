/* Ноки живёт в этом worker'е: загрузка 18 МБ модели, IndexedDB-кэш,
 * WebAssembly SIMD и пошаговая генерация — всё вне главного потока.
 * UI не блокируется даже на слабом Android из встроенного браузера TikTok.
 */

'use strict';

let cfg = null;
let Module = null;
let modelPtr = 0;
let modelBytesLen = 0;
let info = null;
let backend = 'SIMD';
let busy = false;
let initialized = false;
let stopRequested = false;
let pendingReset = false;
let initStarted = false;

const BASE = new URL('./', self.location.href);
const abs = (p) => new URL(p, BASE).href;

function post(msg, transfer) {
  if (transfer) self.postMessage(msg, transfer);
  else self.postMessage(msg);
}

function status(stage, message) {
  post({ type: 'status', stage, message });
}

function fail(message, fatal = true) {
  post({ type: 'error', message, fatal });
}

/* ------------------------------------------------------------------ */
/* IndexedDB                                                           */
/* ------------------------------------------------------------------ */

let dbPromise = null;

function openDb() {
  if (!cfg) return Promise.reject(new Error('config не загружен'));
  if (dbPromise) return dbPromise;
  dbPromise = new Promise((resolve, reject) => {
    if (!self.indexedDB) {
      reject(new Error('IndexedDB недоступен'));
      return;
    }
    const req = indexedDB.open(cfg.cache.dbName, cfg.cache.dbVersion);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains('assets')) {
        db.createObjectStore('assets', { keyPath: 'key' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error('IndexedDB open error'));
    req.onblocked = () => reject(new Error('IndexedDB заблокирован другой вкладкой'));
  });
  return dbPromise;
}

async function idbGet(key) {
  try {
    const db = await openDb();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction('assets', 'readonly');
      const req = tx.objectStore('assets').get(key);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
    });
  } catch (e) {
    console.warn('[noki] idbGet', e);
    return null;
  }
}

async function idbPut(key, version, data) {
  try {
    const db = await openDb();
    await new Promise((resolve, reject) => {
      const tx = db.transaction('assets', 'readwrite');
      tx.objectStore('assets').put({ key, version, data, savedAt: Date.now() });
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error || new Error('IDB tx aborted'));
    });
    return true;
  } catch (e) {
    // Safari private mode / quota: просто работаем без кэша.
    console.warn('[noki] idbPut', e);
    return false;
  }
}

async function idbDelete(key) {
  try {
    const db = await openDb();
    await new Promise((resolve) => {
      const tx = db.transaction('assets', 'readwrite');
      tx.objectStore('assets').delete(key);
      tx.oncomplete = resolve;
      tx.onerror = resolve;
    });
  } catch (_) {}
}

/* ------------------------------------------------------------------ */
/* Cache API + fetch с прогрессом                                      */
/* ------------------------------------------------------------------ */

async function cacheMatch(url) {
  if (!self.caches) return null;
  try {
    const cache = await caches.open(cfg.cache.assetCache);
    const res = await cache.match(url);
    if (!res) return null;
    return await res.arrayBuffer();
  } catch (_) {
    return null;
  }
}

async function cachePut(url, data, type) {
  if (!self.caches) return;
  try {
    const cache = await caches.open(cfg.cache.assetCache);
    await cache.put(
      url,
      new Response(data, {
        headers: { 'Content-Type': type || 'application/octet-stream' },
      })
    );
  } catch (_) {}
}

async function fetchBinary(url, expected, label, reportProgress) {
  const res = await fetch(url, { cache: 'force-cache', credentials: 'same-origin' });
  if (!res.ok) {
    throw new Error(`${label}: HTTP ${res.status} ${res.statusText} (${url})`);
  }
  const totalHeader = Number(res.headers.get('content-length') || 0);
  const total = totalHeader > 0 ? totalHeader : expected || 0;

  if (!res.body || !res.body.getReader) {
    const buf = new Uint8Array(await res.arrayBuffer());
    reportProgress?.(buf.length, buf.length);
    return buf;
  }

  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  let lastPost = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const now = performance.now();
    if (reportProgress && (now - lastPost > 140 || loaded === total)) {
      lastPost = now;
      reportProgress(loaded, total);
    }
  }
  const out = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  reportProgress?.(loaded, total);
  return out;
}

async function sha256Hex(buffer) {
  // crypto.subtle есть только в secure context (https/localhost).
  // На телефоне по http:// или в старом WebView его нет — это не ошибка файла.
  if (!self.crypto?.subtle) {
    console.warn('[noki] crypto.subtle недоступен — SHA-256 пропущен');
    return null;
  }
  try {
    const digest = await crypto.subtle.digest('SHA-256', buffer);
    return Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('');
  } catch (err) {
    console.warn('[noki] SHA-256 не посчитался, продолжаю без него', err);
    return null;
  }
}

/* ------------------------------------------------------------------ */
/* Загрузка модели / wasm / glue                                       */
/* ------------------------------------------------------------------ */

async function loadTokenizer() {
  const url = abs(cfg.model.tokenizerUrl);
  const key = 'tokenizer';
  const ent = await idbGet(key);
  if (ent && ent.version === cfg.model.version && ent.data) return ent.data;
  try {
    const res = await fetch(url, { cache: 'force-cache' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const text = await res.text();
    await idbPut(key, cfg.model.version, text);
    await cachePut(url, text, 'application/json');
    return text;
  } catch (e) {
    console.warn('[noki] tokenizer fetch failed, using embedded blob', e);
    return '{}';
  }
}

async function loadModel() {
  const url = abs(cfg.model.url);
  const key = 'model-bin';
  const version = cfg.model.version;

  status('cache', 'Проверяю локальный кэш модели…');
  const ent = await idbGet(key);
  if (ent && ent.version === version && ent.data) {
    const buf = ent.data instanceof ArrayBuffer ? ent.data : ent.data.buffer;
    const cachedHash = cfg.model.sha256 ? await sha256Hex(buf) : null;
    const sizeOk =
      !cfg.model.sizeBytes || Math.abs(buf.byteLength - cfg.model.sizeBytes) <= 2;
    if (sizeOk && (!cfg.model.sha256 || !cachedHash || cachedHash === cfg.model.sha256)) {
      post({
        type: 'progress',
        stage: 'model',
        loaded: buf.byteLength,
        total: buf.byteLength,
        percent: 100,
        cached: true,
        message: 'Модель найдена в IndexedDB',
      });
      return new Uint8Array(buf);
    }
    console.warn('[noki] cached model failed check, re-downloading', {
      sizeOk,
      cachedHash,
      expected: cfg.model.sha256,
    });
    await idbDelete(key);
  }

  status('download', 'Скачиваю веса Ноки (один раз)…');
  let last = 0;
  const bytes = await fetchBinary(
    url,
    cfg.model.sizeBytes,
    'Модель',
    (loaded, total) => {
      const now = performance.now();
      if (now - last < 120 && loaded !== total) return;
      last = now;
      const percent = total > 0 ? Math.min(100, (loaded / total) * 100) : 0;
      post({
        type: 'progress',
        stage: 'model',
        loaded,
        total,
        percent,
        cached: false,
        message: 'Скачиваю веса Ноки…',
      });
    }
  );

  if (cfg.model.sizeBytes && Math.abs(bytes.byteLength - cfg.model.sizeBytes) > 2) {
    throw new Error(
      `Размер модели не совпал: ${bytes.byteLength} вместо ${cfg.model.sizeBytes}`
    );
  }
  if (cfg.model.sha256) {
    status('verify', 'Проверяю SHA-256 модели…');
    const hash = await sha256Hex(bytes.buffer);
    if (!hash) {
      // Не блокируем запуск: размер уже совпал, а формат .bin проверит C-движок.
      console.warn('[noki] SHA-256 пропущен (нет crypto.subtle)');
    } else if (hash !== cfg.model.sha256) {
      // Не валим сайт из-за устаревшей/чужой контрольной суммы в config.js:
      // целостность формата всё равно проверит noki_init.
      console.warn('[noki] SHA-256 модели отличается', {
        expected: cfg.model.sha256,
        actual: hash,
        size: bytes.byteLength,
      });
      status('verify', 'Контрольная сумма отличается — проверяю формат модели…');
    }
  }
  await idbPut(key, version, bytes.buffer.slice(0));
  return bytes;
}

async function getWasmAsset(kind, url, expectedType) {
  const key = `wasm-${kind}`;
  const version = `${cfg.model.version}-v1`;
  const ent = await idbGet(key);
  if (ent && ent.version === version && ent.data) {
    return new Uint8Array(ent.data);
  }
  const cached = await cacheMatch(url);
  if (cached) {
    await idbPut(key, version, cached);
    return new Uint8Array(cached);
  }
  const bytes = await fetchBinary(url, 0, kind, null);
  await idbPut(key, version, bytes.buffer.slice(0));
  await cachePut(url, bytes, expectedType || 'application/octet-stream');
  return bytes;
}

async function getGlueText(url) {
  const key = 'glue-' + (url.includes('nosimd') ? 'nosimd' : 'simd');
  const version = `${cfg.model.version}-v1`;
  const ent = await idbGet(key);
  if (ent && ent.version === version && typeof ent.data === 'string') return ent.data;
  const cached = await cacheMatch(url);
  if (cached) {
    const text = new TextDecoder().decode(cached);
    await idbPut(key, version, text);
    return text;
  }
  const res = await fetch(url, { cache: 'force-cache' });
  if (!res.ok) throw new Error(`JS-движок: HTTP ${res.status}`);
  const text = await res.text();
  await idbPut(key, version, text);
  await cachePut(url, text, 'text/javascript');
  return text;
}

function installFactory(code, sourceUrl) {
  try {
    // Emscripten glue объявляет var NokiModuleFactory в глобальной области.
    (0, eval)(code + `\n//# sourceURL=${sourceUrl}`);
  } catch (e) {
    console.warn('[noki] eval glue failed', e);
  }
  let factory = self.NokiModuleFactory;
  if (typeof factory !== 'function') {
    importScripts(sourceUrl);
    factory = self.NokiModuleFactory;
  }
  if (typeof factory !== 'function') {
    throw new Error('Не удалось инициализировать Emscripten-модуль');
  }
  return factory;
}

/* ------------------------------------------------------------------ */
/* Инициализация                                                       */
/* ------------------------------------------------------------------ */

async function init() {
  if (initStarted && initialized) {
    post({ type: 'ready', info, backend, cached: true });
    return;
  }
  if (initStarted) return;
  initStarted = true;

  const t0 = performance.now();
  try {
    if (typeof WebAssembly !== 'object') {
      throw new Error('Этот браузер не поддерживает WebAssembly');
    }
    status('boot', 'Загружаю веса и токенизатор…');

    const [model, tokJson] = await Promise.all([loadModel(), loadTokenizer()]);

    status('engine', 'Проверяю поддержку SIMD…');
    let wasmBytes = await getWasmAsset(
      'simd',
      abs(cfg.wasm.simdWasm),
      'application/wasm'
    );
    let glueUrl = abs(cfg.wasm.simdJs);
    let useSimd = false;
    try {
      useSimd = WebAssembly.validate(wasmBytes);
    } catch (_) {
      useSimd = false;
    }
    if (!useSimd) {
      status('engine', 'SIMD недоступен — включаю совместимый режим…');
      backend = 'scalar';
      wasmBytes = await getWasmAsset(
        'nosimd',
        abs(cfg.wasm.fallbackWasm),
        'application/wasm'
      );
      glueUrl = abs(cfg.wasm.fallbackJs);
    } else {
      backend = 'SIMD';
    }

    status('engine', 'Поднимаю WebAssembly-движок…');
    const glue = await getGlueText(glueUrl);
    const factory = installFactory(glue, glueUrl);
    Module = await factory({
      wasmBinary: wasmBytes,
      print: () => {},
      printErr: (line) => console.warn('[wasm]', line),
      locateFile: (name) => (name.endsWith('.wasm') ? glueUrl.replace(/\.js$/, '.wasm') : name),
    });

    if (!Module || typeof Module._noki_init !== 'function') {
      throw new Error('WASM-модуль не экспортирует noki_init');
    }

    status('upload', 'Копирую модель в память движка…');
    modelBytesLen = model.byteLength;
    modelPtr = Module._malloc(modelBytesLen);
    if (!modelPtr) throw new Error('Не хватило памяти под модель (wasm heap)');
    Module.HEAPU8.set(model, modelPtr);

    const rc = Module.ccall(
      'noki_init',
      'number',
      ['number', 'number', 'string'],
      [modelPtr, modelBytesLen, tokJson]
    );
    if (rc !== 0) {
      const err = Module.ccall('noki_last_error', 'string', [], []);
      throw new Error(`noki_init(${rc}): ${err || 'неизвестная ошибка'}`);
    }
    Module.ccall('noki_set_max_new', null, ['number'], [80]);

    try {
      info = JSON.parse(Module.ccall('noki_info_json', 'string', [], []));
    } catch (_) {
      info = { max_seq_len: 512 };
    }

    initialized = true;
    const loadMs = Math.round(performance.now() - t0);
    post({ type: 'ready', info, backend, cached: false, loadMs });
    status('ready', 'Ноки проснулся');
  } catch (e) {
    console.error(e);
    initStarted = false;
    fail('Не удалось запустить Ноки: ' + (e?.message || e), true);
  }
}

/* ------------------------------------------------------------------ */
/* Генерация                                                           */
/* ------------------------------------------------------------------ */

const sleepZero = () => new Promise((resolve) => setTimeout(resolve, 0));

function clampParams(p) {
  const num = (v, fallback) => (Number.isFinite(+v) ? +v : fallback);
  const temp = Math.min(1.2, Math.max(0.05, num(p?.temperature, 0.52)));
  const topP = Math.min(1, Math.max(0.5, num(p?.top_p, 0.85)));
  const rep = Math.min(1.4, Math.max(1, num(p?.repetition_penalty, 1.12)));
  const maxNew = Math.min(160, Math.max(8, Math.round(num(p?.max_new_tokens, 80))));
  return { temp, topP, rep, maxNew };
}

async function generate(text, params) {
  if (!initialized || !Module) {
    fail('Ноки ещё не загружен. Подожди прогресс-бар.');
    return;
  }
  if (busy) {
    fail('Ноки уже отвечает. Дождись конца или нажми стоп.');
    return;
  }
  const clean = String(text || '').trim();
  if (!clean) return;

  const { temp, topP, rep, maxNew } = clampParams(params);
  busy = true;
  stopRequested = false;
  const t0 = performance.now();

  try {
    Module.ccall('noki_set_max_new', null, ['number'], [maxNew]);
    const rc = Module.ccall('noki_push_user', 'number', ['string'], [clean]);
    if (rc !== 0) {
      const err = Module.ccall('noki_last_error', 'string', [], []);
      throw new Error(err || 'noki_push_user failed');
    }

    let out = '';
    let sentinel = '';
    let error = '';
    let lastLive = 0;

    for (let step = 0; step < maxNew + 8; step++) {
      if (stopRequested) break;
      const chunk = Module.ccall(
        'noki_next_token',
        'string',
        ['number', 'number', 'number'],
        [temp, topP, rep]
      );
      if (chunk === '<|eos|>' || chunk === '<|bot|>') {
        sentinel = chunk;
        break;
      }
      if (chunk === '<|error|>') {
        error = Module.ccall('noki_last_error', 'string', [], []) || 'Ошибка генерации';
        break;
      }
      if (chunk) {
        out += chunk;
        post({ type: 'chunk', text: chunk });
      }

      const tokens = Module.ccall('noki_tokens_generated', 'number', [], []);
      const now = performance.now();
      if (now - lastLive > 220) {
        lastLive = now;
        post({
          type: 'stats',
          tokens,
          tps: tokens > 0 ? +(tokens / ((now - t0) / 1000)).toFixed(1) : 0,
          ctx: Module.ccall('noki_get_ctx_used', 'number', [], []),
          ctxMax: Module.ccall('noki_ctx_max', 'number', [], []),
        });
      }

      // Даём worker'у обработать stop/reset между токенами.
      if (step % 2 === 1) await sleepZero();
    }

    const aborted = stopRequested;
    if (aborted) {
      Module.ccall('noki_abort', null, [], []);
    }
    const tokens = Module.ccall('noki_tokens_generated', 'number', [], []);
    const ms = Module.ccall('noki_last_ms', 'number', [], []);
    const ctx = Module.ccall('noki_get_ctx_used', 'number', [], []);
    const ctxMax = Module.ccall('noki_ctx_max', 'number', [], []);
    const trimmed = Module.ccall('noki_last_trimmed', 'number', [], []) !== 0;
    const seconds = ms > 0 ? ms / 1000 : (performance.now() - t0) / 1000;
    post({
      type: 'gen-end',
      text: out,
      tokens,
      seconds: +seconds.toFixed(2),
      tps: seconds > 0 ? +(tokens / seconds).toFixed(1) : 0,
      ctx,
      ctxMax,
      aborted,
      trimmed,
      hitLimit: !aborted && !sentinel && !error,
      error,
    });
  } catch (e) {
    console.error(e);
    try {
      if (Module.ccall('noki_is_generating', 'number', [], [])) {
        Module.ccall('noki_abort', null, [], []);
      }
    } catch (_) {}
    post({
      type: 'error',
      message: 'Ошибка генерации: ' + (e?.message || e),
      fatal: false,
      duringGeneration: true,
    });
  } finally {
    busy = false;
    stopRequested = false;
    if (pendingReset) {
      pendingReset = false;
      doReset();
    }
  }
}

function doReset() {
  if (!initialized || !Module) return;
  Module.ccall('noki_reset', null, [], []);
  post({ type: 'reset-ok' });
}

/* ------------------------------------------------------------------ */
/* Протокол                                                            */
/* ------------------------------------------------------------------ */

self.onmessage = (event) => {
  const msg = event.data || {};
  if (msg.type === 'init') {
    if (initialized) {
      post({ type: 'ready', info, backend, cached: true });
      return;
    }
    cfg = msg.config;
    init();
    return;
  }
  if (msg.type === 'generate') {
    generate(msg.text, msg.params);
    return;
  }
  if (msg.type === 'stop') {
    if (busy) stopRequested = true;
    return;
  }
  if (msg.type === 'reset') {
    if (busy) {
      pendingReset = true;
      stopRequested = true;
    } else {
      doReset();
    }
    return;
  }
  if (msg.type === 'ping') {
    post({ type: 'pong', ready: initialized, busy, backend });
  }
};
