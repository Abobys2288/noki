/* Ноки: офлайн-оболочка сайта. 18 МБ .bin кэшируются отдельно в IndexedDB. */

'use strict';

const VERSION = 'v12';
const SHELL_CACHE = 'noki-shell-' + VERSION;
const ASSET_CACHE = 'noki-assets-' + VERSION;

const SHELL = [
  './',
  './index.html',
  './styles.css',
  './styles.css?v=12',
  './app.js',
  './app.js?v=12',
  './worker.js',
  './worker.js?v=12',
  './config.js',
  './config.js?v=12',
  './manifest.webmanifest',
  './assets/icon.svg',
  './wasm/noki.js',
  './wasm/noki.wasm',
  './wasm/noki-nosimd.js',
  './wasm/noki-nosimd.wasm',
  './wasm/bpe.model.json',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    (async () => {
      const cache = await caches.open(SHELL_CACHE);
      // Отдельные put вместо addAll: один отсутствующий файл не ломает установку.
      await Promise.allSettled(
        SHELL.map(async (url) => {
          try {
            const res = await fetch(url, { cache: 'reload' });
            if (res.ok) await cache.put(url, res);
          } catch (_) {}
        })
      );
      await self.skipWaiting();
    })()
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    (async () => {
      const keep = new Set([SHELL_CACHE, ASSET_CACHE]);
      const names = await caches.keys();
      await Promise.all(names.map((name) => (keep.has(name) ? null : caches.delete(name))));
      await self.clients.claim();
    })()
  );
});

async function networkFirst(request, cacheName, fallbackUrl) {
  const cache = await caches.open(cacheName);
  try {
    const res = await fetch(request);
    if (res.ok) cache.put(request, res.clone());
    return res;
  } catch (_) {
    const hit = await cache.match(request);
    if (hit) return hit;
    if (fallbackUrl) {
      const fallback = await cache.match(fallbackUrl);
      if (fallback) return fallback;
    }
    throw _;
  }
}

async function cacheFirst(request, cacheName) {
  const cache = await caches.open(cacheName);
  const hit = await cache.match(request);
  if (hit) {
    // Фоновое обновление, не задерживая ответ.
    fetch(request)
      .then((res) => {
        if (res.ok) cache.put(request, res.clone());
      })
      .catch(() => {});
    return hit;
  }
  const res = await fetch(request);
  if (res.ok) cache.put(request, res.clone());
  return res;
}

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  // Модель качает worker.js с прогрессом и кладёт в IndexedDB.
  if (/\.bin($|\?)/i.test(url.pathname)) return;
  if (url.pathname.endsWith('/sw.js')) return;

  if (req.mode === 'navigate') {
    event.respondWith(networkFirst(req, SHELL_CACHE, './index.html'));
    return;
  }

  // JS-движок, wasm, стили, картинки — сначала кэш, потом сеть.
  event.respondWith(cacheFirst(req, SHELL_CACHE).catch(async () => {
    const asset = await cacheFirst(req, ASSET_CACHE).catch(() => null);
    if (asset) return asset;
    return new Response('Офлайн: ресурс не найден в кэше', {
      status: 503,
      headers: { 'Content-Type': 'text/plain; charset=utf-8' },
    });
  }));
});

self.addEventListener('message', (event) => {
  if (event.data?.type === 'SKIP_WAITING') self.skipWaiting();
});


