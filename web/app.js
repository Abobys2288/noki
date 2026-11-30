/* Ноки — чистый клиент чата. Инференс остаётся в worker.js без изменений. */

'use strict';

const CFG = window.NOKI_CONFIG;
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const PARAMS_KEY = 'noki.params.v1';
const FEEDBACK_KEY = 'noki.feedback.v1';
const CHATS_KEY = 'noki.chats.v1';
const ACTIVE_CHAT_KEY = 'noki.activeChat.v1';
const CHAT_EXPORT_KEY = 'noki.chatExport.v1';

const KAO_TOKENS = [
  'o///o', 'O///O', 'о///о', 'О///О', '>///<', '>_<', '>.<', '-_-', '-__-',
  ':3', ':з', ':p', ':P', ':р', 'T_T', '^_^', ':D', ':)', ';)', '>_>', '<_<',
  '0_0', 'O_o',
];

const KAO_RE = new RegExp(
  '(' +
    KAO_TOKENS.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
      .sort((a, b) => b.length - a.length)
      .join('|') +
    ')',
  'g'
);

const MOOD_RULES = [
  { mood: 'flustered', re: /(>_<|>\.<|>\/\/\/<)/g },
  { mood: 'shy', re: /(o\/\/\/o|о\/\/\/о|O\/\/\/O|О\/\/\/О)/gi },
  { mood: 'playful', re: /(:p|:P|:р|;p|>:\)|:>)/g },
  { mood: 'happy', re: /(:3|:з|\^_\^|:D|:\)|;\))/gi },
  { mood: 'annoyed', re: /(-_-|-__-|>_>|<_<)/g },
  { mood: 'sad', re: /(T_T|;_ ;|:c)/gi },
];

const MOOD_TITLES = {
  neutral: 'Ноки смотрит на тебя',
  happy: 'Ноки доволен',
  shy: 'Ноки смущён',
  flustered: 'Ноки ворчит и краснеет',
  annoyed: 'Ноки фыркает',
  playful: 'Ноки дразнится',
  sad: 'Ноки обижен',
  smug: 'Ноки доволен собой',
  excited: 'Ноки радуется',
};

const state = {
  worker: null,
  ready: false,
  busy: false,
  params: null,
  preset: null,
  messages: [],
  streaming: null,
  renderQueued: false,
  pinned: true,
  ignoreGenEnd: false,
  feedback: { sft: [], dpo: [] },
  feedbackFlushing: false,
  chats: [],
  activeChatId: null,
  chatExporting: false,
  storageWarned: false,
  maxCtx: 512,
  ctxUsed: 1,
  loadingMinimized: false,
};

const els = {};

/* ------------------------------------------------------------------ */
/* Базовые утилиты                                                     */
/* ------------------------------------------------------------------ */

function uid(prefix) {
  if (self.crypto?.randomUUID) return `${prefix}_${crypto.randomUUID()}`;
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 9)}`;
}

function toast(message, error = false, ms = 2800) {
  if (!els.toasts) return;
  const el = document.createElement('div');
  el.className = 'toast' + (error ? ' is-error' : '');
  el.textContent = message;
  els.toasts.appendChild(el);
  while (els.toasts.children.length > 3) els.toasts.firstElementChild.remove();
  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transform = 'translateY(5px)';
    el.style.transition = '170ms ease';
    setTimeout(() => el.remove(), 190);
  }, ms);
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 МБ';
  const mb = bytes / (1024 * 1024);
  return (mb >= 10 ? mb.toFixed(1) : mb.toFixed(2)) + ' МБ';
}

function readJson(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch (_) {
    return fallback;
  }
}

function writeJson(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
    return true;
  } catch (err) {
    console.warn('[noki] localStorage', err);
    return false;
  }
}

function readText(key) {
  try {
    return localStorage.getItem(key) || '';
  } catch (_) {
    return '';
  }
}

function writeText(key, value) {
  try {
    localStorage.setItem(key, value);
    return true;
  } catch (err) {
    console.warn('[noki] localStorage', err);
    return false;
  }
}

function oneLine(text, limit) {
  const clean = String(text || '').replace(/\s+/g, ' ').trim();
  return clean.length > limit ? clean.slice(0, limit - 1) + '…' : clean;
}

function formatChatTime(ts) {
  const date = new Date(Number(ts) || Date.now());
  const now = new Date();
  if (date.toDateString() === now.toDateString()) {
    return date.toLocaleTimeString('ru-RU', { hour: '2-digit', minute: '2-digit' });
  }
  return date.toLocaleDateString('ru-RU', { day: '2-digit', month: '2-digit' });
}

function downloadJsonl(name, records) {
  if (!records.length) {
    toast('Пока пусто — поставь 👍 или 👎 под ответом.', true);
    return;
  }
  const text = records.map((r) => JSON.stringify(r.data)).join('\n') + '\n';
  const blob = new Blob([text], { type: 'application/x-ndjson;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 3000);
  toast(`Скачал ${name}`, false, 2000);
}

/* ------------------------------------------------------------------ */
/* Параметры                                                           */
/* ------------------------------------------------------------------ */

function normalizeParams(obj) {
  const num = (v, fallback, min, max) => {
    const n = Number(v);
    if (!Number.isFinite(n)) return fallback;
    return Math.min(max, Math.max(min, n));
  };
  return {
    temperature: num(obj?.temperature, 0.52, 0.1, 1.2),
    top_p: num(obj?.top_p, 0.85, 0.5, 1),
    repetition_penalty: num(obj?.repetition_penalty, 1.12, 1, 1.4),
    max_new_tokens: Math.round(num(obj?.max_new_tokens, 80, 8, 160)),
  };
}

function defaultParams() {
  const preset = CFG.presets[CFG.defaultPreset] || CFG.presets.canon;
  return normalizeParams(preset);
}

function loadParams() {
  const saved = readJson(PARAMS_KEY, null);
  return saved ? normalizeParams(saved) : defaultParams();
}

function saveParams() {
  writeJson(PARAMS_KEY, state.params);
}

function presetMatching(params) {
  for (const [id, preset] of Object.entries(CFG.presets)) {
    if (
      Math.abs(params.temperature - preset.temperature) < 0.005 &&
      Math.abs(params.top_p - preset.top_p) < 0.005 &&
      Math.abs(params.repetition_penalty - preset.repetition_penalty) < 0.005
    ) {
      return id;
    }
  }
  return null;
}

function clampNumber(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function countUserTurns() {
  return state.messages.filter(
    (m) => m.role === 'user' && !m.greeting && !m.error && !m.pending && !m.aborted && m.text?.trim()
  ).length;
}

/*
 * Температура подстраивается под длину диалога:
 * короткий — чуть живее, длинный — чуть стабильнее.
 * Возвращает эффективные параметры и режим для подсказки в настройках.
 */
function adaptiveParams(base = state.params) {
  const cfg = CFG.adaptiveTemperature || {};
  const turns = countUserTurns();
  const ctxRatio = state.maxCtx > 0 ? (state.ctxUsed || 1) / state.maxCtx : 0;
  const veryLong = turns >= (cfg.veryLongTurns ?? 12) || ctxRatio >= 0.85;
  const long = !veryLong && (turns >= (cfg.longTurns ?? 7) || ctxRatio >= 0.7);
  const short = !long && !veryLong && turns <= (cfg.shortTurns ?? 2);

  let temperature = base.temperature;
  let topP = base.top_p;
  if (short) {
    temperature += cfg.shortBoost ?? 0.04;
    topP += cfg.shortTopPBoost ?? 0.02;
  } else if (veryLong) {
    temperature -= cfg.veryLongDrop ?? 0.09;
    topP -= cfg.veryLongTopPDrop ?? 0.04;
  } else if (long) {
    temperature -= cfg.longDrop ?? 0.06;
    topP -= cfg.longTopPDrop ?? 0.02;
  }

  const regime = short ? 'short' : veryLong ? 'veryLong' : long ? 'long' : 'normal';
  return {
    regime,
    turns,
    params: {
      temperature: +clampNumber(temperature, cfg.minTemperature ?? 0.32, 1.2).toFixed(3),
      top_p: +clampNumber(topP, 0.5, 1).toFixed(3),
      repetition_penalty: +base.repetition_penalty.toFixed(3),
      max_new_tokens: base.max_new_tokens,
    },
  };
}

function generationParams() {
  return adaptiveParams(state.params).params;
}

/* ------------------------------------------------------------------ */
/* Обратная связь: SFT 👍 / DPO 👎                                     */
/* ------------------------------------------------------------------ */

function loadFeedback() {
  const raw = readJson(FEEDBACK_KEY, null);
  const empty = { sft: [], dpo: [] };
  if (!raw || typeof raw !== 'object') return empty;
  const sft = Array.isArray(raw.sft)
    ? raw.sft.filter((r) => r?.id && Array.isArray(r?.data?.turns) && r.data.turns.length)
    : [];
  const dpo = Array.isArray(raw.dpo)
    ? raw.dpo.filter(
        (r) =>
          r?.id &&
          Array.isArray(r?.data?.messages) &&
          r.data.messages.length &&
          typeof r.data.rejected === 'string' &&
          r.data.rejected.trim()
      )
    : [];
  return { sft, dpo };
}

function saveFeedback() {
  if (!writeJson(FEEDBACK_KEY, state.feedback)) {
    toast('Не удалось сохранить оценки: хранилище браузера переполнено.', true, 4500);
  }
}

function usableMessages(upToExclusive) {
  return state.messages
    .slice(0, upToExclusive)
    .filter((m) => !m.greeting && !m.error && !m.pending && !m.aborted && m.text && m.text.trim());
}

function mergeConsecutive(list) {
  const out = [];
  for (const m of list) {
    const last = out[out.length - 1];
    if (last && last.role === m.role) last.content += '\n' + m.text.trim();
    else out.push({ role: m.role, content: m.text.trim() });
  }
  return out;
}

function buildDpoMessages(msgId) {
  const idx = state.messages.findIndex((m) => m.id === msgId);
  if (idx < 0) return null;
  const merged = mergeConsecutive(usableMessages(idx));
  while (merged.length && merged[merged.length - 1].role !== 'user') merged.pop();
  return merged.length ? merged : null;
}

function turnsFromMessages(list) {
  const turns = [];
  let userBuf = [];

  for (const m of list) {
    if (m.greeting || m.error || m.pending || m.aborted || !m.text || !m.text.trim()) continue;
    if (m.role === 'user') {
      userBuf.push(m.text.trim());
      continue;
    }
    const botText = (m.text || '').trim();
    if (!botText) continue;
    if (userBuf.length) {
      turns.push({ user: userBuf.join('\n'), bot: botText });
      userBuf = [];
    } else if (turns.length) {
      turns[turns.length - 1].bot += '\n' + botText;
    }
  }

  return turns.filter((t) => t.user && t.bot);
}

function buildSftTurns(msgId) {
  const idx = state.messages.findIndex((m) => m.id === msgId);
  if (idx < 0) return null;
  const turns = turnsFromMessages(usableMessages(idx + 1));
  return turns.length ? { turns } : null;
}

function removeRecordById(id) {
  if (!id) return;
  state.feedback.sft = state.feedback.sft.filter((r) => r.id !== id);
  state.feedback.dpo = state.feedback.dpo.filter((r) => r.id !== id);
}

function findMessage(id) {
  return state.messages.find((m) => m.id === id) || null;
}

async function postWebhook(kind, record) {
  const url = (CFG.webhookUrl || '').trim();
  if (!url) return { ok: false, error: 'webhookUrl не задан' };
  try {
    const res = await fetch(url, {
      method: 'POST',
      redirect: 'follow',
      headers: { 'Content-Type': 'text/plain;charset=utf-8' },
      body: JSON.stringify({
        source: 'noki-web',
        kind,
        model: CFG.model.version,
        createdAt: new Date().toISOString(),
        record,
      }),
    });
    const raw = await res.text();
    let data = null;
    try {
      data = JSON.parse(raw);
    } catch (_) {}
    if (!res.ok) return { ok: false, error: `HTTP ${res.status}` };
    if (data && data.ok === false) {
      return { ok: false, error: String(data.error || 'ошибка вебхука') };
    }
    return { ok: true, data };
  } catch (err) {
    console.warn('[noki] webhook', err);
    return { ok: false, error: String(err?.message || err) };
  }
}

async function sendToWebhook(kind, rec) {
  const result = await postWebhook(kind, rec.data);
  if (result.ok) {
    rec.sent = true;
    rec.sentAt = new Date().toISOString();
    saveFeedback();
    updateInfoUI();
  }
  return result.ok;
}

function pendingFeedback() {
  return [
    ...state.feedback.sft.filter((r) => !r.sent).map((rec) => ({ kind: 'like', rec })),
    ...state.feedback.dpo.filter((r) => !r.sent).map((rec) => ({ kind: 'dislike', rec })),
  ];
}

async function flushFeedback(manual = false) {
  const url = (CFG.webhookUrl || '').trim();
  if (!url) {
    if (manual) toast('Вебхук не настроен — оценки останутся в браузере.', true, 4200);
    return;
  }
  if (state.feedbackFlushing) return;

  const pending = pendingFeedback();
  if (!pending.length) {
    if (manual) toast('Все оценки уже отправлены.', false, 2200);
    return;
  }

  state.feedbackFlushing = true;
  updateInfoUI();
  let sent = 0;
  let lastError = '';
  for (const item of pending) {
    const result = await postWebhook(item.kind, item.rec.data);
    if (!result.ok) {
      lastError = result.error || '';
      continue;
    }
    item.rec.sent = true;
    item.rec.sentAt = new Date().toISOString();
    sent += 1;
    saveFeedback();
  }
  state.feedbackFlushing = false;
  saveFeedback();
  updateInfoUI();

  if (manual || sent) {
    const left = pending.length - sent;
    if (!sent && lastError) {
      toast('Вебхук не принял оценки: ' + lastError.slice(0, 220), true, 7000);
    } else {
      toast(
        left ? `Отправлено ${sent} из ${pending.length}, остальное попробую позже.` : `Оценки отправлены: ${sent}.`,
        left > 0,
        left > 0 ? 4500 : 2400
      );
    }
  }
}

function reactTo(msgId, reaction) {
  const msg = findMessage(msgId);
  if (!msg || msg.role !== 'assistant' || msg.greeting || msg.pending || msg.error || msg.aborted) return;
  if (msg.reaction === reaction) return;

  let data;
  if (reaction === 'like') {
    data = buildSftTurns(msgId);
    if (!data) {
      toast('Не из чего собрать SFT-диалог.', true);
      return;
    }
  } else {
    const messages = buildDpoMessages(msgId);
    const rejected = (msg.text || '').trim();
    if (!messages || !rejected) {
      toast('Не хватает контекста для DPO-заготовки.', true);
      return;
    }
    data = {
      messages,
      rejected,
      timestamp: Date.now(),
    };
  }

  removeRecordById(msg.recordId);

  const rec = {
    id: uid(reaction === 'like' ? 'sft' : 'dpo'),
    createdAt: new Date().toISOString(),
    sent: false,
    data,
  };

  if (reaction === 'like') state.feedback.sft.push(rec);
  else state.feedback.dpo.push(rec);

  msg.reaction = reaction;
  msg.recordId = rec.id;

  saveFeedback();
  persistActiveChat();
  renderAllMessages();
  updateInfoUI();
  toast('Спасибо, учту при обучении!');
  sendToWebhook(reaction, rec);
}

/* ------------------------------------------------------------------ */
/* Каомодзи и настроение                                               */
/* ------------------------------------------------------------------ */

function detectMood(text) {
  let best = 'neutral';
  let bestIndex = -1;
  for (const rule of MOOD_RULES) {
    const re = new RegExp(rule.re.source, rule.re.flags);
    let m;
    let guard = 0;
    while ((m = re.exec(text)) && guard++ < 200) {
      if (m.index > bestIndex) {
        bestIndex = m.index;
        best = rule.mood;
      }
      if (m.index === re.lastIndex) re.lastIndex++;
    }
  }
  return best;
}

function setMood(mood) {
  if (!els.spriteWrap) return;
  els.spriteWrap.dataset.mood = mood;
  els.spriteWrap.title = MOOD_TITLES[mood] || MOOD_TITLES.neutral;
}

function moodFromLatest() {
  for (let i = state.messages.length - 1; i >= 0; i--) {
    const m = state.messages[i];
    if (m.role === 'assistant' && m.text) {
      setMood(detectMood(m.text));
      return;
    }
  }
  setMood('neutral');
}

/* ------------------------------------------------------------------ */
/* Рендер                                                              */
/* ------------------------------------------------------------------ */

function fillBubble(bubble, text, pending) {
  bubble.textContent = '';
  const parts = String(text || '').split(KAO_RE);
  for (const part of parts) {
    if (!part) continue;
    if (KAO_TOKENS.some((t) => t.toLowerCase() === part.toLowerCase())) {
      const span = document.createElement('span');
      span.className = 'kao';
      span.textContent = part;
      bubble.appendChild(span);
    } else {
      bubble.appendChild(document.createTextNode(part));
    }
  }
  if (pending) {
    const caret = document.createElement('span');
    caret.className = 'cursor';
    caret.setAttribute('aria-hidden', 'true');
    bubble.appendChild(caret);
  }
}

function createMessageElement(msg) {
  const article = document.createElement('article');
  article.className = 'msg msg--' + (msg.role === 'user' ? 'user' : 'bot');
  article.dataset.id = msg.id;
  if (msg.greeting) article.classList.add('msg--greeting');
  if (msg.error) article.classList.add('msg--error');

  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  fillBubble(bubble, msg.text || '', !!msg.pending);
  article.appendChild(bubble);

  if (msg.aborted) {
    const note = document.createElement('span');
    note.className = 'msg-note';
    note.textContent = 'остановлено';
    article.appendChild(note);
  }

  if (
    msg.role === 'assistant' &&
    !msg.greeting &&
    !msg.pending &&
    !msg.error &&
    !msg.aborted
  ) {
    const row = document.createElement('div');
    row.className = 'reactions';
    row.setAttribute('role', 'group');
    row.setAttribute('aria-label', 'Оценить ответ');

    const like = document.createElement('button');
    like.type = 'button';
    like.className = 'react' + (msg.reaction === 'like' ? ' is-like' : '');
    like.dataset.action = 'like';
    like.dataset.id = msg.id;
    like.textContent = '👍';
    like.title = 'Нравится — в SFT';
    like.setAttribute('aria-label', 'Нравится, сохранить SFT-диалог');
    like.setAttribute('aria-pressed', msg.reaction === 'like' ? 'true' : 'false');

    const dislike = document.createElement('button');
    dislike.type = 'button';
    dislike.className = 'react' + (msg.reaction === 'dislike' ? ' is-dislike' : '');
    dislike.dataset.action = 'dislike';
    dislike.dataset.id = msg.id;
    dislike.textContent = '👎';
    dislike.title = 'Не нравится — в DPO-заготовки';
    dislike.setAttribute('aria-label', 'Не нравится, сохранить DPO-заготовку');
    dislike.setAttribute('aria-pressed', msg.reaction === 'dislike' ? 'true' : 'false');

    row.append(like, dislike);
    article.appendChild(row);
  }

  return article;
}

function renderAllMessages() {
  if (!els.chatLog) return;
  const nearBottom = isNearBottom();
  const frag = document.createDocumentFragment();
  for (const msg of state.messages) frag.appendChild(createMessageElement(msg));
  els.chatLog.replaceChildren(frag);
  if (nearBottom) requestAnimationFrame(() => scrollToBottom(true));
}

function updateStreamingBubble() {
  const msg = state.streaming;
  if (!msg) return;
  const article = els.chatLog.querySelector(`[data-id="${msg.id}"]`);
  if (!article) {
    renderAllMessages();
    return;
  }
  const bubble = article.querySelector('.bubble');
  if (bubble) fillBubble(bubble, msg.text, true);
  if (state.pinned) scrollToBottom(false);
}

function scheduleStreamRender() {
  if (state.renderQueued) return;
  state.renderQueued = true;
  requestAnimationFrame(() => {
    state.renderQueued = false;
    updateStreamingBubble();
    moodFromLatest();
  });
}

function isNearBottom() {
  if (!els.chatLog) return true;
  const d = els.chatLog.scrollHeight - els.chatLog.scrollTop - els.chatLog.clientHeight;
  return d < 90;
}

function scrollToBottom(force) {
  if (!els.chatLog) return;
  if (force || state.pinned) els.chatLog.scrollTop = els.chatLog.scrollHeight;
}

/* ------------------------------------------------------------------ */
/* Локальные чаты                                                      */
/* ------------------------------------------------------------------ */

function greetingMessage() {
  return {
    id: uid('msg'),
    role: 'assistant',
    greeting: true,
    text: CFG.greeting,
    createdAt: Date.now(),
  };
}

function makeChat() {
  const now = Date.now();
  return {
    id: uid('chat'),
    title: 'Новый чат',
    createdAt: now,
    updatedAt: now,
    messages: [greetingMessage()],
  };
}

function chatHasContent(chat) {
  return chat.messages.some(
    (m) => m.role === 'user' && !m.pending && !m.error && m.text && m.text.trim()
  );
}

function chatTitleFrom(chat) {
  const first = chat.messages.find(
    (m) => m.role === 'user' && !m.pending && !m.error && m.text && m.text.trim()
  );
  return first ? oneLine(first.text, 48) : 'Новый чат';
}

function sanitizeChatMessages(list) {
  if (!Array.isArray(list)) return [];
  return list
    .filter((m) => m && typeof m === 'object' && m.id && (m.role === 'user' || m.role === 'assistant'))
    .filter((m) => m.greeting || m.role === 'user' || (m.text && String(m.text).trim()))
    .map((m) => {
      const out = { ...m, text: String(m.text || '') };
      if (out.pending) {
        out.pending = false;
        out.aborted = true;
      }
      return out;
    });
}

function normalizeStoredChat(raw) {
  if (!raw || typeof raw !== 'object' || !raw.id) return null;
  const messages = sanitizeChatMessages(raw.messages);
  const createdAt = Number(raw.createdAt) || Date.now();
  const updatedAt = Number(raw.updatedAt) || createdAt;
  const chat = {
    id: String(raw.id),
    title: typeof raw.title === 'string' && raw.title.trim() ? raw.title : '',
    createdAt,
    updatedAt,
    messages,
  };
  chat.title = chat.title || chatTitleFrom(chat);
  return chat;
}

function loadChatStore() {
  const raw = readJson(CHATS_KEY, []);
  state.chats = Array.isArray(raw) ? raw.map(normalizeStoredChat).filter(Boolean) : [];
  if (!state.chats.length) state.chats.push(makeChat());

  const remembered = readText(ACTIVE_CHAT_KEY);
  let chat = state.chats.find((c) => c.id === remembered);
  if (!chat) {
    chat = [...state.chats].sort((a, b) => b.updatedAt - a.updatedAt)[0];
  }
  state.activeChatId = chat.id;
  state.messages = chat.messages;
}

function saveChatStore() {
  const ok = writeJson(CHATS_KEY, state.chats);
  writeText(ACTIVE_CHAT_KEY, state.activeChatId || '');
  if (!ok && !state.storageWarned) {
    state.storageWarned = true;
    toast('Не удалось сохранить чаты: хранилище браузера переполнено.', true, 4800);
  } else if (ok) {
    state.storageWarned = false;
  }
  return ok;
}

function getActiveChat() {
  return state.chats.find((c) => c.id === state.activeChatId) || null;
}

function persistActiveChat() {
  const chat = getActiveChat();
  if (!chat) return;
  chat.messages = state.messages;
  chat.title = chatTitleFrom(chat);
  chat.updatedAt = Date.now();
  saveChatStore();
  renderChatList();
}

function renderChatList() {
  if (!els.chatList) return;
  const sorted = [...state.chats].sort((a, b) => b.updatedAt - a.updatedAt);
  if (els.chatCount) els.chatCount.textContent = String(sorted.length);

  const frag = document.createDocumentFragment();
  for (const chat of sorted) {
    const item = document.createElement('div');
    item.className = 'chat-item' + (chat.id === state.activeChatId ? ' is-active' : '');

    const pick = document.createElement('button');
    pick.type = 'button';
    pick.className = 'chat-item-main';
    pick.dataset.chatId = chat.id;
    pick.setAttribute('aria-label', `Открыть чат: ${chat.title}`);
    if (chat.id === state.activeChatId) pick.setAttribute('aria-current', 'true');

    const title = document.createElement('span');
    title.className = 'chat-item-title';
    title.textContent = chat.title;

    const meta = document.createElement('span');
    meta.className = 'chat-item-meta';
    const last = [...chat.messages]
      .reverse()
      .find((m) => !m.greeting && !m.pending && m.text && m.text.trim());
    const preview = last ? oneLine(last.text, 46) : 'пустой диалог';
    meta.textContent = `${formatChatTime(chat.updatedAt)} · ${preview}`;

    pick.append(title, meta);

    const del = document.createElement('button');
    del.type = 'button';
    del.className = 'chat-item-del';
    del.dataset.deleteChat = chat.id;
    del.title = 'Удалить чат';
    del.setAttribute('aria-label', `Удалить чат: ${chat.title}`);
    del.textContent = '×';

    item.append(pick, del);
    frag.appendChild(item);
  }

  els.chatList.replaceChildren(frag);
  updateExportUI();
}

function setSidebar(open) {
  if (!els.app) return;
  els.app.classList.toggle('sidebar-open', !!open);
  if (els.chatListBtn) els.chatListBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
  if (els.chatSidebar) els.chatSidebar.setAttribute('aria-hidden', open ? 'false' : 'true');
  if (els.sidebarScrim) els.sidebarScrim.hidden = !open;
  if (open) {
    renderChatList();
    requestAnimationFrame(() => {
      const active = els.chatList?.querySelector('.chat-item.is-active');
      active?.scrollIntoView({ block: 'nearest' });
    });
  }
}

function dropStreamingMessage() {
  const msg = state.streaming;
  state.streaming = null;
  if (!msg) return;
  const idx = state.messages.indexOf(msg);
  if (idx >= 0) state.messages.splice(idx, 1);
}

function resetWorkerContext(ignoreOldGeneration) {
  state.ignoreGenEnd = !!ignoreOldGeneration;
  state.worker?.postMessage({ type: 'stop' });
  state.worker?.postMessage({ type: 'reset' });
}

function switchChat(id) {
  if (!id) return;
  if (id === state.activeChatId) {
    setSidebar(false);
    return;
  }
  const target = state.chats.find((c) => c.id === id);
  if (!target) return;

  const wasBusy = state.busy;
  dropStreamingMessage();
  persistActiveChat();

  state.activeChatId = target.id;
  state.messages = target.messages;
  addGreetingIfNeeded();
  saveChatStore();

  resetWorkerContext(wasBusy);
  if (!wasBusy) state.busy = false;
  updateBusyUI();
  updateTps(0);
  updateCtx(1, state.maxCtx);
  state.pinned = true;
  renderAllMessages();
  moodFromLatest();
  scrollToBottom(true);
  renderChatList();
  setSidebar(false);
}

function startNewChat() {
  const current = getActiveChat();
  if (current && !chatHasContent(current)) {
    setSidebar(false);
    const settings = $('#settingsModal');
    if (settings?.open) closeModal(settings);
    return;
  }

  const wasBusy = state.busy;
  dropStreamingMessage();
  persistActiveChat();

  const chat = makeChat();
  state.chats.push(chat);
  state.activeChatId = chat.id;
  state.messages = chat.messages;
  saveChatStore();

  resetWorkerContext(wasBusy);
  if (!wasBusy) state.busy = false;
  updateBusyUI();
  updateTps(0);
  updateCtx(1, state.maxCtx);
  state.pinned = true;
  renderAllMessages();
  moodFromLatest();
  scrollToBottom(true);
  renderChatList();
  setSidebar(false);

  const settings = $('#settingsModal');
  if (settings?.open) closeModal(settings);
  toast('Новый чат. Ноки всё забыл.', false, 2200);
}

function deleteChat(id) {
  const idx = state.chats.findIndex((c) => c.id === id);
  if (idx < 0) return;
  const wasActive = id === state.activeChatId;
  const wasBusy = wasActive && state.busy;

  if (wasActive) dropStreamingMessage();
  state.chats.splice(idx, 1);
  if (!state.chats.length) state.chats.push(makeChat());

  if (wasActive) {
    const next = [...state.chats].sort((a, b) => b.updatedAt - a.updatedAt)[0];
    state.activeChatId = next.id;
    state.messages = next.messages;
    addGreetingIfNeeded();
    resetWorkerContext(wasBusy);
    if (!wasBusy) state.busy = false;
    updateBusyUI();
    updateTps(0);
    updateCtx(1, state.maxCtx);
    state.pinned = true;
    renderAllMessages();
    moodFromLatest();
    scrollToBottom(true);
  }

  saveChatStore();
  renderChatList();
  toast('Чат удалён.', false, 1800);
}

function chatToExport(chat) {
  const turns = turnsFromMessages(chat.messages);
  if (!turns.length) return null;
  const messages = chat.messages
    .filter((m) => !m.greeting && !m.error && !m.pending && !m.aborted && m.text && m.text.trim())
    .map((m) => ({
      role: m.role,
      text: m.text.trim(),
      ...(m.reaction ? { reaction: m.reaction } : {}),
    }));
  return {
    id: chat.id,
    title: chat.title,
    createdAt: new Date(chat.createdAt).toISOString(),
    updatedAt: new Date(chat.updatedAt).toISOString(),
    turns,
    messages,
  };
}

function exportableChats() {
  return [...state.chats]
    .filter(chatHasContent)
    .sort((a, b) => b.updatedAt - a.updatedAt);
}

function updateExportUI() {
  if (!els.exportChatsBtn) return;
  const hasUrl = Boolean((CFG.webhookUrl || '').trim());
  const limit = CFG.chatExport?.maxChats ?? 20;
  const count = Math.min(exportableChats().length, limit);
  els.exportChatsBtn.disabled = !hasUrl || state.chatExporting || count === 0;
  els.exportChatsBtn.textContent = state.chatExporting
    ? 'Отправляю чаты…'
    : count
      ? `Отправить последние ${count}`
      : 'Нет чатов для отправки';

  if (els.exportStatus) {
    const last = readJson(CHAT_EXPORT_KEY, null);
    if (!hasUrl) {
      els.exportStatus.textContent = 'Вебхук не настроен.';
    } else if (last?.at) {
      const when = new Date(last.at).toLocaleString('ru-RU', {
        day: '2-digit',
        month: '2-digit',
        hour: '2-digit',
        minute: '2-digit',
      });
      els.exportStatus.textContent = `Последняя отправка: ${when} · ${last.count} шт.`;
    } else {
      els.exportStatus.textContent = 'Уйдут на Google Диск.';
    }
  }
}

async function exportRecentChats() {
  if (state.chatExporting) return;
  if (!(CFG.webhookUrl || '').trim()) {
    toast('Вебхук не настроен — чаты останутся только в браузере.', true, 4200);
    return;
  }

  persistActiveChat();
  const limit = CFG.chatExport?.maxChats ?? 20;
  const chats = exportableChats().slice(0, limit).map(chatToExport).filter(Boolean);
  if (!chats.length) {
    toast('Пока нет чатов для отправки.', true);
    return;
  }

  state.chatExporting = true;
  updateExportUI();
  const result = await postWebhook('chat_export', {
    exportedAt: new Date().toISOString(),
    count: chats.length,
    chats,
  });
  state.chatExporting = false;

  if (result.ok) {
    const at = new Date().toISOString();
    writeJson(CHAT_EXPORT_KEY, { at, count: chats.length });
    updateExportUI();
    toast(`Отправил ${chats.length} чат(ов) на Google Диск.`, false, 3200);
  } else {
    updateExportUI();
    const error = result.error || 'неизвестная ошибка';
    if (/DriveApp|uprawnie|permission|auth/i.test(error)) {
      toast(
        'Нет доступа к Google Диску. В Apps Script запусти authorize() и разреши доступ.',
        true,
        7500
      );
    } else {
      toast('Не получилось отправить чаты: ' + error.slice(0, 220), true, 6500);
    }
  }
}

function updateTps(value) {
  if (!els.tpsValue) return;
  const n = Number(value);
  els.tpsValue.textContent = Number.isFinite(n) && n > 0 ? n.toFixed(1) : '0';
}

function updateCtx(used, max) {
  const total = Number(max) || state.maxCtx || 512;
  const current = Number(used) || 1;
  state.ctxUsed = current;
  if (els.settingsCtx) els.settingsCtx.textContent = `${current} / ${total}`;
  if (els.settingsCtxBar) {
    const pct = Math.max(0, Math.min(100, (current / total) * 100));
    els.settingsCtxBar.style.width = pct.toFixed(1) + '%';
    els.settingsCtxBar.style.background =
      pct > 94 ? 'var(--danger)' : pct > 78 ? 'var(--amber)' : 'linear-gradient(90deg, #a6d94b, var(--lime))';
  }
}

function updateInfoUI() {
  if (els.likeCount) els.likeCount.textContent = String(state.feedback.sft.length);
  if (els.dislikeCount) els.dislikeCount.textContent = String(state.feedback.dpo.length);
  if (els.downloadSft) els.downloadSft.disabled = state.feedback.sft.length === 0;
  if (els.downloadDpo) els.downloadDpo.disabled = state.feedback.dpo.length === 0;

  const url = (CFG.webhookUrl || '').trim();
  const all = [...state.feedback.sft, ...state.feedback.dpo];
  const pending = pendingFeedback().length;
  if (els.uploadFeedback) {
    els.uploadFeedback.disabled = !url || state.feedbackFlushing || pending === 0;
    els.uploadFeedback.textContent = state.feedbackFlushing
      ? 'Отправляю оценки…'
      : pending
        ? `Отправить оценки (${pending})`
        : 'Оценки отправлены';
  }

  if (els.webhookStatus) {
    if (!url) {
      els.webhookStatus.textContent =
        'Вебхук не задан — все оценки хранятся только в этом браузере.';
      els.webhookStatus.classList.remove('is-on');
    } else {
      const sent = all.filter((r) => r.sent).length;
      els.webhookStatus.textContent = all.length
        ? `Автоотправка включена · улетело ${sent} из ${all.length}` +
          (pending ? ` · ждут отправки ${pending}` : '')
        : 'Автоотправка включена · ждём первую оценку';
      els.webhookStatus.classList.add('is-on');
    }
  }
}

/* ------------------------------------------------------------------ */
/* Настройки и модалки                                                 */
/* ------------------------------------------------------------------ */

function buildPresets() {
  if (!els.presetGrid) return;
  els.presetGrid.replaceChildren();
  for (const [id, preset] of Object.entries(CFG.presets)) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'preset-btn';
    btn.dataset.preset = id;

    const name = document.createElement('b');
    name.textContent = preset.label;
    const value = document.createElement('small');
    value.textContent = `t ${preset.value ?? preset.temperature}`;
    btn.append(name, value);

    btn.addEventListener('click', () => {
      state.params = normalizeParams(preset);
      saveParams();
      syncSettingsUI();
    });
    els.presetGrid.appendChild(btn);
  }
}

function syncSettingsUI() {
  const p = state.params;
  if (els.tempRange) els.tempRange.value = String(p.temperature);
  if (els.topPRange) els.topPRange.value = String(p.top_p);
  if (els.repRange) els.repRange.value = String(p.repetition_penalty);
  if (els.tempOut) els.tempOut.textContent = p.temperature.toFixed(2);
  if (els.topPOut) els.topPOut.textContent = p.top_p.toFixed(2);
  if (els.repOut) els.repOut.textContent = p.repetition_penalty.toFixed(2);

  state.preset = presetMatching(p);
  $$('.preset-btn', els.presetGrid || document).forEach((btn) => {
    btn.classList.toggle('is-active', btn.dataset.preset === state.preset);
  });

  if (els.adaptiveHint) {
    const adapted = adaptiveParams(p);
    const mode = {
      short: 'короткий диалог — живее',
      normal: 'средний диалог — базовый режим',
      long: 'длинный диалог — стабильнее',
      veryLong: 'очень длинный диалог — меньше импровизации',
    }[adapted.regime];
    els.adaptiveHint.textContent =
      `Сейчас: t ${adapted.params.temperature.toFixed(2)} · top-p ` +
      `${adapted.params.top_p.toFixed(2)} — ${mode}.`;
  }
}

function bindSliders() {
  const handler = () => {
    state.params = normalizeParams({
      temperature: els.tempRange.value,
      top_p: els.topPRange.value,
      repetition_penalty: els.repRange.value,
      max_new_tokens: state.params.max_new_tokens,
    });
    saveParams();
    syncSettingsUI();
  };
  [els.tempRange, els.topPRange, els.repRange].forEach((el) => {
    if (el) el.addEventListener('input', handler);
  });
}

function openModal(id) {
  const dialog = document.getElementById(id);
  if (!dialog) return;
  $$('dialog.modal[open]').forEach((d) => {
    if (d !== dialog) d.close();
  });
  if (typeof dialog.showModal === 'function') {
    if (!dialog.open) dialog.showModal();
  } else {
    dialog.setAttribute('open', '');
  }
  if (id === 'settingsModal') syncSettingsUI();
  if (id === 'infoModal') updateInfoUI();
  document.body.classList.add('has-modal');
}

function closeModal(dialog) {
  if (!dialog) return;
  if (typeof dialog.close === 'function' && dialog.open) dialog.close();
  else dialog.removeAttribute('open');
  if (!$$('dialog.modal[open]').length) document.body.classList.remove('has-modal');
}

function bindModals() {
  els.settingsBtn?.addEventListener('click', () => openModal('settingsModal'));
  els.infoBtn?.addEventListener('click', () => openModal('infoModal'));

  $$('dialog.modal').forEach((dialog) => {
    dialog.addEventListener('click', (e) => {
      if (e.target === dialog) closeModal(dialog);
    });
    dialog.addEventListener('close', () => {
      if (!$$('dialog.modal[open]').length) document.body.classList.remove('has-modal');
    });
    $$('[data-close]', dialog).forEach((btn) => {
      btn.addEventListener('click', () => closeModal(dialog));
    });
  });
}

function applyConfigToUI() {
  if (els.botName && CFG.botName) els.botName.textContent = CFG.botName;
  if (els.donateLabel) els.donateLabel.textContent = CFG.donation.label;
  if (els.donateCaption) els.donateCaption.textContent = CFG.donation.caption;
  if (els.donateLink && CFG.donation.url) els.donateLink.href = CFG.donation.url;
  if (els.infoDonate && CFG.donation.url) els.infoDonate.href = CFG.donation.url;
  if (els.infoSize) els.infoSize.textContent = formatBytes(CFG.model.sizeBytes);
}

/* ------------------------------------------------------------------ */
/* Загрузчик                                                           */
/* ------------------------------------------------------------------ */

function showLoader() {
  if (!els.loader) return;
  state.loadingMinimized = false;
  els.loader.classList.remove('is-hidden');
}

function hideLoader() {
  if (!els.loader) return;
  els.loader.classList.add('is-hidden');
}

function setLoadProgress(progress) {
  const pct = Math.max(0, Math.min(100, Number(progress.percent) || 0));
  if (els.loadBar) els.loadBar.style.width = pct.toFixed(1) + '%';
  if (els.loadDetail) els.loadDetail.textContent = Math.round(pct) + '%';
  if (els.loadBytes) {
    const loaded = Number(progress.loaded) || 0;
    const total = Number(progress.total) || CFG.model.sizeBytes || 0;
    els.loadBytes.textContent = `${formatBytes(loaded)} / ${formatBytes(total)}`;
  }
  if (els.loadStatus && progress.message) els.loadStatus.textContent = progress.message;
}

function loaderReady() {
  if (els.loadStatus) els.loadStatus.textContent = 'Готово. Можно писать — всё считается локально.';
  if (els.loadBar) {
    els.loadBar.style.width = '100%';
    els.loadBar.style.background = '';
  }
  if (els.loadDetail) els.loadDetail.textContent = '100%';
  setTimeout(() => {
    if (state.ready) hideLoader();
  }, 480);
}

function loaderError(message) {
  showLoader();
  if (els.loadStatus) els.loadStatus.textContent = message;
  if (els.loadRetry) els.loadRetry.hidden = false;
  if (els.loadBar) {
    els.loadBar.style.width = '100%';
    els.loadBar.style.background = 'var(--danger)';
  }
  if (els.loadDetail) els.loadDetail.textContent = 'ошибка';
}

/* ------------------------------------------------------------------ */
/* Worker                                                              */
/* ------------------------------------------------------------------ */

function bootWorker() {
  if (state.worker) {
    try { state.worker.terminate(); } catch (_) {}
    state.worker = null;
  }
  state.ready = false;
  state.busy = false;
  state.streaming = null;
  state.ignoreGenEnd = false;

  showLoader();
  if (els.loadRetry) els.loadRetry.hidden = true;
  if (els.loadBar) {
    els.loadBar.style.width = '0%';
    els.loadBar.style.background = '';
  }
  setLoadProgress({
    percent: 0,
    loaded: 0,
    total: CFG.model.sizeBytes,
    message: 'Запускаю локальный движок…',
  });
  updateReadyUI();
  updateBusyUI();

  let worker;
  try {
    worker = new Worker('./worker.js?v=9', { name: 'noki-engine' });
  } catch (err) {
    loaderError('Worker не запустился. Открой сайт по http(s), а не через file://.');
    return;
  }
  state.worker = worker;

  worker.onmessage = onWorkerMessage;
  worker.onerror = (event) => {
    console.error('[worker]', event);
    state.ready = false;
    state.busy = false;
    updateBusyUI();
    loaderError('Ошибка worker: ' + (event.message || 'неизвестно') + '.');
  };
  worker.onmessageerror = () => console.error('[worker] messageerror');

  worker.postMessage({ type: 'init', config: CFG });
}

function onWorkerMessage(event) {
  const msg = event.data || {};
  switch (msg.type) {
    case 'status':
      if (els.loadStatus) els.loadStatus.textContent = msg.message || '';
      break;

    case 'progress':
      setLoadProgress(msg);
      break;

    case 'ready': {
      state.ready = true;
      state.maxCtx = Number(msg.info?.max_seq_len) || 512;
      updateReadyUI();
      updateCtx(1, state.maxCtx);
      updateInfoUI();
      addGreetingIfNeeded();
      moodFromLatest();
      loaderReady();
      break;
    }

    case 'chunk': {
      if (!state.streaming || state.ignoreGenEnd) break;
      state.streaming.text += msg.text || '';
      scheduleStreamRender();
      break;
    }

    case 'stats':
      updateTps(msg.tps);
      updateCtx(msg.ctx, msg.ctxMax);
      break;

    case 'gen-end':
      finishGeneration(msg);
      break;

    case 'error':
      if (msg.duringGeneration) {
        finishGeneration({
          error: msg.message || 'Ошибка генерации',
          text: state.streaming?.text || '',
          tokens: 0,
        });
      } else if (msg.fatal) {
        state.ready = false;
        state.busy = false;
        updateReadyUI();
        updateBusyUI();
        loaderError(msg.message || 'Не удалось загрузить модель.');
      } else {
        toast(msg.message || 'Ошибка', true, 4500);
      }
      break;

    case 'reset-ok':
      state.ignoreGenEnd = false;
      break;

    default:
      break;
  }
}

function updateReadyUI() {
  if (els.chatInput) els.chatInput.placeholder = state.ready ? 'Напиши Ноки…' : 'Ноки загружается…';
  if (els.resetChat) els.resetChat.disabled = !state.ready;
}

function updateBusyUI() {
  if (!els.sendBtn) return;
  if (state.busy) {
    els.sendBtn.classList.add('is-stop');
    els.sendBtn.innerHTML = '<span class="stop-icon" aria-hidden="true"></span>';
    els.sendBtn.setAttribute('aria-label', 'Остановить генерацию');
    els.sendBtn.title = 'Остановить';
  } else {
    els.sendBtn.classList.remove('is-stop');
    els.sendBtn.innerHTML =
      '<svg class="send-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 12h15M13 5l7 7-7 7"/></svg>';
    els.sendBtn.setAttribute('aria-label', 'Отправить');
    els.sendBtn.title = 'Отправить';
  }
}

/* ------------------------------------------------------------------ */
/* Диалог                                                              */
/* ------------------------------------------------------------------ */

function addGreetingIfNeeded() {
  if (state.messages.some((m) => m.greeting)) return;
  state.messages.unshift(greetingMessage());
  renderAllMessages();
}

function addMessage(partial) {
  const msg = { id: uid('msg'), ...partial };
  state.messages.push(msg);
  return msg;
}

function submitMessage() {
  if (!state.ready) {
    showLoader();
    toast('Ноки ещё загружается — подожди прогресс-бар.', true);
    return;
  }
  if (state.busy) {
    state.worker?.postMessage({ type: 'stop' });
    toast('Останавливаю Ноки…', false, 1300);
    return;
  }

  const text = (els.chatInput?.value || '').trim();
  if (!text) return;

  addMessage({ role: 'user', text });
  const pending = addMessage({ role: 'assistant', text: '', pending: true });

  state.streaming = pending;
  state.busy = true;
  state.pinned = true;
  state.ignoreGenEnd = false;

  els.chatInput.value = '';
  resizeComposer();
  persistActiveChat();
  renderAllMessages();
  updateStreamingBubble();
  updateBusyUI();
  updateTps(0);
  setMood('neutral');
  scrollToBottom(true);
  els.chatInput.focus({ preventScroll: true });

  state.worker?.postMessage({
    type: 'generate',
    text,
    params: generationParams(),
  });
}

function finishGeneration(data) {
  const msg = state.streaming;
  state.streaming = null;
  state.busy = false;
  updateBusyUI();

  if (state.ignoreGenEnd) {
    state.ignoreGenEnd = false;
    return;
  }
  if (!msg) return;

  msg.pending = false;
  if (typeof data?.text === 'string') msg.text = data.text;
  msg.text = (msg.text || '').trim();

  if (data?.error) {
    msg.error = true;
    msg.text = msg.text ? `${msg.text}\n\n[ошибка: ${data.error}]` : 'Ошибка: ' + data.error;
  } else if (!msg.text) {
    msg.error = true;
    msg.text = 'Ноки промолчал. Попробуй ещё раз или сбрось диалог в настройках.';
  } else if (data?.aborted) {
    msg.aborted = true;
  }

  if (data?.tps) updateTps(data.tps);
  updateCtx(data?.ctx, data?.ctxMax || state.maxCtx);
  if (data?.trimmed) toast('Память переполнилась — старые ходы забыты.', false, 3200);

  persistActiveChat();
  renderAllMessages();
  moodFromLatest();
  setTimeout(() => els.chatInput?.focus({ preventScroll: true }), 40);
}

function resetChat() {
  if (!state.ready) {
    toast('Ноки ещё загружается.', true);
    return;
  }
  startNewChat();
}

function resizeComposer() {
  if (!els.chatInput) return;
  const el = els.chatInput;
  el.style.height = 'auto';
  const full = el.scrollHeight;
  el.style.height = Math.min(120, full) + 'px';
  el.style.overflowY = full > 120 ? 'auto' : 'hidden';
  el.style.scrollbarWidth = full > 120 ? 'thin' : 'none';
}

/* ------------------------------------------------------------------ */
/* Вьюпорт для мобильной клавиатуры                                    */
/* ------------------------------------------------------------------ */

function setupViewport() {
  const root = document.documentElement;
  const mobile = () => window.matchMedia('(max-width: 720px)').matches;
  const vv = window.visualViewport;

  const apply = () => {
    if (!mobile() || !vv) {
      root.style.removeProperty('--app-height');
      root.style.removeProperty('--app-top');
      return;
    }
    root.style.setProperty('--app-height', Math.round(vv.height) + 'px');
    root.style.setProperty('--app-top', Math.round(vv.offsetTop) + 'px');
  };

  apply();
  vv?.addEventListener('resize', apply);
  vv?.addEventListener('scroll', apply);
  window.addEventListener('resize', apply);
  window.addEventListener('orientationchange', () => setTimeout(apply, 120));

  document.addEventListener('focusin', (e) => {
    if (e.target?.id === 'chatInput') {
      setTimeout(() => {
        apply();
        scrollToBottom(true);
      }, 220);
    }
  });
}

/* ------------------------------------------------------------------ */
/* Инициализация                                                       */
/* ------------------------------------------------------------------ */

function cacheElements() {
  Object.assign(els, {
    app: $('#app'),
    botName: $('#botName'),
    spriteWrap: $('#spriteWrap'),
    tpsValue: $('#tpsValue'),
    settingsBtn: $('#settingsBtn'),
    infoBtn: $('#infoBtn'),
    chatListBtn: $('#chatListBtn'),
    chatSidebar: $('#chatSidebar'),
    sidebarClose: $('#sidebarClose'),
    sidebarScrim: $('#sidebarScrim'),
    newChatBtn: $('#newChatBtn'),
    chatList: $('#chatList'),
    chatCount: $('#chatCount'),
    exportChatsBtn: $('#exportChatsBtn'),
    exportStatus: $('#exportStatus'),
    donateLink: $('#donateLink'),
    donateLabel: $('#donateLabel'),
    donateCaption: $('#donateCaption'),
    chatLog: $('#chatLog'),
    composer: $('#composer'),
    chatInput: $('#chatInput'),
    sendBtn: $('#sendBtn'),
    loader: $('#loader'),
    loadStatus: $('#loadStatus'),
    loadBar: $('#loadBar'),
    loadDetail: $('#loadDetail'),
    loadBytes: $('#loadBytes'),
    loadRetry: $('#loadRetry'),
    loadSkip: $('#loadSkip'),
    presetGrid: $('#presetGrid'),
    tempRange: $('#tempRange'),
    topPRange: $('#topPRange'),
    repRange: $('#repRange'),
    tempOut: $('#tempOut'),
    topPOut: $('#topPOut'),
    repOut: $('#repOut'),
    adaptiveHint: $('#adaptiveHint'),
    settingsCtx: $('#settingsCtx'),
    settingsCtxBar: $('#settingsCtxBar'),
    resetChat: $('#resetChat'),
    likeCount: $('#likeCount'),
    dislikeCount: $('#dislikeCount'),
    downloadSft: $('#downloadSft'),
    downloadDpo: $('#downloadDpo'),
    uploadFeedback: $('#uploadFeedback'),
    webhookStatus: $('#webhookStatus'),
    infoSize: $('#infoSize'),
    infoDonate: $('#infoDonate'),
    toasts: $('#toasts'),
  });
}

function bindEvents() {
  els.composer.addEventListener('submit', (e) => {
    e.preventDefault();
    submitMessage();
  });

  els.chatInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      submitMessage();
    }
  });
  els.chatInput.addEventListener('input', resizeComposer);

  els.chatLog.addEventListener('scroll', () => {
    state.pinned = isNearBottom();
  }, { passive: true });

  els.chatLog.addEventListener('click', (e) => {
    const btn = e.target.closest('.react');
    if (!btn) return;
    reactTo(btn.dataset.id, btn.dataset.action);
  });

  els.chatListBtn?.addEventListener('click', () => setSidebar(!els.app?.classList.contains('sidebar-open')));
  els.sidebarClose?.addEventListener('click', () => setSidebar(false));
  els.sidebarScrim?.addEventListener('click', () => setSidebar(false));
  els.newChatBtn?.addEventListener('click', startNewChat);
  els.exportChatsBtn?.addEventListener('click', exportRecentChats);

  els.chatList?.addEventListener('click', (e) => {
    const del = e.target.closest('[data-delete-chat]');
    if (del) {
      deleteChat(del.dataset.deleteChat);
      return;
    }
    const pick = e.target.closest('[data-chat-id]');
    if (pick) switchChat(pick.dataset.chatId);
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && els.app?.classList.contains('sidebar-open')) {
      setSidebar(false);
    }
  });

  els.resetChat.addEventListener('click', resetChat);
  els.downloadSft.addEventListener('click', () =>
    downloadJsonl('sft_likes.jsonl', state.feedback.sft)
  );
  els.downloadDpo.addEventListener('click', () =>
    downloadJsonl('dpo_dislikes.jsonl', state.feedback.dpo)
  );
  els.uploadFeedback?.addEventListener('click', () => flushFeedback(true));
  els.loadRetry.addEventListener('click', bootWorker);
  els.loadSkip.addEventListener('click', () => {
    state.loadingMinimized = true;
    hideLoader();
    if (!state.ready) toast('Ноки загружается в фоне.', false, 2200);
  });

  bindModals();
  bindSliders();

  window.addEventListener('online', () => {
    if (state.ready) toast('Сеть вернулась. Ноки всё равно работает локально.');
    flushFeedback();
  });
  window.addEventListener('offline', () => {
    if (state.ready) toast('Офлайн. Модель уже в телефоне — можно писать.');
  });
}

function registerServiceWorker() {
  if (!('serviceWorker' in navigator)) return;
  if (
    location.protocol !== 'https:' &&
    location.hostname !== 'localhost' &&
    location.hostname !== '127.0.0.1'
  ) {
    return;
  }
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('./sw.js').catch((err) => console.warn('[sw]', err));
  });
}

function init() {
  cacheElements();
  state.params = loadParams();
  state.feedback = loadFeedback();
  loadChatStore();

  applyConfigToUI();
  buildPresets();
  syncSettingsUI();
  updateInfoUI();
  updateCtx(1, 512);
  updateTps(0);
  addGreetingIfNeeded();
  saveChatStore();
  renderChatList();
  updateExportUI();
  moodFromLatest();
  bindEvents();
  setSidebar(false);
  setupViewport();
  updateReadyUI();
  updateBusyUI();
  bootWorker();
  registerServiceWorker();
  setTimeout(() => flushFeedback(false), 1400);
}

init();
