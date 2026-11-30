/**
 * Google Apps Script для Ноки.
 *
 * Что делает:
 *  - like/dislike  -> строки в Google Sheets (sft_likes / dpo_dislikes);
 *  - chat_export   -> JSONL-файл с последними чатами в папку "Noki Chats" на Google Диске.
 *
 * Как подключить:
 *  1. Открой таблицу -> Расширения -> Apps Script.
 *  2. Замени код на этот и сохрани.
 *  3. Один раз запусти функцию authorize() и разреши доступ к Диску и Таблицам.
 *  4. Разверни как веб-приложение: Execute as "Me", Who has access "Anyone".
 *  5. URL из развёртывания вставь в web/config.js -> webhookUrl.
 */

const CHAT_FOLDER = 'Noki Chats';

/** Запусти это вручную один раз — Google попросит доступ к Диску. */
function authorize() {
  DriveApp.getRootFolder();
  SpreadsheetApp.getActiveSpreadsheet();
  return 'ok';
}

function doPost(e) {
  try {
    const payload = JSON.parse(e.postData.contents);
    if (payload.kind === 'chat_export') {
      return exportChatsToDrive(payload);
    }
    if (payload.kind !== 'like' && payload.kind !== 'dislike') {
      return jsonResponse({ ok: false, error: 'unknown kind: ' + payload.kind });
    }
    return appendFeedback(payload);
  } catch (err) {
    return jsonResponse({ ok: false, error: String(err) });
  }
}

function doGet() {
  return jsonResponse({ ok: true, service: 'noki-webhook' });
}

function appendFeedback(payload) {
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  const sheetName = payload.kind === 'like' ? 'sft_likes' : 'dpo_dislikes';
  let sheet = ss.getSheetByName(sheetName);
  if (!sheet) {
    sheet = ss.insertSheet(sheetName);
    sheet.appendRow(['createdAt', 'model', 'jsonl']);
  }
  sheet.appendRow([
    payload.createdAt || new Date().toISOString(),
    payload.model || '',
    JSON.stringify(payload.record),
  ]);
  return textResponse('ok');
}

function exportChatsToDrive(payload) {
  const chats = Array.isArray(payload.record && payload.record.chats) ? payload.record.chats : [];
  if (!chats.length) {
    return jsonResponse({ ok: false, error: 'no chats' });
  }

  const folder = getOrCreateFolder(CHAT_FOLDER);
  const stamp = Utilities.formatDate(
    new Date(),
    Session.getScriptTimeZone(),
    'yyyy-MM-dd-HH-mm-ss'
  );
  const fileName = 'noki-chats-' + stamp + '.jsonl';
  const body = chats.map((chat) => JSON.stringify(chat)).join('\n') + '\n';
  const file = folder.createFile(fileName, body, MimeType.PLAIN_TEXT);

  const ss = SpreadsheetApp.getActiveSpreadsheet();
  let index = ss.getSheetByName('chat_exports');
  if (!index) {
    index = ss.insertSheet('chat_exports');
    index.appendRow(['createdAt', 'count', 'file', 'url']);
  }
  index.appendRow([
    payload.createdAt || new Date().toISOString(),
    chats.length,
    file.getName(),
    file.getUrl(),
  ]);

  return jsonResponse({
    ok: true,
    count: chats.length,
    fileId: file.getId(),
    url: file.getUrl(),
  });
}

function getOrCreateFolder(name) {
  const folders = DriveApp.getFoldersByName(name);
  return folders.hasNext() ? folders.next() : DriveApp.createFolder(name);
}

function textResponse(text) {
  return ContentService.createTextOutput(text).setMimeType(ContentService.MimeType.TEXT);
}

function jsonResponse(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj))
    .setMimeType(ContentService.MimeType.JSON);
}
