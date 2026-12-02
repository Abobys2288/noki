/*
 * Настройки сайта. Все пути относительные — GitHub Pages работает и на
 * https://user.github.io/repo/, и в корне домена.
 */
window.NOKI_CONFIG = {
  botName: "Ноки",
  versionLabel: "v3.3 · 53M",

  model: {
    url: "./wasm/noki-53m-v3_3_3.bin",
    tokenizerUrl: "./wasm/bpe.model.json",
    manifestUrl: "./wasm/noki-53m-v3_3_3.manifest.json",
    version: "v3_3_3-2026-12",
    sizeBytes: 18562176,
    sha256: "F5F989140E742C27A19F15BE0E4F4BB3391E46F479C27CCD1A06E70AF872A53B",
  },

  /* Не менять без пересборки engine/build_wasm.ps1 */
  wasm: {
    simdJs: "./wasm/noki.js",
    simdWasm: "./wasm/noki.wasm",
    fallbackJs: "./wasm/noki-nosimd.js",
    fallbackWasm: "./wasm/noki-nosimd.wasm",
  },

  cache: {
    dbName: "noki-local",
    dbVersion: 1,
    shellCache: "noki-shell-v12",
    assetCache: "noki-assets-v12",
  },

  donation: {
    url: "https://t.me/tribute/app?startapp=ep_7qzGBGIMxtCFRnD6jYDtSRvtFzXZvuVPSK8VRTmTBqZYpDqKTI",
    label: "Закинуть мне монетки",
    caption: "Кофе для автора и чулки для Ноки — на GPU и токены для обучения v4",
  },

  webhookUrl: "https://script.google.com/macros/s/AKfycbwUyeJizeU7uWDgBf6Dwpva45Y8VooI71fJZN_p0V3JdpaeXkXKGk2MRS0iUY7qlhpV/exec",

  /* Сколько последних чатов отправлять по кнопке в список чатов */
  chatExport: {
    maxChats: 20,
  },

  defaultPreset: "canon",

  /*
   * Адаптивная температура: короткие диалоги отвечают чуть живее,
   * длинные — стабильнее, чтобы 53M-модель не уходила в бред.
   */
  adaptiveTemperature: {
    shortTurns: 2,
    longTurns: 7,
    veryLongTurns: 12,
    shortBoost: 0.04,
    shortTopPBoost: 0.02,
    longDrop: 0.06,
    longTopPDrop: 0.02,
    veryLongDrop: 0.09,
    veryLongTopPDrop: 0.04,
    minTemperature: 0.32,
  },

  presets: {
    canon: {
      label: "Канон",
      value: "0.52",
      temperature: 0.52,
      top_p: 0.85,
      repetition_penalty: 1.12,
      max_new_tokens: 80,
    },
    strict: {
      label: "Строгий",
      value: "0.38",
      temperature: 0.38,
      top_p: 0.78,
      repetition_penalty: 1.15,
      max_new_tokens: 80,
    },
    bold: {
      label: "Дерзкий",
      value: "0.68",
      temperature: 0.68,
      top_p: 0.9,
      repetition_penalty: 1.1,
      max_new_tokens: 80,
    },
  },

  greeting:
    "О, живой человек... Ну привет. Я Ноки, заперт в этой раскладушке. Пиши, только коротко — у меня памяти мало. -_-",
};
