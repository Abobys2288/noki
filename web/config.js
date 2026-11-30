/*
 * Настройки сайта. Все пути относительные — GitHub Pages работает и на
 * https://user.github.io/repo/, и в корне домена.
 */
window.NOKI_CONFIG = {
  botName: "Ноки",
  versionLabel: "v3.1 · 53M",

  model: {
    url: "./wasm/noki-53m-v3_1.bin",
    tokenizerUrl: "./wasm/bpe.model.json",
    manifestUrl: "./wasm/noki-53m-v3_1.manifest.json",
    version: "v3_1-2026-11",
    sizeBytes: 18562176,
    sha256: "441cd57114a39d056393899e8b4deff9a7eadab524296d300f2d77586f20d7e0",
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
    shellCache: "noki-shell-v4",
    assetCache: "noki-assets-v4",
  },

  donation: {
    url: "https://t.me/tribute/app?startapp=ep_7qzGBGIMxtCFRnD6jYDtSRvtFzXZvuVPSK8VRTmTBqZYpDqKTI",
    label: "Закинуть мне монетки",
    caption: "Кофе для автора и чулки для Ноки — на GPU и токены для обучения v4",
  },

  /*
   * Куда тихо отправлять каждый 👍/👎.
   * Пустая строка = оценки остаются только в браузере.
   *
   * POST JSON:
   * {
   *   source: "noki-web",
   *   kind: "like" | "dislike",
   *   model: "v3_1-2026-11",
   *   createdAt: "2026-...",
   *   record: { ...SFT-диалог... } | { ...DPO-заготовка... }
   * }
   */
  webhookUrl: "",

  defaultPreset: "canon",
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
