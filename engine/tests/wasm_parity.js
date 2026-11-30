const fs = require('fs');
const path = require('path');

const wasmJs = process.env.NOKI_JS || path.join(__dirname, 'noki_node.js');
const wasmBin = wasmJs.replace(/\.js$/, '.wasm');
const factory = require(wasmJs);

(async () => {
  const Module = await factory({
    print: () => {},
    printErr: (msg) => console.error(msg),
    wasmBinary: fs.readFileSync(wasmBin),
  });

  const root = process.env.NOKI_ROOT || process.cwd();
  const model = fs.readFileSync(path.join(root, 'export/out/noki-53m-v3_1.bin'));
  const tokJson = fs.readFileSync(path.join(root, 'tokenizer/out/bpe.model.json'), 'utf8');
  const modelPtr = Module._malloc(model.length);
  Module.HEAPU8.set(model, modelPtr);

  const rc = Module.ccall('noki_init', 'number', ['number', 'number', 'string'],
    [modelPtr, model.length, tokJson]);
  if (rc !== 0) {
    console.error('init failed', rc, Module.ccall('noki_last_error', 'string', [], []));
    process.exit(1);
  }

  const prompt = process.argv[2] || 'привет';
  const maxNew = parseInt(process.argv[3] || '24', 10);
  const temp = parseFloat(process.argv[4] || '0');
  const rep = parseFloat(process.argv[5] || '1.12');
  const topP = parseFloat(process.argv[6] || '0.85');

  Module.ccall('noki_set_max_new', null, ['number'], [maxNew]);
  Module.ccall('noki_set_seed', null, ['bigint'], [12345n]);

  const push = Module.ccall('noki_push_user', 'number', ['string'], [prompt]);
  if (push !== 0) {
    console.error('push failed', Module.ccall('noki_last_error', 'string', [], []));
    process.exit(2);
  }

  let text = '';
  const ids = [];
  const t0 = performance.now();
  let sentinel = '';
  for (let i = 0; i < maxNew + 4; i++) {
    const chunk = Module.ccall('noki_next_token', 'string',
      ['number', 'number', 'number'], [temp, topP, rep]);
    if (chunk === '<|eos|>' || chunk === '<|bot|>' || chunk === '<|error|>') {
      sentinel = chunk;
      break;
    }
    if (chunk) text += chunk;
    if (!chunk && i > 0 && Module.ccall('noki_tokens_generated', 'number', [], []) === 0) {
      break;
    }
    ids.push(Module.ccall('noki_last_token', 'number', [], []));
  }
  const ms = performance.now() - t0;

  console.log(JSON.stringify({
    info: JSON.parse(Module.ccall('noki_info_json', 'string', [], [])),
    prompt, temp, rep, top_p: topP,
    ids, text, sentinel,
    ctx: Module.ccall('noki_get_ctx_used', 'number', [], []),
    generated: Module.ccall('noki_tokens_generated', 'number', [], []),
    ms: Math.round(ms),
    tok_s: +(Module.ccall('noki_tokens_generated', 'number', [], []) / (ms / 1000)).toFixed(2),
  }, null, 2));

  Module.ccall('noki_free', null, [], []);
  Module._free(modelPtr);
})().catch((e) => {
  console.error(e);
  process.exit(3);
});
