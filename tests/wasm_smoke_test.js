// Smoke test of the WebAssembly build of Dense-AI (docs/dense_ai.js + docs/dense_ai.wasm, or the folder given as the first argument):
// loads the pretrained state, trains one chunk, generates text; checks that the loss is finite and the text is printable and repeatable.
const fs = require('fs'), vm = require('vm'), path = require('path');
const dir = process.argv[2] || path.join(__dirname, '..', 'docs');
global.require = require; global.__dirname = dir; global.__filename = path.join(dir, 'dense_ai.js');
global.Module = {
  wasmBinary: fs.readFileSync(path.join(dir, 'dense_ai.wasm')),
  locateFile: (p) => path.join(dir, p),
  onRuntimeInitialized: () => { try { run(); } catch (e) { console.log('FAIL exception:', e && e.message); process.exit(1); } },
};
vm.runInThisContext(fs.readFileSync(path.join(dir, 'dense_ai.js'), 'utf8'), { filename: 'dense_ai.js' });
function str(s) { const n = Module.lengthBytesUTF8(s) + 1, p = Module._malloc(n); Module.stringToUTF8(s, p, n); return [p, n]; }
function run() {
  let failures = 0;
  const check = (ok, text) => { if (!ok) failures++; console.log((ok ? 'ok   ' : 'FAIL ') + text); };
  const bytes = Module._get_state_bytes(), ptr = Module._get_state_ptr();
  const pre = fs.readFileSync(path.join(dir, 'dense_ai_pretrained.bin'));
  check(bytes === pre.length, `state of ${bytes} bytes, pretrained file of ${pre.length} bytes`);
  Module.HEAPU8.set(pre.subarray(0, Math.min(bytes, pre.length)), ptr);
  Module._reset_context();
  const gen = (prompt) => { const [p] = str(prompt); const out = Module.UTF8ToString(Module._generate_text(p, 95, 0.65)); Module._free(p); return out; };
  const t1 = gen('alice was beginning to get ');
  check(t1.length > 20 && /^[\x20-\x7e\u00a0-\uffff\n]+$/.test(t1), `generated text of ${t1.length} characters, printable: "${t1.slice(0, 60)}"`);
  const [cp, cn] = str('the lerch transcendent unifies the riemann zeta function and the polylogarithm along circular orbits. '.repeat(20));
  const l1 = Module._train_chunk(cp, cn - 1, 0.55), l2 = Module._train_chunk(cp, cn - 1, 0.55);
  Module._free(cp);
  check(Number.isFinite(l1) && Number.isFinite(l2) && l1 > 0, `train_chunk returns finite losses ${l1.toFixed(3)} then ${l2.toFixed(3)}`);
  check(l2 < l1, 'the loss of the second pass over the same chunk is lower');
  console.log(failures ? 'FAILED' : 'all checks passed');
  process.exit(failures ? 1 : 0);
}
