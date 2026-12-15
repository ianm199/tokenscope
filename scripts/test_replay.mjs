import fs from "node:fs";
import { createHash } from "node:crypto";
import assert from "node:assert/strict";

const read = (file) => fs.readFileSync(file);
const json = (file) => JSON.parse(read(file));
const manifest = json("webgpu/replay-manifest.json");
const {
  instance: { exports: api },
} = await WebAssembly.instantiate(read("webgpu/wasm/replay.wasm"));
assert.equal(api.weight_size(), manifest.size);
let ptr = api.weights();
for (const part of manifest.parts) {
  const data = read("webgpu/replay-model/" + part + ".bin");
  assert.equal(createHash("sha256").update(data).digest("hex"), part);
  new Uint8Array(api.memory.buffer, ptr, data.length).set(data);
  ptr += data.length;
}
assert.equal(ptr - api.weights(), manifest.size);
const scores = new Int32Array(api.memory.buffer, api.scores(), 49152);
const hidden = new Int32Array(api.memory.buffer, api.hidden(), 30 * 576);
let count = 0;
for (const { prompt, gen, sha256 } of json("vectors/smollm2_parity.json")) {
  const ids = prompt.slice();
  const hash = createHash("sha256");
  for (let pos = 0; pos < prompt.length + gen.length - 1; pos++) {
    const next = api.forward(ids[pos], pos, -1);
    hash.update(scores);
    count += scores.length;
    if (pos >= prompt.length - 1) ids.push(next);
  }
  assert.deepEqual(ids.slice(prompt.length), gen);
  assert.equal(hash.digest("hex"), sha256);
}
console.log("Reference scores matched across", count, "entries");
const cases = json("webgpu/wasm/one-bit.json");
const baseline = [];
for (let bit = -1; bit < 8; bit++) {
  const c = cases[bit < 0 ? "original" : "bit" + bit];
  const ids = [504, 3575, 282, 4649, 314];
  const layers = Array(30).fill(0);
  for (let pos = 0; pos < 16; pos++) {
    const next = api.forward(ids[pos], pos, bit);
    if (pos >= 4) ids.push(next);
    if (bit < 0) baseline.push([scores.slice(), hidden.slice()]);
    if (pos < c.score_changes.length) {
      const [ref, state] = baseline[pos];
      assert.equal(
        scores.reduce((n, x, i) => n + (x !== ref[i]), 0),
        c.score_changes[pos],
      );
      hidden.forEach((x, i) => {
        if (x !== state[i]) layers[Math.floor(i / 576)]++;
      });
    }
    if (pos >= 4) {
      const top = Array.from(scores.keys())
        .sort((a, b) => scores[b] - scores[a])
        .slice(0, 3);
      assert.deepEqual(
        top.map((i) => [i, scores[i]]),
        c.rankings[pos - 4].map(([id, , v]) => [id, v]),
      );
    }
  }
  assert.deepEqual(ids.slice(5), c.receipt.gen_tokens);
  assert.deepEqual(layers, c.layer_changes);
}
console.log("All 9 runs matched the CPU tokens, top scores, layer and score counts");
