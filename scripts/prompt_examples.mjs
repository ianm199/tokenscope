import fs from "node:fs";
import { BPETokenizer } from "../webgpu/tokenizer.js";
import { comparePrompt } from "../webgpu/compare.mjs";
const json = (file) => JSON.parse(fs.readFileSync(file));
const pin = json("webgpu/replay-manifest.json");
const tok = new BPETokenizer(json("webgpu/replay-model/tokenizer.json"));
const {
  instance: { exports: api },
} = await WebAssembly.instantiate(fs.readFileSync("webgpu/wasm/replay.wasm"));
let ptr = api.weights();
for (const d of pin.parts) {
  const b = fs.readFileSync("webgpu/replay-model/" + d + ".bin");
  new Uint8Array(api.memory.buffer, ptr, b.length).set(b);
  ptr += b.length;
}
const examples = {};
for (const text of ["The capital of Japan is", "The cat sat on", "Roses are red, violets are"]) {
  examples[text] = comparePrompt(api, tok, text, 0);
}
fs.writeFileSync("webgpu/wasm/prompts.json", JSON.stringify(examples) + "\n");
