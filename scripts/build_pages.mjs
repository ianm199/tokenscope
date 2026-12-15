#!/usr/bin/env node
/**
 * Builds the self-contained static GitHub Pages bundle in _site/:
 *   /           -> site/index.html (TokenScope landing page)
 *   /paper/     -> Formal HTML paper + LaTeX (.tex) + BibTeX (.bib)
 *   /auditor/   -> 28-Layer Auditor UI + archived L4 session JSON (zero GPU needed)
 *   /demo/      -> Live Browser WebGPU SmolLM2-135M demo + 4x~33MB chunked INT8 weights
 *
 * Weight chunking keeps every file under 35 MB (below GitHub's 50 MB warning and 100 MB hard limit)
 * while loading from the same GitHub Pages origin with zero CORS dependencies.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const OUT = path.join(ROOT, "_site");
const CHUNK_BYTES = 34 * 1024 * 1024; // 34 MiB chunks -> 4 files for 129.2 MiB model_q8.bin

function ensureDir(p) {
  fs.mkdirSync(p, { recursive: true });
}

function copyFile(src, dst) {
  ensureDir(path.dirname(dst));
  fs.copyFileSync(src, dst);
}

fs.rmSync(OUT, { recursive: true, force: true });
ensureDir(OUT);
fs.writeFileSync(path.join(OUT, ".nojekyll"), "");

// 1. Landing page + OG card
for (const fn of ["index.html", "og-card.png"]) {
  const src = path.join(ROOT, "site", fn);
  if (fs.existsSync(src)) copyFile(src, path.join(OUT, fn));
}

// 2. Formal Paper (HTML + LaTeX + BibTeX + optional PDF if present)
for (const fn of ["index.html", "tokenscope.tex", "references.bib", "tokenscope.pdf"]) {
  const src = path.join(ROOT, "paper", fn);
  if (fs.existsSync(src)) copyFile(src, path.join(OUT, "paper", fn));
}

// 3. Static 28-Layer Auditor UI
for (const fn of ["index.html", "sample_l4_session.json"]) {
  copyFile(path.join(ROOT, "auditor-ui", fn), path.join(OUT, "auditor", fn));
}

// The online verifier and the portable copy consume the same proof and receipts.
const verifier = path.join(OUT, "ts03");
const source = path.join(ROOT, "webgpu");
for (const [input, output] of [["ts03.html", "index.html"], ["ts03-receipt.js", "ts03-receipt.js"]]) {
  copyFile(path.join(source, input), path.join(verifier, output));
}
const embedded = {};
for (const name of [
  "tokenscope_core.wasm",
  "honest_smollm2_30l.ts03b",
  "smollm2_30l_receipts_and_attacks.json",
  "smollm2_ts03r2_t4.json",
  "one-bit.json",
  "prompts.json",
]) {
  const src = path.join(source, "wasm", name);
  copyFile(src, path.join(verifier, "wasm", name));
  embedded["./wasm/" + name] = fs.readFileSync(src).toString("base64");
}
const meta = "honest_smollm2_30l_meta.json";
copyFile(path.join(source, "wasm", meta), path.join(verifier, "wasm", meta));
const receipts = fs.readFileSync(path.join(verifier, "ts03-receipt.js"), "utf8");
const standalone = fs.readFileSync(path.join(verifier, "index.html"), "utf8")
  .replace('<script src="./ts03-receipt.js"></script>', () =>
    `<script type="application/json" id="assets">${JSON.stringify(embedded)}</script><script>${receipts}</script>`)
  .replaceAll('href="../', 'href="https://ianm199.github.io/tokenscope/');
fs.writeFileSync(path.join(verifier, "tokenscope.html"), standalone);

// Only custom prompts need the full integer checkpoint.
const replayDir = path.join(source, "replay-model");
if (fs.existsSync(replayDir)) {
  const manifest = path.join(source, "replay-manifest.json");
  const { parts } = JSON.parse(fs.readFileSync(manifest, "utf8"));
  for (const name of ["tokenizer.json", ...parts.map(id => id + ".bin")]) {
    copyFile(path.join(replayDir, name), path.join(verifier, "model", name));
  }
  for (const name of ["replay-worker.js", "compare.mjs", "tokenizer.js", "wasm/replay.wasm"]) {
    copyFile(path.join(source, name), path.join(verifier, name));
  }
  copyFile(manifest, path.join(verifier, "model", "manifest.json"));
}

// 4b. Live Browser WebGPU Demo + Real Rust/WASM TS02/TS03 Verifier
for (const fn of ["index.html", "engine.js", "shaders.js", "tokenizer.js"]) {
  copyFile(path.join(ROOT, "webgpu", fn), path.join(OUT, "demo", fn));
}
for (const fn of ["tokenscope_core.wasm", "honest_2layer_ts02.ts02b", "honest_2layer_ts03.ts03b"]) {
  const src = path.join(ROOT, "webgpu", "wasm", fn);
  if (fs.existsSync(src)) copyFile(src, path.join(OUT, "demo", "wasm", fn));
}

// 5. Spec + Golden Vectors + Benchmark Artifacts
copyFile(path.join(ROOT, "docs/SPEC.md"), path.join(OUT, "spec/SPEC.md"));
copyFile(path.join(ROOT, "docs/VLLM_INTEGRATION_SPEC.md"), path.join(OUT, "spec/VLLM_INTEGRATION_SPEC.md"));
for (const fn of [
  "golden_v1.json",
  "benchmarks_l4.json",
  "wave1_l4_results.json",
  "wave1_7b_quality.json",
  "cross_gpu_parity.json",
  "wave2_vllm_l4.json",
  "v02_redteam_and_parity_l4.json",
  "ts02_reference_meta.json",
]) {
  const src = path.join(ROOT, "vectors", fn);
  if (fs.existsSync(src)) copyFile(src, path.join(OUT, "spec", fn));
}

// 6. Chunk SmolLM2-135M INT8 weights into <=34 MiB parts for GitHub Pages
const modelSrc = path.join(ROOT, "webgpu/model");
const modelDst = path.join(OUT, "demo/model");
if (fs.existsSync(path.join(modelSrc, "model_q8.bin"))) {
  ensureDir(modelDst);
  copyFile(path.join(modelSrc, "tokenizer.json"), path.join(modelDst, "tokenizer.json"));
  copyFile(path.join(modelSrc, "config.json"), path.join(modelDst, "config.json"));

  const manifest = JSON.parse(fs.readFileSync(path.join(modelSrc, "manifest.json"), "utf8"));
  const binBuf = fs.readFileSync(path.join(modelSrc, "model_q8.bin"));
  const parts = [];
  let idx = 0;
  for (let off = 0; off < binBuf.byteLength; off += CHUNK_BYTES) {
    const end = Math.min(off + CHUNK_BYTES, binBuf.byteLength);
    const fname = `model_q8.bin.part${idx}`;
    fs.writeFileSync(path.join(modelDst, fname), binBuf.subarray(off, end));
    parts.push({ file: fname, offset: off, bytes: end - off });
    idx++;
  }
  manifest.weight_total_bytes = binBuf.byteLength;
  manifest.weight_parts = parts;
  fs.writeFileSync(path.join(modelDst, "manifest.json"), JSON.stringify(manifest));
  console.log(`Built _site/ with ${parts.length} weight chunks (${(binBuf.byteLength / 1048576).toFixed(1)} MiB total).`);
} else {
  console.log("WARNING: webgpu/model/model_q8.bin not found; built _site/ without bundled weights (use ?modelBase=).");
}
