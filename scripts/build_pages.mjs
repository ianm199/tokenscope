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
const CHUNK_BYTES = 34 * 1024 * 1024; // 34 MiB chunks -> 4 files for 130 MiB model_q8.bin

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

// 1. Landing page + OG card + 46s L4 demo video
for (const fn of ["index.html", "og-card.png", "demo-l4.mp4"]) {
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

// 4. Live Browser WebGPU Demo
for (const fn of ["index.html", "engine.js", "shaders.js", "tokenizer.js"]) {
  copyFile(path.join(ROOT, "webgpu", fn), path.join(OUT, "demo", fn));
}

// 5. Spec + Golden Vectors
copyFile(path.join(ROOT, "docs/SPEC.md"), path.join(OUT, "spec/SPEC.md"));
copyFile(path.join(ROOT, "vectors/golden_v1.json"), path.join(OUT, "spec/golden_v1.json"));
copyFile(path.join(ROOT, "vectors/result.json"), path.join(OUT, "spec/result.json"));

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
