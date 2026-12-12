#!/usr/bin/env node
/**
 * Downloads HuggingFaceTB/SmolLM2-135M-Instruct (config.json, tokenizer.json, model.safetensors)
 * and packs all 210 linear weights + embeddings into a clean 4-byte-aligned INT8 binary
 * (model_q8.bin + manifest.json) for zero-dependency WebGPU exact-INT8 inference & verification.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const MODEL_DIR = path.join(__dirname, "model");
const BASE_URL = "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main";

fs.mkdirSync(MODEL_DIR, { recursive: true });

async function downloadFile(url, dest) {
  if (fs.existsSync(dest) && fs.statSync(dest).size > 1024) {
    console.log(`[skip] ${path.basename(dest)} already exists (${(fs.statSync(dest).size / 1e6).toFixed(1)} MB)`);
    return;
  }
  console.log(`[fetch] ${url} -> ${dest}`);
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
  const buf = Buffer.from(await res.arrayBuffer());
  fs.writeFileSync(dest, buf);
  console.log(`[done] ${path.basename(dest)} (${(buf.length / 1e6).toFixed(1)} MB)`);
}

function bf16ToF32(u16) {
  const buf = new ArrayBuffer(4);
  const dv = new DataView(buf);
  dv.setUint32(0, (u16 & 0xffff) << 16, true);
  return dv.getFloat32(0, true);
}

// Fast vectorized BF16 Uint16Array -> Float32Array
function bf16SliceToF32(rawBuf, byteStart, byteEnd) {
  const count = (byteEnd - byteStart) >> 1;
  const u32 = new Uint32Array(count);
  const dv = new DataView(rawBuf.buffer, rawBuf.byteOffset + byteStart, byteEnd - byteStart);
  for (let i = 0; i < count; i++) {
    u32[i] = dv.getUint16(i << 1, true) << 16;
  }
  return new Float32Array(u32.buffer);
}

async function main() {
  await downloadFile(`${BASE_URL}/config.json`, path.join(MODEL_DIR, "config.json"));
  await downloadFile(`${BASE_URL}/tokenizer.json`, path.join(MODEL_DIR, "tokenizer.json"));
  const sfPath = path.join(MODEL_DIR, "model.safetensors");
  await downloadFile(`${BASE_URL}/model.safetensors`, sfPath);

  console.log("[pack] Parsing model.safetensors and quantizing linear layers to exact per-row INT8...");
  const sfBuf = fs.readFileSync(sfPath);
  const headerLen = Number(sfBuf.readBigUInt64LE(0));
  const header = JSON.parse(sfBuf.subarray(8, 8 + headerLen).toString("utf8"));
  const dataBase = 8 + headerLen;

  const chunks = [];
  let curOffset = 0;
  const tensors = {};

  function appendAligned(typedArray) {
    const u8 = new Uint8Array(typedArray.buffer, typedArray.byteOffset, typedArray.byteLength);
    const pad = (4 - (curOffset % 4)) % 4;
    if (pad > 0) {
      chunks.push(Buffer.alloc(pad));
      curOffset += pad;
    }
    const off = curOffset;
    chunks.push(Buffer.from(u8.buffer, u8.byteOffset, u8.byteLength));
    curOffset += u8.byteLength;
    return { offset: off, byteLength: u8.byteLength };
  }

  for (const [name, info] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    const [b0, b1] = info.data_offsets;
    const shape = info.shape;
    let f32;
    if (info.dtype === "BF16") {
      f32 = bf16SliceToF32(sfBuf, dataBase + b0, dataBase + b1);
    } else if (info.dtype === "F32") {
      f32 = new Float32Array(sfBuf.buffer, sfBuf.byteOffset + dataBase + b0, (b1 - b0) >> 2);
    } else {
      throw new Error(`Unsupported dtype ${info.dtype} on ${name}`);
    }

    // Keep 1D RMSNorm weights in F32; quantize 2D linear weights and embed_tokens to per-row symmetric INT8!
    if (shape.length === 1) {
      const loc = appendAligned(f32);
      tensors[name] = { dtype: "f32", shape, ...loc };
    } else if (shape.length === 2) {
      const [rows, cols] = shape;
      const q8 = new Int8Array(rows * cols);
      const scales = new Float32Array(rows);
      for (let r = 0; r < rows; r++) {
        const rowOff = r * cols;
        let maxAbs = 0;
        for (let c = 0; c < cols; c++) {
          const a = Math.abs(f32[rowOff + c]);
          if (a > maxAbs) maxAbs = a;
        }
        const sc = maxAbs > 1e-8 ? maxAbs / 127.0 : 1.0 / 127.0;
        scales[r] = sc;
        const inv = 1.0 / sc;
        for (let c = 0; c < cols; c++) {
          let v = Math.round(f32[rowOff + c] * inv);
          if (v > 127) v = 127;
          else if (v < -127) v = -127;
          q8[rowOff + c] = v;
        }
      }
      const locQ = appendAligned(q8);
      const locS = appendAligned(scales);
      tensors[name] = {
        dtype: "i8_row",
        shape,
        q_offset: locQ.offset,
        q_bytes: locQ.byteLength,
        s_offset: locS.offset,
        s_bytes: locS.byteLength,
      };
    } else {
      throw new Error(`Unexpected rank ${shape.length} on ${name}`);
    }
  }

  const outBin = path.join(MODEL_DIR, "model_q8.bin");
  fs.writeFileSync(outBin, Buffer.concat(chunks));
  const manifest = {
    model_id: "HuggingFaceTB/SmolLM2-135M-Instruct",
    config: JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "config.json"), "utf8")),
    total_bytes: curOffset,
    tensors,
  };
  fs.writeFileSync(path.join(MODEL_DIR, "manifest.json"), JSON.stringify(manifest, null, 2));
  // Delete the raw 269 MB safetensors after packing to keep disk tidy
  fs.unlinkSync(sfPath);
  console.log(`[ok] Wrote ${outBin} (${(curOffset / 1e6).toFixed(2)} MB) + manifest.json (${Object.keys(tensors).length} tensors).`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
