import { BPETokenizer } from "./tokenizer.js";
import { comparePrompt } from "./compare.mjs";

let model;
const cacheName = "tokenscope-replay-v1";

async function verified(bytes, digest) {
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(hash, (b) => b.toString(16).padStart(2, "0")).join("") === digest;
}

// A slow connection can take minutes. Only time out when bytes stop arriving.
async function download(url, dst, onBytes) {
  const controller = new AbortController();
  let timeout;
  const watch = () => {
    clearTimeout(timeout);
    timeout = setTimeout(() => controller.abort(), 30000);
  };
  try {
    watch();
    const r = await fetch(url, { signal: controller.signal });
    if (!r.ok || !r.body) throw Error("Model file unavailable. Retry the download.");
    const reader = r.body.getReader();
    let offset = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (offset + value.length > dst.length) {
        controller.abort();
        throw Error("Model file is larger than expected.");
      }
      dst.set(value, offset);
      offset += value.length;
      onBytes(offset);
      watch();
    }
    return dst.subarray(0, offset);
  } catch (error) {
    if (error.name === "AbortError")
      throw Error("No data arrived for 30 seconds. Retry to continue from saved files.");
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}

async function read(cache, url, digest, dst, onBytes) {
  if (cache) {
    try {
      const saved = await cache.match(url);
      if (saved) {
        const bytes = new Uint8Array(await saved.arrayBuffer());
        if (bytes.length <= dst.length && (await verified(bytes, digest))) {
          dst.set(bytes);
          onBytes(bytes.length, true);
          return dst.subarray(0, bytes.length);
        }
        await cache.delete(url);
      }
    } catch {
      // Private browsing and storage pressure can make the cache unavailable.
    }
  }
  const bytes = await download(url, dst, onBytes);
  if (!(await verified(bytes, digest)))
    throw Error("A model file failed its integrity check. Retry the download.");
  if (cache) {
    try {
      await cache.put(url, new Response(bytes));
    } catch {
      // The current run can finish even if there is no room for the next visit.
    }
  }
  return bytes;
}

async function load(pin) {
  let cache;
  try {
    cache = await caches.open(cacheName);
  } catch {
    // The model can also run entirely in memory.
  }
  const started = performance.now();
  let pending;
  const counts = new Array(pin.parts.length + 1).fill(0);
  let cached = 0;
  const total = pin.size + pin.tokenizerSize;
  function paint() {
    pending = null;
    const loaded = counts.reduce((a, b) => a + b, 0);
    postMessage({ progress: { loaded, total, cached, elapsed: (performance.now() - started) / 1000 } });
  }
  const update =
    (i) =>
    (bytes, saved = false) => {
      counts[i] = bytes;
      if (saved) cached += bytes;
      pending ??= setTimeout(paint, 120);
    };
  const json = await read(
    cache,
    "./model/tokenizer.json",
    pin.tokenizer,
    new Uint8Array(pin.tokenizerSize),
    update(0),
  );
  const tokenizer = new BPETokenizer(JSON.parse(new TextDecoder().decode(json)));
  const wasm = await fetch("./wasm/replay.wasm");
  const {
    instance: { exports: api },
  } = await WebAssembly.instantiate(await wasm.arrayBuffer());
  if (api.weight_size() !== pin.size || Math.ceil(pin.size / pin.partSize) !== pin.parts.length)
    throw Error("Model layout mismatch");
  const dst = new Uint8Array(api.memory.buffer, api.weights(), pin.size);
  // Two requests overlap network latency and digest checks without buffering the whole model twice.
  async function lane(first) {
    for (let i = first; i < pin.parts.length; i += 2) {
      const digest = pin.parts[i];
      const slice = dst.subarray(i * pin.partSize, (i + 1) * pin.partSize);
      const data = await read(cache, "./model/" + digest + ".bin", digest, slice, update(i + 1));
      if (data.length !== slice.length) throw Error("Incomplete model download");
    }
  }
  try {
    await Promise.all([lane(0), lane(1)]);
  } finally {
    clearTimeout(pending);
  }
  paint();
  return { api, tokenizer };
}

self.onmessage = async ({ data: { pin, text, bit } }) => {
  try {
    model ??= await load(pin);
    postMessage({ ready: true });
    postMessage({ result: comparePrompt(model.api, model.tokenizer, text, bit) });
  } catch (error) {
    postMessage({ error: error.message });
  }
};
