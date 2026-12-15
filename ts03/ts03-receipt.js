"use strict";

const hex32 = /^[0-9a-f]{64}$/;
const demoKey = "799f0bc95372b638703ee857b3f836b1d5c71359ff6bd620396b8032a747670d";
const demoPrompt = [504, 3575, 282, 4649, 314];

function hexToBytes(hex) {
  return Uint8Array.from(hex.match(/../g), value => parseInt(value, 16));
}

function validIds(ids) {
  return Array.isArray(ids) && ids.length > 0 &&
    ids.every(x => Number.isSafeInteger(x) && x >= 0 && x < 49152);
}

function same(a, b) {
  return Array.isArray(a) && Array.isArray(b) &&
    a.length === b.length && a.every((x, i) => x === b[i]);
}

async function promptHash(ids) {
  const view = new DataView(new ArrayBuffer(ids.length * 4));
  ids.forEach((id, i) => view.setInt32(4 * i, id, true));
  const hash = await crypto.subtle.digest("SHA-256", view);
  return Array.from(new Uint8Array(hash), x => x.toString(16).padStart(2, "0")).join("");
}

function receiptPayload(r, live) {
  const bytes = new Uint8Array(112 + r.gen_tokens.length * 4 + (live ? 32 : 0));
  const view = new DataView(bytes.buffer);
  let off = 0;
  function append(data) {
    bytes.set(data, off);
    off += data.length;
  }
  append(new TextEncoder().encode(live ? "TS03R\x00\x00\x02" : "TS03R\x00\x00\x01"));
  if (live) append(hexToBytes(r.nonce));
  append(hexToBytes(r.model_weight_digest));
  append(hexToBytes(r.prompt_sha256));
  for (const n of [r.prompt_len, r.gen_tokens.length, ...r.gen_tokens]) {
    view.setUint32(off, n, true);
    off += 4;
  }
  for (const n of [r.sampling_seed, ...r.eval_fp_str, r.timestamp_ms]) {
    view.setBigUint64(off, BigInt(n), true);
    off += 8;
  }
  return bytes;
}

async function adjudicate(r, proof, digest, key, request) {
  const reject = reason => ({status: "REJECTED", reason});
  const unknown = reason => ({status: "INCONCLUSIVE", reason});
  const live = request !== undefined;
  if (!globalThis.crypto?.subtle) return unknown("WebCrypto is unavailable");
  if (!r || r.spec_version !== (live ? "TS03R2" : "TS03R")) return reject("Receipt version mismatch");
  if (typeof key !== "string" || !hex32.test(key) || key !== r.provider_pubkey_hex)
    return reject("Provider key mismatch");
  if (typeof digest !== "string" || !hex32.test(digest) || digest !== r.model_weight_digest)
    return reject("Model mismatch");
  const prompt = live ? request?.prompt_tokens : demoPrompt;
  if (!validIds(prompt) || !validIds(r.gen_tokens) || prompt.length !== r.prompt_len ||
      r.prompt_sha256 !== await promptHash(prompt)) return reject("Invalid prompt or token IDs");
  if (live) {
    if (Object.keys(request).sort().join() !== "max_tokens,nonce,prompt_tokens" ||
        typeof request.nonce !== "string" || !hex32.test(request.nonce) || request.nonce !== r.nonce ||
        request.max_tokens !== r.gen_tokens.length || r.sampling_seed !== 0 || "eval_fp" in r ||
        prompt.length + request.max_tokens < 3 || prompt.length + request.max_tokens > 65)
      return reject("Request or greedy decoding contract mismatch");
  } else if ("nonce" in r) return reject("Unexpected nonce");
  if (![r.timestamp_ms, r.sampling_seed].every(n => Number.isSafeInteger(n) && n >= 0) ||
      typeof r.signature_hex !== "string" || !/^[0-9a-f]{128}$/.test(r.signature_hex))
    return reject("Invalid signature encoding, timestamp or seed");
  if (!Array.isArray(r.eval_fp_str) || r.eval_fp_str.length !== 2 ||
      !r.eval_fp_str.every(n => typeof n === "string" && /^(0|[1-9][0-9]{0,18})$/.test(n) &&
        BigInt(n) < (1n << 61n) - 1n)) return reject("Invalid field elements");
  // Legacy JSON numbers can lose low bits. Only the exact decimal strings enter the payload.
  if (!live && !same(r.eval_fp, r.eval_fp_str.map(Number))) return reject("Fingerprint mismatch");
  try {
    const pub = await crypto.subtle.importKey("raw", hexToBytes(key), "Ed25519", false, ["verify"]);
    const ok = await crypto.subtle.verify("Ed25519", pub, hexToBytes(r.signature_hex), receiptPayload(r, live));
    if (!ok) return reject("Invalid provider signature");
  } catch {
    return unknown("WebCrypto could not verify Ed25519");
  }
  if (!proof?.accepted || proof.spec_version !== "TS03" || !proof.weight_openings_verified ||
      proof.model_weight_digest !== digest || proof.prompt_len !== prompt.length ||
      !same(prompt, proof.seq_tokens?.slice(0, proof.prompt_len)))
    return unknown("No verified TS03 proof for this model and prompt");
  if (proof.gen_tokens.length !== r.gen_tokens.length) return unknown("Completion lengths differ");
  if (!same(proof.gen_tokens, r.gen_tokens)) {
    if (r.sampling_seed !== 0) return unknown("Sampled outputs cannot be compared with greedy choices");
    return {status: "CONTRADICTION", reason: "Signed greedy tokens differ from the verified tokens"};
  }
  if (!same(proof.eval_fp_str, r.eval_fp_str))
    return {status: "CONTRADICTION", reason: "Signed scores contradict the verified fingerprint"};
  return {status: "RECEIPT CONSISTENT", reason: "Signature, model, prompt, output IDs and fingerprint agree"};
}
