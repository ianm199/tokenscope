/**
 * Zero-dependency GPT-2 / SmolLM2 byte-level BPE tokenizer from HuggingFace tokenizer.json.
 */
function buildByteTables() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const byteToChar = new Array(256);
  const charToByte = new Map();
  for (let i = 0; i < 256; i++) {
    const ch = String.fromCharCode(cs[i]);
    byteToChar[bs[i]] = ch;
    charToByte.set(ch, bs[i]);
  }
  return { byteToChar, charToByte };
}

const { byteToChar, charToByte } = buildByteTables();
const utf8Enc = new TextEncoder();
const utf8Dec = new TextDecoder("utf-8", { fatal: false });

export class BPETokenizer {
  constructor(tokJson) {
    this.vocab = tokJson.model.vocab;
    this.idToToken = new Array(Object.keys(this.vocab).length);
    for (const [tok, id] of Object.entries(this.vocab)) {
      this.idToToken[id] = tok;
    }
    this.specialToId = new Map();
    for (const st of tokJson.added_tokens || []) {
      this.specialToId.set(st.content, st.id);
      this.idToToken[st.id] = st.content;
    }
    this.merges = new Map();
    const mergesList = tokJson.model.merges || [];
    for (let i = 0; i < mergesList.length; i++) {
      const m = mergesList[i];
      const key = Array.isArray(m) ? `${m[0]} ${m[1]}` : m;
      this.merges.set(key, i);
    }
    this.bosId = this.specialToId.get("<|im_start|>") ?? 1;
    this.eosId = this.specialToId.get("<|im_end|>") ?? 2;
  }

  bpe(word) {
    if (word.length <= 1) return [word];
    let syms = Array.from(word);
    while (syms.length > 1) {
      let bestRank = Infinity;
      let bestIdx = -1;
      for (let i = 0; i < syms.length - 1; i++) {
        const rank = this.merges.get(`${syms[i]} ${syms[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestIdx = i;
        }
      }
      if (bestIdx === -1) break;
      const merged = syms[bestIdx] + syms[bestIdx + 1];
      const next = [];
      let i = 0;
      while (i < syms.length) {
        if (i < syms.length - 1 && syms[i] === syms[bestIdx] && syms[i + 1] === syms[bestIdx + 1]) {
          next.push(merged);
          i += 2;
        } else {
          next.push(syms[i]);
          i += 1;
        }
      }
      syms = next;
    }
    return syms;
  }

  encodePlain(text) {
    // GPT-2 / Llama-3 style pre-tokenization splitting punctuation, contractions, spaces+words, digits
    const re = /'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+/g;
    const pieces = text.match(re) || [];
    const ids = [];
    for (const p of pieces) {
      const bytes = utf8Enc.encode(p);
      let bstr = "";
      for (let i = 0; i < bytes.length; i++) bstr += byteToChar[bytes[i]];
      for (const tok of this.bpe(bstr)) {
        const id = this.vocab[tok];
        if (id !== undefined) ids.push(id);
      }
    }
    return ids;
  }

  encodeChat(userPrompt, systemPrompt = "You are a concise, helpful assistant.") {
    const ids = [];
    ids.push(this.bosId, ...this.encodePlain(`system\n${systemPrompt}`), this.eosId, ...this.encodePlain("\n"));
    ids.push(this.bosId, ...this.encodePlain(`user\n${userPrompt}`), this.eosId, ...this.encodePlain("\n"));
    ids.push(this.bosId, ...this.encodePlain("assistant\n"));
    return ids;
  }

  decode(ids) {
    const bytes = [];
    for (const id of ids) {
      const tok = this.idToToken[id];
      if (!tok) continue;
      if (this.specialToId.has(tok)) continue;
      for (let i = 0; i < tok.length; i++) {
        const b = charToByte.get(tok[i]);
        if (b !== undefined) bytes.push(b);
      }
    }
    return utf8Dec.decode(new Uint8Array(bytes));
  }
}
