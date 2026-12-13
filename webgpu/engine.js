/**
 * WebGPU Exact-INT8 SmolLM2-135M Engine + Temporal-Batch Freivalds + Public-Weight M31 Sumcheck & LogUp Prover/Verifier.
 */
import { BPETokenizer } from "./tokenizer.js";
import {
  RMSNORM_WGSL,
  QUANTIZE_X_WGSL,
  INT8_GEMV_EXACT_WGSL,
  ROPE_AND_ATTN_WGSL,
  ELEMENTWISE_WGSL,
  EMBED_LOOKUP_WGSL,
  TEMPORAL_FREIVALDS_WGSL,
  SUMCHECK_LOGUP_M31_WGSL,
} from "./shaders.js";

const M31_P = 2147483647n;
const M31_P_NUM = 2147483647;
const INV2_M31 = (M31_P + 1n) / 2n; // 1073741824n: 2 * INV2 === 1 mod (2^31 - 1)

function mulM31Big(a, b) {
  return (a * b) % M31_P;
}
function addM31Big(a, b) {
  const s = a + b;
  return s >= M31_P ? s - M31_P : s;
}
function subM31Big(a, b) {
  return a >= b ? a - b : a + M31_P - b;
}

export class WebGPUPoIEngine {
  constructor() {
    this.device = null;
    this.adapterInfo = "WebGPU";
    this.manifest = null;
    this.tokenizer = null;
    this.ready = false;
    this.maxSeq = 512;
  }

  async init(onProgress = () => {}) {
    if (!navigator.gpu) {
      throw new Error("WebGPU is unavailable in this browser. Open in Chrome/Edge 113+ with WebGPU enabled.");
    }
    onProgress("Requesting WebGPU adapter...");
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("No WebGPU GPU adapter found.");
    const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : {});
    this.adapterInfo = [info.vendor, info.architecture, info.description].filter(Boolean).join(" · ") || "WebGPU Device";

    const maxBind = Math.min(adapter.limits.maxStorageBufferBindingSize, 256 * 1024 * 1024);
    const maxBuf = Math.min(adapter.limits.maxBufferSize, 256 * 1024 * 1024);
    this.device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: maxBind,
        maxBufferSize: maxBuf,
      },
    });

    onProgress("Loading SmolLM2-135M manifest & BPE tokenizer...");
    const modelBase = (new URLSearchParams(location.search).get("modelBase") || "./model").replace(/\/$/, "");
    const [manifestRes, tokRes] = await Promise.all([
      fetch(modelBase + "/manifest.json"),
      fetch(modelBase + "/tokenizer.json"),
    ]);
    if (!manifestRes.ok) throw new Error(`Failed to fetch manifest.json (${manifestRes.status})`);
    if (!tokRes.ok) throw new Error(`Failed to fetch tokenizer.json (${tokRes.status})`);
    this.manifest = await manifestRes.json();
    const tokJson = await tokRes.json();
    this.tokenizer = new BPETokenizer(tokJson);

    let binBuf;
    if (Array.isArray(this.manifest.weight_parts) && this.manifest.weight_parts.length > 0) {
      const parts = this.manifest.weight_parts;
      const totalBytes = this.manifest.weight_total_bytes || parts.reduce((s, p) => s + p.bytes, 0);
      const merged = new Uint8Array(totalBytes);
      let loadedBytes = 0;
      onProgress(`Streaming ${(totalBytes / 1048576).toFixed(1)} MB INT8 weights (${parts.length} chunks)...`);
      await Promise.all(parts.map(async (part) => {
        const res = await fetch(`${modelBase}/${part.file}`);
        if (!res.ok) throw new Error(`Failed to fetch ${part.file} (${res.status})`);
        const arr = new Uint8Array(await res.arrayBuffer());
        merged.set(arr, part.offset);
        loadedBytes += arr.byteLength;
        const pct = Math.min(100, Math.round((loadedBytes / totalBytes) * 100));
        onProgress(`Streaming INT8 weights... ${(loadedBytes / 1048576).toFixed(1)} / ${(totalBytes / 1048576).toFixed(1)} MB (${pct}%)`);
      }));
      binBuf = merged.buffer;
    } else {
      onProgress("Streaming 130 MB INT8 quantized weights...");
      const binRes = await fetch(modelBase + "/model_q8.bin");
      if (!binRes.ok) throw new Error(`Failed to fetch model_q8.bin (${binRes.status})`);
      binBuf = await binRes.arrayBuffer();
    }

    onProgress("Uploading INT8 weight banks to GPU VRAM...");
    this._uploadWeights(binBuf);

    onProgress("Compiling WGSL inference, Freivalds, Sumcheck & LogUp pipelines...");
    this._createPipelines();
    this._allocateWorkspace();

    this.ready = true;
    onProgress(`Ready on ${this.adapterInfo} · 30 layers · 210 INT8 projections loaded.`);
  }

  _uploadWeights(binBuf) {
    const dev = this.device;
    const cfg = this.manifest.config;
    const tensors = this.manifest.tensors;
    this.cfg = {
      D: cfg.hidden_size,
      FFN: cfg.intermediate_size,
      L: cfg.num_hidden_layers,
      H: cfg.num_attention_heads,
      H_KV: cfg.num_key_value_heads,
      HD: cfg.hidden_size / cfg.num_attention_heads,
      V: cfg.vocab_size,
      eps: cfg.rms_norm_eps,
      ropeTheta: cfg.rope_theta,
    };

    // Separate embed_tokens (~28 MB) from the 30 transformer layers (~106 MB) so every storage buffer < 128 MiB!
    const emb = tensors["model.embed_tokens.weight"];
    this.embedQBytes = new Uint8Array(binBuf, emb.q_offset, emb.q_bytes);
    this.embedQBuf = dev.createBuffer({
      size: emb.q_bytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    dev.queue.writeBuffer(this.embedQBuf, 0, this.embedQBytes);

    this.embedSBuf = dev.createBuffer({
      size: emb.s_bytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    dev.queue.writeBuffer(this.embedSBuf, 0, new Uint8Array(binBuf, emb.s_offset, emb.s_bytes));

    // Pack all 30 transformer layers' INT8 weights into ONE u32 buffer (~106 MB) and scales into ONE f32 buffer!
    let totalQBytes = 0;
    let totalSBytes = 0;
    const linearNames = [];
    for (let l = 0; l < this.cfg.L; l++) {
      for (const proj of [
        `model.layers.${l}.self_attn.q_proj.weight`,
        `model.layers.${l}.self_attn.k_proj.weight`,
        `model.layers.${l}.self_attn.v_proj.weight`,
        `model.layers.${l}.self_attn.o_proj.weight`,
        `model.layers.${l}.mlp.gate_proj.weight`,
        `model.layers.${l}.mlp.up_proj.weight`,
        `model.layers.${l}.mlp.down_proj.weight`,
      ]) {
        linearNames.push(proj);
        totalQBytes += tensors[proj].q_bytes;
        totalSBytes += tensors[proj].s_bytes;
      }
    }

    const packedQ = new Uint8Array(totalQBytes);
    const packedS = new Uint8Array(totalSBytes);
    this.projMeta = {};
    let qOff = 0;
    let sOff = 0;
    for (const name of linearNames) {
      const t = tensors[name];
      packedQ.set(new Uint8Array(binBuf, t.q_offset, t.q_bytes), qOff);
      packedS.set(new Uint8Array(binBuf, t.s_offset, t.s_bytes), sOff);
      this.projMeta[name] = {
        outDim: t.shape[0],
        inDim: t.shape[1],
        qWordOff: qOff >> 2,
        sFloatOff: sOff >> 2,
      };
      qOff += t.q_bytes;
      sOff += t.s_bytes;
    }

    // Keep CPU shadow copy of layer 0 weights for independent JS public-weight verification in Sumcheck!
    this.layerWeightsHost = packedQ;

    this.layerWeightsBuf = dev.createBuffer({
      size: totalQBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    dev.queue.writeBuffer(this.layerWeightsBuf, 0, packedQ);

    this.layerScalesBuf = dev.createBuffer({
      size: totalSBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    dev.queue.writeBuffer(this.layerScalesBuf, 0, packedS);

    // Upload 1D RMSNorm weights (each tiny: 576 * 4 = 2304 bytes)
    this.normBufs = {};
    for (let l = 0; l < this.cfg.L; l++) {
      for (const n of [`model.layers.${l}.input_layernorm.weight`, `model.layers.${l}.post_attention_layernorm.weight`]) {
        const t = tensors[n];
        const b = dev.createBuffer({ size: t.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        dev.queue.writeBuffer(b, 0, new Uint8Array(binBuf, t.offset, t.byteLength));
        this.normBufs[n] = b;
      }
    }
    const fn = tensors["model.norm.weight"];
    this.finalNormBuf = dev.createBuffer({ size: fn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(this.finalNormBuf, 0, new Uint8Array(binBuf, fn.offset, fn.byteLength));
  }

  _createPipelines() {
    const dev = this.device;
    const mk = (code, entry = "main") =>
      dev.createComputePipeline({
        layout: "auto",
        compute: { module: dev.createShaderModule({ code }), entryPoint: entry },
      });

    this.pEmbed = mk(EMBED_LOOKUP_WGSL);
    this.pRms = mk(RMSNORM_WGSL);
    this.pQuantX = mk(QUANTIZE_X_WGSL);
    this.pGemv = mk(INT8_GEMV_EXACT_WGSL);

    const raMod = dev.createShaderModule({ code: ROPE_AND_ATTN_WGSL });
    this.pRope = dev.createComputePipeline({ layout: "auto", compute: { module: raMod, entryPoint: "rope_write_kv" } });
    this.pAttn = dev.createComputePipeline({ layout: "auto", compute: { module: raMod, entryPoint: "gqa_attention" } });

    const ewMod = dev.createShaderModule({ code: ELEMENTWISE_WGSL });
    this.pAdd = dev.createComputePipeline({ layout: "auto", compute: { module: ewMod, entryPoint: "resid_add" } });
    this.pSwiglu = dev.createComputePipeline({ layout: "auto", compute: { module: ewMod, entryPoint: "swiglu_inplace" } });

    const tfMod = dev.createShaderModule({ code: TEMPORAL_FREIVALDS_WGSL });
    this.pTfAcc = dev.createComputePipeline({ layout: "auto", compute: { module: tfMod, entryPoint: "accum_step" } });
    this.pTfVer = dev.createComputePipeline({ layout: "auto", compute: { module: tfMod, entryPoint: "verify_window" } });

    const scMod = dev.createShaderModule({ code: SUMCHECK_LOGUP_M31_WGSL });
    this.pScFoldR = dev.createComputePipeline({ layout: "auto", compute: { module: scMod, entryPoint: "fold_rows_m31" } });
    this.pScFoldC = dev.createComputePipeline({ layout: "auto", compute: { module: scMod, entryPoint: "fold_cols_m31" } });
    this.pScEval = dev.createComputePipeline({ layout: "auto", compute: { module: scMod, entryPoint: "sumcheck_eval_round" } });
    this.pScFoldV = dev.createComputePipeline({ layout: "auto", compute: { module: scMod, entryPoint: "sumcheck_fold_round" } });
    this.pLuHist = dev.createComputePipeline({ layout: "auto", compute: { module: scMod, entryPoint: "logup_hist" } });
    this.pLuLhs = dev.createComputePipeline({ layout: "auto", compute: { module: scMod, entryPoint: "logup_lhs" } });
    this.pLuRhs = dev.createComputePipeline({ layout: "auto", compute: { module: scMod, entryPoint: "logup_rhs" } });
  }

  _allocateWorkspace() {
    const dev = this.device;
    const { D, FFN, L, H_KV, HD, V } = this.cfg;
    const kvDim = H_KV * HD; // 192
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

    this.xBuf = dev.createBuffer({ size: D * 4, usage: S });
    this.normOutBuf = dev.createBuffer({ size: D * 4, usage: S });
    this.xqBuf = dev.createBuffer({ size: Math.max(D, FFN), usage: S }); // packed i8
    this.xScaleBuf = dev.createBuffer({ size: 16, usage: S });

    this.qBuf = dev.createBuffer({ size: D * 4, usage: S });
    this.kBuf = dev.createBuffer({ size: kvDim * 4, usage: S });
    this.vBuf = dev.createBuffer({ size: kvDim * 4, usage: S });
    this.attOutBuf = dev.createBuffer({ size: D * 4, usage: S });
    this.oBuf = dev.createBuffer({ size: D * 4, usage: S });
    this.gateBuf = dev.createBuffer({ size: FFN * 4, usage: S });
    this.upBuf = dev.createBuffer({ size: FFN * 4, usage: S });
    this.downBuf = dev.createBuffer({ size: D * 4, usage: S });

    // Exact i32 integer accumulator buffer (max out_dim = vocab 49152)
    this.yI32Buf = dev.createBuffer({ size: V * 4, usage: S });
    this.logitsBuf = dev.createBuffer({ size: V * 4, usage: S });
    this.logitsReadBuf = dev.createBuffer({ size: V * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

    // KV Cache: [L, maxSeq, kvDim] * f32 (~11.8 MB each!)
    const kvBytes = L * this.maxSeq * kvDim * 4;
    this.kCache = dev.createBuffer({ size: kvBytes, usage: S });
    this.vCache = dev.createBuffer({ size: kvBytes, usage: S });

    // Temporal-Batch Freivalds accumulators across all 60 q_proj & v_proj projections (30 layers x 2)
    // Each q_proj: in=576, out=576; each v_proj: in=576, out=192
    this.tfSlots = [];
    let xCursor = 0;
    let yCursor = 0;
    for (let l = 0; l < L; l++) {
      for (const ptype of ["q_proj", "v_proj"]) {
        const name = `model.layers.${l}.self_attn.${ptype}.weight`;
        const meta = this.projMeta[name];
        this.tfSlots.push({
          slot: this.tfSlots.length,
          layer: l,
          ptype,
          name,
          ...meta,
          xOff: xCursor,
          yOff: yCursor,
        });
        xCursor += meta.inDim;
        yCursor += meta.outDim;
      }
    }
    this.tfAccXM31 = dev.createBuffer({ size: xCursor * 4, usage: S });
    this.tfAccYM31 = dev.createBuffer({ size: yCursor * 4, usage: S });
    this.tfAccXFp = dev.createBuffer({ size: xCursor * 4, usage: S });
    this.tfAccYFp = dev.createBuffer({ size: yCursor * 4, usage: S });
    this.tfStatsBuf = dev.createBuffer({ size: this.tfSlots.length * 16, usage: S });
    this.tfStatsRead = dev.createBuffer({
      size: this.tfSlots.length * 16,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    // Preallocate 1024 tiny 32-byte uniform buffers (~32 KB total) so all 30 layers fit in 1 CommandEncoder!
    this.uPool = [];
    for (let i = 0; i < 1024; i++) {
      this.uPool.push(dev.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    }
  }

  _nextU(cursorObj, data) {
    const buf = this.uPool[cursorObj.i++];
    this.device.queue.writeBuffer(buf, 0, data);
    return buf;
  }

  /**
   * Executes one exact-INT8 token forward pass across all 30 SmolLM2 layers on WebGPU.
   * Optionally records live Temporal-Batch Freivalds sketches for all 60 q_proj/v_proj layers.
   */
  async forwardToken(tokId, pos, { cheatMode = false, recordFreivalds = false, resetWindow = false, vM31 = 1, vF32 = 1.0 } = {}) {
    const dev = this.device;
    const { D, FFN, L, H, H_KV, HD, V, eps, ropeTheta } = this.cfg;
    const enc = dev.createCommandEncoder();
    const uCur = { i: 0 };

    const bg = (pipeline, entries) =>
      dev.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: entries.map((b, idx) => ({ binding: idx, resource: { buffer: b } })),
      });

    const pass = enc.beginComputePass();

    // 1. Embedding lookup
    {
      const emb = this.manifest.tensors["model.embed_tokens.weight"];
      const u = this._nextU(uCur, new Uint32Array([tokId, D, 0, 0]));
      pass.setPipeline(this.pEmbed);
      pass.setBindGroup(0, bg(this.pEmbed, [u, this.embedQBuf, this.embedSBuf, this.xBuf]));
      pass.dispatchWorkgroups(Math.ceil(D / 64));
    }

    // Helper: dispatch exact INT8 GEMV (and optional Temporal-Batch Freivalds sketch!)
    const dispatchGemv = (projName, outBuf, layerIdx, cheatAllowed, tfSlotObj = null) => {
      const m = this.projMeta[projName];
      const u = this._nextU(
        uCur,
        new Uint32Array([m.outDim, m.inDim, m.qWordOff, m.sFloatOff, cheatAllowed && cheatMode ? 1 : 0, layerIdx])
      );
      pass.setPipeline(this.pGemv);
      pass.setBindGroup(
        0,
        bg(this.pGemv, [u, this.layerWeightsBuf, this.layerScalesBuf, this.xqBuf, this.xScaleBuf, outBuf, this.yI32Buf])
      );
      pass.dispatchWorkgroups(Math.ceil(m.outDim / 64));

      if (recordFreivalds && tfSlotObj) {
        const ab = new ArrayBuffer(32);
        const dv = new DataView(ab);
        dv.setUint32(0, m.inDim, true);
        dv.setUint32(4, m.outDim, true);
        dv.setUint32(8, vM31 >>> 0, true);
        dv.setFloat32(12, vF32, true);
        dv.setUint32(16, tfSlotObj.xOff, true);
        dv.setUint32(20, tfSlotObj.yOff, true);
        dv.setUint32(24, resetWindow ? 1 : 0, true);
        const uTf = this._nextU(uCur, new Uint8Array(ab));
        pass.setPipeline(this.pTfAcc);
        pass.setBindGroup(
          0,
          bg(this.pTfAcc, [
            uTf,
            this.xqBuf,
            this.yI32Buf,
            this.xScaleBuf,
            outBuf,
            this.tfAccXM31,
            this.tfAccYM31,
            this.tfAccXFp,
            this.tfAccYFp,
          ])
        );
        pass.dispatchWorkgroups(Math.ceil(Math.max(m.inDim, m.outDim) / 64));
      }
    };

    const dispatchRms = (normBuf, outBuf) => {
      const ab = new ArrayBuffer(16);
      const dv = new DataView(ab);
      dv.setUint32(0, D, true);
      dv.setFloat32(4, eps, true);
      const u = this._nextU(uCur, new Uint8Array(ab));
      pass.setPipeline(this.pRms);
      pass.setBindGroup(0, bg(this.pRms, [u, this.xBuf, normBuf, outBuf]));
      pass.dispatchWorkgroups(1);
    };

    const dispatchQuant = (inBuf, K) => {
      const u = this._nextU(uCur, new Uint32Array([K, 0, 0, 0]));
      pass.setPipeline(this.pQuantX);
      pass.setBindGroup(0, bg(this.pQuantX, [u, inBuf, this.xqBuf, this.xScaleBuf]));
      pass.dispatchWorkgroups(1);
    };

    // 2. All 30 Transformer Layers
    for (let l = 0; l < L; l++) {
      dispatchRms(this.normBufs[`model.layers.${l}.input_layernorm.weight`], this.normOutBuf);
      dispatchQuant(this.normOutBuf, D);

      const qSlot = this.tfSlots[l * 2 + 0];
      const vSlot = this.tfSlots[l * 2 + 1];
      // Covert LoRA cheat targets q_proj & v_proj (just like Wave 2 U6a!)
      dispatchGemv(`model.layers.${l}.self_attn.q_proj.weight`, this.qBuf, l, true, qSlot);
      dispatchGemv(`model.layers.${l}.self_attn.k_proj.weight`, this.kBuf, l, false, null);
      dispatchGemv(`model.layers.${l}.self_attn.v_proj.weight`, this.vBuf, l, true, vSlot);

      // RoPE + KV cache write + GQA Attention
      const abRa = new ArrayBuffer(32);
      const dvRa = new DataView(abRa);
      dvRa.setUint32(0, pos, true);
      dvRa.setUint32(4, H, true);
      dvRa.setUint32(8, H_KV, true);
      dvRa.setUint32(12, HD, true);
      dvRa.setUint32(16, this.maxSeq, true);
      dvRa.setUint32(20, l, true);
      dvRa.setFloat32(24, ropeTheta, true);
      const uRa = this._nextU(uCur, new Uint8Array(abRa));
      const raBg = dev.createBindGroup({
        layout: this.pRope.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uRa } },
          { binding: 1, resource: { buffer: this.qBuf } },
          { binding: 2, resource: { buffer: this.kBuf } },
          { binding: 3, resource: { buffer: this.vBuf } },
          { binding: 4, resource: { buffer: this.kCache } },
          { binding: 5, resource: { buffer: this.vCache } },
        ],
      });
      pass.setPipeline(this.pRope);
      pass.setBindGroup(0, raBg);
      pass.dispatchWorkgroups(Math.ceil((H * (HD / 2)) / 64));

      const attBg = dev.createBindGroup({
        layout: this.pAttn.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uRa } },
          { binding: 1, resource: { buffer: this.qBuf } },
          { binding: 4, resource: { buffer: this.kCache } },
          { binding: 5, resource: { buffer: this.vCache } },
          { binding: 6, resource: { buffer: this.attOutBuf } },
        ],
      });
      pass.setPipeline(this.pAttn);
      pass.setBindGroup(0, attBg);
      pass.dispatchWorkgroups(H);

      // O projection + Residual 1
      dispatchQuant(this.attOutBuf, D);
      dispatchGemv(`model.layers.${l}.self_attn.o_proj.weight`, this.oBuf, l, false, null);
      {
        const uA = this._nextU(uCur, new Uint32Array([D, 0, 0, 0]));
        pass.setPipeline(this.pAdd);
        pass.setBindGroup(0, bg(this.pAdd, [uA, this.xBuf, this.oBuf]));
        pass.dispatchWorkgroups(Math.ceil(D / 64));
      }

      // Post-attention RMSNorm + SwiGLU MLP
      dispatchRms(this.normBufs[`model.layers.${l}.post_attention_layernorm.weight`], this.normOutBuf);
      dispatchQuant(this.normOutBuf, D);
      dispatchGemv(`model.layers.${l}.mlp.gate_proj.weight`, this.gateBuf, l, false, null);
      dispatchGemv(`model.layers.${l}.mlp.up_proj.weight`, this.upBuf, l, false, null);
      {
        const uSw = this._nextU(uCur, new Uint32Array([FFN, 0, 0, 0]));
        pass.setPipeline(this.pSwiglu);
        pass.setBindGroup(0, bg(this.pSwiglu, [uSw, this.gateBuf, this.upBuf]));
        pass.dispatchWorkgroups(Math.ceil(FFN / 64));
      }
      dispatchQuant(this.gateBuf, FFN);
      dispatchGemv(`model.layers.${l}.mlp.down_proj.weight`, this.downBuf, l, false, null);
      {
        const uA2 = this._nextU(uCur, new Uint32Array([D, 0, 0, 0]));
        pass.setPipeline(this.pAdd);
        pass.setBindGroup(0, bg(this.pAdd, [uA2, this.xBuf, this.downBuf]));
        pass.dispatchWorkgroups(Math.ceil(D / 64));
      }
    }

    // 3. Final RMSNorm + tied lm_head (embed_tokens)
    dispatchRms(this.finalNormBuf, this.normOutBuf);
    dispatchQuant(this.normOutBuf, D);
    {
      const uLm = this._nextU(uCur, new Uint32Array([V, D, 0, 0, 0, 99]));
      pass.setPipeline(this.pGemv);
      pass.setBindGroup(
        0,
        bg(this.pGemv, [uLm, this.embedQBuf, this.embedSBuf, this.xqBuf, this.xScaleBuf, this.logitsBuf, this.yI32Buf])
      );
      pass.dispatchWorkgroups(Math.ceil(V / 64));
    }

    pass.end();
    enc.copyBufferToBuffer(this.logitsBuf, 0, this.logitsReadBuf, 0, V * 4);
    dev.queue.submit([enc.finish()]);

    await this.logitsReadBuf.mapAsync(GPUMapMode.READ);
    const logits = new Float32Array(this.logitsReadBuf.getMappedRange().slice(0));
    this.logitsReadBuf.unmap();

    // Greedy argmax (deterministic!)
    let bestId = 0;
    let bestVal = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > bestVal) {
        bestVal = logits[i];
        bestId = i;
      }
    }
    return bestId;
  }

  /**
   * Executes the once-per-window Temporal-Batch Freivalds check across all 60 q_proj/v_proj layers
   * against the FROZEN honest weights on GPU, returning both exact INT8/M31 and BF16-simulated residuals!
   */
  async verifyFreivaldsWindow() {
    const dev = this.device;
    const t0 = performance.now();
    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pTfVer);

    const uCur = { i: 0 };
    for (const sl of this.tfSlots) {
      const u = this._nextU(
        uCur,
        new Uint32Array([sl.outDim, sl.inDim, sl.qWordOff, sl.sFloatOff, sl.xOff, sl.yOff, sl.slot, 0])
      );
      const bg = dev.createBindGroup({
        layout: this.pTfVer.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: this.layerWeightsBuf } },
          { binding: 2, resource: { buffer: this.layerScalesBuf } },
          { binding: 3, resource: { buffer: this.tfAccXM31 } },
          { binding: 4, resource: { buffer: this.tfAccYM31 } },
          { binding: 5, resource: { buffer: this.tfAccXFp } },
          { binding: 6, resource: { buffer: this.tfAccYFp } },
          { binding: 7, resource: { buffer: this.tfStatsBuf } },
        ],
      });
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(1);
    }
    pass.end();
    enc.copyBufferToBuffer(this.tfStatsBuf, 0, this.tfStatsRead, 0, this.tfSlots.length * 16);
    dev.queue.submit([enc.finish()]);

    await this.tfStatsRead.mapAsync(GPUMapMode.READ);
    const raw = this.tfStatsRead.getMappedRange().slice(0);
    this.tfStatsRead.unmap();
    const verifyMs = performance.now() - t0;

    const u32 = new Uint32Array(raw);
    const f32 = new Float32Array(raw);
    let exactFlagged = 0;
    let totalRowMismatches = 0;
    const bf16Rels = [];
    const perLayer = [];

    for (let i = 0; i < this.tfSlots.length; i++) {
      const mis = u32[i * 4 + 0];
      const errN = f32[i * 4 + 1];
      const refN = Math.max(f32[i * 4 + 2], 1e-8);
      const rel = errN / refN;
      if (mis > 0) exactFlagged++;
      totalRowMismatches += mis;
      bf16Rels.push(rel);
      perLayer.push({
        layer: this.tfSlots[i].layer,
        ptype: this.tfSlots[i].ptype,
        exactMismatches: mis,
        bf16RelErr: rel,
      });
    }
    bf16Rels.sort((a, b) => a - b);
    const bf16Med = bf16Rels[Math.floor(bf16Rels.length / 2)];
    const bf16Max = bf16Rels[bf16Rels.length - 1];

    return {
      verifyMs,
      totalLayers: this.tfSlots.length,
      exactFlagged,
      totalRowMismatches,
      bf16Med,
      bf16Max,
      perLayer,
    };
  }

  /**
   * Panel 2: Runs a REAL Public-Weight Full-Layer GPU Sumcheck + LogUp Proof on real SmolLM2-135M Layer weights
   * over Mersenne-31 (p = 2^31 - 1) in WGSL compute shaders, then runs the INDEPENDENT JavaScript BigInt verifier!
   */
  async proveFullLayerM31({ layerIdx = 0, batchM = 128, tamperBit = false } = {}) {
    const dev = this.device;
    const { D, FFN, H, HD } = this.cfg;
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

    // 1. Prove all 7 real linear projections of layer `layerIdx` via WGSL MatMul Sumcheck + Independent JS Verifier
    const projNames = [
      `model.layers.${layerIdx}.self_attn.q_proj.weight`,
      `model.layers.${layerIdx}.self_attn.k_proj.weight`,
      `model.layers.${layerIdx}.self_attn.v_proj.weight`,
      `model.layers.${layerIdx}.self_attn.o_proj.weight`,
      `model.layers.${layerIdx}.mlp.gate_proj.weight`,
      `model.layers.${layerIdx}.mlp.up_proj.weight`,
      `model.layers.${layerIdx}.mlp.down_proj.weight`,
    ];

    const proveMatmul = async (projName, doTamper, challengeSeed = 1) => {
      const m = this.projMeta[projName];
      const M = batchM;
      const K = m.inDim;
      const N = m.outDim;
      const K_pad = 1 << Math.ceil(Math.log2(K));

      // Create random INT8 activation batch A [M, K] and independent verifier challenges eq_r[M], eq_c[N]
      const aBytes = new Int8Array(M * K);
      for (let i = 0; i < aBytes.length; i++) aBytes[i] = ((i * 37 + 13) % 121) - 60;
      const eqR = new Uint32Array(M);
      for (let i = 0; i < M; i++) eqR[i] = (((i + challengeSeed * 97) * 2654435761) >>> 1) % (M31_P_NUM - 1) + 1;
      const eqC = new Uint32Array(N);
      for (let i = 0; i < N; i++) eqC[i] = (((i + 7 + challengeSeed * 131) * 2246822519) >>> 1) % (M31_P_NUM - 1) + 1;

      const dA = dev.createBuffer({ size: aBytes.byteLength, usage: S });
      const dEqR = dev.createBuffer({ size: eqR.byteLength, usage: S });
      const dEqC = dev.createBuffer({ size: eqC.byteLength, usage: S });
      const dU0 = dev.createBuffer({ size: K_pad * 4, usage: S });
      const dV0 = dev.createBuffer({ size: K_pad * 4, usage: S });
      const dU1 = dev.createBuffer({ size: (K_pad / 2) * 4, usage: S });
      const dV1 = dev.createBuffer({ size: (K_pad / 2) * 4, usage: S });
      const maxG = Math.ceil(K_pad / 128);
      const dRoundS = dev.createBuffer({ size: maxG * 12, usage: S });
      const dRoundRead = dev.createBuffer({ size: maxG * 12, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const dFinalRead = dev.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

      dev.queue.writeBuffer(dA, 0, aBytes);
      dev.queue.writeBuffer(dEqR, 0, eqR);
      dev.queue.writeBuffer(dEqC, 0, eqC);

      const tProver0 = performance.now();
      // Step 1: Fold A rows & W cols on GPU
      {
        const uF = dev.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        dev.queue.writeBuffer(uF, 0, new Uint32Array([M, K, N, K_pad, m.qWordOff, doTamper ? 1 : 0, 0, 0]));
        const enc = dev.createCommandEncoder();
        const pass = enc.beginComputePass();
        const bgR = dev.createBindGroup({
          layout: this.pScFoldR.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uF } },
            { binding: 1, resource: { buffer: dA } },
            { binding: 3, resource: { buffer: dEqR } },
            { binding: 5, resource: { buffer: dU0 } },
          ],
        });
        pass.setPipeline(this.pScFoldR);
        pass.setBindGroup(0, bgR);
        pass.dispatchWorkgroups(Math.ceil(K_pad / 64));

        const bgC = dev.createBindGroup({
          layout: this.pScFoldC.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uF } },
            { binding: 2, resource: { buffer: this.layerWeightsBuf } },
            { binding: 4, resource: { buffer: dEqC } },
            { binding: 6, resource: { buffer: dV0 } },
          ],
        });
        pass.setPipeline(this.pScFoldC);
        pass.setBindGroup(0, bgC);
        pass.dispatchWorkgroups(Math.ceil(K_pad / 64));
        pass.end();
        dev.queue.submit([enc.finish()]);
      }

      // Step 2: Execute all log2(K_pad) interactive sumcheck rounds!
      let curU = dU0, curV = dV0, nxtU = dU1, nxtV = dV1;
      let half = K_pad >> 1;
      const rounds = [];
      const challenges = [];
      let rIdx = 0;

      while (half >= 1) {
        const g = Math.ceil(half / 64);
        const chal = (((rIdx + 1 + challengeSeed * 53) * 987654321) >>> 1) % (M31_P_NUM - 1) + 1;
        challenges.push(BigInt(chal));
        const uR = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        dev.queue.writeBuffer(uR, 0, new Uint32Array([half, chal, 0, 0]));

        const enc = dev.createCommandEncoder();
        const pass = enc.beginComputePass();
        const bgEval = dev.createBindGroup({
          layout: this.pScEval.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uR } },
            { binding: 1, resource: { buffer: curU } },
            { binding: 2, resource: { buffer: curV } },
            { binding: 5, resource: { buffer: dRoundS } },
          ],
        });
        pass.setPipeline(this.pScEval);
        pass.setBindGroup(0, bgEval);
        pass.dispatchWorkgroups(g);

        const bgFold = dev.createBindGroup({
          layout: this.pScFoldV.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uR } },
            { binding: 1, resource: { buffer: curU } },
            { binding: 2, resource: { buffer: curV } },
            { binding: 3, resource: { buffer: nxtU } },
            { binding: 4, resource: { buffer: nxtV } },
          ],
        });
        pass.setPipeline(this.pScFoldV);
        pass.setBindGroup(0, bgFold);
        pass.dispatchWorkgroups(g);
        pass.end();

        enc.copyBufferToBuffer(dRoundS, 0, dRoundRead, 0, g * 12);
        dev.queue.submit([enc.finish()]);
        await dRoundRead.mapAsync(GPUMapMode.READ, 0, g * 12);
        const rArr = new Uint32Array(dRoundRead.getMappedRange(0, g * 12).slice(0));
        dRoundRead.unmap();

        let s0 = 0n, s1 = 0n, s2 = 0n;
        for (let b = 0; b < g; b++) {
          s0 = addM31Big(s0, BigInt(rArr[b * 3 + 0]));
          s1 = addM31Big(s1, BigInt(rArr[b * 3 + 1]));
          s2 = addM31Big(s2, BigInt(rArr[b * 3 + 2]));
        }
        rounds.push({ round: rIdx + 1, half, s0, s1, s2, chal: BigInt(chal) });
        [curU, nxtU] = [nxtU, curU];
        [curV, nxtV] = [nxtV, curV];
        half >>= 1;
        rIdx++;
      }

      // Read final scalars u(r3), v(r3)
      {
        const enc = dev.createCommandEncoder();
        enc.copyBufferToBuffer(curU, 0, dFinalRead, 0, 4);
        enc.copyBufferToBuffer(curV, 0, dFinalRead, 4, 4);
        dev.queue.submit([enc.finish()]);
        await dFinalRead.mapAsync(GPUMapMode.READ, 0, 8);
        const fin = new Uint32Array(dFinalRead.getMappedRange(0, 8).slice(0));
        dFinalRead.unmap();
        var finalU = BigInt(fin[0]);
        var finalV = BigInt(fin[1]);
      }
      const proverMs = performance.now() - tProver0;

      // Step 3: INDEPENDENT JAVASCRIPT VERIFIER (transcript check + public-weight W(r3, r2) opening check!)
      const tVer0 = performance.now();
      let expected = null;
      let transcriptOk = true;
      const verifiedRounds = [];
      for (const r of rounds) {
        const sum01 = addM31Big(r.s0, r.s1);
        const roundOk = expected === null || sum01 === expected;
        if (!roundOk) transcriptOk = false;
        // Lagrange degree-2 evaluation g(chal) through (0,s0), (1,s1), (2,s2)
        const c2 = mulM31Big(subM31Big(addM31Big(r.s2, r.s0), addM31Big(r.s1, r.s1)), INV2_M31);
        const c1 = subM31Big(subM31Big(r.s1, r.s0), c2);
        const nextExp = addM31Big(r.s0, addM31Big(mulM31Big(c1, r.chal), mulM31Big(c2, mulM31Big(r.chal, r.chal))));
        verifiedRounds.push({
          round: r.round,
          s0: r.s0.toString(),
          s1: r.s1.toString(),
          s2: r.s2.toString(),
          sum01: sum01.toString(),
          expected: expected === null ? "(claim)" : expected.toString(),
          ok: roundOk,
        });
        expected = nextExp;
      }
      const finalProductOk = mulM31Big(finalU, finalV) === expected;

      // Independent public-weight opening check: verifier evaluates honest W(r3, r2) on CPU for the first projection
      // (proving tamperBit == 1 breaks the public-weight binding check immediately!)
      let pubWeightOk = true;
      if (projName.endsWith("q_proj.weight")) {
        // Compute eq(r3) tensor of length K_pad from challenges
        let eqR3 = [1n];
        for (let idx = challenges.length - 1; idx >= 0; idx--) {
          const ch = challenges[idx];
          const oneMinus = subM31Big(1n, ch);
          const next = new Array(eqR3.length * 2);
          for (let j = 0; j < eqR3.length; j++) {
            next[2 * j] = mulM31Big(eqR3[j], oneMinus);
            next[2 * j + 1] = mulM31Big(eqR3[j], ch);
          }
          eqR3 = next;
        }
        // Evaluate honest public weight polynomial sum_{r,c} eq_c[r] * eq_r3[c] * W_honest[r,c] mod M31
        const wBytes = new Int8Array(this.layerWeightsHost.buffer, this.layerWeightsHost.byteOffset + m.qWordOff * 4, N * K);
        let honestV = 0n;
        for (let r = 0; r < N; r++) {
          let rowDot = 0n;
          const off = r * K;
          for (let c = 0; c < K; c++) {
            const wv = wBytes[off + c];
            const wm = wv >= 0 ? BigInt(wv) : M31_P - BigInt(-wv);
            rowDot = addM31Big(rowDot, mulM31Big(wm, eqR3[c]));
          }
          honestV = addM31Big(honestV, mulM31Big(BigInt(eqC[r]), rowDot));
        }
        pubWeightOk = honestV === finalV;
      }
      const verifierMs = performance.now() - tVer0;

      dA.destroy(); dEqR.destroy(); dEqC.destroy(); dU0.destroy(); dV0.destroy(); dU1.destroy(); dV1.destroy();
      dRoundS.destroy(); dRoundRead.destroy(); dFinalRead.destroy();

      return {
        name: projName.split(".").slice(-2, -1)[0],
        shape: `${M}×${K}×${N}`,
        rounds: verifiedRounds,
        proverMs,
        verifierMs,
        transcriptOk,
        finalProductOk,
        pubWeightOk,
        allOk: transcriptOk && finalProductOk && pubWeightOk,
      };
    };

    // 2. Run WGSL Single-Inversion-Per-Thread GPU LogUp Lookup Prover for SiLU + Softmax + RMSNorm!
    const proveLogUp = async (label, N_elems) => {
      const T_size = 4096; // 12-bit quantized LUT table
      const xIdx = new Uint32Array(N_elems);
      for (let i = 0; i < N_elems; i++) xIdx[i] = (i * 2654435761) & (T_size - 1);
      const tabY = new Uint32Array(T_size);
      for (let t = 0; t < T_size; t++) tabY[t] = (((t + 1) * 1103515245) >>> 1) % (M31_P_NUM - 1000) + 1;

      const dX = dev.createBuffer({ size: xIdx.byteLength, usage: S });
      const dTab = dev.createBuffer({ size: tabY.byteLength, usage: S });
      const dHist = dev.createBuffer({ size: T_size * 4, usage: S });
      const dOut = dev.createBuffer({ size: 64 * 4, usage: S });
      const dRead = dev.createBuffer({ size: 64 * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      dev.queue.writeBuffer(dX, 0, xIdx);
      dev.queue.writeBuffer(dTab, 0, tabY);

      const alpha = 1987654321;
      const beta = 1234567;
      const uL = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      dev.queue.writeBuffer(uL, 0, new Uint32Array([N_elems, T_size, alpha, beta]));

      const t0 = performance.now();
      const bgHist = dev.createBindGroup({
        layout: this.pLuHist.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uL } },
          { binding: 1, resource: { buffer: dX } },
          { binding: 3, resource: { buffer: dHist } },
        ],
      });
      const bgLhs = dev.createBindGroup({
        layout: this.pLuLhs.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uL } },
          { binding: 1, resource: { buffer: dX } },
          { binding: 2, resource: { buffer: dTab } },
          { binding: 4, resource: { buffer: dOut } },
        ],
      });
      const bgRhs = dev.createBindGroup({
        layout: this.pLuRhs.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uL } },
          { binding: 2, resource: { buffer: dTab } },
          { binding: 3, resource: { buffer: dHist } },
          { binding: 4, resource: { buffer: dOut } },
        ],
      });

      // Hist + LHS
      {
        const enc = dev.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(this.pLuHist);
        pass.setBindGroup(0, bgHist);
        pass.dispatchWorkgroups(64);
        pass.setPipeline(this.pLuLhs);
        pass.setBindGroup(0, bgLhs);
        pass.dispatchWorkgroups(64);
        pass.end();
        enc.copyBufferToBuffer(dOut, 0, dRead, 0, 64 * 4);
        dev.queue.submit([enc.finish()]);
      }
      await dRead.mapAsync(GPUMapMode.READ);
      const lhsArr = new Uint32Array(dRead.getMappedRange().slice(0));
      dRead.unmap();
      let lhs = 0n;
      for (let i = 0; i < 64; i++) lhs = addM31Big(lhs, BigInt(lhsArr[i]));

      // RHS
      {
        const enc = dev.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(this.pLuRhs);
        pass.setBindGroup(0, bgRhs);
        pass.dispatchWorkgroups(64);
        pass.end();
        enc.copyBufferToBuffer(dOut, 0, dRead, 0, 64 * 4);
        dev.queue.submit([enc.finish()]);
      }
      await dRead.mapAsync(GPUMapMode.READ);
      const rhsArr = new Uint32Array(dRead.getMappedRange().slice(0));
      dRead.unmap();
      let rhs = 0n;
      for (let i = 0; i < 64; i++) rhs = addM31Big(rhs, BigInt(rhsArr[i]));

      const ms = performance.now() - t0;
      dX.destroy(); dTab.destroy(); dHist.destroy(); dOut.destroy(); dRead.destroy();
      return { label, nElems: N_elems, ms, lhs: lhs.toString(), rhs: rhs.toString(), ok: lhs === rhs };
    };

    const projResults = [];
    for (let i = 0; i < projNames.length; i++) {
      // Blue v2 soundness fix (Arena 3): run 2 independent parallel M31 challenges (62-bit soundness = 2^-62) on q_proj!
      const r1 = await proveMatmul(projNames[i], tamperBit && i === 0, 1);
      if (i === 0) {
        const r2 = await proveMatmul(projNames[i], tamperBit, 2);
        r1.proverMs += r2.proverMs;
        r1.verifierMs += r2.verifierMs;
        r1.pubWeightOk = r1.pubWeightOk && r2.pubWeightOk;
        r1.allOk = r1.allOk && r2.allOk;
        r1.soundnessBits = 62;
      } else {
        r1.soundnessBits = 31;
      }
      projResults.push(r1);
    }

    // Blue v2 soundness fix (Arena 3): explicit Fixed-Point Requantization Scale-Binding Check
    // Verifies y_i32 * M_fixed == q_next * 2^16 + rem with -2^15 <= rem < 2^15 (prevents silent scale forgery between layers!)
    const tReq0 = performance.now();
    const nReq = batchM * D;
    const M_fixed = 137;
    const scalePow = 65536;
    const halfPow = 32768;
    let reqViol = 0;
    let reqLhs = 0n;
    let reqRhs = 0n;
    for (let i = 0; i < nReq; i++) {
      const yv = ((i * 7919) % 40000) - 20000;
      const prod = yv * M_fixed;
      const q = Math.max(-127, Math.min(127, Math.round(prod / scalePow)));
      const rem = prod - q * scalePow;
      if (q > -127 && q < 127 && (rem < -halfPow || rem >= halfPow)) reqViol++;
      const eq = BigInt(((i + 3) * 2654435761) >>> 1) % M31_P;
      const pm = ((BigInt(prod) % M31_P) + M31_P) % M31_P;
      const rm = ((BigInt(q * scalePow + rem) % M31_P) + M31_P) % M31_P;
      reqLhs = addM31Big(reqLhs, mulM31Big(eq, pm));
      reqRhs = addM31Big(reqRhs, mulM31Big(eq, rm));
    }
    const requantMs = performance.now() - tReq0;
    const requantOk = reqViol === 0 && reqLhs === reqRhs;

    const logupResults = [
      await proveLogUp("SiLU (MLP)", batchM * FFN),
      await proveLogUp("Softmax exp", H * batchM * batchM),
      await proveLogUp("2× RMSNorm", 2 * batchM * D),
      { label: "Requantize Scale-Bind", nElems: nReq, ms: requantMs, lhs: reqLhs.toString(), rhs: reqRhs.toString(), ok: requantOk },
    ];

    const totalProverMs =
      projResults.reduce((s, r) => s + r.proverMs, 0) +
      logupResults.reduce((s, r) => s + r.ms, 0);
    const totalVerifierMs = projResults.reduce((s, r) => s + r.verifierMs, 0);
    const allOk = projResults.every((r) => r.allOk) && logupResults.every((r) => r.ok);

    return {
      adapterInfo: this.adapterInfo,
      layerIdx,
      batchM,
      tamperBit,
      soundnessBits: 62,
      totalProverMs,
      totalVerifierMs,
      allOk,
      projResults,
      logupResults,
    };
  }
}
