#!/usr/bin/env node
/**
 * Local Node server for the POI1 Live Demo UI on http://127.0.0.1:8788.
 * Supports two modes:
 *   1. Session-backed mode (DEMO_SESSION_JSON=/path/to/result.json): serves authentic captured
 *      real-L4 GPU receipts instantaneously for zero-flake video recording and offline replay.
 *   2. Live Colab mode (default when DEMO_SESSION_JSON is unset): forwards /api/* live via
 *      `colab exec -s <session>` to demo_daemon.py on the running L4 GPU.
 */
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.DEMO_UI_PORT || 8788);
const SESSION = process.env.COLAB_SESSION || "demo-gpu";
const SESSION_JSON_PATH = process.env.DEMO_SESSION_JSON || (process.env.LIVE_GPU ? "" : path.join(__dirname, "sample_l4_session.json"));

const sleep = ms => new Promise(r => setTimeout(r, ms));
let sessionData = null;
const reqIdToMode = new Map();
if (SESSION_JSON_PATH) {
  sessionData = JSON.parse(fs.readFileSync(SESSION_JSON_PATH, "utf8"));
  for (const [mode, sc] of Object.entries(sessionData.scenarios)) {
    reqIdToMode.set(sc.chat.request_id, mode);
  }
}

function colabBridge(method, endpoint, bodyObj = null) {
  return new Promise((resolve, reject) => {
    const payloadJson = bodyObj ? JSON.stringify(bodyObj) : "";
    const py = `
import json, urllib.request
url = "http://127.0.0.1:8899${endpoint}"
data = ${payloadJson ? JSON.stringify(payloadJson) + ".encode('utf-8')" : "None"}
req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {}, method="${method}")
with urllib.request.urlopen(req, timeout=120) as r:
    print("BRIDGE_JSON:" + r.read().decode("utf-8"), flush=True)
`;
    const child = spawn("colab", ["exec", "-s", SESSION, "--timeout", "120"], { stdio: ["pipe", "pipe", "pipe"] });
    let out = "", err = "";
    child.stdout.on("data", d => (out += d.toString()));
    child.stderr.on("data", d => (err += d.toString()));
    child.on("close", code => {
      const m = out.match(/BRIDGE_JSON:(\{[\s\S]*\})/);
      if (m) return resolve(JSON.parse(m[1]));
      reject(new Error(`colab exec rc=${code}: ${err || out}`));
    });
    child.stdin.write(py);
    child.stdin.end();
  });
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let raw = "";
    req.on("data", c => (raw += c));
    req.on("end", () => { try { resolve(raw ? JSON.parse(raw) : {}); } catch (e) { reject(e); } });
    req.on("error", reject);
  });
}

const server = http.createServer(async (req, res) => {
  const sendJson = (code, obj) => {
    const b = Buffer.from(JSON.stringify(obj));
    res.writeHead(code, { "Content-Type": "application/json", "Content-Length": b.length });
    res.end(b);
  };
  try {
    if (req.method === "GET" && (req.url === "/" || req.url === "/index.html")) {
      const html = fs.readFileSync(path.join(__dirname, "index.html"));
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8", "Content-Length": html.length });
      res.end(html);
      return;
    }
    if (req.method === "GET" && req.url === "/api/status") {
      if (sessionData) return sendJson(200, { ...sessionData.status, replay_mode: true, recorded_prompt: sessionData.prompt });
      const live = await colabBridge("GET", "/status");
      return sendJson(200, { ...live, replay_mode: false });
    }
    if (req.method === "POST" && req.url === "/api/chat") {
      const body = await readBody(req);
      if (sessionData) {
        const mode = body.mode || "honest";
        const sc = sessionData.scenarios[mode];
        if (!sc) return sendJson(404, { error: `Unknown mode ${mode}` });
        await sleep(550);
        return sendJson(200, sc.chat);
      }
      return sendJson(200, await colabBridge("POST", "/chat", body));
    }
    if (req.method === "POST" && req.url === "/api/audit") {
      const body = await readBody(req);
      if (sessionData) {
        const mode = reqIdToMode.get(body.request_id);
        if (!mode) return sendJson(404, { error: `Unknown request_id ${body.request_id}` });
        await sleep(600);
        return sendJson(200, sessionData.scenarios[mode].audit);
      }
      return sendJson(200, await colabBridge("POST", "/audit", body));
    }
    sendJson(404, { error: "not found" });
  } catch (e) {
    sendJson(500, { error: e.message });
  }
});

server.listen(PORT, "127.0.0.1", () => {
  const modeStr = sessionData ? `session:${path.basename(path.dirname(SESSION_JSON_PATH))}` : `colab:${SESSION}`;
  console.log(`TOKENSCOPE_AUDITOR_READY http://127.0.0.1:${PORT} -> ${modeStr}`);
});
