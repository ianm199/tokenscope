#!/usr/bin/env node
/**
 * Minimal zero-dependency static server for the WebGPU Proof-of-Inference Demo.
 */
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 8765);

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".bin": "application/octet-stream",
  ".ts02b": "application/octet-stream",
  ".wasm": "application/wasm",
  ".css": "text/css; charset=utf-8",
};

const server = http.createServer((req, res) => {
  const urlPath = (req.url || "/").split("?")[0];
  const rel = urlPath === "/" ? "index.html" : urlPath.replace(/^\/+/, "");
  const full = path.resolve(__dirname, rel);
  if (!full.startsWith(__dirname) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
    res.writeHead(404);
    res.end("Not found");
    return;
  }
  const ext = path.extname(full);
  res.writeHead(200, {
    "Content-Type": MIME[ext] || "application/octet-stream",
    "Cache-Control": ext === ".bin" || ext === ".json" ? "public, max-age=3600" : "no-cache",
  });
  fs.createReadStream(full).pipe(res);
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`[tokenscope-webgpu] Listening at http://127.0.0.1:${PORT}`);
});
