#!/usr/bin/env python3
"""Minimal zero-dependency live streaming web chat UI for llama-recgen."""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>RecGen Live Chat · Nanbeige4.3-3B-RecGen</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #111827;
    --panel2: #161f30;
    --border: #243147;
    --text: #e6edf7;
    --muted: #8ea0bc;
    --accent: #10b981;
    --accent-dim: rgba(16, 185, 129, 0.14);
    --warn: #f59e0b;
    --danger: #ef4444;
    --user-bg: #152538;
    --bot-bg: #111928;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; background: var(--bg); color: var(--text); font-family: var(--sans); }
  .app { display: flex; flex-direction: column; height: 100vh; max-width: 1060px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    padding: 14px 18px; border-bottom: 1px solid var(--border); background: rgba(11,15,23,0.92);
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 10px var(--accent); }
  .dot.off { background: var(--muted); box-shadow: none; }
  .title { font-weight: 700; font-size: 16px; letter-spacing: -0.01em; }
  .sub { font-size: 12px; color: var(--muted); font-family: var(--mono); }
  .hud { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .pill {
    font-family: var(--mono); font-size: 12px; padding: 4px 9px; border-radius: 999px;
    background: var(--panel2); border: 1px solid var(--border); color: var(--muted);
  }
  .pill b { color: var(--text); font-weight: 600; }
  .pill.live { border-color: rgba(16,185,129,0.5); background: var(--accent-dim); color: #a7f3d0; }
  .controls {
    display: flex; flex-wrap: wrap; align-items: center; gap: 12px; padding: 10px 18px;
    border-bottom: 1px solid var(--border); background: var(--panel); font-size: 12px; color: var(--muted);
  }
  .controls label { display: inline-flex; align-items: center; gap: 6px; }
  .controls select, .controls input[type=number] {
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 4px 7px; font-size: 12px; font-family: var(--mono);
  }
  .controls input[type=number] { width: 68px; }
  .btn {
    border: 1px solid var(--border); background: var(--panel2); color: var(--text);
    padding: 5px 11px; border-radius: 8px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .btn:hover { border-color: #3d5278; }
  .btn.primary { background: var(--accent); border-color: var(--accent); color: #052218; }
  .btn.primary:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn.danger { border-color: rgba(239,68,68,0.45); color: #fca5a5; }
  .spacer { flex: 1; }
  main { flex: 1; overflow-y: auto; padding: 18px; display: flex; flex-direction: column; gap: 14px; }
  .empty {
    margin: auto; text-align: center; max-width: 560px; color: var(--muted); line-height: 1.55;
  }
  .empty h2 { color: var(--text); margin: 0 0 8px; font-size: 19px; }
  .chips { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; margin-top: 14px; }
  .chip {
    background: var(--panel); border: 1px solid var(--border); color: var(--text);
    padding: 7px 11px; border-radius: 10px; font-size: 12px; cursor: pointer;
  }
  .chip:hover { border-color: var(--accent); }
  .msg {
    padding: 13px 16px; border-radius: 13px; border: 1px solid var(--border);
    line-height: 1.55; font-size: 14.5px; white-space: pre-wrap; word-break: break-word;
  }
  .msg.user { background: var(--user-bg); align-self: flex-end; max-width: 82%; border-color: #264366; }
  .msg.assistant { background: var(--bot-bg); align-self: stretch; }
  .msg .role { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 6px; display: flex; justify-content: space-between; }
  .msg .meta { font-family: var(--mono); font-weight: 400; text-transform: none; letter-spacing: 0; font-size: 11px; color: #7dd3fc; }
  details.think {
    margin: 0 0 10px; padding: 8px 11px; border-radius: 9px;
    background: rgba(148,163,184,0.07); border: 1px solid rgba(148,163,184,0.18);
  }
  details.think summary { cursor: pointer; color: var(--muted); font-size: 12px; font-family: var(--mono); }
  details.think .think-body { margin-top: 6px; color: #9fb0c9; font-size: 13px; white-space: pre-wrap; }
  footer {
    padding: 12px 18px 16px; border-top: 1px solid var(--border); background: var(--panel);
  }
  .composer { display: flex; gap: 10px; align-items: flex-end; }
  textarea {
    flex: 1; resize: none; min-height: 46px; max-height: 180px; padding: 11px 13px;
    border-radius: 11px; border: 1px solid var(--border); background: var(--bg); color: var(--text);
    font-family: var(--sans); font-size: 14.5px; line-height: 1.45; outline: none;
  }
  textarea:focus { border-color: var(--accent); }
  .hint { margin-top: 6px; font-size: 11.5px; color: var(--muted); display: flex; justify-content: space-between; }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <div id="statusDot" class="dot"></div>
      <div>
        <div class="title">RecGen Live Chat</div>
        <div id="modelLabel" class="sub">Loading model...</div>
      </div>
    </div>
    <div class="hud">
      <span class="pill live" id="speedPill"><b>—</b> tok/s</span>
      <span class="pill" id="prefillPill">prefill <b>—</b></span>
      <span class="pill" id="kvPill">KV <b>—</b></span>
      <span class="pill" id="vramPill">weights <b>—</b></span>
    </div>
  </header>

  <div class="controls">
    <label>Mode
      <select id="mode">
        <option value="raw" selected>Direct Completion (best for Tier 1)</option>
        <option value="chatml">ChatML (&lt;think&gt;)</option>
      </select>
    </label>
    <label>Max tokens <input id="maxTokens" type="number" min="16" max="2048" value="256" /></label>
    <label>Temp <input id="temp" type="number" min="0" max="2" step="0.05" value="0.0" /></label>
    <label>Top-K <input id="topK" type="number" min="0" max="200" value="40" /></label>
    <label>Top-P <input id="topP" type="number" min="0.05" max="1" step="0.05" value="0.9" /></label>
    <span class="spacer"></span>
    <button class="btn" id="clearBtn">Clear</button>
    <button class="btn danger" id="gpuBtn">Unload GPU</button>
  </div>

  <main id="chat">
    <div class="empty" id="emptyState">
      <h2>Nanbeige4.3-3B-RecGen · Live on R9700</h2>
      <div>Native C++ ROCm HIP engine (<code>llama-recgen</code>), 4× compressed coarse KV cache, streaming live at ~160 tok/s in 3.7 GiB VRAM.<br/>Note: Tier 1 (100M tok) is sharpest in <b>Direct Completion</b> mode; ChatML <code>&lt;think&gt;</code> improves in Tier 2.</div>
      <div class="chips">
        <button class="chip" data-p="Write a clean Python function to compute Fibonacci numbers iteratively with type hints:">Python Fibonacci</button>
        <button class="chip" data-p="Explain why the sky is blue in three clear sentences:">Why is the sky blue?</button>
        <button class="chip" data-p="Write a SQL query to find the top 5 customers by total order value in the last 30 days:">SQL top customers</button>
        <button class="chip" data-p="Summarize the key advantages of a 4x compressed hierarchical KV cache for long-context LLMs:">4x KV cache summary</button>
      </div>
    </div>
  </main>

  <footer>
    <div class="composer">
      <textarea id="input" rows="2" placeholder="Send a prompt... (Enter to send, Shift+Enter for newline)"></textarea>
      <button class="btn primary" id="sendBtn" style="height:46px;padding:0 18px;">Send</button>
    </div>
    <div class="hint">
      <span>Resident GPU worker · 0 ms model reload between turns</span>
      <span id="ctxInfo"></span>
    </div>
  </footer>
</div>

<script>
const chat = document.getElementById("chat");
const emptyState = document.getElementById("emptyState");
const input = document.getElementById("input");
const sendBtn = document.getElementById("sendBtn");
const clearBtn = document.getElementById("clearBtn");
const gpuBtn = document.getElementById("gpuBtn");
const statusDot = document.getElementById("statusDot");
const modelLabel = document.getElementById("modelLabel");
const speedPill = document.getElementById("speedPill");
const prefillPill = document.getElementById("prefillPill");
const kvPill = document.getElementById("kvPill");
const vramPill = document.getElementById("vramPill");
const ctxInfo = document.getElementById("ctxInfo");

let history = [];
let busy = false;
let loaded = true;

async function refreshStatus() {
  const r = await fetch("/api/status");
  const s = await r.json();
  loaded = s.loaded;
  statusDot.className = "dot" + (loaded ? "" : " off");
  gpuBtn.textContent = loaded ? "Unload GPU" : "Reload GPU";
  modelLabel.textContent = s.model_name + " · " + (loaded ? s.device : "GPU unloaded");
  vramPill.innerHTML = "weights <b>" + (loaded ? (s.weight_mib / 1024).toFixed(2) + " GiB" : "0 GiB") + "</b>";
  ctxInfo.textContent = "max ctx " + (s.max_ctx_tokens || 0).toLocaleString() + " tok";
}

function renderAssistantContent(el, text) {
  const open = text.indexOf("<think>");
  if (open === -1) {
    el.textContent = text;
    return;
  }
  const close = text.indexOf("</think>", open + 7);
  const before = text.slice(0, open).trim();
  const think = close === -1 ? text.slice(open + 7) : text.slice(open + 7, close);
  const after = close === -1 ? "" : text.slice(close + 8).replace(/^\s+/, "");
  el.innerHTML = "";
  if (before) {
    const p = document.createElement("div");
    p.textContent = before;
    el.appendChild(p);
  }
  const det = document.createElement("details");
  det.className = "think";
  if (close === -1) det.open = true;
  const sum = document.createElement("summary");
  sum.textContent = close === -1 ? "Thinking..." : "Thought process";
  const tb = document.createElement("div");
  tb.className = "think-body";
  tb.textContent = think.trim();
  det.appendChild(sum);
  det.appendChild(tb);
  el.appendChild(det);
  if (after) {
    const body = document.createElement("div");
    body.textContent = after;
    el.appendChild(body);
  }
}

function addMsg(role, text) {
  if (emptyState) emptyState.style.display = "none";
  const wrap = document.createElement("div");
  wrap.className = "msg " + role;
  const hdr = document.createElement("div");
  hdr.className = "role";
  const name = document.createElement("span");
  name.textContent = role === "user" ? "You" : "RecGen";
  const meta = document.createElement("span");
  meta.className = "meta";
  hdr.appendChild(name);
  hdr.appendChild(meta);
  const body = document.createElement("div");
  body.textContent = text;
  wrap.appendChild(hdr);
  wrap.appendChild(body);
  chat.appendChild(wrap);
  chat.scrollTop = chat.scrollHeight;
  return { wrap, body, meta };
}

async function sendPrompt(overrideText) {
  if (busy) return;
  const text = (overrideText !== undefined ? overrideText : input.value).trim();
  if (!text) return;
  input.value = "";
  busy = true;
  sendBtn.disabled = true;

  addMsg("user", text);
  const bot = addMsg("assistant", "");
  history.push({ role: "user", content: text });

  const mode = document.getElementById("mode").value;
  const payload = {
    mode,
    messages: history,
    max_tokens: parseInt(document.getElementById("maxTokens").value || "256", 10),
    temperature: parseFloat(document.getElementById("temp").value || "0"),
    top_k: parseInt(document.getElementById("topK").value || "40", 10),
    top_p: parseFloat(document.getElementById("topP").value || "0.9"),
  };

  let full = "";
  const t0 = performance.now();
  let ttft = null;
  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop();
      for (const chunk of parts) {
        for (const line of chunk.split("\n")) {
          if (!line.startsWith("data: ")) continue;
          const ev = JSON.parse(line.slice(6));
          if (ev.error) {
            bot.body.textContent = "Error: " + ev.error;
          } else if (ev.token !== undefined) {
            if (ttft === null) ttft = Math.round(performance.now() - t0);
            full += ev.token;
            renderAssistantContent(bot.body, full);
            chat.scrollTop = chat.scrollHeight;
          } else if (ev.done) {
            const dec = Number(ev.decode_tok_s || 0);
            const pre = Number(ev.prefill_tok_s || 0);
            const kv = Number(ev.coarse_kv_mib || 0);
            speedPill.innerHTML = "<b>" + dec.toFixed(1) + "</b> tok/s";
            prefillPill.innerHTML = "prefill <b>" + pre.toFixed(0) + " tok/s</b>";
            kvPill.innerHTML = "KV <b>" + kv.toFixed(2) + " MiB</b>";
            bot.meta.textContent = dec.toFixed(1) + " tok/s · " + ev.gen_tokens + " tok · TTFT " + (ttft ?? 0) + " ms · KV " + kv.toFixed(2) + " MiB";
          }
        }
      }
    }
    history.push({ role: "assistant", content: full });
    await refreshStatus();
  } catch (err) {
    bot.body.textContent = "Request failed: " + err;
  } finally {
    busy = false;
    sendBtn.disabled = false;
    input.focus();
  }
}

sendBtn.onclick = () => sendPrompt();
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendPrompt();
  }
});
clearBtn.onclick = () => {
  history = [];
  chat.innerHTML = "";
  chat.appendChild(emptyState);
  emptyState.style.display = "";
};
gpuBtn.onclick = async () => {
  if (busy) return;
  gpuBtn.disabled = true;
  await fetch(loaded ? "/api/unload" : "/api/reload", { method: "POST" });
  await refreshStatus();
  gpuBtn.disabled = false;
};
document.querySelectorAll(".chip").forEach((b) => {
  b.onclick = () => sendPrompt(b.dataset.p);
});
refreshStatus();
</script>
</body>
</html>
"""


class ResidentWorker:
    def __init__(self, binary: Path, model: Path, device: str, kv_type: str, ctx_chunks: int) -> None:
        self.binary = binary
        self.model = model
        self.device = device
        self.kv_type = kv_type
        self.ctx_chunks = ctx_chunks
        self.lock = threading.Lock()
        self.proc: subprocess.Popen[str] | None = None
        self.info: dict[str, Any] = {
            "loaded": False,
            "model_name": model.name,
            "device": device,
            "weight_mib": 0.0,
            "max_ctx_tokens": ctx_chunks * 4,
        }

    def start(self) -> None:
        with self.lock:
            self._start_locked()

    def _start_locked(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        cmd = [
            str(self.binary),
            "--model", str(self.model),
            "--device", self.device,
            "--kv-type", self.kv_type,
            "--ctx-chunks", str(self.ctx_chunks),
            "--batch-chunks", "128",
            "--serve-stdio",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None
        ready = self.proc.stdout.readline().strip()
        if not ready.startswith("READY "):
            self._stop_locked()
            raise RuntimeError(f"Worker failed to start: {ready!r}")
        parts = ready.split()
        self.info = {
            "loaded": True,
            "model_name": self.model.name,
            "device": parts[1],
            "weight_mib": float(parts[2]),
            "max_ctx_tokens": int(parts[3]),
        }

    def stop(self) -> None:
        with self.lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()
            self.proc = None
        self.info["loaded"] = False

    def stream(self, prompt: str, max_tokens: int, temp: float, top_k: int, top_p: float, add_bos: bool):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start_locked()
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            hex_prompt = prompt.encode("utf-8").hex()
            req = f"{max_tokens} {temp:.4f} {top_k} {top_p:.4f} {1 if add_bos else 0} {hex_prompt}\n"
            self.proc.stdin.write(req)
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    self._stop_locked()
                    yield {"error": "Worker exited unexpectedly"}
                    return
                line = line.strip()
                if line.startswith("T "):
                    piece = bytes.fromhex(line[2:]).decode("utf-8", errors="replace")
                    yield {"token": piece}
                elif line.startswith("DONE "):
                    p = line.split()
                    yield {
                        "done": True,
                        "prefill_tok_s": float(p[1]),
                        "decode_tok_s": float(p[2]),
                        "prompt_tokens": int(p[3]),
                        "gen_tokens": int(p[4]),
                        "coarse_kv_mib": float(p[5]),
                        "weight_mib": float(p[6]),
                        "device": p[7],
                    }
                    return
                elif line.startswith("ERR "):
                    err = line[4:]
                    try:
                        err = bytes.fromhex(err).decode("utf-8", errors="replace")
                    except Exception:
                        pass
                    yield {"error": err}
                    return


def format_prompt(mode: str, messages: list[dict[str, str]]) -> tuple[str, bool]:
    if mode == "chatml":
        parts = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        # Prompt already begins with <|im_start|> (BOS=166100), so disable duplicate BOS.
        return "".join(parts), False
    # Direct completion mode: keep single-turn raw prompt (best for Tier 1).
    last_user = messages[-1]["content"] if messages else ""
    if len(messages) > 1:
        lines = []
        for m in messages[:-1]:
            prefix = "User: " if m["role"] == "user" else "Assistant: "
            lines.append(prefix + m["content"])
        lines.append("User: " + last_user + "\nAssistant:")
        return "\n\n".join(lines), False
    return last_user, False


def main() -> None:
    parser = argparse.ArgumentParser(description="Live streaming web chat UI for llama-recgen")
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8520)
    parser.add_argument("--device", default="ROCm0")
    parser.add_argument("--kv-type", default="f16")
    parser.add_argument("--ctx-chunks", type=int, default=8192)
    args = parser.parse_args()

    worker = ResidentWorker(args.binary, args.model, args.device, args.kv_type, args.ctx_chunks)
    print(f"[recgen-ui] Loading {args.model.name} on {args.device}...", flush=True)
    worker.start()
    print(f"[recgen-ui] Ready: {worker.info} — listening on http://{args.host}:{args.port}", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            pass

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/status":
                self._send_json(worker.info)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path == "/api/unload":
                worker.stop()
                self._send_json(worker.info)
                return
            if self.path == "/api/reload":
                worker.start()
                self._send_json(worker.info)
                return
            if self.path != "/api/chat":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
            mode = req.get("mode", "raw")
            messages = req.get("messages", [])
            max_tokens = max(1, min(2048, int(req.get("max_tokens", 256))))
            temp = max(0.0, min(2.0, float(req.get("temperature", 0.0))))
            top_k = max(0, min(500, int(req.get("top_k", 40))))
            top_p = max(0.05, min(1.0, float(req.get("top_p", 0.9))))
            prompt, add_bos = format_prompt(mode, messages)

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            for ev in worker.stream(prompt, max_tokens, temp, top_k, top_p, add_bos):
                chunk = f"data: {json.dumps(ev)}\n\n".encode("utf-8")
                try:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                except BrokenPipeError:
                    break

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        worker.stop()
        server.server_close()


if __name__ == "__main__":
    main()
