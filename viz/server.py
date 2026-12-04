#!/usr/bin/env python3
"""RACGEN training & benchmark visualizer — stdlib-only, CPU-only, read-only.

Never imports torch or touches the GPU driver; VRAM is read from amdgpu sysfs.
"""
from __future__ import annotations

import glob
import json
import os
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
INDEX = Path(__file__).resolve().parent / "index.html"
ARCH = ROOT / "docs" / "racgen_flow.html"
HOST = os.environ.get("RACGEN_VIZ_HOST", "0.0.0.0")
PORT = int(os.environ.get("RACGEN_VIZ_PORT", "8775"))
LIVE_WINDOW_S = 15 * 60
MAX_LOG_BYTES = 8 * 1024 * 1024

# Extra live logs per run (task logs written outside the run dir).
EXTRA_LOGS: dict[str, list[str]] = {}
_extra_env = os.environ.get("RACGEN_VIZ_EXTRA_LOGS")  # "run=/path,run2=/path2"
if _extra_env:
    for item in _extra_env.split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            EXTRA_LOGS.setdefault(k.strip(), []).append(v.strip())

NUM = r"([-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|nan|inf))"
RE_DISTILL = re.compile(
    r"\[distill\]\s*step=\s*(\d+)/(\d+)\s*\|\s*stg=(\d+)\s+p_rec=" + NUM + r"\s+lr=" + NUM
    + r"\s*\|\s*tot=" + NUM + r"\s+ce=" + NUM + r"\s+kl=" + NUM + r"\s+hid=" + NUM + r"\s+rec=" + NUM
    + r"(?:\s*\|\s*VRAM=" + NUM + r"G\s+RAM_avail=" + NUM + r"G)?(?:\s*\|\s*(\d+)s)?"
)
RE_BENCH = re.compile(
    r"\[bench\]\[\s*(\w+)\s*\]\s*ctx=\s*(\d+)\s*\|\s*(?:(OOM)|TTFT=\s*" + NUM + r"\s*ms\s*\|\s*decode=\s*" + NUM
    + r"\s*tok/s\s*\|\s*KV=\s*" + NUM + r"\s*MiB\s*\|\s*TPM=\s*" + NUM + r")"
)
RE_EVAL_STOCK = re.compile(r"\[eval\].*Stock.*PPL:\s*" + NUM)
RE_EVAL_PRE = re.compile(r"\[eval\].*pre-distill.*PPL:\s*" + NUM)
RE_EVAL_POST = re.compile(r"\[eval\].*post-distill.*PPL:\s*" + NUM)
RE_DONE = re.compile(r"^\[done\]", re.M)


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def read_tail(p: Path) -> str:
    try:
        size = p.stat().st_size
        with p.open("rb") as f:
            if size > MAX_LOG_BYTES:
                f.seek(size - MAX_LOG_BYTES)
            return f.read().decode("utf-8", "replace")
    except Exception:
        return ""


def norm_mode(m: str) -> str:
    m = (m or "").lower()
    if m in ("vanilla", "stock", "teacher"):
        return "stock"
    return "hiergen" if "hier" in m else "racgen" if "rec" in m or "racgen" in m else m


def parse_log(text: str) -> dict:
    hist: dict[int, dict] = {}
    bench: dict[tuple, dict] = {}
    evals: dict = {}
    max_steps = None
    for line in text.splitlines():
        if "[distill]" in line:
            m = RE_DISTILL.search(line)
            if m:
                g = m.groups()
                step = int(g[0])
                max_steps = int(g[1])
                hist[step] = {
                    "step": step, "stage": int(g[2]), "racgen_prob": fnum(g[3]), "lr": fnum(g[4]),
                    "total_loss": fnum(g[5]), "ce_loss": fnum(g[6]), "kl_loss": fnum(g[7]),
                    "hidden_loss": fnum(g[8]), "recursive_loss": fnum(g[9]),
                    "vram_gb": fnum(g[10]), "ram_avail_gb": fnum(g[11]),
                    "elapsed_s": int(g[12]) if g[12] else None,
                }
        elif "[bench]" in line:
            m = RE_BENCH.search(line)
            if m:
                mode, ctx = norm_mode(m.group(1)), int(m.group(2))
                if m.group(3):
                    bench[(mode, ctx)] = {"mode": mode, "ctx": ctx, "oom": True}
                else:
                    bench[(mode, ctx)] = {
                        "mode": mode, "ctx": ctx, "oom": False, "ttft_ms": fnum(m.group(4)),
                        "decode_tok_per_s": fnum(m.group(5)), "peak_kv_mib": fnum(m.group(6)),
                        "kv_bytes_per_token": (fnum(m.group(6)) or 0) * 1048576 / ctx if ctx else None,
                        "tpm_tok_s_per_gib": fnum(m.group(7)),
                    }
        elif "[eval]" in line:
            for key, rx in (("stock_ppl", RE_EVAL_STOCK), ("pre_ppl", RE_EVAL_PRE), ("post_ppl", RE_EVAL_POST)):
                m = rx.search(line)
                if m:
                    evals[key] = fnum(m.group(1))
    return {
        "history": [hist[k] for k in sorted(hist)],
        "bench": list(bench.values()),
        "evals": evals,
        "max_steps": max_steps,
        "done": bool(RE_DONE.search(text)),
    }


def run_logs(name: str, d: Path) -> list[Path]:
    logs = sorted(d.glob("*.log"))
    for extra in EXTRA_LOGS.get(name, []):
        p = Path(extra)
        if p.is_file():
            logs.append(p)
    return logs


def load_run(name: str) -> dict | None:
    d = RUNS / name
    if not d.is_dir() or "/" in name or name.startswith("."):
        return None
    report = read_json(d / "conversion_report.json")
    config = read_json(d / "racgen_config.json")
    summary = read_json(d / "summary.json")
    ckpt_meta = read_json(d / "checkpoints" / "latest.meta.json")

    sources = []
    history = None
    dh = read_json(d / "distill_history.json")
    if isinstance(dh, list) and dh:
        history = dh
        sources.append("distill_history.json")
    mj = d / "metrics.jsonl"
    if history is None and mj.is_file():
        rows = []
        for line in read_tail(mj).splitlines():
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
        if rows:
            history = rows
            sources.append("metrics.jsonl")

    # Logs (in-run *.log + extra task log); merge, later files win per step.
    log_hist: dict[int, dict] = {}
    log_bench: dict[tuple, dict] = {}
    log_evals: dict = {}
    log_max = None
    log_done = False
    mtimes = []
    for lp in run_logs(name, d):
        parsed = parse_log(read_tail(lp))
        if parsed["history"] or parsed["bench"] or parsed["evals"]:
            sources.append(str(lp.name if lp.parent == d else lp))
            try:
                mtimes.append(lp.stat().st_mtime)
            except OSError:
                pass
        for r in parsed["history"]:
            log_hist[r["step"]] = r
        for r in parsed["bench"]:
            log_bench[(r["mode"], r["ctx"])] = r
        log_evals.update(parsed["evals"])
        log_max = parsed["max_steps"] or log_max
        log_done = log_done or parsed["done"]

    if history is None:
        history = [log_hist[k] for k in sorted(log_hist)]
    else:  # enrich with VRAM/RAM from logs when available
        for r in history:
            lr = log_hist.get(r.get("step"))
            if lr:
                for k in ("vram_gb", "ram_avail_gb", "elapsed_s"):
                    r.setdefault(k, lr.get(k))
    if ckpt_meta and isinstance(ckpt_meta.get("last_metrics"), dict):
        lm = ckpt_meta["last_metrics"]
        if lm.get("step") is not None and not any(r.get("step") == lm["step"] for r in history):
            history = sorted(history + [lm], key=lambda r: r.get("step", 0))
        if "checkpoints/latest.meta.json" not in sources:
            sources.append("checkpoints/latest.meta.json")

    # Benchmarks
    bench: dict[tuple, dict] = dict(log_bench)
    if summary and isinstance(summary.get("bench_rows"), list):
        for r in summary["bench_rows"]:
            mode = norm_mode(r.get("mode", ""))
            ctx = int(r.get("prompt_len", 0))
            bench[(mode, ctx)] = {
                "mode": mode, "ctx": ctx, "oom": False, "ttft_ms": r.get("ttft_ms"),
                "decode_tok_per_s": r.get("decode_tok_per_s"), "peak_kv_mib": r.get("peak_kv_mib"),
                "kv_bytes_per_token": r.get("kv_bytes_per_token"), "tpm_tok_s_per_gib": r.get("tpm_tok_s_per_gib"),
            }
        sources.append("summary.json")
    bench_list = sorted(bench.values(), key=lambda r: (r["ctx"], r["mode"]))

    evals = {
        "stock_ppl": (summary or {}).get("stock_wikitext2_ppl", log_evals.get("stock_ppl")),
        "pre_ppl": (summary or {}).get("racgen_pre_distill_ppl", log_evals.get("pre_ppl")),
        "post_ppl": (summary or {}).get("racgen_post_distill_ppl", log_evals.get("post_ppl")),
    }
    max_steps = (summary or {}).get("max_steps") or log_max

    # Status
    candidates = [p for p in d.rglob("*") if p.is_file()]
    try:
        mtimes += [p.stat().st_mtime for p in candidates]
    except OSError:
        pass
    last_mtime = max(mtimes) if mtimes else None
    if summary:
        status = "COMPLETE"
    elif last_mtime and time.time() - last_mtime < LIVE_WINDOW_S and not log_done:
        status = "LIVE"
    elif history or report:
        status = "STALLED"
    else:
        status = "EMPTY"

    last = history[-1] if history else None
    return {
        "name": name,
        "status": status,
        "last_update": last_mtime,
        "sources": sources,
        "report": report,
        "config": config,
        "checkpoint": ckpt_meta,
        "history": history,
        "max_steps": max_steps,
        "current": last,
        "evals": evals,
        "bench": bench_list,
        "analytical": (summary or {}).get("analytical_kv_scaling"),
        "summary_meta": {k: v for k, v in (summary or {}).items() if k not in ("bench_rows", "analytical_kv_scaling")},
    }


def run_brief(name: str) -> dict:
    r = load_run(name) or {}
    cur = r.get("current") or {}
    rep = r.get("report") or {}
    return {
        "name": name, "status": r.get("status"), "last_update": r.get("last_update"),
        "step": cur.get("step"), "stage": cur.get("stage"), "max_steps": r.get("max_steps"),
        "total_loss": cur.get("total_loss"), "evals": r.get("evals"),
        "n_history": len(r.get("history") or []), "n_bench": len(r.get("bench") or []),
        "source_architecture": rep.get("source_architecture"), "sources": r.get("sources"),
    }


def system_info() -> dict:
    mem = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                mem[k] = int(v.split()[0]) * 1024
    except Exception:
        pass
    gpus = []
    for used_p in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")):
        dev = Path(used_p).parent
        try:
            used = int((dev / "mem_info_vram_used").read_text())
            total = int((dev / "mem_info_vram_total").read_text())
        except Exception:
            continue
        busy = None
        try:
            busy = int((dev / "gpu_busy_percent").read_text())
        except Exception:
            pass
        gpus.append({"card": dev.parent.name, "vram_used": used, "vram_total": total, "busy_pct": busy})
    gpus.sort(key=lambda g: -g["vram_total"])
    return {
        "time": time.time(),
        "ram_total": mem.get("MemTotal"), "ram_available": mem.get("MemAvailable"),
        "gpus": gpus,
    }


def clean(o):
    if isinstance(o, float):
        return o if o == o and o not in (float("inf"), float("-inf")) else None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


class Handler(BaseHTTPRequestHandler):
    server_version = "RacgenViz/1.0"

    def log_message(self, fmt, *args):  # quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(clean(obj), allow_nan=False, default=str).encode(), "application/json")

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        try:
            if path in ("/", "/index.html"):
                self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
            elif path in ("/architecture", "/architecture/", "/architecture.html"):
                self._send(200, ARCH.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/runs":
                names = sorted(p.name for p in RUNS.iterdir() if p.is_dir() and not p.name.startswith("."))
                runs = [run_brief(n) for n in names]
                runs.sort(key=lambda r: -(r["last_update"] or 0))
                self._json({"runs": runs})
            elif path.startswith("/api/run/"):
                r = load_run(path[len("/api/run/"):])
                self._json(r) if r else self._json({"error": "not found"}, 404)
            elif path == "/api/system":
                self._json(system_info())
            elif path == "/healthz":
                self._send(200, b"ok", "text/plain")
            else:
                self._json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            self._json({"error": str(e)}, 500)


def main():
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    srv.daemon_threads = True
    print(f"RACGEN viz on http://{HOST}:{PORT}  (runs: {RUNS})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
