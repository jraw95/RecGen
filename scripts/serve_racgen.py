#!/usr/bin/env python3
"""Lightweight OpenAI-compatible SSE server for Stock HF Qwen3 and custom experimental runtimes.

Incorporates Bug-Hunter #3 fixes:
  - `logits_to_keep=1` on Stock HF prefill (fair 64K comparison, no multi-GB full-prompt logits!)
  - Real Qwen3 `apply_chat_template` tokenization
  - UTF-8-safe incremental BPE prefix-diff decoding (zero replacement-char corruption)
  - Full Qwen3 stop-ID set + accurate `finish_reason` + `torch.cuda.max_memory_allocated` peak VRAM
  - Proper prefill + cached-step warmup
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from racgen.config import RacgenConfig
from racgen.model import RacgenModel


class InferenceBackend:
    def __init__(
        self,
        mode: str,
        model_path: str,
        tokenizer_path: str,
        served_model: str,
        decode_mode: str = "racgen",
        force_ignore_eos: bool = False,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.mode = mode
        self.served_model = served_model
        self.decode_mode = decode_mode
        self.force_ignore_eos = force_ignore_eos
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.stop_ids: set[int] = set()
        if self.tokenizer.eos_token_id is not None:
            self.stop_ids.add(int(self.tokenizer.eos_token_id))
        gen_cfg_path = Path(tokenizer_path) / "generation_config.json"
        if gen_cfg_path.exists():
            gc = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
            e = gc.get("eos_token_id")
            if isinstance(e, list):
                self.stop_ids.update(int(x) for x in e)
            elif isinstance(e, int):
                self.stop_ids.add(e)
        self.max_model_len = 131_072

        if mode == "stock":
            print(f"[serve] Loading Stock HF model from {model_path} in BF16...", flush=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path, dtype=torch.bfloat16, device_map={"": self.device}
            )
            self.model.eval()
            self.max_model_len = int(getattr(self.model.config, "max_position_embeddings", 40960))
        elif mode == "racgen":
            run_dir = Path(model_path)
            print(f"[serve] Loading custom model from {run_dir} in BF16...", flush=True)
            cfg = RacgenConfig.load_json(run_dir / "racgen_config.json")
            self.model = RacgenModel(cfg)
            state_dict = torch.load(run_dir / "racgen_bf16.pt", map_location="cpu", weights_only=True)
            if "decoders.0.norm.weight" in state_dict:
                from racgen.layers import RMSNorm
                self.model.decoders[0].norm = RMSNorm(cfg.decoder_embed_dim, eps=cfg.rms_norm_eps)
            has_lora_keys = any(".lora_a" in k for k in state_dict.keys())
            if cfg.lora.enabled and has_lora_keys:
                self.model.encoders[-1].inject_lora(cfg.lora, freeze_base=True)  # type: ignore[union-attr]
            self.model.load_state_dict(state_dict)
            merged = self.model.merge_lora()
            if merged > 0:
                print(f"[serve] Merged {merged} LoRA adapters into base weights.", flush=True)
            self.model.to(device=self.device, dtype=torch.bfloat16)
            self.model.eval()
            self.max_model_len = 131_072
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Warmup BOTH prefill and cached decode step for ROCm kernel compilation.
        with torch.no_grad():
            dummy = torch.randint(0, 1000, (1, 64), device=self.device)
            if mode == "stock":
                wout = self.model(input_ids=dummy, use_cache=True, logits_to_keep=1)
                _ = self.model(
                    input_ids=dummy[:, :1], past_key_values=wout.past_key_values, use_cache=True, logits_to_keep=1
                )
                del wout
            else:
                _ = self.model.generate(dummy, max_new_tokens=16, mode=decode_mode)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
        print(f"[serve] Ready ({mode}/{served_model}, max_model_len={self.max_model_len})", flush=True)

    def _encode_messages(self, messages: list[dict[str, Any]]) -> torch.Tensor:
        norm_msgs = []
        for m in messages:
            role = str(m.get("role", "user"))
            content = m.get("content", "")
            if isinstance(content, list):
                content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
            norm_msgs.append({"role": role, "content": str(content)})
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            out = self.tokenizer.apply_chat_template(
                norm_msgs,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
            ids = out["input_ids"] if isinstance(out, dict) or hasattr(out, "keys") else out
            return ids.to(self.device)
        text = "\n".join(f"{m['role']}: {m['content']}" for m in norm_msgs) + "\nassistant:"
        ids = self.tokenizer.encode(text, add_special_tokens=True)
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    @torch.no_grad()
    def stream_tokens(
        self,
        prompt_ids: torch.Tensor,
        max_tokens: int,
        temperature: float = 0.0,
        ignore_eos: bool = False,
    ):
        stop_set = set() if (ignore_eos or self.force_ignore_eos) else self.stop_ids
        prompt_n = int(prompt_ids.shape[1])
        produced = 0
        generated_ids: list[int] = []
        emitted_text_len = 0
        finish_reason = "length"

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        t_start = time.perf_counter()
        t_first_token: float | None = None
        model_decode_s = 0.0

        if self.mode == "stock":
            out = self.model(input_ids=prompt_ids, use_cache=True, logits_to_keep=1)
            past = out.past_key_values
            logits = out.logits[:, -1, :]
            del out
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t_prefill_end = time.perf_counter()

            for step in range(max_tokens):
                t_step0 = time.perf_counter()
                if temperature <= 0.0:
                    next_tok = logits.argmax(dim=-1, keepdim=True)
                else:
                    probs = torch.softmax(logits.float() / temperature, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)
                tok_id = int(next_tok.item())
                if t_first_token is None:
                    t_first_token = time.perf_counter()

                if tok_id in stop_set:
                    finish_reason = "stop"
                    break

                produced += 1
                generated_ids.append(tok_id)
                full_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                # Hold back incomplete UTF-8 trailing replacement char until next token completes it.
                if full_text.endswith("\ufffd") and step + 1 < max_tokens:
                    piece = ""
                else:
                    piece = full_text[emitted_text_len:]
                    emitted_text_len = len(full_text)
                if piece:
                    yield {"text": piece, "n_toks": 1}

                if step + 1 < max_tokens:
                    t_m0 = time.perf_counter()
                    step_out = self.model(
                        input_ids=next_tok, past_key_values=past, use_cache=True, logits_to_keep=1
                    )
                    past = step_out.past_key_values
                    logits = step_out.logits[:, -1, :]
                    del step_out
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    model_decode_s += time.perf_counter() - t_m0
            del past
        else:
            state = self.model.prefill(prompt_ids, mode=self.decode_mode)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t_prefill_end = time.perf_counter()

            trailing = state.trailing_tokens.shape[1]
            while produced < max_tokens:
                skip = trailing
                trailing = 0
                t_m0 = time.perf_counter()
                if self.decode_mode == "racgen":
                    blk, _, _ = self.model.decode_meta_block_racgen(state, temperature=temperature)
                else:
                    blk, _, _ = self.model.decode_meta_block_hiergen(state, temperature=temperature)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                model_decode_s += time.perf_counter() - t_m0
                if t_first_token is None:
                    t_first_token = time.perf_counter()

                new_part = blk[0, skip : skip + (max_tokens - produced)].tolist()
                hit_stop = False
                kept: list[int] = []
                for tid in new_part:
                    if tid in stop_set:
                        hit_stop = True
                        finish_reason = "stop"
                        break
                    kept.append(tid)
                if kept:
                    produced += len(kept)
                    generated_ids.extend(kept)
                    full_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                    if full_text.endswith("\ufffd") and not hit_stop and produced < max_tokens:
                        piece = ""
                    else:
                        piece = full_text[emitted_text_len:]
                        emitted_text_len = len(full_text)
                    if piece:
                        yield {"text": piece, "n_toks": len(kept)}
                if hit_stop:
                    break
            del state

        # Flush any trailing buffered bytes
        if generated_ids:
            final_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            if len(final_text) > emitted_text_len:
                yield {"text": final_text[emitted_text_len:], "n_toks": 0}

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_vram_gb = torch.cuda.max_memory_allocated(self.device) / (1024.0**3)
            torch.cuda.empty_cache()
        else:
            peak_vram_gb = 0.0

        t_end = time.perf_counter()
        prompt_ms = (t_prefill_end - t_start) * 1000.0
        decode_ms = max(model_decode_s * 1000.0, 1e-6)
        ttft_ms = ((t_first_token or t_end) - t_start) * 1000.0
        yield {
            "done": True,
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_n,
            "completion_tokens": produced,
            "total_tokens": prompt_n + produced,
            "timings": {
                "prompt_n": prompt_n,
                "cache_n": 0,
                "prompt_ms": round(prompt_ms, 3),
                "prompt_per_second": round(prompt_n / max(prompt_ms / 1000.0, 1e-9), 2),
                "predicted_n": produced,
                "predicted_ms": round(decode_ms, 3),
                "predicted_per_second": round(produced / max(decode_ms / 1000.0, 1e-9), 2),
                "ttft_ms": round(ttft_ms, 3),
                "peak_vram_gb": round(peak_vram_gb, 3),
            },
        }


def make_handler(backend: InferenceBackend):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "mode": backend.mode, "model": backend.served_model})
                return
            if self.path in ("/v1/models", "/models"):
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": backend.served_model,
                                "object": "model",
                                "owned_by": "local",
                                "max_model_len": backend.max_model_len,
                            }
                        ],
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path not in ("/v1/chat/completions", "/chat/completions", "/v1/completions"):
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"invalid json: {exc}"})
                return

            is_chat = "chat" in self.path
            stream = bool(req.get("stream", False))
            max_tokens = req.get("max_tokens")
            if max_tokens is None:
                max_tokens = req.get("max_completion_tokens", 256)
            max_tokens = int(max_tokens)
            if max_tokens <= 0:
                self._send_json(400, {"error": "max_tokens must be positive"})
                return
            temperature = float(req.get("temperature", 0.0))
            ignore_eos = bool(req.get("ignore_eos", False))
            req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            with backend.lock:
                if is_chat:
                    prompt_ids = backend._encode_messages(req.get("messages", []))
                else:
                    p = req.get("prompt", "")
                    ids = backend.tokenizer.encode(p, add_special_tokens=True)
                    prompt_ids = torch.tensor([ids], dtype=torch.long, device=backend.device)

                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()

                    sent_role = False
                    final_meta: dict[str, Any] = {}
                    for item in backend.stream_tokens(
                        prompt_ids, max_tokens=max_tokens, temperature=temperature, ignore_eos=ignore_eos
                    ):
                        if item.get("done"):
                            final_meta = item
                            break
                        if is_chat:
                            delta: dict[str, Any] = {"content": item["text"]}
                            if not sent_role:
                                delta["role"] = "assistant"
                                sent_role = True
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": backend.served_model,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                            }
                        else:
                            chunk = {
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": backend.served_model,
                                "choices": [{"index": 0, "text": item["text"], "finish_reason": None}],
                            }
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()

                    end_choice = (
                        {"index": 0, "delta": {}, "finish_reason": final_meta.get("finish_reason", "length")}
                        if is_chat
                        else {"index": 0, "text": "", "finish_reason": final_meta.get("finish_reason", "length")}
                    )
                    end_chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk" if is_chat else "text_completion",
                        "created": created,
                        "model": backend.served_model,
                        "choices": [end_choice],
                        "usage": {
                            "prompt_tokens": final_meta.get("prompt_tokens", 0),
                            "completion_tokens": final_meta.get("completion_tokens", 0),
                            "total_tokens": final_meta.get("total_tokens", 0),
                            "prompt_tokens_details": {"cached_tokens": 0},
                        },
                        "timings": final_meta.get("timings", {}),
                    }
                    self.wfile.write(f"data: {json.dumps(end_chunk)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    pieces: list[str] = []
                    final_meta = {}
                    for item in backend.stream_tokens(
                        prompt_ids, max_tokens=max_tokens, temperature=temperature, ignore_eos=ignore_eos
                    ):
                        if item.get("done"):
                            final_meta = item
                            break
                        pieces.append(item["text"])
                    full_text = "".join(pieces)
                    fr = final_meta.get("finish_reason", "length")
                    resp = {
                        "id": req_id,
                        "object": "chat.completion" if is_chat else "text_completion",
                        "created": created,
                        "model": backend.served_model,
                        "choices": [
                            {"index": 0, "message": {"role": "assistant", "content": full_text}, "finish_reason": fr}
                            if is_chat
                            else {"index": 0, "text": full_text, "finish_reason": fr}
                        ],
                        "usage": {
                            "prompt_tokens": final_meta.get("prompt_tokens", 0),
                            "completion_tokens": final_meta.get("completion_tokens", 0),
                            "total_tokens": final_meta.get("total_tokens", 0),
                            "prompt_tokens_details": {"cached_tokens": 0},
                        },
                        "timings": final_meta.get("timings", {}),
                    }
                    self._send_json(200, resp)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI-compatible server for R9700 benchmarking")
    parser.add_argument("--mode", choices=["stock", "racgen"], required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tokenizer-path", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--served-model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--decode-mode", choices=["racgen", "hiergen"], default="racgen")
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8790)
    args = parser.parse_args()

    backend = InferenceBackend(
        mode=args.mode,
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        served_model=args.served_model,
        decode_mode=args.decode_mode,
        force_ignore_eos=args.ignore_eos,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(backend))
    print(f"[serve] Listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
