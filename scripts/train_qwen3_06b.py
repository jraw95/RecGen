#!/usr/bin/env python3
"""Train grounded L=1 PHOTON from a local Qwen3 teacher on packed 512-token rows."""
import argparse
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import replace
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from photon.config import LoRAConfig
from photon.convert import ConversionSpec, convert_from_hf_causal_lm
from photon.distill import MemoryWatchdog, compute_boundary_matching_loss
from photon.model import cosine_distance_loss
from photon.tiled_loss import tiled_linear_dense_ce_kd

PROMPTS = ("The capital of France is", "I have 12 apples and give away 5. I have",
           "The old lighthouse keeper opened the letter and")


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    large = ROOT / "data/corpus_qwen3_24m_512"
    p.add_argument("--corpus-dir", type=Path, default=large if (large / "input_ids.int32").exists()
                   else ROOT / "data/corpus_qwen3_8m_512")
    p.add_argument("--model-dir", type=Path, default=Path("models/Qwen3-0.6B"))
    p.add_argument("--output-dir", type=Path, default=ROOT / "runs/qwen3_06b")
    p.add_argument("--wiki-valid", type=Path, default=Path.home() / "models/bench/wikitext2/wikitext-2-raw/wiki.valid.raw")
    p.add_argument("--c4-valid", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--adapt-mode", choices=["full", "lora"], default="full")
    p.add_argument("--chunker-init", choices=["boundary_biased", "uniform"], default="boundary_biased")
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=False)
    for name, value in [("batch-size", 8), ("loss-tile-size", 64), ("num-local-dec-layers", 4),
                        ("lora-rank", 32), ("seed", 42), ("total-steps", 0)]:
        p.add_argument("--" + name, type=int, default=value)
    for name, value in [("lr-bridges", 3e-4), ("lr-lora", 1e-4), ("lr-pretrained", 3e-5),
                        ("warmup-frac", .05), ("max-minutes", 55.), ("eval-every-minutes", 8.),
                        ("ckpt-every-minutes", 20.)]:
        p.add_argument("--" + name, type=float, default=value)
    for name in ("pilot-bench", "resume", "dry-run-unit"):
        p.add_argument("--" + name, action="store_true")
    a = p.parse_args()
    if min(a.batch_size, a.loss_tile_size, a.max_minutes, a.eval_every_minutes,
           a.ckpt_every_minutes, a.num_local_dec_layers, a.lora_rank) <= 0 or a.total_steps < 0:
        p.error("batch sizes, layers, rank and durations must be positive")
    return a


def rows(path):
    if path.stat().st_size == 0 or path.stat().st_size % (4 * 512):
        raise ValueError(f"Invalid int32 corpus length: {path}")
    return np.memmap(path, dtype="<i4", mode="r").reshape(-1, 512)


class Stream:
    def __init__(self, path, seed, epoch=0, cursor=0):
        self.data = rows(path)
        self.seed, self.epoch, self.cursor = seed, epoch, cursor
        self.shuffle()

    def shuffle(self):
        self.order = np.random.default_rng(self.seed + self.epoch).permutation(len(self.data))

    def batch(self, n, device):
        parts = []
        while n:
            size = min(n, len(self.order) - self.cursor)
            parts.append(self.order[self.cursor:self.cursor + size])
            self.cursor += size
            n -= size
            if self.cursor == len(self.order):
                self.epoch += 1
                self.cursor = 0
                self.shuffle()
        return torch.from_numpy(self.data[np.concatenate(parts)]).to(device, torch.long)


def convert(teacher, a):
    coarse = len(teacher.model.layers) - a.num_local_dec_layers
    if coarse < 1:
        raise ValueError("Split needs at least one encoder layer")
    lora = a.adapt_mode == "lora"
    spec = ConversionSpec(chunk_sizes=(4,), converter_prefix_lengths=(2,), encoder_layers=(coarse,),
                          decoder_layers=(a.num_local_dec_layers,), grounded_l1_recgen=True,
                          boundary_biased_chunker=a.chunker_init == "boundary_biased",
                          recursive_loss_weight=0., freeze_coarse_backbone=lora,
                          lora=LoRAConfig(enabled=lora, rank=a.lora_rank if lora else 0, alpha=64.,
                                          target_modules=("q_proj", "k_proj", "v_proj", "o_proj",
                                                          "gate_proj", "up_proj", "down_proj")))
    m, _ = convert_from_hf_causal_lm(teacher, spec)
    frozen = {id(mod.weight) for mod in (m.enc_embed, m.dec_embed, m.lm_head)}
    assert all(not mod.weight.requires_grad for mod in (m.enc_embed, m.dec_embed, m.lm_head))
    if not lora:
        assert all(p.requires_grad == (id(p) not in frozen) for p in m.parameters())
    for p in m.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    m.set_gradient_checkpointing(a.grad_ckpt)
    print("embed_tokens and lm_head frozen; trainable parameters:", sum(p.numel() for p in m.parameters() if p.requires_grad))
    return m, coarse - 1


def optimizer(m, a):
    grouped = defaultdict(list)
    for name, p in m.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith((".lora_a", ".lora_b")):
            group = "lora"
        elif name.startswith(("encoders.0.layers.", "decoders.", "final_norm.")):
            group = "pretrained"
        else:
            group = "bridges"
        grouped[group, .01 if p.ndim >= 2 else 0.].append(p)
    expected = {"bridges", "pretrained"} | ({"lora"} if a.adapt_mode == "lora" else set())
    assert {g for g, _ in grouped} == expected
    assert {id(p) for ps in grouped.values() for p in ps} == {id(p) for p in m.parameters() if p.requires_grad}
    groups = []
    for (name, decay), params in grouped.items():
        lr = getattr(a, "lr_" + name)
        groups.append(dict(name=name, params=params, peak=lr, lr=lr, weight_decay=decay))
    return torch.optim.AdamW(groups, betas=(.9, .95), eps=1e-8, fused=m.lm_head.weight.is_cuda)


@torch.no_grad()
def targets(t, x, layer):
    captured = []
    def hook(_, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        captured.append(h[:, 3::4].contiguous())
    handle = t.model.layers[layer].register_forward_hook(hook)
    try:
        h = t.model(input_ids=x, use_cache=False).last_hidden_state
    finally:
        handle.remove()
    return h, captured[0]


def autocast(x):
    return torch.autocast("cuda", dtype=torch.bfloat16) if x.is_cuda else nullcontext()


@torch.no_grad()
def calibrate(m, t, x, layer):
    def median(h):
        return h.float().square().mean(-1).sqrt().median().item()
    with autocast(x):
        _, boundary = targets(t, x, layer)
        embed = median(t.model.embed_tokens(x[:, 3::4]))
        target = median(boundary)
        def measure():
            emb = m.enc_embed(x)
            chunk = m.chunkers[0](emb)
            enc, _ = m.encoders[0](chunk)
            return dict(chunker=median(chunk), encoder=median(enc),
                        adapter=median(m.dec_token_adapter.norm(emb[:, 3::4])))
        before = measure()
        m.calibrate_boundary_gains(embed, target)
        print(dict(boundary_layer=layer, teacher_embed=embed, teacher_boundary=target,
                   student_before=before, student_after=measure()), flush=True)


def student(m, x):
    # Packed grounded L=1 parallel path. Skip unused recursive reconstruction loss.
    top = m._encode_blocks(x)[-1]
    start = m.start_latent.to(top.dtype).expand(x.shape[0], 1, -1)
    cond = torch.cat((start, top[:, :-1]), dim=1)
    return m.final_norm(m._decode_token_level_teacher_forced(cond, x)), top


def update(m, t, opt, x, layer, tile):
    opt.zero_grad(set_to_none=True)
    with autocast(x):
        target, boundary = targets(t, x, layer)
        hidden, top = student(m, x)
        assert boundary.shape == top.shape
        s, th = hidden[:, 1:].flatten(0, 1), target[:, :-1].flatten(0, 1)
        dense, ce, kl = tiled_linear_dense_ce_kd(s, m.lm_head.weight, x[:, 1:].reshape(-1),
                        teacher_hiddens=th, teacher_lm_head_weight=t.lm_head.weight,
                        kl_weight=1., tile_size=tile)
        hid = cosine_distance_loss(s, th)
        bnd = compute_boundary_matching_loss(top, boundary)
        loss = dense + .1 * hid + .25 * bnd
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
    values = torch.stack((loss.detach(), ce, kl, hid.detach(), bnd.detach(), norm)).tolist()
    valid = all(map(math.isfinite, values))
    if valid:
        opt.step()
    return dict(zip(("loss", "ce", "kl", "hid", "boundary", "grad_norm"), values), skipped=not valid)


def atomic_save(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def weights(m):
    # Preserve shared vocabulary storage during CPU transfer and serialization.
    unique = {}
    out = {}
    for name, tensor in m.state_dict().items():
        key = (tensor.data_ptr(), tensor.shape, tensor.stride())
        if key not in unique:
            unique[key] = tensor.to("cpu", torch.bfloat16)
        out[name] = unique[key]
    return out


def append(path, record):
    with path.open("a") as f:
        print(json.dumps(record, allow_nan=False), file=f)


def validation(a, tok, train_path):
    if a.wiki_valid.suffix == ".int32":
        if a.wiki_valid.samefile(train_path):
            raise ValueError("WikiText validation aliases training corpus")
        wt = rows(a.wiki_valid)[:64]
    else:
        if a.wiki_valid.name != "wiki.valid.raw":
            raise ValueError("Supply wiki.valid.raw or a reserved validation .int32 file")
        ids = tok.encode(a.wiki_valid.read_text(), add_special_tokens=False)
        wt = np.asarray(ids[:64 * 512], dtype=np.int32).reshape(-1, 512)
    if len(wt) != 64:
        raise ValueError("WikiText validation needs 64 full windows")
    datasets = {"wt2": wt}
    candidates = (a.corpus_dir / "eval_c4_val.int32", ROOT / "data/eval_c4_val.int32")
    path = a.c4_valid or next((p for p in candidates if p.exists()), None)
    if path:
        if path.samefile(train_path) or path.samefile(a.wiki_valid):
            raise ValueError("C4 validation aliases another split")
        datasets["c4"] = rows(path)[:64]
    else:
        print("C4 validation absent; selecting best weights by WikiText validation NLL.")
    held_out = set()
    for name, split in datasets.items():
        digests = {hashlib.sha256(row).digest() for row in split}
        if held_out.intersection(digests):
            raise ValueError(f"{name} contains windows from another validation split")
        held_out.update(digests)
    if any(hashlib.sha256(row).digest() in held_out for row in rows(train_path)):
        raise ValueError("A validation window also appears in the training corpus")
    return datasets


@torch.no_grad()
def evaluate(m, tok, datasets, a, step, device):
    previous_mode = m.training
    m.eval()
    try:
        return evaluate_windows(m, tok, datasets, a, step, device)
    finally:
        m.train(previous_mode)


def evaluate_windows(m, tok, datasets, a, step, device):
    stats = {}
    means = []
    with (torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()):
        for name, data in datasets.items():
            sums = torch.zeros(4, device=device, dtype=torch.float64)
            for row in data:
                x = torch.tensor(row.copy(), device=device).long().unsqueeze(0)
                h, _ = student(m, x)
                losses = []
                for i in range(32, 512, a.loss_tile_size):
                    end = min(i + a.loss_tile_size, 512)
                    z = m.lm_head(h[0, i:end]).float()
                    losses.append(F.cross_entropy(z, x[0, i:end], reduction="none"))
                sums += torch.cat(losses).view(-1, 4).sum(0)
            nll = sums / (len(data) * 120)
            means.append(nll.mean().item())
            stats[f"val_{name}_ppl"] = math.exp(means[-1])
            stats.update({f"val_{name}_off{i}_ppl": v for i, v in enumerate(nll.exp().tolist())})
        for prompt in PROMPTS:
            x = tok(prompt, return_tensors="pt").input_ids.to(device)
            ids, _ = m.generate(x, 96, mode="recgen", temperature=0.)
            sample = tok.decode(ids[0, x.shape[1]:], skip_special_tokens=True)
            append(a.output_dir / "samples.jsonl", dict(step=step, prompt=prompt, continuation=sample))
            print(prompt, repr(sample[:100]), flush=True)
    return stats, sum(means) / len(means)


def pilot(m, teacher, layer, stream, a, guard, device, deadline):
    records = []
    for batch in (8, 16):
        for ckpt in (False, True):
            m.set_gradient_checkpointing(ckpt)
            for tile in (64, 128, 32):
                if time.monotonic() >= deadline:
                    break
                record = dict(batch_size=batch, grad_ckpt=ckpt, loss_tile_size=tile)
                opt = None
                try:
                    opt = optimizer(m, a)
                    guard.check(device=device)
                    torch.cuda.reset_peak_memory_stats()
                    base = MemoryWatchdog.read_gpu_memory_gib(device)
                    warm_start = time.monotonic()
                    warm = update(m, teacher, opt, stream.batch(batch, device), layer, tile)
                    if warm["skipped"]:
                        record.update(safe=False, error="nonfinite warmup")
                        records.append(record)
                        continue
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    warm_seconds = time.monotonic() - warm_start
                    if time.monotonic() + warm_seconds > deadline:
                        record.update(safe=False, error="time budget exhausted during warmup")
                        records.append(record)
                        break
                    start = time.perf_counter()
                    timed_steps = 0
                    skipped = False
                    trial_budget = (deadline - time.monotonic()) / max(1, 12 - len(records))
                    for _ in range(5):
                        result = update(m, teacher, opt, stream.batch(batch, device), layer, tile)
                        torch.cuda.synchronize()
                        timed_steps += 1
                        skipped |= result["skipped"]
                        spent = time.perf_counter() - start
                        if skipped or spent + spent / timed_steps > trial_budget:
                            break
                    seconds = (time.perf_counter() - start) / timed_steps
                    mem = MemoryWatchdog.read_gpu_memory_gib(device)
                    ram = guard.check(device=None)["available_gib"]
                    peak = torch.cuda.max_memory_reserved() / 2**30
                    free = min(mem["free_vram_gib"], base["free_vram_gib"] -
                               max(0., peak - base["reserved_vram_gib"]))
                    record.update(timed_steps=timed_steps, tok_per_sec=batch * 512 / seconds, step_ms=1000 * seconds,
                                  peak_reserved_vram_gib=peak, peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30,
                                  free_vram_gib=free, available_ram_gib=ram,
                                  safe=free >= 2 and ram >= 4 and not skipped)
                except torch.OutOfMemoryError:
                    record.update(safe=False, error="GPU out of memory")
                finally:
                    m.zero_grad(set_to_none=True)
                    del opt
                    gc.collect()
                    torch.cuda.empty_cache()
                records.append(record)
                print(json.dumps(record), flush=True)
                if record.get("error"):
                    break
    best = max((r for r in records if r["safe"]), key=lambda r: r["tok_per_sec"], default=None)
    summary = dict(results=records, recommended=best, measured=len(records), planned=12)
    (a.output_dir / "pilot_bench.json").write_text(json.dumps(summary, indent=2))
    print("Recommended:", json.dumps(best), flush=True)


def train(m, t, layer, stream, a, guard, device, tok, datasets, start):
    latest = a.output_dir / "latest.pt"
    opt = optimizer(m, a)
    step = tokens = 0
    best = math.inf
    total = a.total_steps
    stat = (a.corpus_dir / "input_ids.int32").stat()
    identity = (str(a.corpus_dir.resolve()), stat.st_size, stat.st_mtime_ns, a.seed,
                str(a.model_dir.resolve()), layer, a.adapt_mode, a.lora_rank, a.batch_size,
                tuple((name, hashlib.sha256(data).hexdigest()) for name, data in datasets.items()),
                str(a.wiki_valid.resolve()), tuple(datasets), str(a.c4_valid))
    if a.resume:
        state = torch.load(latest, map_location="cpu", mmap=True, weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Resume dataset or training configuration changed")
        m.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        stream.epoch, stream.cursor = state["epoch"], state["cursor"]
        stream.shuffle()
        torch.set_rng_state(state["rng_state"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["device_rng_state"], device=device)
        step, tokens, best = state["step"], state["tokens_seen"], state["best"]
        total = total or state["total_steps"]
        del state
    elif latest.exists() or (a.output_dir / "metrics.jsonl").exists():
        raise FileExistsError("Use --resume or select a fresh --output-dir")

    m.config.save_json(a.output_dir / "photon_config.json")

    def save():
        guard.check(device=device)
        atomic_save(dict(model=m.state_dict(), optimizer=opt.state_dict(), step=step,
                         epoch=stream.epoch, cursor=stream.cursor, tokens_seen=tokens,
                         rng_state=torch.get_rng_state(), device_rng_state=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                         identity=identity, best=best, total_steps=total), latest)

    deadline = start + 60 * a.max_minutes
    next_eval = start + 60 * a.eval_every_minutes
    next_save = start + 60 * a.ckpt_every_minutes
    val = {"val_wt2_ppl": None, "val_c4_ppl": None}
    last_eval = None
    record = {}

    def assess():
        nonlocal best, last_eval
        opt.zero_grad(set_to_none=True)
        measured, score = evaluate(m, tok, datasets, a, step, device)
        val.update(measured)
        last_eval = step
        if score < best:
            guard.check(device=device)
            atomic_save(weights(m), a.output_dir / "best_weights.pt")
            best = score

    while time.monotonic() < deadline and (not a.total_steps or step < a.total_steps):
        guard.check(device=device)
        tick = time.monotonic()
        warm = max(20, math.ceil(a.warmup_frac * total))
        progress = min(1., max(0., (step + 1 - warm) / max(1, total - warm)))
        factor = (step + 1) / warm if step < warm else .55 + .45 * math.cos(math.pi * progress)
        for group in opt.param_groups:
            group["lr"] = group["peak"] * factor
        x = stream.batch(a.batch_size, device)
        metrics = update(m, t, opt, x, layer, a.loss_tile_size)
        if device.type == "cuda":
            torch.cuda.synchronize()
        duration = time.monotonic() - tick
        step += 1
        tokens += x.numel()
        if not a.total_steps and (step <= 5 or not total):
            total = step + max(0, int(.95 * (deadline - time.monotonic()) / duration))
        now = time.monotonic()
        if now >= next_eval or step == a.total_steps or now >= deadline:
            assess()
            next_eval = time.monotonic() + 60 * a.eval_every_minutes
        record = dict(step=step, total_steps=total, stage=2, rec=0., lr=a.lr_bridges * factor,
                      tok_per_sec=x.numel() / duration, elapsed_s=time.monotonic() - start,
                      tokens_seen=tokens, **metrics, **val)
        record.update(total_loss=metrics["loss"], ce_loss=metrics["ce"], kl_loss=metrics["kl"],
                      hidden_loss=metrics["hid"], recursive_loss=0.)
        for k, v in record.items():
            if isinstance(v, float) and not math.isfinite(v):
                record[k] = None
        append(a.output_dir / "metrics.jsonl", record)
        print(json.dumps(record), flush=True)
        if time.monotonic() >= next_save:
            save()
            next_save = time.monotonic() + 60 * a.ckpt_every_minutes
    if last_eval != step:
        assess()
        record.update(step=step, total_steps=total, stage=2, tokens_seen=tokens,
                      elapsed_s=time.monotonic()-start, **val)
        append(a.output_dir / "metrics.jsonl", record)
    save()
    del opt
    m.zero_grad(set_to_none=True)
    m.merge_lora()
    export = a.output_dir / "export_bf16"
    export.mkdir(exist_ok=True)
    replace(m.config, lora=LoRAConfig(enabled=False)).save_json(export / "photon_config.json")
    atomic_save(weights(m), export / "model_bf16.pt")
    summary = json.dumps(dict(step=step, max_steps=step, tokens_seen=tokens, best_mean_nll=best,
                              photon_post_distill_ppl=val["val_wt2_ppl"], validation=val,
                              elapsed_s=time.monotonic()-start), indent=2)
    (export / "summary.json").write_text(summary)
    (a.output_dir / "summary.json").write_text(summary)


def smoke(a):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.set_num_threads(1)
    torch.manual_seed(42)
    t = Qwen3ForCausalLM(Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, tie_word_embeddings=True)).eval().requires_grad_(False)
    a.num_local_dec_layers = 1
    x = torch.randint(0, 97, (8, 16))
    for a.adapt_mode in ("full", "lora"):
        m, layer = convert(t, a)
        calibrate(m, t, x, layer)
        opt = optimizer(m, a)
        for i in range(2):
            result = update(m, t, opt, x, layer, 8)
            assert not result["skipped"]
            norms = {name: sum(p.grad.float().square().sum().item() for p in module.parameters()
                               if p.grad is not None)**.5 for name, module in
                     [("bridge", m.chunkers), ("encoder", m.encoders[0].layers), ("decoder", m.decoders)]}
            assert all(v > 0 for v in norms.values())
            print(a.adapt_mode, i+1, sorted({g["name"] for g in opt.param_groups}), result["loss"], norms)


@contextmanager
def exclusive_gpu():
    lock = Path("/tmp/r9700-gpu-serial.lock")
    with lock.open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another process holds {lock}")
        yield  # Closing the descriptor releases the kernel lock even after an exception.


def main():
    a = arguments()
    if a.dry_run_unit:
        smoke(a)
        return
    if a.pilot_bench and a.device != "cuda":
        raise ValueError("--pilot-bench requires CUDA/ROCm telemetry")
    device = torch.device("cuda:0" if a.device == "cuda" else "cpu")
    with (exclusive_gpu() if device.type == "cuda" else nullcontext()):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        start = time.monotonic()
        guard = MemoryWatchdog()
        initial = guard.check("start", device)
        if device.type == "cuda" and initial["total_vram_gib"] - initial["free_vram_gib"] > 1.:
            raise SystemExit("GPU already has more than 1 GiB in use")
        torch.manual_seed(a.seed)
        path = a.corpus_dir / "input_ids.int32"
        stream = Stream(path, a.seed)
        if len(stream.data) < 8:
            raise ValueError("Calibration requires eight train sequences")
        a.output_dir.mkdir(parents=True, exist_ok=True)
        tok = AutoTokenizer.from_pretrained(a.model_dir, local_files_only=True)
        datasets = {} if a.pilot_bench else validation(a, tok, path)
        teacher = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                      local_files_only=True).to(device).eval().requires_grad_(False)
        model, layer = convert(teacher, a)
        guard.check(device=device)
        if not a.resume or a.pilot_bench:
            calibration_ids = torch.from_numpy(stream.data[stream.order[:8]]).to(device, torch.long)
            calibrate(model, teacher, calibration_ids, layer)
        if a.pilot_bench:
            pilot(model, teacher, layer, stream, a, guard, device, start + 180)
        else:
            train(model, teacher, layer, stream, a, guard, device, tok, datasets, start)


if __name__ == "__main__":
    main()
