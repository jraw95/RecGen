"""CPU integration tests. Set LLAMA_RECGEN to use a non-sibling build."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BINARY = Path(os.environ.get("LLAMA_RECGEN", ROOT.parent / "llama-cpp-recgen/build/bin/llama-recgen"))
CPU = dict(os.environ, ROCR_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from recgen import RecGenConfig, RecGenModel, TransformerBlockConfig

if BINARY.is_file():
    from convert_recgen_to_gguf import export_recgen_to_gguf, gguf


def toy(drafts=0, overlap=1, chunk=4, dim=256):
    common = dict(hidden_size=dim, intermediate_size=dim * 2, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=128, rope_theta=500000.0,
                  qk_norm=True, rms_norm_eps=1e-5)
    enc = TransformerBlockConfig(**common, num_layers=6, physical_layers=4, loop_norm_every=4,
                                 sliding_window=2, global_layer_indices=(1, 5))
    dec = TransformerBlockConfig(**common, num_layers=2)
    cfg = RecGenConfig(vocab_size=128, chunk_sizes=(chunk,), converter_prefix_lengths=(4,),
                       chunker_types=("linear",), encoder_embed_dim=dim, decoder_embed_dim=dim,
                       encoders=(enc,), decoders=(dec,), grounded_l1_recgen=True,
                       encoder_tap_layers=(1, 3, 4, 5), decoder_overlap_tokens=overlap,
                       use_token_adapter=True, token_adapter_type="swiglu_residual",
                       early_token_layers=2, mtp_draft_steps=drafts)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = RecGenModel(cfg).eval()
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.ndim == 1 and name.endswith(".weight"):
                    p.uniform_(0.7, 1.3)
                elif name == "start_overlap_embed" or ("down_proj" in name and "mlp" not in name):
                    p.normal_(std=0.04)
    return model


def run(*args):
    p = subprocess.run([str(BINARY), *map(str, args)], capture_output=True, env=CPU, timeout=60)
    if p.returncode:
        raise AssertionError(p.stderr.decode(errors="replace"))
    return p.stdout, dict(re.findall(r"(\w+)=([\d.e+-]+)", p.stderr.decode()))


@unittest.skipUnless(BINARY.is_file(), "Build llama-recgen or set LLAMA_RECGEN for native parity")
class GGUFParity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def decode(self, path, prompt, n, *options):
        dump = self.root / "logits.bin"
        out, stats = run("--model", path, "--tokens", ",".join(map(str, prompt)),
                         "--n-predict", n, "--temp", 0, "--ctx-chunks", 8,
                         "--kv-type", "f32", "--dump-logits", dump, "--bench", *options)
        ids = list(map(int, out.strip().split(b","))) if n else []
        self.assertEqual(len(ids), n)
        scores = np.fromfile(dump, dtype=np.float32).reshape(len(prompt) + n, -1)
        self.assertTrue(np.isfinite(scores).all())
        return ids, scores, stats

    @torch.no_grad()
    def parity(self, model, lengths, total, formats=("f32", "f16")):
        cfg = model.config
        for dtype in formats:
            path = export_recgen_to_gguf(model, self.root / f"{dtype}.gguf", outtype=dtype)
            reader = gguf.GGUFReader(path)
            self.assertEqual(reader.fields["general.architecture"].contents(), "nanbeige_recgen")
            names = [t.name for t in reader.tensors]
            self.assertEqual(sum(name.startswith("enc.") and name.endswith(".self_attn.q_proj.weight")
                                 for name in names), 4)
            self.assertNotIn("dec_embd.weight", names)
            for length in lengths:
                with self.subTest(dtype=dtype, prompt=length, mtp=cfg.mtp_draft_steps):
                    prompt = torch.arange(5, 5 + length).unsqueeze(0)
                    generated, _ = model.generate(prompt, total - length, temperature=0.0)
                    expected, state = model.score_stepwise(generated, mode="recgen")
                    args = path, prompt[0].tolist(), total - length
                    ids, scores, stats = self.decode(*args)
                    self.assertEqual(ids, generated[0, length:].tolist())
                    error = np.max(np.abs(scores - expected[0].numpy()))
                    print(dtype, "prompt", length, "mtp", cfg.mtp_draft_steps, "max_abs_diff", error, stats)
                    self.assertLess(error, 1e-4 if dtype == "f32" else 5e-2)
                    self.assertEqual(int(stats["coarse_kv_bytes"]), state.kv_cache.global_kv_bytes())
                    self.assertEqual(int(stats["coarse_kv_bytes"]),
                                     cfg.theoretical_global_kv_bytes(total, dtype_bytes=4))
                    self.assertEqual(int(stats["local_kv_bytes"]), cfg.theoretical_peak_local_kv_bytes(dtype_bytes=4))
                    self.assertEqual(int(stats["weight_bytes"]), sum(t.n_bytes for t in reader.tensors))
                    if cfg.mtp_draft_steps:
                        speculative, verified, counts = self.decode(*args, "--mtp")
                        self.assertGreater(int(counts["mtp_passes"]), 0)
                        self.assertEqual(speculative, ids)
                        np.testing.assert_allclose(verified, scores, atol=1e-4, rtol=0)

    def test_looped_hybrid_and_adapter(self):
        self.parity(toy(), (8, 10), 24)

    def test_mtp_three(self):
        self.parity(toy(3), (8, 10), 24)

    def test_no_overlap_short_chunks(self):
        self.parity(toy(1, overlap=0, chunk=3, dim=64), (1, 6), 15, ("f32",))

    def test_accept_all_drafts(self):
        model = toy(3, dim=64)
        with torch.no_grad():
            model.lm_head.weight.zero_()
        path = export_recgen_to_gguf(model, self.root / "accept.gguf")
        ids, _, stats = self.decode(path, [2, 4, 6, 8], 10, "--mtp")
        self.assertEqual(ids, [0] * 10)
        self.assertEqual(int(stats["mtp_accepted"]), 7)
        self.assertEqual(int(stats["mtp_proposed"]), 7)
        greedy, _ = run("--model", path, "--tokens", "2,4,6,8", "--n-predict", 10, "--mtp")
        self.assertEqual(list(map(int, greedy.split(b","))), ids)

    def test_quantization(self):
        model = toy(3)
        source = export_recgen_to_gguf(model.state_dict(), self.root / "model.gguf", model.config,
                                        outtype="f16")
        for fmt in ("q4_k_m", "q4_k_pro", "q8_0"):
            dest = self.root / f"{fmt}.gguf"
            run("--quantize", source, dest, fmt)
            types = {t.name: t.tensor_type.name for t in gguf.GGUFReader(dest).tensors}
            self.assertEqual(types["enc.0.self_attn.q_proj.weight"], "Q4_K" if fmt != "q8_0" else "Q8_0")
            for name in ("output.weight", "token_embd.weight"):
                self.assertEqual(types[name], "Q6_K" if fmt != "q8_0" else "Q8_0")
            for name in ("adapter.proj.weight", "converter.tap_projs.0.weight", "chunker.proj.weight"):
                self.assertEqual(types[name], "F16")
            self.assertEqual(types["output_norm.weight"], "F32")
            for layer in (0, 1):
                for proj in ("self_attn.q_proj", "mlp.down_proj"):
                    self.assertEqual(types[f"early.{layer}.{proj}.weight"],
                                     "Q5_K" if fmt == "q4_k_m" else "Q8_0")
            for stack in ("enc", "dec"):
                self.assertEqual(types[f"{stack}.1.mlp.down_proj.weight"],
                                 {"q4_k_m": "Q4_K", "q4_k_pro": "Q5_K", "q8_0": "Q8_0"}[fmt])
            self.assertEqual(types["mtp.boundary_heads.0.gate_proj.weight"],
                             "Q4_K" if fmt == "q4_k_m" else "Q8_0")
            args = dest, list(range(10)), 14
            ids, _, _ = self.decode(*args)
            self.assertEqual(self.decode(*args, "--mtp")[0], ids)
        for fmt in ("bf16", "q8_0"):
            dest = export_recgen_to_gguf(model, self.root / f"export-{fmt}.gguf", outtype=fmt)
            self.decode(dest, list(range(10)), 14)

    def test_batched_prefill_wrap_and_causality(self):
        path = export_recgen_to_gguf(toy(dim=64), self.root / "wrap.gguf")
        # A non-divisor of 256 forces both a ring wrap and a global KV bucket change mid-batch.
        prompt = [(i * 13 + 7) % 128 for i in range(4 * 269 + 2)]
        opts = ("--ctx-chunks", 280, "--threads", 2)
        serial, logits, stats = self.decode(path, prompt, 10, *opts, "--batch-chunks", 1)
        batched, scores, fast = self.decode(path, prompt, 10, *opts, "--batch-chunks", 19)
        self.assertEqual(batched, serial)
        error = np.max(np.abs(scores - logits))
        print("batched vs serial across ring wrap, max_abs_diff", error)
        np.testing.assert_allclose(scores, logits, atol=1e-5, rtol=0)
        self.assertLess(int(fast["graph_runs"]), int(stats["graph_runs"]) - 240)
        self.assertLess(int(fast["graph_builds"]), 20)
        changed = prompt.copy()
        changed[4 * 257] ^= 1
        _, altered, _ = self.decode(path, changed, 0, *opts, "--batch-chunks", 19)
        np.testing.assert_array_equal(altered[:4 * 257 + 1], scores[:4 * 257 + 1])

    def test_kv_precision_and_device_greedy(self):
        path = export_recgen_to_gguf(toy(3, dim=128), self.root / "kv.gguf")
        prompt = list(range(45))
        opts = ("--ctx-chunks", 50, "--threads", 2)
        expected, reference, base = self.decode(path, prompt, 15, *opts)
        args = ("--model", path, "--tokens", ",".join(map(str, prompt)), "--n-predict", 15,
                "--bench", *opts)
        for dtype, size, tol in (("f32", 4, 0), ("f16", 2, 0.005), ("q8_0", 34 / 32, 0.05)):
            with self.subTest(kv=dtype):
                flags = ("--kv-type", dtype, "--cpu-embd")
                ids, scores, stats = self.decode(path, prompt, 15, *opts, *flags)
                self.assertEqual(ids, expected)
                print(dtype, "KV vs f32, max_abs_diff", np.max(np.abs(scores - reference)))
                np.testing.assert_allclose(scores, reference, atol=tol, rtol=0)
                for key in ("coarse_kv_bytes", "coarse_capacity_bytes"):
                    self.assertEqual(int(stats[key]), int(base[key]) * size / 4)
                for key in ("local_kv_bytes", "local_capacity_bytes"):
                    self.assertEqual(int(stats[key]), int(base[key]) // (1 if dtype == "f32" else 2))
                self.assertEqual(int(stats["host_embedding_bytes"]), 128 * 128 * 4)
                for mtp in ((), ("--mtp",)):
                    out, counts = run(*args, *flags, *mtp, "--device", "CPU")
                    self.assertEqual(list(map(int, out.split(b","))), ids)
                    self.assertLess(int(counts["graph_builds"]), int(counts["graph_runs"]))
        default, stats = run(*args)
        self.assertEqual(list(map(int, default.split(b","))), expected)
        self.assertEqual(int(stats["local_kv_bytes"]), int(base["local_kv_bytes"]) // 2)
        self.assertEqual(int(stats["readback_bytes"]), 15 * 4)

    def test_power_of_two_prefill_and_tokens_file(self):
        path = export_recgen_to_gguf(toy(dim=64), self.root / "buckets.gguf")
        prompt = [(i * 13 + 7) % 128 for i in range(4 * 1024)]
        args = ("--model", path, "--ctx-chunks", 1027, "--threads", 2, "--bench")
        source = self.root / "tokens.txt"
        # Exceed the per-argument size limit without scoring a large context in CI.
        source.write_text(" " * 131072 + ",\n".join(" ".join(map(str, prompt[i:i + 8]))
                                                  for i in range(0, len(prompt), 8)) + "\n")
        file_args = (*args, "--tokens-file", source)
        _, pre = run(*file_args, "--n-predict", 0)
        self.assertEqual(int(pre["graph_runs"]), 4)
        self.assertEqual(int(pre["graph_builds"]), 3)
        ids, _ = run(*file_args, "--n-predict", 8)
        reference, _ = run(*args, "--tokens", ",".join(map(str, prompt)),
                           "--batch-chunks", 1, "--n-predict", 8)
        self.assertEqual(ids, reference)
        for invalid in ("", "4,-1", "5,128", "4,5oops"):
            source.write_text(invalid)
            with self.assertRaises(AssertionError):
                run(*file_args, "--n-predict", 0)

    def test_host_embedding_single_split(self):
        model = toy(3)
        for fmt in ("f32", "f16", "bf16", "q8_0", "q4_k_m"):
            with self.subTest(fmt=fmt):
                path = self.root / f"{fmt}.gguf"
                if fmt == "q4_k_m":
                    run("--quantize", self.root / "f16.gguf", path, fmt)
                else:
                    export_recgen_to_gguf(model, path, outtype=fmt)
                args = (path, list(range(10)), 12, "--threads", 2, "--mtp")
                expected, reference, _ = self.decode(*args)
                ids, scores, stats = self.decode(*args, "--cpu-embd")
                self.assertEqual(ids, expected)
                self.assertLess(np.max(np.abs(scores - reference)), 1e-6)
                self.assertEqual(int(stats["max_splits"]), 1)
                self.assertGreater(int(stats["host_embedding_bytes"]), 0)

    def test_suffix_draft_accept_and_rollback_without_mtp(self):
        model = toy(dim=64)
        path = export_recgen_to_gguf(model, self.root / "suffix.gguf")
        for offset in range(4):
            prompt = ([5, 6, 7, 8] * 4)[:12 + offset]
            args = (path, prompt, 16, "--threads", 2)
            expected, reference, _ = self.decode(*args)
            ids, scores, stats = self.decode(*args, "--suffix-draft")
            self.assertEqual(ids, expected)
            np.testing.assert_allclose(scores, reference, atol=1e-5, rtol=0)
            if offset < 3:
                self.assertGreater(int(stats["suffix_proposed"]), int(stats["suffix_accepted"]))
        args = ("--model", path, "--tokens", "0,0,9,7,0,0", "--n-predict", 96,
                "--bench", "--cpu-embd", "--threads", 2)
        plain, base = run(*args)
        drafted, stats = run(*args, "--suffix-draft")
        self.assertEqual(drafted, plain)
        self.assertGreater(int(stats["suffix_accepted"]), 0)
        self.assertGreater(int(stats["suffix_proposed"]), int(stats["suffix_accepted"]))
        self.assertLess(int(stats["graph_runs"]), int(base["graph_runs"]))
        self.assertEqual(int(stats["mtp_proposed"]), 0)
        sampling = ("--temp", "0.7", "--top-k", 8, "--top-p", "0.8", "--seed", 5)
        self.assertEqual(run(*args, *sampling, "--suffix-draft")[0], run(*args, *sampling)[0])

    def test_stdio_committed_prefix_and_divergence(self):
        (self.root / "tokenizer.json").write_text(json.dumps({
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2, "c": 3},
                      "merges": [["a", "b"]]}, "added_tokens": [],
        }))
        path = export_recgen_to_gguf(toy(dim=64), self.root / "stdio.gguf", base_model=self.root)
        args = [str(BINARY), "--model", str(path), "--serve-stdio", "--bench", "--device", "CPU",
                "--threads", "2", "--cpu-embd", "--suffix-draft", "--ctx-chunks", "300"]

        def serve(requests):
            lines = "".join(f"{n} 0 0 1 0 {s.encode().hex()}\n" for s, n in requests)
            result = subprocess.run(args, input=lines + "QUIT\n", capture_output=True, env=CPU,
                                    check=True, text=True, timeout=60)
            responses, pieces = [], []
            for line in result.stdout.splitlines():
                self.assertFalse(line.startswith("ERR"), line)
                if line.startswith("T "):
                    pieces.append(line[2:])
                if line.startswith("DONE "):
                    responses.append((pieces, line.split()[3:5]))
                    pieces = []
            self.assertEqual(len(responses), len(requests))
            return responses, list(map(int, re.findall(r"reused_chunks=(\d+)", result.stderr)))

        prefix = "ac" * 520
        requests = [(prefix, 1), (prefix + "c", 2), (prefix + "ccccc", 6),
                    (prefix[:-8] + "cccccccc", 5), ("acacacac", 6)]
        warm, reuse = serve(requests)
        self.assertEqual(reuse, [0, 260, 260, 0, 0])
        self.assertEqual(warm, [serve([req])[0][0] for req in requests])
        self.assertTrue(any(parts for parts, _ in warm))

        model = toy(dim=64)
        with torch.no_grad():
            model.lm_head.weight.zero_()
        export_recgen_to_gguf(model, path, base_model=self.root)
        generated, reuse = serve([("cccc", 4), ("ccccaaaac", 3)])
        self.assertEqual(reuse, [0, 2])
        self.assertEqual(generated[1], serve([("ccccaaaac", 3)])[0][0])

    def test_seeded_top_k_top_p_matches_full_logits(self):
        path = export_recgen_to_gguf(toy(3, dim=128), self.root / "sampling.gguf")
        args = ("--model", path, "--tokens", "2,5,8,7", "--n-predict", 18,
                "--temp", 0.7, "--top-k", 8, "--top-p", 0.8, "--seed", 5)
        reference, _ = run(*args, "--dump-logits", self.root / "sample.bin")
        sampled, stats = run(*args, "--bench")
        self.assertEqual(sampled, reference)
        self.assertEqual(int(stats["readback_bytes"]), 18 * 8 * (4 + 4))
        self.assertEqual(run(*args, "--mtp")[0], reference)
        self.assertEqual(run(*args, "--top-k", 1)[0], run(*args, "--temp", 0)[0])

    def test_early_metadata_independent_of_decoder(self):
        from convert_recgen_to_gguf import _metadata
        cfg = toy(dim=64).config
        cfg = replace(cfg, decoders=(replace(cfg.decoders[0], num_layers=10, physical_layers=6),))
        path = self.root / "meta.gguf"
        writer = gguf.GGUFWriter(path, "nanbeige_recgen")
        try:
            _metadata(writer, cfg)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()
        finally:
            writer.close()
        fields = gguf.GGUFReader(path).fields
        self.assertEqual(fields["nanbeige_recgen.early_n_layer_phys"].contents(), 2)
        self.assertEqual(fields["nanbeige_recgen.decoder_n_layer_phys"].contents(), 6)

    def test_stripped_checkpoint_and_prompt(self):
        from safetensors.torch import save_file
        model = toy(dim=64)
        state = model.state_dict()
        base = self.root / "base"
        base.mkdir()
        state.pop("enc_embed.weight")
        save_file({"model.embed_tokens.weight": state.pop("dec_embed.weight"),
                   "lm_head.weight": state.pop("lm_head.weight")}, base / "model.safetensors")
        (base / "config.json").write_text(json.dumps({"tie_word_embeddings": False}))
        (base / "tokenizer.json").write_text(json.dumps({
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": [["a", "b"]]},
            "added_tokens": [],
        }))
        ckpt = self.root / "best_nonembed_bf16.pt"
        config = self.root / "recgen_config.json"
        path = self.root / "restored.gguf"
        model.config.save_json(config)
        torch.save({k: v.bfloat16() for k, v in state.items()}, ckpt)
        subprocess.run([sys.executable, str(ROOT / "scripts/convert_recgen_to_gguf.py"),
                        "--ckpt", str(ckpt), "--recgen-config", str(config), "--base-model", str(base),
                        "--outtype", "f32", "--output", str(path)], env=CPU, check=True, timeout=60)
        dump = self.root / "prompt.bin"
        run("--model", path, "--prompt", "abab", "--n-predict", 6, "--kv-type", "f32", "--dump-logits", dump)
        scores = np.fromfile(dump, dtype=np.float32).reshape(8, -1)
        ids, token_scores, _ = self.decode(path, [2, 2], 6)
        np.testing.assert_array_equal(scores, token_scores)
        model.load_state_dict({k: v.bfloat16() for k, v in state.items()}, strict=False)
        expected, _ = model.score_stepwise(torch.tensor([[2, 2, *ids]]), mode="recgen")
        np.testing.assert_allclose(scores, expected[0].numpy(), atol=1e-4, rtol=0)

    @torch.no_grad()
    def test_nanbeige_schedule_packed_prefill(self):
        # Keep the 2:1 Q projection expansion, GQA ratio and logical schedule.
        cfg = toy(2, dim=192).config
        taps = (10, 21, 26, 33)
        common = dict(num_attention_heads=48, num_key_value_heads=8, head_dim=8,
                      rope_theta=120_000_000.0, qk_norm=False)
        enc = replace(cfg.encoders[0], **common, num_layers=34, physical_layers=22,
                      loop_norm_every=22, sliding_window=32, global_layer_indices=taps)
        dec = replace(cfg.decoders[0], **common, num_layers=10)
        cfg = replace(cfg, encoders=(enc,), decoders=(dec,), encoder_tap_layers=taps)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(27)
            model = RecGenModel(cfg).eval()
        prompt = torch.arange(134).remainder(cfg.vocab_size).unsqueeze(0)
        sequence, _ = model.generate(prompt, 14)
        expected = model(sequence).logits[0].numpy()
        model.pack_inference_projections()
        path = export_recgen_to_gguf(model, self.root / "packed.gguf")
        args = ("--model", path, "--ctx-chunks", 37, "--n-predict", 14, "--kv-type", "f32",
                "--tokens", ",".join(map(str, prompt[0].tolist())), "--bench")
        plain, stats = run(*args)
        self.assertEqual(list(map(int, plain.split(b","))), sequence[0, 134:].tolist())
        self.assertEqual(int(stats["coarse_kv_bytes"]), cfg.theoretical_global_kv_bytes(148, dtype_bytes=4))
        dump = self.root / "all.bin"
        verified, _ = run(*args, "--mtp", "--dump-logits", dump)
        self.assertEqual(plain, verified)
        scores = np.fromfile(dump, dtype=np.float32).reshape(expected.shape)
        error = np.max(np.abs(scores - expected))
        print("22 physical / 34 logical, max_abs_diff", error, stats)
        self.assertLess(error, 1e-4)

    @torch.no_grad()
    def test_partial_final_chunk_and_untied_embeddings(self):
        cfg = toy(1, overlap=0, chunk=2, dim=64).config
        enc = replace(cfg.encoders[0], loop_norm_every=None, partial_rotary_factor=0.5,
                      attention_bias=True, mlp_bias=True, o_proj_bias=True)
        cfg = replace(cfg, encoders=(enc,), encoder_tap_layers=(), use_token_adapter=False,
                      early_token_layers=0, tie_encoder_decoder_embeddings=False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9)
            model = RecGenModel(cfg).eval()
        path = export_recgen_to_gguf(model, self.root / "untied.gguf")
        prompt = [4, 17, 0]
        ids, scores, stats = self.decode(path, prompt, 10, "--mtp")
        sequence, _ = model.generate(torch.tensor([prompt]), 10)
        self.assertEqual(ids, sequence[0, len(prompt):].tolist())
        np.testing.assert_allclose(scores, model(sequence).logits[0].numpy(), atol=1e-4, rtol=0)
        self.assertEqual(int(stats["coarse_kv_bytes"]), cfg.theoretical_global_kv_bytes(13, dtype_bytes=4))
