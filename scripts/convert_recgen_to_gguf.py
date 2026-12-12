"""Export grounded, native L=1 RecGen weights for llama-recgen.

Requires gguf (or put llama.cpp/gguf-py on PYTHONPATH). Stripped checkpoints
use only the embedding and output tensors from the HF safetensors shards.
For text prompts provide the base tokenizer with --base-model. Nanbeige's
tokenizer.model requires sentencepiece. Without it, use a full checkpoint
and token IDs. Run with --help for CLI arguments.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.append(str(ROOT.parent / "llama-cpp-recgen" / "gguf-py"))
import gguf
from recgen import RecGenConfig, RecGenModel
from recgen.layers import LoRALinear, PackedLoRA

ARCH = "nanbeige_recgen"
Q = gguf.GGMLQuantizationType
FORMATS = {"f32": Q.F32, "f16": Q.F16, "bf16": Q.BF16, "q8_0": Q.Q8_0}
EMBED = {"enc_embed.weight": "token_embd.weight", "dec_embed.weight": "dec_embd.weight",
         "lm_head.weight": "output.weight"}


def _name(key):
    if key in EMBED:
        return EMBED[key]
    for old, new in (("encoders.0.", "enc."), ("early_token_decoder.", "early."),
                     ("decoders.0.", "dec."), ("converters.0.", "converter."),
                     ("chunkers.0.", "chunker."), ("dec_token_adapter.", "adapter."),
                     ("mtp_drafter.", "mtp."), ("final_norm.", "output_norm.")):
        if key.startswith(old):
            return new + key[len(old):].removeprefix("layers.")
    return key


def _metadata(writer, cfg):
    # Exclude source paths and non-inference training settings.
    data = cfg.to_dict()
    for key in ("source_model_name", "lora", "recursive_loss_weight"):
        data.pop(key)
    writer.add_string(f"{ARCH}.config", json.dumps(data, separators=(",", ":")))
    for name, value in {
        "vocab_size": cfg.vocab_size, "chunk_size": cfg.meta_block_size,
        "decoder_overlap_width": cfg.decoder_overlap_tokens,
        "converter_prefix_len": cfg.converter_prefix_lengths[0],
        "early_token_layers": cfg.early_token_layers, "mtp_draft_steps": cfg.mtp_draft_steps,
        "early_n_layer_phys": cfg.decoders[0].physical_layers or cfg.early_token_layers,
    }.items():
        writer.add_uint32(f"{ARCH}.{name}", value)
    writer.add_float32(f"{ARCH}.eps", cfg.rms_norm_eps)
    if cfg.encoder_tap_layers:
        writer.add_array(f"{ARCH}.encoder_tap_layers", list(cfg.encoder_tap_layers))
    for name, stack in (("encoder", cfg.encoders[0]), ("decoder", cfg.decoders[0])):
        prefix = f"{ARCH}.{name}_"
        for key, value in {
            "n_layer": stack.num_layers, "n_layer_phys": stack.effective_physical_layers,
            "dim": stack.hidden_size, "n_head": stack.num_attention_heads,
            "n_head_kv": stack.num_key_value_heads, "head_dim": stack.head_dim,
            "rotary_dim": stack.rotary_dim, "loop_norm_every": stack.loop_norm_every or 0,
            "sliding_window": stack.sliding_window or 0,
        }.items():
            writer.add_uint32(prefix + key, value)
        writer.add_float32(prefix + "rope_theta", stack.rope_theta)
        writer.add_float32(prefix + "eps", stack.rms_norm_eps)
        if stack.global_layer_indices:
            writer.add_array(prefix + "global_layers", list(stack.global_layer_indices))


def _base_dir(base, need_weights):
    path = Path(base)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download
    files = ["config.json", "tokenizer*", "added_tokens.json", "special_tokens_map.json",
             "merges.txt", "vocab.json", "model.safetensors.index.json"]
    path = Path(snapshot_download(str(base), allow_patterns=files))
    if need_weights:
        index = path / "model.safetensors.index.json"
        shards = {"model.safetensors"}
        if index.exists():
            shards = {v for k, v in json.loads(index.read_text())["weight_map"].items()
                      if k.endswith(("embed_tokens.weight", "lm_head.weight"))}
        snapshot_download(str(base), revision=path.name, allow_patterns=list(shards))
    return path


def _restore(state, path):
    from safetensors import safe_open
    found = {}
    for shard in path.glob("*.safetensors"):
        with safe_open(shard, framework="pt", device="cpu") as f:
            for key in f.keys():
                for kind in ("embed_tokens.weight", "lm_head.weight"):
                    if key.endswith(kind):
                        found[kind] = f.get_tensor(key)
    if "embed_tokens.weight" not in found and not {"enc_embed.weight", "dec_embed.weight"} <= state.keys():
        raise ValueError("Missing embed_tokens.weight in base model safetensors")
    for key in ("enc_embed.weight", "dec_embed.weight"):
        if key not in state:
            state[key] = found["embed_tokens.weight"]
    if "lm_head.weight" not in state:
        tied = json.loads((path / "config.json").read_text()).get("tie_word_embeddings", False)
        key = "embed_tokens.weight" if tied else "lm_head.weight"
        if key not in found:
            raise ValueError(f"Missing {key} in base model safetensors")
        state["lm_head.weight"] = found[key]


def _tokenizer(writer, path, size):
    tokens = [f"[PAD{i}]" for i in range(size)]
    kinds = [gguf.TokenType.UNUSED] * size
    scores = [-10000.0] * size
    raw = path / "tokenizer.json"
    tok = json.loads(raw.read_text()) if raw.exists() else {}
    spm = (path / "tokenizer.model").exists() or tok.get("model", {}).get("byte_fallback")
    if spm:
        vocab = (gguf.SentencePieceVocab if (path / "tokenizer.model").exists()
                 else gguf.LlamaHfVocab)(path)
        for i, (token, score, kind) in enumerate(vocab.all_tokens()):
            tokens[i], scores[i], kinds[i] = token, float(score), int(kind)
        writer.add_token_scores(scores)
        writer.add_tokenizer_model("llama")
        writer.add_tokenizer_pre("default")
    else:
        if tok.get("model", {}).get("type") != "BPE":
            raise ValueError("Expected a Nanbeige SentencePiece or Qwen byte-level BPE tokenizer")
        for token, i in tok["model"]["vocab"].items():
            tokens[i], kinds[i] = token, gguf.TokenType.NORMAL
        writer.add_tokenizer_model("gpt2")
        writer.add_tokenizer_pre("qwen2")
    extra = {t["id"]: t for t in tok.get("added_tokens", [])}
    config = path / "tokenizer_config.json"
    if config.exists():
        settings = json.loads(config.read_text())
        if settings.get("add_prefix_space") is not None:
            writer.add_add_space_prefix(settings["add_prefix_space"])
        extra.update({int(i): t for i, t in settings.get("added_tokens_decoder", {}).items()})
    for i, item in extra.items():
        tokens[i] = item["content"]
        kinds[i] = gguf.TokenType.CONTROL if item.get("special") else gguf.TokenType.USER_DEFINED
    writer.add_token_list(tokens)
    writer.add_token_types([int(k) for k in kinds])
    gguf.SpecialVocab(path, load_merges=not spm, n_vocab=size).add_to_gguf(writer)


def _unpack(cfg, state):
    """Undo RecGen training and inference packing without copying rows."""
    for key in list(state):
        if not key.endswith((".weight", ".bias")) or key.count(".") < 2:
            continue
        path, proj, suffix = key.rsplit(".", 2)
        if proj in ("qkv_proj", "_qkv_packed"):
            stack = cfg.encoders[0] if path.startswith("encoders.") else cfg.decoders[0]
            sizes = [h * stack.head_dim for h in (stack.num_attention_heads,
                                                 stack.num_key_value_heads, stack.num_key_value_heads)]
            parts = zip(("q_proj", "k_proj", "v_proj"), state.pop(key).split(sizes))
        elif proj in ("gate_up_proj", "_gate_up_packed"):
            parts = zip(("gate_proj", "up_proj"), state.pop(key).chunk(2))
        else:
            continue
        for name, value in parts:
            state[f"{path}.{name}.{suffix}"] = value


def _validate(cfg, state):
    # Check every physical tensor without allocating a second copy of the model.
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode():
        expected = RecGenModel(cfg).state_dict()
    if state.keys() != expected.keys():
        raise ValueError(f"Missing {expected.keys() - state.keys()}, unexpected {state.keys() - expected.keys()}")
    for key, t in state.items():
        if t.shape != expected[key].shape or not t.is_floating_point():
            raise ValueError(f"Bad tensor {key}: {t.shape} {t.dtype}, expected {expected[key].shape}")


def _storage(name, tensor, outtype):
    if tensor.ndim != 2 or name == "start_overlap_embed":
        return Q.F32
    if name.startswith(("enc.", "early.", "dec.")) or name in EMBED.values():
        if outtype != "q8_0" or tensor.shape[-1] % 32 == 0:
            return FORMATS[outtype]
    return Q.F32 if outtype == "f32" else Q.F16


def _convert(tensor, dtype):
    t = tensor.detach().cpu().contiguous()
    if dtype == Q.F32:
        return t.float().numpy()
    if dtype == Q.F16:
        return t.half().numpy()
    if dtype == Q.BF16:
        return t.bfloat16().view(torch.uint16).numpy()
    block, stride = gguf.GGML_QUANT_SIZES[dtype]
    result = np.empty((len(t), t.shape[1] // block * stride), dtype=np.uint8)
    for offset in range(0, len(t), 1024):
        result[offset:offset + 1024] = gguf.quantize(t[offset:offset + 1024].float().numpy(), dtype)
    return result


@torch.no_grad()
def export_recgen_to_gguf(model: RecGenModel | Mapping[str, torch.Tensor], output: str | Path,
                          config: RecGenConfig | None = None, *, outtype: str = "f32",
                          base_model: str | Path | None = None) -> Path:
    """Export a model or a merged state_dict plus config, preserving physical layer sharing."""
    if isinstance(model, RecGenModel):
        config = model.config
        state = dict(model.state_dict())
        for name, layer in model.named_modules():
            if isinstance(layer, (LoRALinear, PackedLoRA)):
                for key in list(state):
                    if key.startswith(name + "."):
                        del state[key]
                state[name + ".weight"] = layer.merged_weight()
                if layer.base.bias is not None:
                    state[name + ".bias"] = layer.base.bias
    else:
        state = dict(model)
    if (config is None or config.num_levels != 1 or not config.grounded_l1_recgen
            or config.backbone_mode != "native" or config.meta_block_size < 2
            or config.decoder_overlap_tokens > 1 or config.mtp_draft_steps > 3):
        raise ValueError("Expected native grounded L=1, C>=2, overlap 0/1 and at most 3 drafts")
    if any(stack.head_dim % 4 for stack in (*config.encoders, *config.decoders)):
        raise ValueError("ggml FlashAttention requires a head dimension divisible by four")
    if outtype not in FORMATS:
        raise ValueError(f"Unsupported outtype {outtype}")
    if config.tie_encoder_decoder_embeddings:
        if "dec_embed.weight" in state:
            state.setdefault("enc_embed.weight", state["dec_embed.weight"])
        elif "enc_embed.weight" in state:
            state["dec_embed.weight"] = state["enc_embed.weight"]
    if config.tie_word_embeddings and "dec_embed.weight" in state:
        state.setdefault("lm_head.weight", state["dec_embed.weight"])
    missing = EMBED.keys() - state.keys()
    base = _base_dir(base_model, bool(missing)) if base_model else None
    if missing:
        if not base:
            raise ValueError(f"Supply --base-model to restore {missing}")
        _restore(state, base)
    _unpack(config, state)
    _validate(config, state)
    if config.tie_encoder_decoder_embeddings:
        del state["dec_embed.weight"]
    output = Path(output)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    writer = gguf.GGUFWriter(temp, ARCH)
    try:
        _metadata(writer, config)
        file_type = "ALL_F32" if outtype == "f32" else "MOSTLY_" + outtype.upper()
        writer.add_file_type(getattr(gguf.LlamaFileType, file_type))
        if outtype == "q8_0":
            writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
        if base and any((base / name).exists() for name in ("tokenizer.json", "tokenizer.model")):
            _tokenizer(writer, base, config.vocab_size)
        plan = []
        for key, t in state.items():
            name = _name(key)
            dtype = _storage(name, t, outtype)
            block, stride = gguf.GGML_QUANT_SIZES[dtype]
            writer.add_tensor_info(name, t.shape, np.dtype("float32"), t.numel() // block * stride, dtype)
            plan.append((t, dtype))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for t, dtype in plan:
            writer.write_tensor_data(_convert(t, dtype))
        writer.close()
        temp.replace(output)
    finally:
        writer.close()
        temp.unlink(missing_ok=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--recgen-config", required=True, type=Path)
    parser.add_argument("--base-model")
    parser.add_argument("--outtype", choices=FORMATS, default="f16")
    parser.add_argument("--output", "--outfile", required=True, type=Path)
    args = parser.parse_args()
    if args.output.resolve() in (args.ckpt.resolve(), args.recgen_config.resolve()):
        parser.error("Output must be different from the checkpoint and config")
    state = torch.load(args.ckpt, map_location="cpu", mmap=True, weights_only=True)
    for key in ("model_state_dict", "state_dict", "model"):
        if key in state:
            state = state[key]
            break
    export_recgen_to_gguf(state, args.output, RecGenConfig.load_json(args.recgen_config),
                          outtype=args.outtype, base_model=args.base_model)


if __name__ == "__main__":
    main()
