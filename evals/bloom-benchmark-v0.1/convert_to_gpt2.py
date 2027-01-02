#!/usr/bin/env python3
"""Convert a Bloom GPT-2-style checkpoint (bloom.model.Bloom) to HF GPT2LMHeadModel.

Bloom uses torch TransformerEncoderLayer(norm_first=True, activation="gelu"): pre-norm,
exact (erf) GELU, learned positions, final LayerNorm, tied output head. GPT-2 is the same
layout except its default activation is the tanh approximation, so activation_function
is set to "gelu" (erf). Linear weights are transposed into GPT-2's Conv1D layout.
"""
import argparse, json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from tokenizers import Tokenizer


def convert(model_dir, weights, out_dir):
    model_dir, out_dir = Path(model_dir), Path(out_dir)
    raw = json.loads((model_dir / "config.json").read_text())
    sd = load_file(str(weights or model_dir / "model.safetensors"))
    cfg = GPT2Config(
        vocab_size=raw["vocab_size"], n_positions=raw["context"], n_ctx=raw["context"],
        n_embd=raw["width"], n_layer=raw["layers"], n_head=raw["heads"],
        activation_function="gelu", layer_norm_epsilon=1e-5,
        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
        bos_token_id=0, eos_token_id=0, tie_word_embeddings=True,
    )
    m = GPT2LMHeadModel(cfg)
    new = {
        "transformer.wte.weight": sd["tokens.weight"],
        "transformer.wpe.weight": sd["positions.weight"],
        "transformer.ln_f.weight": sd["norm.weight"],
        "transformer.ln_f.bias": sd["norm.bias"],
    }
    for i in range(raw["layers"]):
        s, d = "blocks.layers.%d." % i, "transformer.h.%d." % i
        new[d + "ln_1.weight"] = sd[s + "norm1.weight"]
        new[d + "ln_1.bias"] = sd[s + "norm1.bias"]
        new[d + "ln_2.weight"] = sd[s + "norm2.weight"]
        new[d + "ln_2.bias"] = sd[s + "norm2.bias"]
        new[d + "attn.c_attn.weight"] = sd[s + "self_attn.in_proj_weight"].t().contiguous()
        new[d + "attn.c_attn.bias"] = sd[s + "self_attn.in_proj_bias"]
        new[d + "attn.c_proj.weight"] = sd[s + "self_attn.out_proj.weight"].t().contiguous()
        new[d + "attn.c_proj.bias"] = sd[s + "self_attn.out_proj.bias"]
        new[d + "mlp.c_fc.weight"] = sd[s + "linear1.weight"].t().contiguous()
        new[d + "mlp.c_fc.bias"] = sd[s + "linear1.bias"]
        new[d + "mlp.c_proj.weight"] = sd[s + "linear2.weight"].t().contiguous()
        new[d + "mlp.c_proj.bias"] = sd[s + "linear2.bias"]
    missing, unexpected = m.load_state_dict(new, strict=False)
    missing = [k for k in missing if not k.endswith("attn.bias") and not k.endswith("masked_bias") and k != "lm_head.weight"]
    if missing or unexpected:
        raise RuntimeError("state dict mismatch: missing=%s unexpected=%s" % (missing, unexpected))
    m.tie_weights()
    out_dir.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(out_dir, safe_serialization=True)
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>",
                                   bos_token="<|endoftext|>", unk_token=None, pad_token="<|endoftext|>")
    fast.save_pretrained(out_dir)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    convert(a.model_dir, a.weights, a.out)
    print("wrote", a.out)
