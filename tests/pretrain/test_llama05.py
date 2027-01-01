"""Bloom 0.5 Llama-style model: counts, GQA, RoPE, training, and resume."""
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from bloom.pretrain.model import (
    Bloom, Config, browser_problems, build_model, init_model, is_llama, load_config, param_count,
)
from bloom.pretrain.model_llama import (
    LlamaAttention, LlamaConfig, apply_rope, init_llama, llama_param_count, rope_cos_sin,
)
from bloom.pretrain import train
from tests.pretrain.conftest import ROOT

CONFIG_05 = ROOT / "configs/bloom-0.5-355m.json"
CONFIG_04 = ROOT / "configs/bloom-0.4-200m.json"


def tiny_llama(**overrides):
    raw = dict(arch="llama", vocab_size=128, context=32, width=32, heads=4, kv_heads=2,
               head_dim=8, ffn=64, layers=2, rope_base=10000.0)
    raw.update(overrides)
    return LlamaConfig(**raw)


def test_05_config_has_exactly_355005440_parameters():
    cfg = load_config(CONFIG_05)
    assert is_llama(cfg)
    assert (cfg.vocab_size, cfg.context, cfg.width, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.ffn, cfg.layers) == (
        16384, 2048, 1024, 16, 4, 64, 2816, 30)
    with torch.device("meta"):
        model = build_model(cfg)
    n = sum(p.numel() for p in model.parameters())
    assert n == 355_005_440
    assert param_count(cfg) == 355_005_440
    assert llama_param_count(cfg) == 355_005_440
    assert model.head.weight is model.tokens.weight
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert not any(name.endswith("bias") for name, _ in model.named_parameters())


def test_04_config_still_loads_gpt2_style_and_counts_197655552():
    cfg = load_config(CONFIG_04)
    assert type(cfg) is Config
    assert not is_llama(cfg)
    assert (cfg.vocab_size, cfg.context, cfg.width, cfg.heads, cfg.layers) == (16384, 1024, 768, 12, 26)
    model = build_model(cfg)
    assert type(model) is Bloom
    assert sum(p.numel() for p in model.parameters()) == 197_655_552
    assert param_count(cfg) == 197_655_552
    assert browser_problems(cfg) == []
    assert "positions.weight" in model.state_dict()


def test_gqa_projection_shapes_and_repeat():
    cfg = tiny_llama()
    attn = LlamaAttention(cfg)
    assert tuple(attn.q_proj.weight.shape) == (cfg.heads * cfg.head_dim, cfg.width)
    assert tuple(attn.k_proj.weight.shape) == (cfg.kv_heads * cfg.head_dim, cfg.width)
    assert tuple(attn.v_proj.weight.shape) == (cfg.kv_heads * cfg.head_dim, cfg.width)
    assert tuple(attn.o_proj.weight.shape) == (cfg.width, cfg.heads * cfg.head_dim)
    x = torch.randn(2, 5, cfg.width)
    b, t, _ = x.shape
    k = attn.k_proj(x).view(b, t, cfg.kv_heads, cfg.head_dim).transpose(1, 2)
    repeated = k.repeat_interleave(cfg.heads // cfg.kv_heads, dim=1)
    assert tuple(repeated.shape) == (b, cfg.heads, t, cfg.head_dim)
    assert torch.equal(repeated[:, 0], k[:, 0])
    assert torch.equal(repeated[:, 1], k[:, 0])
    assert torch.equal(repeated[:, 2], k[:, 1])
    assert torch.equal(repeated[:, 3], k[:, 1])


def test_rope_position_zero_is_identity_and_relative():
    head_dim = 8
    cos, sin = rope_cos_sin(6, head_dim, 10000.0, "cpu", torch.float32)
    x = torch.randn(1, 2, 6, head_dim)
    y = apply_rope(x, cos[None, None], sin[None, None])
    assert torch.allclose(y[:, :, 0], x[:, :, 0], atol=1e-6)
    # A rotation preserves vector norms.
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    # Dot product of rotated vectors depends on the position difference.
    q = torch.randn(head_dim)
    k = torch.randn(head_dim)
    def rot(vec, pos):
        return apply_rope(vec.view(1, 1, 1, -1), cos[pos].view(1, 1, 1, -1), sin[pos].view(1, 1, 1, -1)).view(-1)
    d1 = torch.dot(rot(q, 2), rot(k, 4))
    d2 = torch.dot(rot(q, 1), rot(k, 3))
    assert torch.allclose(d1, d2, atol=1e-5)
    other = torch.dot(rot(q, 0), rot(k, 4))
    assert not torch.allclose(d1, other, atol=1e-4)
    cos_b, _ = rope_cos_sin(6, head_dim, 500000.0, "cpu", torch.float32)
    assert not torch.allclose(cos, cos_b)


def test_llama_is_causal():
    cfg = tiny_llama()
    model = init_llama(build_model(cfg), 7).eval()
    tokens = torch.randint(0, cfg.vocab_size, (1, 12))
    with torch.no_grad():
        base = model(tokens)
        changed = tokens.clone()
        changed[0, -1] = (changed[0, -1] + 1) % cfg.vocab_size
        alt = model(changed)
    assert torch.allclose(base[:, :-1], alt[:, :-1], atol=1e-5)
    assert not torch.allclose(base[:, -1], alt[:, -1], atol=1e-4)


def test_tiny_llama_forward_backward():
    cfg = tiny_llama()
    model = init_model(cfg, 3)
    tokens = torch.randint(0, cfg.vocab_size, (2, 16))
    logits = model(tokens[:, :-1])
    assert tuple(logits.shape) == (2, 15, cfg.vocab_size)
    loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert model.head.weight is model.tokens.weight


def _write_tiny_llama(path):
    Path(path).write_text(json.dumps({
        "arch": "llama", "vocab_size": 16384, "context": 32, "width": 32,
        "heads": 4, "kv_heads": 2, "head_dim": 8, "ffn": 64, "layers": 2,
    }))
    return path


def _args(cfg, data, out, *extra):
    return ["--config", str(cfg), "--tokenizer", str(data / "tokenizer.json"), "--data", str(data),
            "--out", str(out), "--total-tokens", str(8 * 4 * 32), "--micro-batch", "2", "--grad-accum", "2",
            "--warmup-steps", "2", "--device", "cpu", "--ckpt-every-steps", "4", "--eval-every-steps", "100",
            "--eval-windows", "1", "--log-every", "1", "--deterministic", *extra]


def _losses(capsys_text):
    out = []
    for line in capsys_text.splitlines():
        if line.startswith("step ") and "loss " in line:
            out.append(float(line.split("loss ")[1].split()[0]))
    return out


def test_llama_save_load_resume_matches_next_step_loss(sample_data, tmp_path, capsys):
    cfg = _write_tiny_llama(tmp_path / "llama.json")
    train.main(_args(cfg, sample_data, tmp_path / "full"))
    full = _losses(capsys.readouterr().out)
    train.main(_args(cfg, sample_data, tmp_path / "part", "--max-steps-this-session", "4"))
    capsys.readouterr()
    train.main(_args(cfg, sample_data, tmp_path / "part"))
    resumed = _losses(capsys.readouterr().out)
    assert len(full) >= 5
    assert resumed, "resumed session did not log a step"
    # The first logged step after resume is the next optimizer step.
    assert resumed[0] == full[4]
    assert resumed == full[4:]


def test_speedcheck_reports_both_contexts(sample_data, tmp_path):
    from bloom.pretrain import speedcheck
    cfg = _write_tiny_llama(tmp_path / "llama.json")
    report = tmp_path / "speed.json"
    rows = speedcheck.main([
        "--config", str(cfg), "--data", str(sample_data), "--tokenizer", str(sample_data / "tokenizer.json"),
        "--steps", "3", "--warmup-steps", "1", "--device", "cpu", "--contexts", "32,16",
        "--report", str(report),
    ])
    assert [r["context"] for r in rows] == [32, 16]
    assert all(r["tokens_per_second"] and r["tokens_per_second"] > 0 for r in rows)
    assert all(r["peak_mem_gb"] > 0 for r in rows)
    assert json.loads(report.read_text())[0]["context"] == 32
