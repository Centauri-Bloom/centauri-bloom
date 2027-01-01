"""Short speed and sanity check for Bloom 0.5.

Runs N optimizer steps at context 2048 and at context 1024 and reports tokens/sec,
peak memory, and whether the loss fell. Uploads nothing and does not write checkpoints.

    python -m bloom.pretrain.speedcheck --data DIR --tokenizer TOKENIZER.json

Defaults to configs/bloom-0.5-355m.json. Use a small --steps for a smoke test.
This is the tool for the roadmap's few-hour check, not a full training run.
"""
import argparse
import json
import math
import os
import resource
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import MixtureLoader
from .model import init_model, is_llama, load_config, param_count
from .schedule import lr_at


def _sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device.startswith("mps") and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _reset_peak(device):
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    elif device.startswith("mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def _peak_gb(device):
    if device.startswith("cuda"):
        return torch.cuda.max_memory_allocated(device) / 2**30, "cuda max_memory_allocated"
    if device.startswith("mps") and hasattr(torch.mps, "driver_allocated_memory"):
        return torch.mps.driver_allocated_memory() / 2**30, "mps driver_allocated_memory"
    # Linux ru_maxrss is kilobytes; it is the process peak, not a device allocator peak.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20, "cpu process peak RSS"


def run_one(cfg, context, data, device, steps, warmup, micro_batch, grad_accum, peak_lr, seed):
    if context > cfg.context:
        raise SystemExit(f"context {context} exceeds model context {cfg.context}")
    _reset_peak(device)
    torch.manual_seed(seed)
    model = init_model(cfg, seed).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != param_count(cfg):
        raise SystemExit(f"parameter count {n_params} != expected {param_count(cfg)}")
    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
        lr=peak_lr, betas=(0.9, 0.95),
    )
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loader = MixtureLoader(data, context, seed, micro_batch * grad_accum)
    tokens_per_step = micro_batch * grad_accum * context
    losses = []
    timed_steps = 0
    t_start = None
    model.train()
    for step in range(steps):
        if step == warmup:
            _sync(device)
            t_start = time.monotonic()
        lr = lr_at(step, max(steps, 1) * 4, peak_lr, max(1, warmup))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = loader.batch(step)
        x = torch.from_numpy(x).to(device)
        y = torch.from_numpy(y).to(device)
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for m in range(grad_accum):
            xs = x[m * micro_batch:(m + 1) * micro_batch]
            ys = y[m * micro_batch:(m + 1) * micro_batch]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(xs)
            loss = F.cross_entropy(logits.float().flatten(0, 1), ys.flatten()) / grad_accum
            scaler.scale(loss).backward()
            total += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        losses.append(total)
        if t_start is not None:
            timed_steps += 1
    _sync(device)
    secs = time.monotonic() - t_start if t_start is not None else float("nan")
    mem, mem_kind = _peak_gb(device)
    tps = tokens_per_step * timed_steps / secs if timed_steps and secs > 0 else None
    return {
        "context": context,
        "steps": steps,
        "timed_steps": timed_steps,
        "tokens_per_step": tokens_per_step,
        "tokens_per_second": tps,
        "seconds_per_step": secs / timed_steps if timed_steps else None,
        "peak_mem_gb": mem,
        "peak_mem_kind": mem_kind,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "loss_dropped": bool(losses) and losses[-1] < losses[0],
        "params": n_params,
        "device": device,
        "amp": "fp16" if use_amp else "fp32",
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(Path(__file__).resolve().parents[2] / "configs" / "bloom-0.5-355m.json"))
    p.add_argument("--data", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--warmup-steps", type=int, default=3)
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--peak-lr", type=float, default=6e-4)
    p.add_argument("--seed", type=int, default=1003)
    p.add_argument("--device", default=None)
    p.add_argument("--contexts", default="2048,1024")
    p.add_argument("--report", default=None)
    a = p.parse_args(argv)
    if a.steps <= a.warmup_steps:
        raise SystemExit("--steps must be greater than --warmup-steps")

    if a.device:
        device = a.device
    elif torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    cfg = load_config(a.config)
    if not is_llama(cfg):
        raise SystemExit("speedcheck expects a Llama-style config (arch llama)")
    tok_vocab = len(json.loads(Path(a.tokenizer).read_text())["model"]["vocab"])
    if tok_vocab != cfg.vocab_size:
        raise SystemExit("tokenizer vocab size does not match config")

    contexts = [int(x) for x in a.contexts.split(",") if x.strip()]
    rows = []
    for context in contexts:
        rec = run_one(cfg, context, a.data, device, a.steps, a.warmup_steps,
                      a.micro_batch, a.grad_accum, a.peak_lr, a.seed)
        rows.append(rec)
        tps = rec["tokens_per_second"]
        tps_s = f"{tps:,.0f}" if tps else "n/a"
        print(
            f"SPEEDCHECK context {context}: {tps_s} tok/s | peak mem {rec['peak_mem_gb']:.2f} GB "
            f"({rec['peak_mem_kind']}) | loss {rec['loss_first']:.3f} -> {rec['loss_last']:.3f} | "
            f"{rec['device']} {rec['amp']} | params {rec['params']:,}",
            flush=True,
        )
    if len(rows) == 2 and rows[0]["tokens_per_second"] and rows[1]["tokens_per_second"]:
        a0, a1 = rows[0], rows[1]
        ratio = a0["tokens_per_second"] / a1["tokens_per_second"]
        print(
            f"SPEEDCHECK context {a0['context']} / context {a1['context']} throughput ratio: {ratio:.3f}",
            flush=True,
        )
    if a.report:
        Path(a.report).write_text(json.dumps(rows, indent=2) + "\n")
    return rows


if __name__ == "__main__":
    main()
