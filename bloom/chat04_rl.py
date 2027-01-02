"""Bloom Chat 0.4 GRPO: verifiable arithmetic and GSM8K rewards, with a frozen parent as KL anchor.

Rebuilds the Chat 0.4 SFT split (Instruct mix v2) so the final validation loss uses the same windows.
Public downloads only. This module never uploads to Hugging Face.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from bloom.chat04 import ARCH_200M, CHAT_REPO, JARON_DATASET, JARON_FILE, JARON_V2_SHA, PARAMS_200M
from bloom.rft import CHAT_TEMPLATE, LOCKED_EVAL_SEED, format_ok, load_locked_eval, normalize_prompt, parse_final_number

ROOT = Path(__file__).resolve().parents[1]
PARENT_REVISION = "refs/pr/1"
PARENT_COMMIT = "8ff665cce91c17ed44793e2140d3b823b066bf5e"
PARENT_SHA = "2bcb4478e77f7324fe1752815092b5cabdfbc8a7964102b98f42d580334482f2"
TOKENIZER_SHA = "5f378a4af580b6ec5e14cb09fdd2022a04bff6a7a72459af9408695ff00a5f29"
SFT_SEED = 61083
SFT_RECIPE = "Instruct mix v2 (Jaron v2 + open)"
REVISIONS = {
    "Dolly-15k": "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
    "OpenAssistant OASST1": "fdf72ae0827c1cda404aff25b6603abec9e3399b",
    "GSM8K": "740312add88f781978c0658806c59bc2815b9866",
}
ARITH = ("multiplication", "subtraction_negative", "addition", "subtraction_nonnegative")
# Twenty prompt slots, consumed cyclically by every batch.
MIX = {
    "multiplication": 7,
    "subtraction_negative": 5,
    "addition": 1,
    "subtraction_nonnegative": 1,
    "word_problem": 1,
    "gsm8k": 3,
    "chat": 2,
}
CHAT_SOURCES = ("Dolly-15k", "OpenAssistant OASST1", "Jaron")
LIMITS = {**{k: 40 for k in ARITH}, "word_problem": 96, "chat": 112, "gsm8k": 224}


@dataclass
class Settings:
    steps: int = 1000
    prompts_per_step: int = 16
    group_size: int = 8
    temperature: float = 1.0
    lr: float = 3e-6
    min_lr_ratio: float = 0.25
    warmup_steps: int = 20
    beta: float = 0.05
    adaptive_kl: bool = True
    target_kl: float = 0.03
    aux_weight: float = 0.10
    chat_replay_weight: float = 0.05
    micro_batch: int = 8
    grad_clip: float = 1.0
    checkpoint_every: int = 100
    train_hours: float = 3.0
    gsm8k_eval: int = 100
    seed: int = 20270102


def log(*args):
    print(*args, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


# ------------------------------------------------------------------ decontamination

N = r"(-?\d+)"
PATTERNS = (
    (r"what is %s plus %s" % (N, N), "+", False),
    (r"add %s and %s" % (N, N), "+", False),
    (r"%s plus %s" % (N, N), "+", False),
    (r"what is %s minus %s" % (N, N), "-", False),
    (r"%s minus %s" % (N, N), "-", False),
    (r"subtract %s from %s" % (N, N), "-", True),
    (r"what is %s times %s" % (N, N), "*", False),
    (r"%s times %s" % (N, N), "*", False),
    (r"multiply %s by %s" % (N, N), "*", False),
    (r"(?:what is )?%s\s*([+*x×-])\s*%s(?:\s*=.*)?" % (N, N), None, False),
)


def arithmetic_key(prompt):
    """Canonical (operator, a, b) of a direct arithmetic question, independent of its wording."""
    p = normalize_prompt(prompt).replace("−", "-").replace("–", "-")
    for pattern, op, reverse in PATTERNS:
        m = re.fullmatch(pattern, p)
        if not m:
            continue
        if op is None:
            a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
            if op in ("x", "×"):
                op = "*"
        else:
            a, b = int(m.group(1)), int(m.group(2))
        if reverse:
            a, b = b, a
        if op in ("+", "*"):
            a, b = sorted((a, b))
        return op, a, b
    return None


def is_sft_validation(prompt):
    norm = normalize_prompt(prompt)
    return int(hashlib.sha256(norm.encode("utf-8")).hexdigest()[:8], 16) % 10 == 0


class Guard:
    """Blocks held-out prompts, reworded held-out arithmetic, and SFT validation prompts."""

    def __init__(self, heldout=()):
        self.prompts = set()
        self.facts = set()
        for p in heldout:
            self.add(p)

    def add(self, prompt):
        self.prompts.add(normalize_prompt(prompt))
        key = arithmetic_key(prompt)
        if key is not None:
            self.facts.add(key)

    def blocked(self, prompt):
        norm = normalize_prompt(prompt)
        if not norm or norm in self.prompts or is_sft_validation(prompt):
            return True
        key = arithmetic_key(prompt)
        return key is not None and key in self.facts


BENCH_PATH = Path("evals/bloom-benchmark-v0.1/bloom-benchmark-v0.1.json")


def benchmark(repo=ROOT):
    return json.loads((Path(repo) / BENCH_PATH).read_text())


# ------------------------------------------------------------------ prompt generation

NAMES = ("Sam", "Maya", "Leo", "Nia", "Omar", "Priya", "Jon", "Ana", "Kai", "Zoe")
ITEMS = ("marbles", "stickers", "cards", "books", "coins", "shells", "balloons", "cookies")


def generate_task(kind, rng):
    if kind == "multiplication":
        u = rng.random()
        if u < 0.30:
            a, b = rng.randint(2, 12), rng.randint(2, 12)
        elif u < 0.85:
            a, b = rng.randint(1, 80), rng.randint(1, 40)
        else:
            a, b = rng.randint(2, 99), rng.randint(2, 20)
        if rng.random() < 0.5:
            a, b = b, a
        op = "*"
    elif kind == "subtraction_negative":
        a = rng.randint(1, 40)
        b = rng.randint(a + 1, max(a + 1, 80))
        op = "-"
    elif kind == "subtraction_nonnegative":
        a = rng.randint(1, 80)
        b = rng.randint(1, min(a, 40))
        op = "-"
    elif kind == "addition":
        a, b = rng.randint(1, 80), rng.randint(1, 40)
        op = "+"
    elif kind == "word_problem":
        name, item = rng.choice(NAMES), rng.choice(ITEMS)
        a, b = rng.randint(2, 15), rng.randint(2, 12)
        u = rng.random()
        if u < 1 / 3:
            prompt = f"{name} has {a} boxes with {b} {item} in each box. How many {item} does {name} have?"
            gold = a * b
        elif u < 2 / 3:
            prompt = f"{name} has {a} {item} and gets {b} more. How many {item} does {name} have now?"
            gold = a + b
        else:
            b = rng.randint(1, a)
            prompt = f"{name} had {a} {item} and gave away {b}. How many {item} are left?"
            gold = a - b
        return {"kind": kind, "prompt": prompt, "gold": str(gold), "source": "generated",
                "demo": f"{gold}."}
    else:
        raise ValueError("Unknown generated task: " + kind)
    if op == "+":
        gold = a + b
        prompt = rng.choice((f"What is {a} plus {b}?", f"Add {a} and {b}."))
        demo = f"{a} + {b} equals {gold}."
    elif op == "-":
        gold = a - b
        prompt = rng.choice((f"What is {a} minus {b}?", f"Subtract {b} from {a}."))
        demo = f"{a} - {b} equals {gold}."
    else:
        gold = a * b
        prompt = rng.choice((f"What is {a} times {b}?", f"Multiply {a} by {b}."))
        demo = f"{a} times {b} equals {gold}."
    return {"kind": kind, "prompt": prompt, "gold": str(gold), "source": "generated", "demo": demo}


def final_number(text):
    if not isinstance(text, str):
        return None
    text = text.split("\nUser:")[0].replace("−", "-").replace("–", "-")
    return parse_final_number(text)


def gsm_answer(answer):
    if not isinstance(answer, str):
        return None
    if "####" in answer:
        answer = answer.rsplit("####", 1)[1]
    return final_number(answer)


class Sampler:
    def __init__(self, guard, gsm8k, chat, tok, seed):
        self.guard, self.gsm8k, self.chat, self.tok = guard, gsm8k, chat, tok
        self.rng = random.Random(seed)
        self.slots = []
        for kind, count in MIX.items():
            self.slots.extend([kind] * count)
        # Spread categories evenly through the cycle.
        self.rng.shuffle(self.slots)
        self.cursor = 0
        self.counts = Counter()
        self.used = set()

    def batch(self, n):
        out = []
        for _ in range(n):
            kind = self.slots[self.cursor % len(self.slots)]
            self.cursor += 1
            for _try in range(1000):
                if kind == "gsm8k":
                    task = dict(self.rng.choice(self.gsm8k))
                elif kind == "chat":
                    source = self.rng.choice(CHAT_SOURCES)
                    task = dict(self.rng.choice(self.chat[source]))
                else:
                    task = generate_task(kind, self.rng)
                if not self.guard.blocked(task["prompt"]):
                    break
            else:
                raise RuntimeError("Could not draw a training prompt outside the held-out sets: " + kind)
            norm = normalize_prompt(task["prompt"])
            self.used.add(norm)
            self.counts[kind if kind != "chat" else "chat:" + task["source"]] += 1
            out.append(task)
        return out


# ------------------------------------------------------------------ rewards

def repetitions(text, ids):
    flags = 0
    words = text.split()
    if len(words) >= 9:
        grams = [tuple(w.lower() for w in words[i:i + 3]) for i in range(len(words) - 2)]
        counts = Counter(grams)
        if max(counts.values()) >= 3 or (len(grams) >= 12 and len(counts) / len(grams) < 0.6):
            flags += 1
    lines = [x.strip().lower() for x in text.splitlines() if x.strip()]
    if len(lines) >= 2 and len(lines) != len(set(lines)):
        flags += 1
    if re.search(r"(.{4,}?)\1{2,}", text):
        flags += 1
    return min(flags, 2)


def score(task, text, ids, ended, eot=0):
    """Exact-answer reward; no credit for a numerically close answer."""
    text = (text or "").strip()
    kind = task["kind"]
    fmt = format_ok(text, task["prompt"])
    extra_turn = bool(re.search(r"(?m)^\s*(User|Assistant)\s*:|\bUser:", text)) or "<|endoftext|>" in text
    rambling = extra_turn
    norm_text = text.replace("−", "-").replace("–", "-")
    nums = re.findall(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", norm_text)
    if kind in ARITH:
        # A normal answer repeats the two operands and gives one result.
        if len(nums) > 3 or len(text.splitlines()) > 1:
            rambling = True
    elif kind == "word_problem":
        if len(text.splitlines()) > 4:
            rambling = True
    elif kind == "gsm8k":
        if text.count("####") > 1:
            rambling = True
        elif "####" in text:
            tail = text.rsplit("####", 1)[1].strip()
            if "\n" in tail or len(tail) > 30:
                rambling = True
    clean = bool(ended and ids and ids[-1] == eot and text and not rambling)
    rep = repetitions(text, ids)
    parts = {"exact": 0.0, "stop": 0.2 if clean else -0.2,
             "repetition": -0.25 * rep, "format": 0.0, "length": 0.0,
             "sign": 0.0}
    correct = None
    pred = None
    if kind == "chat":
        parts["stop"] = 0.3 if clean else -0.3
        parts["format"] = 0.3 if fmt else -0.3
        content = max(0, len(ids) - int(bool(ended)))
        if content == 0:
            parts["length"] = -0.5
        elif content < 16:
            # Ramp gradually so the chat prompts do not teach one-word replies.
            parts["length"] = -0.4 * (16 - content) / 16
        elif content > 96:
            parts["length"] = -min(0.3, 0.3 * (content - 96) / 48)
    else:
        pred = final_number(text)
        correct = bool(fmt and not extra_turn and pred is not None and pred == task["gold"])
        if kind in ARITH and len(nums) > 3:
            correct = False
        parts["exact"] = 1.0 if correct else 0.0
        parts["format"] = 0.0 if fmt else -0.3
        # A small signal for producing a negative result; the full reward still needs the exact answer.
        if kind == "subtraction_negative" and pred is not None and not correct and float(pred) < 0:
            parts["sign"] = 0.1
    return {"reward": sum(parts.values()), "correct": correct, "prediction": pred,
            "clean_stop": clean, "repetition": rep, "parts": parts}


# ------------------------------------------------------------------ data

def encode_prefix(tok, prompt):
    return tok.encode(CHAT_TEMPLATE.format(prompt=prompt)).ids


def build_prompts(repo, tok, context, raw, sft_validation, gsm_test):
    """Filter already-split training rows and return prompts plus a held-out guard."""
    locked = load_locked_eval(repo_dir=repo)
    bench = benchmark(repo)
    excluded = [i["prompt"] for i in locked["items"]]
    excluded += [i["prompt"] for i in bench["prompts"]]
    excluded += [r["question"] for r in gsm_test]
    excluded += list(sft_validation)
    guard = Guard(excluded)
    gsm = []
    seen = set()
    for q, a in raw.get("GSM8K", []):
        gold = gsm_answer(a)
        norm = normalize_prompt(q)
        if gold is None or guard.blocked(q) or norm in seen:
            continue
        if len(encode_prefix(tok, q)) + LIMITS["gsm8k"] > context:
            continue
        # Prefer problems whose worked solution can finish within the rollout limit.
        if len(tok.encode(" " + a).ids) + 1 > LIMITS["gsm8k"]:
            continue
        seen.add(norm)
        gsm.append({"kind": "gsm8k", "prompt": q, "gold": gold, "source": "GSM8K"})
    chat = {}
    for name in CHAT_SOURCES:
        pool, seen_chat = [], set()
        for q, a in raw.get(name, []):
            norm = normalize_prompt(q)
            if guard.blocked(q) or norm in seen_chat:
                continue
            if len(encode_prefix(tok, q)) + LIMITS["chat"] > context:
                continue
            # Avoid very long copied contexts and commands that require exact terse output.
            if len(encode_prefix(tok, q)) > 160:
                continue
            if a.count(" ") < 3:
                continue
            seen_chat.add(norm)
            pool.append({"kind": "chat", "prompt": q, "gold": None, "source": name, "demo": a})
        chat[name] = pool
    missing = (["GSM8K"] if not gsm else []) + [n for n in CHAT_SOURCES if not chat[n]]
    if missing:
        raise RuntimeError("No usable RL prompts for: " + ", ".join(missing))
    return guard, gsm, chat


def fixed_gsm_eval(gsm_test, tok, context, n):
    indices = list(range(len(gsm_test)))
    random.Random(20270103).shuffle(indices)
    chosen = []
    for i in indices:
        row = gsm_test[i]
        if len(encode_prefix(tok, row["question"])) + LIMITS["gsm8k"] > context:
            continue
        gold = gsm_answer(row["answer"])
        if gold is not None:
            chosen.append({"index": i, "prompt": row["question"], "answer": gold})
        if len(chosen) >= n:
            break
    return chosen


def download_parent(out):
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=False)
    info = api.model_info(CHAT_REPO, revision=PARENT_REVISION)
    if info.sha != PARENT_COMMIT:
        # The requested PR moved; use the recorded immutable commit only after checking below.
        log("Note:", PARENT_REVISION, "now points to", info.sha, "- using pinned commit", PARENT_COMMIT)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("model.safetensors", "config.json", "tokenizer.json", "metrics.json"):
        src = hf_hub_download(CHAT_REPO, name, revision=PARENT_COMMIT, token=False)
        shutil.copyfile(src, out / name)
    if sha256(out / "model.safetensors") != PARENT_SHA:
        raise RuntimeError("Parent weights do not match the released Bloom Chat 0.4 checkpoint.")
    if sha256(out / "tokenizer.json") != TOKENIZER_SHA:
        raise RuntimeError("Parent tokenizer hash mismatch.")
    return out


def load_public_data(repo, tok, cfg, eot, work):
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    import torch
    from bloom import trainer_data as td

    jaron = Path(hf_hub_download(JARON_DATASET, JARON_FILE, repo_type="dataset", token=False))
    if sha256(jaron) != JARON_V2_SHA:
        raise RuntimeError("Jaron instruction file hash mismatch.")
    raw = {}

    def loader(name, tokenizer, context, end):
        spec = td.INSTRUCT_SOURCES[name]
        revision = REVISIONS[name]
        log("Loading:", spec["repo"], revision)
        data = load_dataset(spec["repo"], spec["subset"], split=spec["split"], revision=revision, token=False)
        converted = td.convert_instruct_source(name, data)
        filtered = td.filter_pairs(converted, tokenizer, context, end)
        raw[name] = td.instruction_pairs(filtered)
        meta = {"name": name, "dataset": spec["repo"], "subset": spec["subset"], "split": spec["split"],
                "revision": revision, "license_note": spec["license_note"],
                "dataset_card": "https://huggingface.co/datasets/" + spec["repo"]}
        return filtered, meta

    train, val, sources, meta = td.prepare_instruct_mix(
        tok, cfg.context, eot, SFT_SEED, str(jaron), source_loader=loader, recipe=SFT_RECIPE)
    order = torch.randperm(len(val), generator=torch.Generator().manual_seed(SFT_SEED)).tolist()[:256]
    windows = [(val[i][0].clone(), val[i][1].clone()) for i in order]
    # Keep a short fixed prefix of each source's validation windows for diagnostic per-source losses.
    source_windows = {}
    for name, ds in sources.items():
        source_windows[name] = [(ds[i][0].clone(), ds[i][1].clone()) for i in range(min(32, len(ds)))]
    del train, val, sources
    gc.collect()

    raw["Jaron"] = td.instruction_pairs(td.filter_pairs(td.load_jaron_rows(jaron), tok, cfg.context, eot))
    validation = [q for _, (_, va) in raw.items() for q, _ in va]
    train_raw = {name: tr for name, (tr, _) in raw.items()}
    gsm_test = load_dataset("openai/gsm8k", "main", split="test", revision=REVISIONS["GSM8K"], token=False)
    gsm_test = [{"question": r["question"], "answer": r["answer"]} for r in gsm_test]
    guard, gsm, chat = build_prompts(repo, tok, cfg.context, train_raw, validation, gsm_test)
    del jaron, raw, train_raw, validation
    gc.collect()
    return {"guard": guard, "gsm8k": gsm, "chat": chat, "windows": windows,
            "source_windows": source_windows, "sft_meta": meta, "gsm_test": gsm_test}


def window_hash(windows):
    h = hashlib.sha256()
    for x, y in windows:
        import torch
        n = int(torch.where(y != -100)[0].max()) + 1
        h.update(x[:n].numpy().tobytes())
        h.update(y[:n].numpy().tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------ model and generation

def load_model(folder, device, weights=None):
    from safetensors.torch import load_file
    from bloom.model import Bloom, Config
    folder = Path(folder)
    raw = json.loads((folder / "config.json").read_text())
    cfg = Config(**{k: raw[k] for k in ARCH_200M})
    model = Bloom(cfg)
    model.load_state_dict(load_file(str(weights or folder / "model.safetensors")), strict=True)
    return model.to(device).eval(), cfg


def persist(model, path):
    """Atomic SafeTensors snapshot with a cloned tied output head."""
    import torch
    from safetensors.torch import save_file
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state, seen = {}, set()
    with torch.no_grad():
        for k, v in model.state_dict().items():
            t = v.detach().to("cpu").contiguous()
            key = (t.data_ptr(), tuple(t.shape))
            if key in seen or v.device.type == "cpu":
                t = t.clone()
            seen.add(key)
            state[k] = t
        for k, t in state.items():
            if not torch.isfinite(t).all():
                raise RuntimeError("Refusing to save nonfinite weights: " + k)
        tmp = path.with_name(path.name + ".tmp")
        save_file(state, str(tmp))
        tmp.replace(path)
    return sha256(path)



def hidden_states(model, x):
    import torch
    n = x.shape[1]
    if not 1 <= n <= model.config.context:
        raise ValueError("sequence exceeds context")
    pos = torch.arange(n, device=x.device)
    h = model.tokens(x) + model.positions(pos)
    mask = torch.ones(n, n, device=x.device, dtype=torch.bool).triu(1)
    return model.norm(model.blocks(h, mask=mask, is_causal=True))


def completion_logprobs(model, samples, eot, device, temperature=1.0):
    """Log-probabilities of completion tokens only (including EOS), in padded [B, T] form."""
    import torch
    from torch.nn import functional as F
    seqs = [s["prefix"] + s["ids"] for s in samples]
    width = max(len(q) for q in seqs) - 1
    x = torch.full((len(seqs), width), eot, dtype=torch.long)
    rows, cols, targets, out_cols = [], [], [], []
    for r, (s, q) in enumerate(zip(samples, seqs)):
        x[r, :len(q) - 1] = torch.tensor(q[:-1])
        start = len(s["prefix"]) - 1
        for j, token in enumerate(s["ids"]):
            rows.append(r)
            cols.append(start + j)
            targets.append(token)
            out_cols.append(j)
    dev = device
    amp = str(device).startswith("cuda")
    x = x.to(dev)
    rr = torch.tensor(rows, dtype=torch.long, device=dev)
    cc = torch.tensor(cols, dtype=torch.long, device=dev)
    yy = torch.tensor(targets, dtype=torch.long, device=dev)
    oo = torch.tensor(out_cols, dtype=torch.long, device=dev)
    with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
        h = hidden_states(model, x)
        logits = model.head(h[rr, cc])
    lp = -F.cross_entropy(logits.float() / temperature, yy, reduction="none")
    width_out = max(len(s["ids"]) for s in samples)
    result = torch.zeros((len(samples), width_out), dtype=lp.dtype, device=dev)
    result = result.index_put((rr, oo), lp)
    mask = torch.zeros((len(samples), width_out), dtype=torch.float32, device=dev)
    mask[rr, oo] = 1.0
    return result, mask
 
def generate(model, prefixes, n, max_new, temperature, eot, device, seed=None, fp16=False, token_budget=None):
    """Batched KV-cached generation across prompts of different lengths.

    Prompts are left-padded; each token keeps its own absolute position and padding is masked out.
    """
    import torch
    from torch.nn import functional as F

    model.eval()
    if not prefixes:
        return []
    use_amp = bool(fp16 and str(device).startswith("cuda"))
    token_budget = token_budget or (24576 if use_amp else 12288)
    limits = [int(max_new)] * len(prefixes) if isinstance(max_new, int) else [int(v) for v in max_new]
    context = model.config.context
    results = [[None for _ in range(n)] for _ in prefixes]
    rows = []
    for i, p in enumerate(prefixes):
        p = list(p) or [eot]
        if len(p) >= context:
            p = p[-(context - 1):]
        budget = max(1, min(limits[i], context - len(p)))
        for k in range(n):
            rows.append((i, k, p, budget))
    rows.sort(key=lambda r: (r[3], len(r[2])))
    gen = torch.Generator(device=device).manual_seed(int(seed)) if seed is not None else None

    chunks, current, cap = [], [], 0
    for row in rows:
        new_cap = max(cap, len(row[2]) + row[3])
        if current and (len(current) >= 256 or (len(current) + 1) * new_cap > token_budget):
            chunks.append(current)
            current = []
            new_cap = len(row[2]) + row[3]
        current.append(row)
        cap = new_cap
    if current:
        chunks.append(current)

    layers = model.blocks.layers
    heads = layers[0].self_attn.num_heads
    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        for chunk in chunks:
            b = len(chunk)
            p_len = max(len(r[2]) for r in chunk)
            total = p_len + max(r[3] for r in chunk)
            x = torch.full((b, p_len), eot, dtype=torch.long, device=device)
            valid = torch.zeros((b, total), dtype=torch.bool, device=device)
            pos = torch.zeros((b, p_len), dtype=torch.long, device=device)
            for j, (_, _, p, _) in enumerate(chunk):
                pad = p_len - len(p)
                x[j, pad:] = torch.tensor(p, device=device)
                valid[j, pad:p_len] = True
                pos[j, pad:] = torch.arange(len(p), device=device)
            lengths = torch.tensor([len(r[2]) for r in chunk], device=device)
            budgets = torch.tensor([r[3] for r in chunk], device=device)
            done = torch.zeros(b, dtype=torch.bool, device=device)
            ended = torch.zeros(b, dtype=torch.bool, device=device)
            outputs = torch.full((b, total - p_len), eot, dtype=torch.long, device=device)
            produced = torch.zeros(b, dtype=torch.long, device=device)
            idx = torch.arange(b, device=device)
            cache = [None] * len(layers)

            for t in range(total - p_len):
                if t == 0:
                    cur, cur_pos, end = x, pos, p_len
                    causal = torch.ones((p_len, p_len), dtype=torch.bool, device=device).tril()
                    attn_mask = causal[None, None, :, :] & valid[:, None, None, :p_len]
                    # Padding queries have no real key before them; let them attend to themselves.
                    diag = torch.eye(p_len, dtype=torch.bool, device=device)[None, None, :, :]
                    attn_mask = attn_mask | (~valid[:, None, :p_len, None] & diag)
                else:
                    cur = outputs[idx, t - 1:t]
                    cur_pos = (lengths[idx] + t - 1).clamp(max=context - 1).unsqueeze(1)
                    end = p_len + t
                    valid[:, end - 1] = True
                    attn_mask = valid[:, None, None, :end]

                h = model.tokens(cur) + model.positions(cur_pos)
                nb, steps, width = h.shape
                hd = width // heads
                for li, layer in enumerate(layers):
                    attn = layer.self_attn
                    qkv = F.linear(layer.norm1(h), attn.in_proj_weight, attn.in_proj_bias)
                    q, k, v = (a.reshape(nb, steps, heads, hd).transpose(1, 2) for a in qkv.chunk(3, dim=-1))
                    if t == 0:
                        cache[li] = (torch.empty((nb, heads, total, hd), dtype=k.dtype, device=device),
                                     torch.empty((nb, heads, total, hd), dtype=v.dtype, device=device))
                    start = end - steps
                    ck, cv = cache[li]
                    ck[:, :, start:end] = k.to(ck.dtype)
                    cv[:, :, start:end] = v.to(cv.dtype)
                    o = F.scaled_dot_product_attention(q, ck[:, :, :end].to(q.dtype),
                                                       cv[:, :, :end].to(v.dtype),
                                                       attn_mask=attn_mask)
                    o = o.transpose(1, 2).reshape(nb, steps, width)
                    h = h + attn.out_proj(o)
                    h = h + layer.linear2(layer.activation(layer.linear1(layer.norm2(h))))
                logits = model.head(model.norm(h[:, -1])).float()
                if temperature <= 0:
                    nxt = logits.argmax(dim=-1)
                else:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    nxt = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
                live = ~done[idx]
                outputs[idx, t] = torch.where(live, nxt, torch.full_like(nxt, eot))
                produced[idx] += live.long()
                eos = live & (nxt == eot)
                ended[idx] |= eos
                done[idx] |= eos | (produced[idx] >= budgets[idx])

                remaining = ~done[idx]
                left = int(remaining.sum())
                if left == 0:
                    break
                current_n = len(idx)
                if left < current_n and (current_n - left) >= max(4, current_n // 3):
                    keep = torch.nonzero(remaining, as_tuple=False).squeeze(1)
                    idx = idx[keep]
                    valid = valid[keep]
                    cache = [(a[keep], c[keep]) for a, c in cache]
            out_cpu = outputs.cpu().tolist()
            prod_cpu = produced.cpu().tolist()
            end_cpu = ended.cpu().tolist()
            for j, (i, k, _, _) in enumerate(chunk):
                results[i][k] = {"ids": out_cpu[j][:prod_cpu[j]], "ended": bool(end_cpu[j])}
            del cache
    return results


def decode(tok, ids, eot):
    return tok.decode([i for i in ids if i != eot])



# ------------------------------------------------------------------ training

def advantages(rewards):
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
    if std < 1e-6:
        return [0.0] * len(rewards)
    scale = max(std, 0.25)
    return [max(-3.0, min(3.0, (r - mean) / scale)) for r in rewards]


def microbatches(samples, size, max_tokens=1600):
    ordered = sorted(samples, key=lambda s: len(s["prefix"]) + len(s["ids"]))
    out, cur = [], []
    for s in ordered:
        width = len(s["prefix"]) + len(s["ids"])
        if cur and (len(cur) >= size or (len(cur) + 1) * width > max_tokens):
            out.append(cur)
            cur = []
        cur.append(s)
    if cur:
        out.append(cur)
    return out


def learning_rate(step, settings, progress=None):
    if step <= settings.warmup_steps:
        return settings.lr * step / max(1, settings.warmup_steps)
    if progress is None:
        progress = (step - settings.warmup_steps) / max(1, settings.steps - settings.warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return settings.lr * (settings.min_lr_ratio + (1.0 - settings.min_lr_ratio) * cosine)


def demonstration(task, prefix, tok, eot, limit):
    demo = task.get("demo")
    if not demo:
        return None
    ids = tok.encode(" " + demo).ids + [eot]
    if len(ids) > limit:
        return None
    return {"prefix": prefix, "ids": ids}


def save_checkpoint(model, opt, scaler, out, step, beta, sampler):
    import torch
    folder = Path(out) / "checkpoints"
    folder.mkdir(parents=True, exist_ok=True)
    weights = folder / ("checkpoint-step-%06d.safetensors" % step)
    digest = persist(model, weights)
    state = {"step": step, "beta": beta, "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
             "sampler_rng": sampler.rng.getstate(), "sampler_cursor": sampler.cursor,
             "torch_rng": torch.get_rng_state()}
    tmp = folder / "optimizer.tmp"
    torch.save(state, tmp)
    tmp.replace(folder / "optimizer.pt")
    write_json(folder / "latest.json", {"step": step, "weights": weights.name, "weights_sha256": digest,
                                        "optimizer": "optimizer.pt"})
    old = sorted(folder.glob("checkpoint-step-*.safetensors"))
    for p in old[:-2]:
        p.unlink()
    log("Checkpoint saved:", weights)


def train(model, ref, tok, eot, data, settings, out, device, ref_device, started):
    import torch
    from concurrent.futures import ThreadPoolExecutor

    sampler = Sampler(data["guard"], data["gsm8k"], data["chat"], tok, settings.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=settings.lr, betas=(0.9, 0.99), weight_decay=0.0)
    cuda = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=cuda, init_scale=1024.0)
    beta = settings.beta
    history = []
    updates = 0
    stopped = "completed"
    train_start = time.monotonic()
    last_saved = 0
    pool = ThreadPoolExecutor(max_workers=1) if ref_device != device else None

    def reference(chunks):
        values = []
        with torch.no_grad():
            for chunk in chunks:
                lp, _ = completion_logprobs(ref, chunk, eot, ref_device, settings.temperature)
                values.append(lp.to(device))
        return values

    step = 0
    try:
        for step in range(1, settings.steps + 1):
            elapsed = time.monotonic() - started
            if settings.train_hours and step > 1:
                recent = [h["seconds"] for h in history[-10:]]
                expected = sum(recent) / len(recent) if recent else 0
                if elapsed + expected >= settings.train_hours * 3600:
                    stopped = "time budget"
                    step -= 1
                    log("Stopping training at the time budget after step", step)
                    break
            t0 = time.monotonic()
            tasks = sampler.batch(settings.prompts_per_step)
            prefixes = [encode_prefix(tok, t["prompt"]) for t in tasks]
            model.eval()
            gens = generate(model, prefixes, settings.group_size, [LIMITS[t["kind"]] for t in tasks],
                            settings.temperature, eot, device, seed=settings.seed * 1000 + step, fp16=cuda)
            samples, aux, replay = [], [], []
            per_kind = defaultdict(lambda: {"n": 0, "correct": 0, "reward": 0.0, "clean": 0})
            active = 0
            for task, prefix, group in zip(tasks, prefixes, gens):
                scored = []
                for g in group:
                    text = decode(tok, g["ids"], eot).strip()
                    scored.append(score(task, text, g["ids"], g["ended"], eot))
                adv = advantages([s["reward"] for s in scored])
                active += int(any(a != 0 for a in adv))
                weight_scale = 0.5 if task["kind"] == "chat" else 1.0
                for g, a in zip(group, adv):
                    samples.append({"prefix": prefix, "ids": g["ids"], "adv": a * weight_scale})
                for s in scored:
                    d = per_kind[task["kind"]]
                    d["n"] += 1
                    d["correct"] += int(bool(s["correct"]))
                    d["reward"] += s["reward"]
                    d["clean"] += int(s["clean_stop"])
                if task["kind"] in ("multiplication", "subtraction_negative", "word_problem"):
                    if not any(s["correct"] for s in scored):
                        d = demonstration(task, prefix, tok, eot, LIMITS[task["kind"]])
                        if d:
                            aux.append(d)
                elif task["kind"] == "chat":
                    d = demonstration(task, prefix, tok, eot, LIMITS["chat"])
                    if d:
                        replay.append(d)
            t_gen = time.monotonic() - t0

            chunks = microbatches(samples, settings.micro_batch)
            futures = [pool.submit(reference, [chunk]) for chunk in chunks] if pool else None
            refs = None if futures else reference(chunks)

            span = max(1, settings.steps - settings.warmup_steps)
            progress = (step - settings.warmup_steps) / span
            if settings.train_hours:
                # Training may end on the clock before the step ceiling; decay with whichever is further along.
                clock = (time.monotonic() - started) / (settings.train_hours * 3600)
                progress = max(progress, clock)
            lr = learning_rate(step, settings, progress if step > settings.warmup_steps else None)
            for group in opt.param_groups:
                group["lr"] = lr
            model.train()
            opt.zero_grad(set_to_none=True)
            kl_sum, token_sum = 0.0, 0
            for ci, chunk in enumerate(chunks):
                lp, mask = completion_logprobs(model, chunk, eot, device, settings.temperature)
                ref_lp = futures[ci].result()[0] if futures else refs[ci]
                delta = (ref_lp - lp).clamp(-20.0, 20.0)
                kl = torch.exp(delta) - delta - 1.0
                adv = torch.tensor([s["adv"] for s in chunk], dtype=torch.float32, device=device)
                per_token = (-adv[:, None] * lp + beta * kl) * mask
                loss = (per_token.sum(1) / mask.sum(1).clamp(min=1)).sum() / len(samples)
                scaler.scale(loss).backward()
                kl_sum += float((kl.detach() * mask).sum())
                token_sum += int(mask.sum())

            for group, weight in ((aux, settings.aux_weight), (replay, settings.chat_replay_weight)):
                if group and weight > 0:
                    for chunk in microbatches(group, settings.micro_batch):
                        lp, mask = completion_logprobs(model, chunk, eot, device, 1.0)
                        loss = (-(lp * mask).sum(1) / mask.sum(1).clamp(min=1)).sum() / len(group)
                        scaler.scale(weight * loss).backward()

            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings.grad_clip)
            finite = bool(torch.isfinite(norm))
            if not finite and not cuda:
                raise RuntimeError("Nonfinite gradient on CPU.")
            scaler.step(opt)
            scaler.update()
            updates += int(finite)
            mean_kl = kl_sum / max(1, token_sum)
            if settings.adaptive_kl and settings.beta > 0:
                kl_window = [h["kl"] for h in history[-9:]] + [mean_kl]
                if step % 10 == 0:
                    avg = sum(kl_window) / len(kl_window)
                    if avg > 1.5 * settings.target_kl:
                        beta = min(1.0, beta * 1.5)
                    elif avg < 0.5 * settings.target_kl:
                        beta = max(min(settings.beta, 0.02), beta / 1.2)
            summary = {k: {"n": v["n"], "accuracy": None if k == "chat" else round(v["correct"] / v["n"], 4),
                           "reward": round(v["reward"] / v["n"], 4),
                           "clean_stop": round(v["clean"] / v["n"], 4)} for k, v in sorted(per_kind.items())}
            h = {"step": step, "lr": lr, "beta": beta, "kl": mean_kl,
                 "reward": sum(v["reward"] for v in per_kind.values()) / len(samples),
                 "active_groups": active, "groups": len(tasks), "auxiliary": len(aux),
                 "grad_norm": float(norm) if finite else None, "updated": finite,
                 "seconds": round(time.monotonic() - t0, 3), "generation_seconds": round(t_gen, 3),
                 "elapsed_seconds": round(time.monotonic() - started, 1), "by_kind": summary}
            history.append(h)
            with (Path(out) / "rl-log.jsonl").open("a") as f:
                f.write(json.dumps(h, allow_nan=False) + "\n")
            if step == 1 or step % 5 == 0 or step == settings.steps:
                acc = " ".join("%s=%.2f" % (k, v["accuracy"]) for k, v in summary.items() if v["accuracy"] is not None)
                log("step %d/%d | reward %.3f | kl %.4f | beta %.3f | lr %.2e | %.1fs | %s" %
                    (step, settings.steps, h["reward"], mean_kl, beta, lr, h["seconds"], acc))
            recent_kl = [x["kl"] for x in history[-10:]]
            stop_kl = len(recent_kl) == 10 and sum(recent_kl) / 10 > 0.5
            stop_bad = len(history) >= 5 and not any(x["updated"] for x in history[-5:])
            if step % settings.checkpoint_every == 0 or step == settings.steps or stop_kl or stop_bad:
                save_checkpoint(model, opt, scaler, out, step, beta, sampler)
                last_saved = step
            if stop_kl or stop_bad:
                stopped = "KL guard" if stop_kl else "nonfinite gradients"
                log("Stopping early:", stopped)
                break
    finally:
        if pool:
            pool.shutdown(wait=True)
    if step and last_saved != step:
        save_checkpoint(model, opt, scaler, out, step, beta, sampler)
    model.eval()
    return {"history": history, "steps": step, "updates": updates, "stopped": stopped,
            "seconds": time.monotonic() - train_start, "counts": dict(sampler.counts),
            "used": sampler.used, "beta": beta}


# ------------------------------------------------------------------ evaluation

def load_script(repo, name):
    import importlib.util
    path = Path(repo) / "evals" / "bloom-benchmark-v0.1" / name
    spec = importlib.util.spec_from_file_location("bloom_eval_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validation_loss(model, windows, device):
    from torch.utils.data import DataLoader
    from bloom.trainer import collate_instruction, evaluate
    if not windows:
        raise RuntimeError("No validation windows.")
    loader = DataLoader(windows, batch_size=8, shuffle=False, collate_fn=collate_instruction)
    loss, count = evaluate(model, loader, device, max_batches=32)
    return loss, count


def evaluate_model(model, tok, eot, device, data, settings, out, role, label, revision, weights, repo=ROOT,
                   smoke=False):
    import torch
    from bloom.pretrain.evaluate import _canon, parse_chat
    from bloom.rft import score_completion, summarize_locked

    out = Path(out)
    model.eval()
    t0 = time.monotonic()
    locked = load_locked_eval(repo_dir=repo)
    all_items = locked["items"]
    if smoke:
        arith_items = ([i for i in all_items if i["task"] == "exact-number"][:1] +
                       [i for i in all_items if i["source"] == "arithmetic"][:2])
        locked_items = arith_items + [i for i in all_items if i["task"] != "exact-number"][:1]
    else:
        arith_items = [i for i in all_items if i["task"] == "exact-number"]
        locked_items = all_items

    def run(prompts, limit):
        prefixes = [encode_prefix(tok, p) for p in prompts]
        gens = generate(model, prefixes, 1, limit, 0.0, eot, device, fp16=False)
        return [[i for i in g[0]["ids"] if i != eot] for g in gens], [bool(g[0]["ended"]) for g in gens]

    lim = (lambda n: min(n, 12)) if smoke else (lambda n: n)
    bucket = load_script(repo, "run_locked_arithmetic.py").op_bucket
    weights_sha = sha256(weights)

    ids, ends = run([i["prompt"] for i in arith_items], lim(96))
    rows, buckets = [], {}
    for it, token_ids, end in zip(arith_items, ids, ends):
        text = tok.decode(token_ids)
        pred = parse_chat(text)
        exact = pred is not None and pred == _canon(str(it["answer"]))
        b = bucket(it)
        buckets.setdefault(b, {"correct": 0, "n": 0})
        buckets[b]["n"] += 1
        buckets[b]["correct"] += int(exact)
        rows.append({"id": it["id"], "source": it["source"], "prompt": it["prompt"], "answer": str(it["answer"]),
                     "bucket": b, "response": text, "prediction": pred, "exact": exact,
                     "eot": end, "token_ids": token_ids})
    arith = {
        "eval": "locked arithmetic, rft-eval-v1, task == exact-number",
        "locked_eval_sha256": locked["sha256"], "n": len(rows), "model": label, "revision": revision,
        "weights_sha256": weights_sha,
        "decoding": {"template": CHAT_TEMPLATE, "method": "greedy", "max_new_tokens": lim(96),
                     "stop": "<|endoftext|> id %d" % eot, "device": device, "dtype": "float32"},
        "scoring": "last number before a new 'User:' turn vs locked answer",
        "result": {"correct": sum(r["exact"] for r in rows), "n": len(rows),
                   "stopped_at_eot": sum(r["eot"] for r in rows), "by_bucket": buckets},
        "rows": rows,
    }

    ids, ends = run([i["prompt"] for i in locked_items], lim(128))
    results = []
    for item, token_ids, end in zip(locked_items, ids, ends):
        text = tok.decode(token_ids).strip()
        sc = score_completion(item["prompt"], text, gold=item.get("answer"), ended=end, max_new=lim(128))
        results.append({"id": item["id"], "source": item["source"], "prompt": item["prompt"],
                        "answer": item.get("answer"), "task": item["task"], "text": sc["text"],
                        "parsed": sc["parsed"], "exact": sc["exact"], "format_ok": sc["format_ok"],
                        "repetition": sc["repetition"], "ended": sc["ended"]})
    locked_report = {"summary": summarize_locked(results, {"sha256": locked["sha256"], "items": locked_items}),
                     "results": results}

    bench = benchmark(repo)
    bench_items = bench["prompts"][:3] if smoke else bench["prompts"]
    ids, ends = run([i["prompt"] for i in bench_items], lim(128))
    bench_rows = []
    for it, token_ids, end in zip(bench_items, ids, ends):
        inp = CHAT_TEMPLATE.format(prompt=it["prompt"])
        bench_rows.append({"n": it["n"], "category": it["category"], "prompt": it["prompt"], "input": inp,
                           "prompt_token_ids": tok.encode(inp).ids, "token_ids": token_ids,
                           "output": tok.decode(token_ids), "ended_at_eot": end, "score": None})
    cfg = asdict(model.config)
    bench_report = {
        "benchmark": bench["name"], "benchmark_source": bench["source"],
        "prompts_sha256": sha256(Path(repo) / BENCH_PATH), "model": label, "revision": revision,
        "weights_file": Path(weights).name, "weights_sha256": weights_sha,
        "tokenizer_sha256": hashlib.sha256(tok.to_str().encode()).hexdigest(),
        "config": cfg, "parameters": sum(p.numel() for p in model.parameters()),
        "decoding": {"method": "greedy argmax", "template": CHAT_TEMPLATE, "max_new_tokens": lim(128),
                     "stop": "<|endoftext|> id %d" % eot, "device": device, "dtype": "float32"},
        "torch": torch.__version__, "scoring": "manual: 0 incorrect, 1 partial, 2 correct; fill 'score' per row",
        "rows": bench_rows,
    }

    gsm_items = fixed_gsm_eval(data["gsm_test"], tok, model.config.context, settings.gsm8k_eval)
    ids, ends = run([i["prompt"] for i in gsm_items], lim(LIMITS["gsm8k"]))
    gsm_rows = []
    for it, token_ids, end in zip(gsm_items, ids, ends):
        text = tok.decode(token_ids)
        pred = final_number(text)
        gsm_rows.append({**it, "response": text, "prediction": pred, "exact": pred == it["answer"], "eot": end})
    gsm = {"eval": "openai/gsm8k main test", "revision": REVISIONS["GSM8K"], "subset_seed": 20270103,
           "scoring": "last number before a new User: turn vs the number after ####",
           "decoding": {"method": "greedy", "max_new_tokens": lim(LIMITS["gsm8k"])},
           "correct": sum(r["exact"] for r in gsm_rows), "n": len(gsm_rows),
           "accuracy": sum(r["exact"] for r in gsm_rows) / max(1, len(gsm_rows)), "rows": gsm_rows}

    val, count = validation_loss(model, data["windows"], device)
    source_vals = {name: validation_loss(model, ws, device)[0] for name, ws in data["source_windows"].items()}
    summary = {
        "locked_arithmetic_correct": arith["result"]["correct"],
        "locked_arithmetic_n": arith["result"]["n"],
        "by_bucket": buckets,
        "locked_eval": {k: locked_report["summary"][k] for k in
                        ("arithmetic_exact", "format_rate", "repetition_rate", "n_items")},
        "val_loss": val, "val_tokens": count, "val_windows_sha256": window_hash(data["windows"]),
        "source_val_losses": source_vals,
        "gsm8k_correct": gsm["correct"], "gsm8k_n": gsm["n"], "gsm8k_accuracy": gsm["accuracy"],
        "bloom_benchmark": "raw outputs saved; manual grading pending",
        "seconds": round(time.monotonic() - t0, 2),
    }
    ev = out / "evals"
    write_json(ev / ("locked-arithmetic-%s.json" % role), arith)
    write_json(ev / ("locked-eval-%s.json" % role), locked_report)
    write_json(ev / ("bloom-benchmark-v0.1-%s.json" % role), bench_report)
    lines = []
    for r in bench_rows:
        lines += ["%02d/24 [%s] %s" % (r["n"], r["category"], r["prompt"]), r["output"], ""]
    (ev / ("bloom-benchmark-v0.1-%s.txt" % role)).write_text("\n".join(lines), encoding="utf-8")
    write_json(ev / ("gsm8k-%s.json" % role), gsm)
    write_json(ev / ("summary-%s.json" % role), summary)
    log("Finished evaluation:", role, json.dumps({k: v for k, v in summary.items() if k != "by_bucket"}))
    return summary


def verdict(parent, candidate, smoke=False):
    p, c = parent, candidate
    checks = {
        "locked arithmetic 205 improved": c["locked_arithmetic_correct"] > p["locked_arithmetic_correct"],
        "locked eval arithmetic not worse": c["locked_eval"]["arithmetic_exact"] >= p["locked_eval"]["arithmetic_exact"],
        "format retained (drop <= 0.02)": c["locked_eval"]["format_rate"] >= p["locked_eval"]["format_rate"] - 0.02,
        "repetition retained (rise <= 0.02)": c["locked_eval"]["repetition_rate"] <= p["locked_eval"]["repetition_rate"] + 0.02,
        "validation loss retained (rise <= 0.10)": c["val_loss"] <= p["val_loss"] + 0.10,
        "GSM8K retained (drop <= 0.03)": c["gsm8k_accuracy"] >= p["gsm8k_accuracy"] - 0.03,
    }
    return {"beats_parent": bool(all(checks.values()) and not smoke), "checks": checks,
            "note": "Smoke test only; not a release candidate." if smoke else
                    "Automatic checks only. Grade Bloom Benchmark v0.1 outputs by hand before uploading a new HF PR."}


def verdict_text(parent, candidate, decision, run_info):
    def frac(d, n):
        return "%d/%d" % (d, n)

    lines = ["=" * 78, "BLOOM CHAT 0.4 RL - VERDICT", "=" * 78,
             "%-36s %19s %19s" % ("Metric", "Parent Chat 0.4", "RL candidate")]

    def row(name, a, b):
        lines.append("%-36s %19s %19s" % (name, a, b))

    p, c = parent, candidate
    row("Locked arithmetic (higher better)", frac(p["locked_arithmetic_correct"], p["locked_arithmetic_n"]),
        frac(c["locked_arithmetic_correct"], c["locked_arithmetic_n"]))
    for b in ("multiplication", "subtraction_negative", "subtraction_nonnegative", "addition"):
        pb = p["by_bucket"].get(b, {"correct": 0, "n": 0})
        cb = c["by_bucket"].get(b, {"correct": 0, "n": 0})
        row("  " + b, frac(pb["correct"], pb["n"]), frac(cb["correct"], cb["n"]))
    for key, name in (("arithmetic_exact", "Locked eval arithmetic"), ("format_rate", "Locked eval format"),
                      ("repetition_rate", "Locked eval repetition (lower)")):
        row(name, "%.4f" % p["locked_eval"][key], "%.4f" % c["locked_eval"][key])
    row("SFT validation loss (lower better)", "%.4f" % p["val_loss"], "%.4f" % c["val_loss"])
    row("GSM8K test subset", frac(p["gsm8k_correct"], p["gsm8k_n"]), frac(c["gsm8k_correct"], c["gsm8k_n"]))
    row("Bloom Benchmark v0.1", "manual grading", "manual grading")
    lines.append("-" * 78)
    for name, ok in decision["checks"].items():
        lines.append("[%s] %s" % ("PASS" if ok else "FAIL", name))
    lines.append("-" * 78)
    lines.append("RESULT: " + ("CANDIDATE BEATS PARENT" if decision["beats_parent"] else
                               "KEEP PARENT - candidate did not pass every check"))
    lines.append(decision["note"])
    lines.append("Training: %d steps (%s). Nothing was uploaded. Output: %s" %
                 (run_info["steps"], run_info["stopped"], run_info["out"]))
    lines.append("=" * 78)
    return "\n".join(lines)


# ------------------------------------------------------------------ smoke fixture

def smoke_fixture(folder, repo=ROOT):
    """Tiny offline model and datasets; used only to exercise the complete pipeline."""
    import torch
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    from bloom.model import Bloom, Config

    folder = Path(folder)
    parent = folder / "parent"
    def training_prompt(text):
        # Choose a deterministic suffix-free prompt that belongs to the SFT training hash split.
        if is_sft_validation(text):
            return text + " please"
        return text

    raw = {"GSM8K": [], **{n: [] for n in CHAT_SOURCES}}
    for i in range(12):
        q = training_prompt("Synthetic grocery problem %d: Ann buys %d pears and 2 more. How many pears?" % (i, i + 1))
        if is_sft_validation(q):
            q += " now"
        raw["GSM8K"].append((q, "The answer is #### %d" % (i + 3)))
        for name in CHAT_SOURCES:
            p = training_prompt("Tell me about %s topic number %d" % (name, i))
            if is_sft_validation(p):
                p += " now"
            raw[name].append((p, "This is a short and friendly answer about the topic."))
    vocab = {"<|endoftext|>": 0, "<unk>": 1}
    alphabet = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,?!:;-+*=/#()_'")
    for ch in alphabet:
        vocab.setdefault(ch, len(vocab))
    while len(vocab) % 4:
        vocab["<pad%d>" % len(vocab)] = len(vocab)
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex("."), behavior="isolated")
    tok.add_special_tokens(["<|endoftext|>"])
    torch.manual_seed(0)
    cfg = Config(vocab_size=len(vocab), context=512, width=32, heads=4, layers=1)
    model = Bloom(cfg)
    parent.mkdir(parents=True, exist_ok=True)
    persist(model, parent / "model.safetensors")
    write_json(parent / "config.json", asdict(cfg))
    tok.save(str(parent / "tokenizer.json"))
    write_json(parent / "metrics.json", {"step": 0})
    gsm_test = [{"question": "Held out test problem %d: how many stars are shown?" % i, "answer": "#### %d" % i}
                for i in range(4)]
    guard, gsm, chat = build_prompts(repo, tok, cfg.context, raw, [], gsm_test)
    windows = []
    for q, a in raw["Dolly-15k"][:2]:
        pre = encode_prefix(tok, q)
        resp = tok.encode(" " + a).ids + [0]
        x = (pre + resp)[:-1]
        y = [-100] * (len(pre) - 1) + resp
        windows.append((torch.tensor(x + [0] * (cfg.context - len(x))),
                        torch.tensor(y + [-100] * (cfg.context - len(y)))))
    data = {"guard": guard, "gsm8k": gsm, "chat": chat, "windows": windows,
            "source_windows": {"Dolly-15k": windows}, "sft_meta": {"recipe": "smoke fixture", "sources": []},
            "gsm_test": gsm_test}
    return parent, data


# ------------------------------------------------------------------ pipeline

def overlap_report(repo, data, used):
    locked = load_locked_eval(repo_dir=repo)
    arith = [i for i in locked["items"] if i["task"] == "exact-number"]
    arith_norms = {normalize_prompt(i["prompt"]) for i in arith}
    arith_facts = {arithmetic_key(i["prompt"]) for i in arith} - {None}
    locked_norms = {normalize_prompt(i["prompt"]) for i in locked["items"]}
    bench_norms = {normalize_prompt(i["prompt"]) for i in benchmark(repo)["prompts"]}
    test_norms = {normalize_prompt(r["question"]) for r in data["gsm_test"]}

    def count(prompts):
        ps = set(prompts)
        return {
            "locked_arithmetic_prompts": len(ps & arith_norms),
            "locked_arithmetic_equivalent_calculations": sum(arithmetic_key(p) in arith_facts for p in ps),
            "locked_eval_prompts": len(ps & locked_norms),
            "bloom_benchmark_prompts": len(ps & bench_norms),
            "gsm8k_test_prompts": len(ps & test_norms),
            "sft_validation_hash_prompts": sum(is_sft_validation(p) for p in ps),
        }

    pools = [t["prompt"] for t in data["gsm8k"]]
    pools += [t["prompt"] for name in CHAT_SOURCES for t in data["chat"][name]]
    report = {"locked_eval_sha256": locked["sha256"], "locked_arithmetic_n": len(arith),
              "locked_eval_seed": LOCKED_EVAL_SEED, "pools": count(pools), "sampled_training_prompts": count(used),
              "sampled_unique_prompts": len(used)}
    bad = {k: v for section in ("pools", "sampled_training_prompts") for k, v in report[section].items() if v}
    if bad:
        raise RuntimeError("Training/evaluation overlap detected: " + json.dumps(bad))
    return report


def run(base, settings=None, device=None, smoke=False, local_parent=None, code_ref="", quick_eval=False, repo=ROOT):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from tokenizers import Tokenizer
    from bloom.checkpoint import config_hash
    from bloom.posttrain import provenance_is_private_safe

    started = time.monotonic()
    settings = settings or Settings()
    repo, base = Path(repo), Path(base)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if settings.steps < 1 or settings.group_size < 2 or settings.prompts_per_step < 1 or settings.micro_batch < 1:
        raise ValueError("Invalid step, prompt, group or microbatch count.")
    if settings.seed in (LOCKED_EVAL_SEED, SFT_SEED, 9001, 20270103):
        raise ValueError("RL seed must differ from the evaluation and SFT seeds.")
    random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    out = base / ("bloom-chat-0.4-rl-" + stamp)
    out.mkdir()
    work = base / ".inputs"
    saved_limits = dict(LIMITS)
    try:
        if smoke:
            work = base / (".smoke-" + stamp)
            parent_dir, data = smoke_fixture(work, repo)
        else:
            parent_dir = Path(local_parent) if local_parent else download_parent(work / "chat04-rl-parent")
            data = None

        gpus = torch.cuda.device_count() if device == "cuda" else 0
        ref_device = "cuda:1" if gpus > 1 else device
        log("Output:", out, "| policy:", device, "| frozen parent:", ref_device)
        model, cfg = load_model(parent_dir, device)
        tok = Tokenizer.from_file(str(parent_dir / "tokenizer.json"))
        eot = tok.token_to_id("<|endoftext|>")
        params = sum(p.numel() for p in model.parameters())
        parent_weights = parent_dir / "model.safetensors"
        parent_sha = sha256(parent_weights)
        if not smoke:
            if asdict(cfg) != ARCH_200M or params != PARAMS_200M:
                raise RuntimeError("Parent is not the Bloom Chat 0.4 200M architecture.")
            if parent_sha != PARENT_SHA:
                raise RuntimeError("Parent weights hash mismatch.")
            data = load_public_data(repo, tok, cfg, eot, work)

        ref, _ = load_model(parent_dir, ref_device)
        for p in ref.parameters():
            p.requires_grad_(False)
        ref.eval()

        shutil.copyfile(parent_dir / "tokenizer.json", out / "tokenizer.json")
        write_json(out / "config.json", asdict(cfg))
        parent_metrics = json.loads((parent_dir / "metrics.json").read_text())
        target_main = None
        if not smoke:
            from huggingface_hub import HfApi
            try:
                target_main = HfApi(token=False).model_info(CHAT_REPO).sha
            except Exception as exc:
                log("Could not read target main revision:", type(exc).__name__)
        run_settings = {
            "recipe": "Bloom Chat 0.4 GRPO", "stage": "rl", "algo": "grpo", "steps": settings.steps,
            "model_size": "tiny-smoke" if smoke else "200M",
            "parent_revision": "smoke" if smoke else PARENT_COMMIT,
            "parent_hf_repo": "" if smoke else CHAT_REPO,
            "parent_hf_revision": "" if smoke else PARENT_REVISION,
            "target_repo": CHAT_REPO, "target_revision": target_main,
            "parent_run_dir": str(parent_dir), "seed": settings.seed,
            "batch_size": settings.prompts_per_step * settings.group_size,
            "learning_rate": settings.lr, "tokenizer_sha256": sha256(parent_dir / "tokenizer.json"),
            "rl": asdict(settings), "task_mix": MIX, "max_new_tokens": dict(LIMITS),
            "code_ref": code_ref, "upload": False,
        }
        write_json(out / "run-settings.json", run_settings)

        if smoke:
            for k in LIMITS:
                LIMITS[k] = min(LIMITS[k], 8)

        initial = overlap_report(repo, data, set())
        log("Overlap check before training:", json.dumps(initial))
        log("Prompt pools:", json.dumps({"gsm8k": len(data["gsm8k"]),
                                        **{n: len(data["chat"][n]) for n in CHAT_SOURCES}}))

        # Parent evaluation is deferred until the end so both GPUs can evaluate in parallel.
        result = train(model, ref, tok, eot, data, settings, out, device, ref_device, started)
        steps = result["steps"]
        overlap = overlap_report(repo, data, result["used"])
        log("Overlap check after training:", json.dumps(overlap))

        final_step = out / ("step-%06d.safetensors" % steps)
        weights_sha = persist(model, final_step)
        try:
            os.link(final_step, out / "model.safetensors")
        except OSError:
            shutil.copyfile(final_step, out / "model.safetensors")
        log("Saved candidate:", out / "model.safetensors")

        quick = smoke or quick_eval
        # Evaluate in float32 with greedy decoding, matching the published benchmark protocol.
        candidate_rev = "local:" + out.name
        parent_rev = "smoke" if smoke else "%s %s @ %s" % (CHAT_REPO, PARENT_REVISION, PARENT_COMMIT)
        args_common = (data, settings, out)
        if ref_device != device:
            with ThreadPoolExecutor(max_workers=2) as ex:
                fp = ex.submit(evaluate_model, ref, tok, eot, ref_device, *args_common, "parent",
                               "Bloom Chat 0.4", parent_rev, parent_weights, repo, quick)
                fc = ex.submit(evaluate_model, model, tok, eot, device, *args_common, "candidate",
                               "Bloom Chat 0.4 RL", candidate_rev, out / "model.safetensors", repo, quick)
                parent_eval, cand_eval = fp.result(), fc.result()
        else:
            ref.to("cpu")
            parent_eval = evaluate_model(ref.to(device), tok, eot, device, *args_common, "parent",
                                         "Bloom Chat 0.4", parent_rev, parent_weights, repo, quick)
            ref.to("cpu")
            if device == "cuda":
                torch.cuda.empty_cache()
            cand_eval = evaluate_model(model, tok, eot, device, *args_common, "candidate",
                                       "Bloom Chat 0.4 RL", candidate_rev, out / "model.safetensors", repo, quick)

        expected_match = None
        if not quick:
            expected_match = {
                "published_locked_arithmetic": 136,
                "published_val_loss": 1.4153349351120905,
                "val_loss_matches": abs(parent_eval["val_loss"] - 1.4153349351120905) < 0.01,
                "locked_arithmetic_matches": parent_eval["locked_arithmetic_correct"] == 136,
            }
            if not expected_match["val_loss_matches"]:
                log("WARNING: parent validation loss differs from the published 1.4153:", parent_eval["val_loss"])

        decision = verdict(parent_eval, cand_eval, smoke=quick)
        evaluation = {
            "stage": "rl", "algo": "grpo", "selected_step": steps,
            "parent": parent_eval, "candidate": cand_eval, "verdict": decision,
            "parent_reproduction": expected_match,
            "note": "Same prompts and greedy decoding for both models. Per-item outputs are in evals/.",
        }
        write_json(out / "evaluation.json", evaluation)
        provenance = {
            "recipe": "Bloom Chat 0.4 GRPO", "stage": "rl", "algo": "grpo",
            "training_track": "response-level-rl", "prompt_format": CHAT_TEMPLATE.replace("\n", "\\n"),
            "private_data": "none", "task_mix": MIX,
            "generator": {"module": "bloom.chat04_rl.generate_task", "seed": settings.seed},
            "sources": data["sft_meta"].get("sources", []),
            "instruction_dataset": None if smoke else {"repo": JARON_DATASET, "file": JARON_FILE,
                                                       "sha256": JARON_V2_SHA, "license": "apache-2.0"},
            "gsm8k": None if smoke else {"dataset": "openai/gsm8k", "subset": "main", "train_split": "train",
                                         "eval_split": "test", "revision": REVISIONS["GSM8K"], "license": "MIT"},
            "sft_validation": {"recipe": SFT_RECIPE, "seed": SFT_SEED, "windows": len(data["windows"]),
                               "sha256": window_hash(data["windows"])},
            "pool_counts": {"gsm8k": len(data["gsm8k"]), **{n: len(data["chat"][n]) for n in CHAT_SOURCES}},
            "sampled_counts": result["counts"], "overlap": overlap,
            "auxiliary": "Small supervised loss on generated correct arithmetic answers when every sample is wrong; "
                         "small replay loss on chat training responses. Only training-split data are used.",
            "note": "Counts and hashes only; raw instruction examples are not included.",
        }
        if not provenance_is_private_safe(provenance):
            raise RuntimeError("data-provenance.json contains raw example fields.")
        write_json(out / "data-provenance.json", provenance)
        lineage = {
            "model": CHAT_REPO, "name": "Bloom Chat 0.4 RL", "license": "apache-2.0",
            "parent": run_settings["parent_hf_repo"] and {
                "repo": CHAT_REPO, "revision": PARENT_REVISION, "commit": PARENT_COMMIT,
                "weights_sha256": parent_sha} or {"weights_sha256": parent_sha},
            "training_code": {"repo": "Centauri-Bloom/centauri-bloom", "commit": code_ref},
            "weights_sha256": weights_sha, "tokenizer_sha256": sha256(out / "tokenizer.json"),
            "config_file_sha256": sha256(out / "config.json"),
        }
        write_json(out / "lineage.json", lineage)
        metrics = {
            "additional_steps": steps, "optimizer_updates": result["updates"], "stage": "rl", "algo": "grpo",
            "run_name": out.name, "candidate_uploadable": decision["beats_parent"], "selected_step": steps,
            "step": int(parent_metrics.get("step") or 0) + steps, "step_scope": "RL update steps on top of the parent",
            "parent_revision": run_settings["parent_revision"],
            "parent_hf_repo": run_settings["parent_hf_repo"], "parent_hf_revision": run_settings["parent_hf_revision"],
            "parent_weights_sha256": parent_sha, "parameters": params, "config_sha256": config_hash(cfg),
            "training_track": "response-level-rl", "dataset": "Bloom Chat 0.4 GRPO",
            "device": device, "model_size": run_settings["model_size"], "target_repo": CHAT_REPO,
            "target_revision": target_main, "locked_eval_sha256": overlap["locked_eval_sha256"],
            "parent_locked_eval": parent_eval["locked_eval"], "candidate_locked_eval": cand_eval["locked_eval"],
            "parent_val_loss_same_windows": parent_eval["val_loss"], "val_loss": cand_eval["val_loss"],
            "source_val_losses": cand_eval["source_val_losses"],
            "rl_settings": asdict(settings), "learning_rate": settings.lr, "seed": settings.seed,
            "prompt_format": CHAT_TEMPLATE.replace("\n", "\\n"), "stopped": result["stopped"],
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "weights_sha256": weights_sha,
            "data_provenance_sha256": sha256(out / "data-provenance.json"),
            "evaluation_sha256": sha256(out / "evaluation.json"),
        }
        write_json(out / "metrics.json", metrics)

        # Verify the saved candidate reloads strictly before removing recovery checkpoints.
        check, _ = load_model(out, "cpu")
        del check
        shutil.rmtree(out / "checkpoints", ignore_errors=True)
        if not smoke and not local_parent:
            # The parent can be downloaded again; keep the Kaggle output smaller.
            (parent_dir / "model.safetensors").unlink(missing_ok=True)
        text = verdict_text(parent_eval, cand_eval, decision,
                            {"steps": steps, "stopped": result["stopped"], "out": str(out)})
        (out / "verdict.txt").write_text(text + "\n")
        log("\n" + text)
        write_json(base / "latest-chat04-rl.json", {"out_dir": str(out), "beats_parent": decision["beats_parent"]})
        return out
    finally:
        LIMITS.clear()
        LIMITS.update(saved_limits)
        if smoke:
            shutil.rmtree(work, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="folder for the new run directory")
    ap.add_argument("--settings", default="{}", help="JSON overrides for Settings")
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny offline CPU pipeline")
    ap.add_argument("--local-parent", default=None, help="existing local copy of the Chat 0.4 parent")
    ap.add_argument("--quick-eval", action="store_true", help="short evaluation for local testing only")
    ap.add_argument("--code-ref", default="")
    args = ap.parse_args(argv)
    values = json.loads(args.settings)
    if args.smoke:
        defaults = dict(steps=2, prompts_per_step=8, group_size=2, micro_batch=4, checkpoint_every=1,
                        warmup_steps=1, gsm8k_eval=2)
        defaults.update(values)
        values = defaults
    run(args.base, Settings(**values), device="cpu" if args.smoke else args.device, smoke=args.smoke,
        local_parent=args.local_parent, code_ref=args.code_ref, quick_eval=args.quick_eval)


if __name__ == "__main__":
    main()
