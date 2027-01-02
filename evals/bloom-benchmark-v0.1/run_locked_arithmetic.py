#!/usr/bin/env python3
"""Locked arithmetic eval (Chat 0.3 session 5 protocol, 147/205 reference).

Selects task == "exact-number" from datasets/rft-eval-v1/locked-eval.json in file order
(5 probes + 200 arithmetic items = 205). Prompt "User: {prompt}\nAssistant:", greedy,
stop at <|endoftext|> (0) or 96 new tokens. Score: last number before a new "User:" turn,
compared with the locked answer (bloom.pretrain.evaluate.parse_chat).
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def op_bucket(item):
    p = item["prompt"].lower()
    if "plus" in p or "+" in p or "add" in p or "sum" in p:
        return "addition"
    if "times" in p or "multipl" in p or "*" in p or "×" in p or "product" in p:
        return "multiplication"
    if "minus" in p or "subtract" in p or "-" in p or "difference" in p:
        return "subtraction_negative" if int(item["answer"]) < 0 else "subtraction_nonnegative"
    return "other"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--repo", default=str(HERE.parent.parent))
    ap.add_argument("--label", required=True)
    ap.add_argument("--revision", default="")
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sys.path.insert(0, a.repo)
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from bloom.model import Bloom, Config
    from bloom.fastgen import generate_batch
    from bloom.rft import load_locked_eval
    from bloom.pretrain.evaluate import parse_chat, _canon

    if a.threads:
        torch.set_num_threads(a.threads)
    mdir = Path(a.model_dir)
    weights = Path(a.weights) if a.weights else mdir / "model.safetensors"
    raw_cfg = json.loads((mdir / "config.json").read_text())
    cfg = Config(**{k: raw_cfg[k] for k in ("vocab_size", "context", "width", "heads", "layers")})
    model = Bloom(cfg)
    model.load_state_dict(load_file(str(weights)), strict=True)
    model.eval()
    tok = Tokenizer.from_file(str(mdir / "tokenizer.json"))
    eot = tok.token_to_id("<|endoftext|>")

    eval_set = load_locked_eval(repo_dir=Path(a.repo))
    items = [i for i in eval_set["items"] if i["task"] == "exact-number"]
    prefixes = [tok.encode("User: %s\nAssistant:" % i["prompt"]).ids for i in items]
    t0 = time.time()
    with torch.no_grad():
        outs = generate_batch(model, prefixes, n=1, max_new=a.max_new, temperature=0, eot=eot, device="cpu")
    secs = time.time() - t0

    rows, buckets = [], {}
    for it, o in zip(items, outs):
        ids = [i for i in o[0]["ids"] if i != eot]
        text = tok.decode(ids)
        pred = parse_chat(text)
        exact = pred is not None and pred == _canon(str(it["answer"]))
        b = op_bucket(it)
        buckets.setdefault(b, {"correct": 0, "n": 0})
        buckets[b]["n"] += 1
        buckets[b]["correct"] += int(exact)
        rows.append({"id": it["id"], "source": it["source"], "prompt": it["prompt"], "answer": str(it["answer"]),
                     "bucket": b, "response": text, "prediction": pred, "exact": exact,
                     "eot": bool(o[0]["ended"]), "token_ids": ids})
    correct = sum(r["exact"] for r in rows)
    arith = [r for r in rows if r["source"] == "arithmetic"]
    report = {
        "eval": "locked arithmetic, rft-eval-v1, task == exact-number",
        "locked_eval_sha256": eval_set.get("sha256"), "n": len(rows),
        "model": a.label, "revision": a.revision, "weights_sha256": sha256(weights),
        "decoding": {"template": "User: {prompt}\nAssistant:", "method": "greedy", "max_new_tokens": a.max_new,
                     "stop": "<|endoftext|> id %d" % eot},
        "scoring": "last number before a new 'User:' turn vs locked answer",
        "result": {"correct": correct, "n": len(rows),
                   "arithmetic_only": {"correct": sum(r["exact"] for r in arith), "n": len(arith)},
                   "stopped_at_eot": sum(r["eot"] for r in rows), "by_bucket": buckets},
        "reference": {"Bloom Chat 0.3 session 5": "147/205 (PR #66, issue #60)"},
        "seconds": round(secs, 2), "rows": rows,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report["result"]), "in", round(secs, 1), "s")


if __name__ == "__main__":
    main()
