#!/usr/bin/env python3
"""Run Bloom Benchmark v0.1 (24 prompts, GitHub issue #21) on a Bloom checkpoint.

Greedy decoding with the repo chat template "User: {prompt}\nAssistant:".
Stops at <|endoftext|> (token 0) or --max-new tokens. Writes raw outputs to JSON
and a text transcript in the same layout as the Nov 25 baseline. Scoring is manual
(0 incorrect, 1 partial, 2 correct; 48 points total).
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True, help="folder with config.json and tokenizer.json")
    ap.add_argument("--weights", default=None, help="weights file (default: <model-dir>/model.safetensors)")
    ap.add_argument("--repo", default=str(HERE.parent.parent), help="centauri-bloom checkout (for bloom.model)")
    ap.add_argument("--prompts", default=str(HERE / "bloom-benchmark-v0.1.json"))
    ap.add_argument("--label", required=True, help="model name recorded in the output")
    ap.add_argument("--revision", default="", help="exact HF revision/commit the weights came from")
    ap.add_argument("--template", choices=["chat", "plain"], default="chat")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", required=True, help="output JSON path (a .txt transcript is written beside it)")
    a = ap.parse_args()

    sys.path.insert(0, a.repo)
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from bloom.model import Bloom, Config
    from bloom.fastgen import generate_batch

    if a.threads:
        torch.set_num_threads(a.threads)
    mdir = Path(a.model_dir)
    weights = Path(a.weights) if a.weights else mdir / "model.safetensors"
    raw_cfg = json.loads((mdir / "config.json").read_text())
    keys = ("vocab_size", "context", "width", "heads", "layers")
    cfg = Config(**{k: raw_cfg[k] for k in keys})
    model = Bloom(cfg)
    model.load_state_dict(load_file(str(weights)), strict=True)
    model.eval()
    tok = Tokenizer.from_file(str(mdir / "tokenizer.json"))
    eot = tok.token_to_id("<|endoftext|>")

    bench = json.loads(Path(a.prompts).read_text())
    items = bench["prompts"]
    fmt = (lambda p: "User: %s\nAssistant:" % p) if a.template == "chat" else (lambda p: p)
    prefixes = [tok.encode(fmt(it["prompt"])).ids for it in items]

    t0 = time.time()
    with torch.no_grad():
        outs = generate_batch(model, prefixes, n=1, max_new=a.max_new, temperature=0, eot=eot, device="cpu")
    secs = time.time() - t0

    rows = []
    for it, pre, o in zip(items, prefixes, outs):
        ids = [i for i in o[0]["ids"] if i != eot]
        rows.append({"n": it["n"], "category": it["category"], "prompt": it["prompt"],
                     "input": fmt(it["prompt"]), "prompt_token_ids": pre, "token_ids": ids,
                     "output": tok.decode(ids), "ended_at_eot": bool(o[0]["ended"]), "score": None})
    report = {
        "benchmark": bench["name"], "benchmark_source": bench["source"],
        "prompts_sha256": sha256(a.prompts),
        "model": a.label, "revision": a.revision,
        "weights_file": weights.name, "weights_sha256": sha256(weights),
        "tokenizer_sha256": sha256(mdir / "tokenizer.json"), "config": raw_cfg,
        "parameters": sum(p.numel() for p in model.parameters()),
        "decoding": {"method": "greedy argmax", "template": fmt("{prompt}"), "max_new_tokens": a.max_new,
                     "stop": "<|endoftext|> id %d" % eot, "device": "cpu", "dtype": "float32"},
        "torch": torch.__version__, "seconds": round(secs, 2),
        "scoring": "manual: 0 incorrect, 1 partial, 2 correct; fill 'score' per row",
        "rows": rows,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    lines = []
    for r in rows:
        lines.append("%02d/24 [%s] %s" % (r["n"], r["category"], r["prompt"]))
        lines.append(r["output"])
        lines.append("")
    out.with_suffix(".txt").write_text("\n".join(lines))
    print("wrote", out, "and", out.with_suffix(".txt"), "in", round(secs, 1), "s")


if __name__ == "__main__":
    main()
