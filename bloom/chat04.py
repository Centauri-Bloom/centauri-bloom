"""Bloom Chat 0.4 supervised fine-tune helpers.

Bloom 0.4 pretraining (Offstage) stores resumable checkpoints inside its Hugging Face
backup PRs, under training/session-N/checkpoints/step-XXXXXXX/, not as a root
model.safetensors + metrics.json pair. This module finds the newest such checkpoint
(the final pretraining checkpoint is step 61,036), verifies it against its recorded
hashes, and lays it out as a parent folder the canonical trainer can load
(model.safetensors, config.json, tokenizer.json, metrics.json).

It also fetches Jaron's reviewed instruction file from the public dataset repo and
runs the parent-vs-candidate chat evals (locked eval, output pilot).

Nothing here uploads, merges, or writes to Hugging Face.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

TEXT_REPO = "Centauri-Bloom/Bloom-Text-0.4"
CHAT_REPO = "Centauri-Bloom/Bloom-Chat-0.4"
FINAL_STEP = 61_036
PARAMS_200M = 197_655_552
ARCH_200M = {"vocab_size": 16384, "context": 1024, "width": 768, "heads": 12, "layers": 26}
JARON_DATASET = "Centauri-Bloom/Bloom-Text-Instructions"
JARON_FILE = "bloom_instruction_expanded_v2.json"
JARON_V2_SHA = "395fbe80c62ed9890a1646944d9b266a2825936c2e0dee6adc913fcc5fef88b0"
CKPT_RE = re.compile(r"training/session-(\d+)/checkpoints/step-(\d+)/state\.json")


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoints_in(files):
    """All (session, step, folder) checkpoints listed in a revision's file list."""
    out = []
    for name in files:
        m = CKPT_RE.fullmatch(name)
        if m:
            out.append((int(m[1]), int(m[2]), name.rsplit("/", 1)[0]))
    return out


def list_revisions(api, repo=TEXT_REPO):
    """main plus every pull request revision (open, draft and merged), newest PR first."""
    revs = []
    try:
        prs = api.get_repo_discussions(repo, repo_type="model", discussion_type="pull_request")
        revs = [("refs/pr/%d" % d.num, d.num, getattr(d, "status", None)) for d in prs]
    except Exception as exc:  # listing failure should not hide main
        print("Could not list PRs on", repo, ":", exc, flush=True)
    revs.sort(key=lambda r: -r[1])
    return [(r, n, s) for r, n, s in revs] + [("main", None, None)]


def find_parent(api, repo=TEXT_REPO, revision="auto", min_step=FINAL_STEP):
    """Locate the parent checkpoint.

    revision "auto": the checkpoint with the highest step across main and all PRs
    (ties: newest PR, then main). Any other revision: the newest checkpoint inside
    that revision, or its root model.safetensors if it is an exported checkpoint.
    Raises if the chosen checkpoint is below min_step, so the fine-tune cannot
    silently start from a checkpoint older than the finished pretraining.
    """
    candidates = []
    if revision in (None, "", "auto"):
        scan = list_revisions(api, repo)
    else:
        scan = [(revision, None, None)]
    for rev, pr, status in scan:
        try:
            files = api.list_repo_files(repo, revision=rev)
        except Exception:
            continue
        sha = api.model_info(repo, revision=rev).sha
        for session, step, folder in checkpoints_in(files):
            candidates.append({"revision": rev, "pr": pr, "status": status, "sha": sha,
                               "session": session, "step": step, "folder": folder})
        if not checkpoints_in(files) and {"model.safetensors", "metrics.json"} <= set(files):
            candidates.append({"revision": rev, "pr": pr, "status": status, "sha": sha,
                               "session": None, "step": None, "folder": ""})
    if not candidates:
        raise RuntimeError("No Bloom 0.4 checkpoint found in %s at %s." % (repo, revision))
    best = max(candidates, key=lambda c: ((c["step"] or -1), c["pr"] if c["pr"] is not None else -1))
    if best["step"] is None:
        raise RuntimeError("Revision %s only has a root export with no step recorded in a checkpoint folder; "
                           "pick a backup PR revision instead." % best["revision"])
    if min_step and best["step"] < min_step:
        raise RuntimeError(
            "Newest Bloom 0.4 checkpoint is step %s in %s (%s), below the required step %s. "
            "Pretraining has probably not finished or its final backup has not landed yet."
            % (format(best["step"], ","), best["revision"], best["folder"], format(min_step, ",")))
    return best


def prepare_parent(api, out_dir, repo=TEXT_REPO, revision="auto", min_step=FINAL_STEP, token=None):
    """Download and verify the parent checkpoint and write a trainer-ready parent folder."""
    from huggingface_hub import hf_hub_download
    from bloom.model import Config
    from bloom.checkpoint import config_hash

    info = find_parent(api, repo, revision, min_step)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rev = info["sha"]  # pin to the exact commit
    folder = info["folder"]
    get = lambda name: Path(hf_hub_download(repo, name, revision=rev, token=token))
    state = json.loads(get(folder + "/state.json").read_text())
    weights = get(folder + "/model.safetensors")
    config_path = get("config.json")
    tok_path = get("tokenizer.json")
    settings = state["settings"]
    if state["step"] != info["step"]:
        raise RuntimeError("Checkpoint folder and state.json disagree on the step.")
    if _sha256(weights) != state["weights_sha256"]:
        raise RuntimeError("Parent weights do not match the hash recorded in state.json.")
    if _sha256(config_path) != settings["config_sha256"]:
        raise RuntimeError("config.json does not match the checkpoint's training hash.")
    if _sha256(tok_path) != settings["tokenizer_sha256"]:
        raise RuntimeError("tokenizer.json does not match the checkpoint's training hash.")
    cfg_dict = json.loads(config_path.read_text())
    if any(cfg_dict.get(k) != v for k, v in ARCH_200M.items()) or state.get("params") != PARAMS_200M:
        raise RuntimeError("Parent is not the Bloom 0.4 197,655,552-parameter architecture.")
    cfg = Config(**{k: cfg_dict[k] for k in ARCH_200M})
    shutil.copyfile(weights, out / "model.safetensors")
    shutil.copyfile(config_path, out / "config.json")
    shutil.copyfile(tok_path, out / "tokenizer.json")
    metrics = {
        "step": state["step"],
        "train_tokens": state["tokens_seen"],
        "parameters": state["params"],
        "weights_sha256": state["weights_sha256"],
        # The trainer verifies config_hash (canonical dataclass JSON); pretraining records the file hash.
        "config_sha256": config_hash(cfg),
        "config_file_sha256": settings["config_sha256"],
        "tokenizer_sha256": settings["tokenizer_sha256"],
        "training_track": "pretraining",
        "model_id": "Bloom-Text-0.4",
        "best": state.get("best"),
        "parent_source": {"repo": repo, "revision": info["revision"], "commit": rev,
                          "folder": folder, "session": info["session"], "pr_status": info["status"]},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Parent ready:", json.dumps({k: metrics[k] for k in ("step", "train_tokens", "parent_source")}), flush=True)
    return out, metrics


def fetch_jaron(out_dir, token=None, repo=JARON_DATASET):
    """Download Jaron's cleaned v2 file from the public dataset repo and check its hash."""
    from huggingface_hub import hf_hub_download
    path = Path(hf_hub_download(repo, JARON_FILE, repo_type="dataset", token=token))
    digest = _sha256(path)
    if digest != JARON_V2_SHA:
        raise RuntimeError("%s hash %s is not the reviewed cleaned v2 file." % (JARON_FILE, digest))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / JARON_FILE
    shutil.copyfile(path, dest)
    rows = json.loads(dest.read_text(encoding="utf-8"))
    print("Jaron data:", JARON_FILE, "| rows:", len(rows), "| sha256:", digest, flush=True)
    return dest, len(rows)


def _load_run_model(run_dir, weights_name):
    from bloom.model import Bloom, Config
    from safetensors.torch import load_file
    run_dir = Path(run_dir)
    cfg = Config(**{k: v for k, v in json.loads((run_dir / "config.json").read_text()).items() if k in ARCH_200M})
    model = Bloom(cfg)
    model.load_state_dict(load_file(str(run_dir / weights_name)), strict=True)
    model.eval()
    return model, cfg


def evaluate_chat(parent_dir, run_dir, steps, device="cpu", output_items=0):
    """Parent vs candidate: locked eval (chat arithmetic, format, repetition) and the output pilot."""
    from tokenizers import Tokenizer
    from bloom.policy_eval import evaluate_locked_fast
    from bloom.output_suite import SUITE, load_suite, select_items, evaluate_outputs, regressions
    from bloom.pretrain.evaluate import generate as plain_generate

    parent_dir, run_dir = Path(parent_dir), Path(run_dir)
    tok = Tokenizer.from_file(str(parent_dir / "tokenizer.json"))
    eot = tok.token_to_id("<|endoftext|>")
    parent, pcfg = _load_run_model(parent_dir, "model.safetensors")
    cand, _ = _load_run_model(run_dir, "step-%06d.safetensors" % steps)
    parent.to(device)
    cand.to(device)
    report = {"device": device}
    p = evaluate_locked_fast(parent, tok, eot, device, repo_dir=Path(__file__).resolve().parent.parent)
    c = evaluate_locked_fast(cand, tok, eot, device, repo_dir=Path(__file__).resolve().parent.parent)
    report["parent_locked_eval"] = p["summary"]
    report["candidate_locked_eval"] = c["summary"]
    items, sha = load_suite(SUITE)
    if output_items:
        items = select_items(items, output_items)
    gen = lambda model, ids, context, n, temperature=0.0: plain_generate(model, ids, context, n, temperature=temperature)
    po = evaluate_outputs(parent, tok, pcfg.context, items, gen)
    co = evaluate_outputs(cand, tok, pcfg.context, items, gen)
    report["output_pilot"] = {"suite_sha256": sha, "items": len(items),
                              "parent": po["categories"], "candidate": co["categories"],
                              "regressed_categories": regressions(po, co),
                              "parent_rows": po["rows"], "candidate_rows": co["rows"]}
    (run_dir / "chat-eval.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare-parent")
    a.add_argument("--out", required=True)
    a.add_argument("--revision", default="auto")
    a.add_argument("--min-step", type=int, default=FINAL_STEP)
    a.add_argument("--repo", default=TEXT_REPO)
    j = sub.add_parser("fetch-jaron")
    j.add_argument("--out", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--parent", required=True)
    e.add_argument("--run", required=True)
    e.add_argument("--steps", type=int, required=True)
    e.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    import os
    token = os.environ.get("HF_TOKEN") or None
    if args.cmd == "prepare-parent":
        from huggingface_hub import HfApi
        prepare_parent(HfApi(token=token), args.out, args.repo, args.revision, args.min_step, token)
    elif args.cmd == "fetch-jaron":
        fetch_jaron(args.out, token)
    else:
        print(json.dumps({k: v for k, v in evaluate_chat(args.parent, args.run, args.steps, args.device).items()
                          if k != "output_pilot"}, indent=2))


if __name__ == "__main__":
    main()
