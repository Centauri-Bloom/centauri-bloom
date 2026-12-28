"""Compare a Bloom Text HF PR against the current merged parent on fixed local shards.

No uploads or merges. Requires the project's training extras and a complete local
validation shard directory. Use only trusted local evaluation data.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time

from .review_policy import assess


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def newest(files):
    matches = []
    for name in files:
        m = re.fullmatch(r"training/session-(\d+)/checkpoints/step-(\d+)/state\.json", name)
        if m:
            matches.append((int(m[1]), int(m[2]), name))
    if not matches:
        raise ValueError("No resumable Bloom Text checkpoint found")
    return max(matches)


def review(repo, pr, shards, windows=8, device="cpu", threshold=0.02, retention_items=8, output_items=20, output_suite=None):
    from huggingface_hub import HfApi, hf_hub_download
    import torch
    from safetensors.torch import load_file
    from .pretrain.model import Bloom, load_config, param_count, browser_problems
    from .pretrain.data import val_windows
    from .pretrain.train import evaluate

    if pr < 1 or windows < 1:
        raise ValueError("PR and windows must be positive")
    api = HfApi()
    main_sha = api.model_info(repo, revision="main").sha
    pr_sha = api.model_info(repo, revision=f"refs/pr/{pr}").sha

    def fetch(name, rev):
        return Path(hf_hub_download(repo_id=repo, filename=name, revision=rev))

    def read(name, rev):
        return json.loads(fetch(name, rev).read_text())

    parent_files = api.list_repo_files(repo, revision=main_sha)
    candidate_files = api.list_repo_files(repo, revision=pr_sha)
    ps, pstep, pp = newest(parent_files)
    cs, cstep, cp = newest(candidate_files)
    if cs != ps + 1 or cstep <= pstep:
        raise ValueError("Candidate is not the next session after the current merged parent")
    parent = read(pp, main_sha)
    candidate = read(cp, pr_sha)
    recipe = read(f"training/session-{cs}/recipe.json", pr_sha)
    if (recipe.get("parent_session") != ps or recipe.get("parent_step") != pstep
        or recipe.get("parent_weights_sha256") != parent["weights_sha256"]):
        raise ValueError("Candidate recipe does not match the current merged parent")
    if candidate["step"] != cstep or parent["step"] != pstep:
        raise ValueError("Checkpoint step mismatch")
    for state in (parent, candidate):
        settings = state["settings"]
        expected = state["step"] * settings["global_seqs"] * settings["context"]
        if state["tokens_seen"] != expected:
            raise ValueError("Checkpoint token counter mismatch")
    if parent["settings"]["global_seqs"] != candidate["settings"]["global_seqs"]:
        raise ValueError("Global batch changed; separate review required")
    for key in ("config_sha256", "tokenizer_sha256"):
        if parent["settings"][key] != candidate["settings"][key]:
            raise ValueError(f"Different {key}; requires a separate evaluation protocol")
    config = fetch("config.json", main_sha)
    tokenizer = fetch("tokenizer.json", main_sha)
    for path, key in ((config, "config_sha256"), (tokenizer, "tokenizer_sha256")):
        if digest(path) != parent["settings"][key]:
            raise ValueError(f"Parent {key} mismatch")
    # The candidate root artifacts must agree with the declared architecture.
    for filename, key in (("config.json", "config_sha256"), ("tokenizer.json", "tokenizer_sha256")):
        if digest(fetch(filename, pr_sha)) != candidate["settings"][key]:
            raise ValueError(f"Candidate {key} mismatch")

    shards = Path(shards)
    manifest_path = shards / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if digest(shards / "tokenizer.json") != parent["settings"]["tokenizer_sha256"]:
        raise ValueError("Validation tokenizer mismatch")
    if manifest["tokenizer_sha256"] != parent["settings"]["tokenizer_sha256"]:
        raise ValueError("Manifest tokenizer mismatch")
    # Verify the exact validation files used by val_windows before evaluation.
    for name, entry in manifest["sources"].items():
        filename = entry.get("val_file")
        if not filename:
            continue
        if Path(name).name != name or Path(filename).name != filename:
            raise ValueError("Invalid validation path")
        expected = entry["files"][filename]["sha256"]
        if digest(shards / name / filename) != expected:
            raise ValueError(f"Validation hash mismatch: {name}")
    cfg = load_config(config)
    if browser_problems(cfg) or param_count(cfg) != parent["params"] or candidate["params"] != parent["params"]:
        raise ValueError("Architecture mismatch")
    batches = val_windows(shards, cfg.context, windows)
    if not batches:
        raise ValueError("No validation windows")
    dev = torch.device(device)
    if dev.type not in {"cpu", "cuda", "mps"}:
        raise ValueError("Supported review devices are cpu, cuda and mps")

    from .pretrain.arithmetic import LOCKED_EVAL
    from .pretrain.evaluate import arithmetic_eval, generate
    from .output_suite import SUITE, load_suite, select_items, evaluate_outputs, regressions
    from tokenizers import Tokenizer
    if retention_items < 0:
        raise ValueError("retention_items must be nonnegative")
    locked = json.loads(Path(LOCKED_EVAL).read_text()) if retention_items else None
    items = locked["items"][:retention_items] if locked else []
    pilot, pilot_sha = load_suite(output_suite or SUITE)
    pilot = select_items(pilot, output_items)
    tok = Tokenizer.from_file(str(tokenizer)) if items or pilot else None

    def score(state, path, revision):
        weights = fetch(path.rsplit("/", 1)[0] + "/model.safetensors", revision)
        if digest(weights) != state["weights_sha256"]:
            raise ValueError("Weights hash mismatch")
        model = Bloom(cfg)
        model.load_state_dict(load_file(str(weights)), strict=True)
        model.head.weight = model.tokens.weight
        model.to(dev)
        result = evaluate(model, batches, dev, False, batch=1)
        retention = arithmetic_eval(model, tok, cfg.context, items) if items else None
        outputs = evaluate_outputs(model, tok, cfg.context, pilot, generate) if pilot else None
        del model
        return result, retention, outputs

    p, pr_ret, pr_outputs = score(parent, pp, main_sha)
    c, ca_ret, ca_outputs = score(candidate, cp, pr_sha)
    decision = assess(p, c, max_relative_regression=threshold)
    retention = None
    if pr_ret and ca_ret and pr_ret["n"] and pr_ret["n"] == ca_ret["n"]:
        retention = {"parent": pr_ret, "candidate": ca_ret,
                     "locked_eval_sha256": digest(LOCKED_EVAL)}
        if any(ca_ret[k] < pr_ret[k] for k in ("plain_exact", "chat_exact")):
            decision["recommendation"] = "needs_review"
            decision["retention_regression"] = True
    else:
        decision["recommendation"] = "needs_review"
    output_results = None
    if pr_outputs and ca_outputs:
        output_regressions = regressions(pr_outputs, ca_outputs)
        output_results = {"suite_sha256": pilot_sha, "parent": pr_outputs,
                          "candidate": ca_outputs, "regressions": output_regressions}
        if output_regressions:
            decision["recommendation"] = "needs_review"
    else:
        decision["recommendation"] = "needs_review"
    return {"repo": repo, "pr": pr, "parent_revision": main_sha, "candidate_revision": pr_sha,
            "parent_session": ps, "parent_step": pstep, "candidate_session": cs,
            "candidate_step": cstep, "parent_weights_sha256": parent["weights_sha256"],
            "candidate_weights_sha256": candidate["weights_sha256"],
            "validation_manifest_sha256": digest(manifest_path), "windows_per_source": windows,
            "device": device, "torch_version": torch.__version__, "policy_version": 1,
            "decision": decision, "arithmetic_retention": retention, "output_pilot": output_results,
            "note": "Base loss and limited arithmetic retention only. Broader capability and chat retention require human review."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default="Centauri-Bloom/Bloom-Text-0.4")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pr", type=int)
    mode.add_argument("--watch", action="store_true")
    p.add_argument("--shards", type=Path, required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    p.add_argument("--windows", type=int, default=8)
    p.add_argument("--max-relative-regression", type=float, default=0.02)
    p.add_argument("--out", type=Path, required=True, help="Report file, or directory in watch mode")
    p.add_argument("--retention-items", type=int, default=8)
    p.add_argument("--output-items", type=int, default=20)
    p.add_argument("--output-suite", type=Path, help="Trusted local output-pilot-v1 JSON, including private held-out prompts")
    p.add_argument("--interval", type=int, default=300)
    a = p.parse_args()
    def save(report, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp = destination.with_suffix(destination.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        os.replace(tmp, destination)
        print(report["decision"]["recommendation"], destination, flush=True)

    def run(pr):
        return review(a.repo, pr, a.shards, a.windows, a.device, a.max_relative_regression, a.retention_items, a.output_items, a.output_suite)

    if not a.watch:
        save(run(a.pr), a.out)
        return
    if a.interval < 60:
        p.error("--interval must be at least 60 seconds")
    from huggingface_hub import HfApi
    api = HfApi()
    a.out.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            main_sha = api.model_info(a.repo, revision="main").sha
            for discussion in api.get_repo_discussions(repo_id=a.repo, discussion_type="pull_request"):
                if discussion.status not in ("open", "draft"):
                    continue
                pr = int(discussion.num)
                try:
                    sha = api.model_info(a.repo, revision=f"refs/pr/{pr}").sha
                    destination = a.out / f"pr-{pr}-{main_sha}-{sha}.json"
                    if destination.exists():
                        continue
                    report = run(pr)
                    # Revisions may change while evaluation is running.
                    if report["parent_revision"] != main_sha or report["candidate_revision"] != sha:
                        print("Revision changed; retrying next poll", pr, flush=True)
                        continue
                    save(report, destination)
                except ValueError as exc:
                    save({"repo": a.repo, "pr": pr, "parent_revision": main_sha,
                          "candidate_revision": sha, "reason": str(exc),
                          "decision": {"recommendation": "not_eligible"}}, destination)
                except Exception as exc:
                    print(f"PR {pr} needs retry: {type(exc).__name__}: {exc}", flush=True)
        except Exception as exc:
            print(f"Discovery failed: {type(exc).__name__}: {exc}", flush=True)
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
