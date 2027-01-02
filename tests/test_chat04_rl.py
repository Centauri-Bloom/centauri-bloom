import json
import random
import subprocess
import sys
from pathlib import Path

import torch

from bloom import chat04_rl as rl
from bloom.fastgen import generate_batch
from bloom.rft import load_locked_eval, normalize_prompt

ROOT = Path(__file__).resolve().parents[1]


def test_generated_arithmetic_never_overlaps_locked_eval(tmp_path):
    _, data = rl.smoke_fixture(tmp_path, ROOT)
    locked = load_locked_eval(repo_dir=ROOT)
    arith = [i for i in locked["items"] if i["task"] == "exact-number"]
    assert len(arith) == 205
    assert all(rl.arithmetic_key(i["prompt"]) is not None for i in arith)
    sampler = rl.Sampler(data["guard"], data["gsm8k"], data["chat"], None, rl.Settings().seed)
    tasks = sampler.batch(3000)
    report = rl.overlap_report(ROOT, data, {normalize_prompt(t["prompt"]) for t in tasks})
    assert not any(report["sampled_training_prompts"].values())
    facts = {rl.arithmetic_key(i["prompt"]) for i in arith}
    norms = {normalize_prompt(i["prompt"]) for i in locked["items"]}
    for t in tasks:
        assert normalize_prompt(t["prompt"]) not in norms
        if t["kind"] in rl.ARITH:
            op, a, b = rl.arithmetic_key(t["prompt"])
            assert (op, a, b) not in facts
            expected = {"+": a + b, "-": a - b, "*": a * b}[op]
            assert t["gold"] == str(expected)
        if t["kind"] == "subtraction_negative":
            assert int(t["gold"]) < 0
    assert sampler.counts["multiplication"] > sampler.counts["addition"]
    assert sampler.counts["subtraction_negative"] > sampler.counts["subtraction_nonnegative"]


def test_reworded_eval_questions_are_blocked():
    guard = rl.Guard(["What is 12 times 5?", "Subtract 11 from 4."])
    for p in ("Multiply 5 by 12.", "What is 5 times 12?", "What is 4 minus 11?", "4 - 11"):
        assert guard.blocked(p)


def test_exact_rewards_stopping_and_repetition():
    task = {"kind": "subtraction_negative", "prompt": "What is 5 minus 9?", "gold": "-4"}
    ids = [4, 5, 0]
    good = rl.score(task, "5 - 9 equals -4.", ids, True)
    wrong = rl.score(task, "5 - 9 equals -3.", ids, True)
    unsigned = rl.score(task, "5 - 9 equals 4.", ids, True)
    cut = rl.score(task, "5 - 9 equals -4.", ids[:-1], False)
    ramble = rl.score(task, "5 - 9 equals -4.\nUser: next", ids, True)
    repeated = rl.score(task, "5 - 9 equals -4.\n5 - 9 equals -4.", ids, True)
    assert good["correct"] and good["clean_stop"]
    assert not wrong["correct"] and not unsigned["correct"]
    assert wrong["parts"]["exact"] == 0
    assert good["reward"] > wrong["reward"]
    assert good["reward"] > cut["reward"]
    assert not ramble["clean_stop"] and not ramble["correct"]
    assert repeated["parts"]["repetition"] < 0

    gsm = {"kind": "gsm8k", "prompt": "How many pears?", "gold": "72"}
    assert rl.gsm_answer("48/2 = 24.\n#### 72") == "72"
    assert rl.score(gsm, "She has 24 + 48 = 72 pears.\n#### 72", ids, True)["correct"]
    assert not rl.score(gsm, "She has 71 pears.\n#### 71", ids, True)["correct"]
    chat = {"kind": "chat", "prompt": "Tell me about the Moon."}
    normal = rl.score(chat, "The Moon is Earth's natural satellite and goes around our planet.", list(range(1, 25)) + [0], True)
    empty = rl.score(chat, "", [0], True)
    assert normal["reward"] > empty["reward"]


def test_batched_generation_and_logprobs_match_reference(tmp_path):
    parent, _ = rl.smoke_fixture(tmp_path, ROOT)
    model, _ = rl.load_model(parent, "cpu")
    rng = random.Random(1)
    prefixes = [[rng.randint(2, 20) for _ in range(n)] for n in (1, 3, 3, 7, 12, 2)]
    ours = rl.generate(model, prefixes, 1, 16, 0, 0, "cpu")
    base = generate_batch(model, prefixes, 1, 16, 0, 0, "cpu")
    assert ours == base

    samples = [{"prefix": prefixes[0], "ids": [3, 4, 0]}, {"prefix": prefixes[3], "ids": [5, 0]}]
    with torch.no_grad():
        lp, mask = rl.completion_logprobs(model, samples, 0, "cpu")
        for i, s in enumerate(samples):
            seq = s["prefix"] + s["ids"]
            full = torch.log_softmax(model(torch.tensor([seq[:-1]])), dim=-1)[0]
            expected = [float(full[len(s["prefix"]) - 1 + j, t]) for j, t in enumerate(s["ids"])]
            torch.testing.assert_close(lp[i, :len(expected)], torch.tensor(expected), atol=1e-5, rtol=1e-5)
            assert int(mask[i].sum()) == len(s["ids"])


def test_tiny_pipeline_writes_candidate_and_evaluations(tmp_path):
    settings = rl.Settings(steps=2, prompts_per_step=6, group_size=2, micro_batch=4,
                           checkpoint_every=1, warmup_steps=1, gsm8k_eval=2, lr=0.001)
    out = rl.run(tmp_path, settings, smoke=True)
    for name in ("model.safetensors", "step-000002.safetensors", "config.json", "tokenizer.json",
                 "metrics.json", "data-provenance.json", "run-settings.json", "lineage.json",
                 "evaluation.json", "verdict.txt", "rl-log.jsonl"):
        assert (out / name).is_file(), name
    for role in ("parent", "candidate"):
        for name in ("locked-arithmetic", "locked-eval", "bloom-benchmark-v0.1", "gsm8k", "summary"):
            assert (out / "evals" / ("%s-%s.json" % (name, role))).is_file()
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["weights_sha256"] == rl.sha256(out / "model.safetensors")
    assert metrics["weights_sha256"] != metrics["parent_weights_sha256"]
    assert metrics["candidate_uploadable"] is False
    assert "BLOOM CHAT 0.4 RL - VERDICT" in (out / "verdict.txt").read_text()
    assert not (out / "checkpoints").exists()


def test_time_budget_stops_and_keeps_candidate(tmp_path):
    settings = rl.Settings(steps=5, prompts_per_step=2, group_size=2, micro_batch=4,
                           checkpoint_every=10, train_hours=1e-9, gsm8k_eval=1)
    out = rl.run(tmp_path, settings, smoke=True)
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["stopped"] == "time budget"
    assert metrics["additional_steps"] == 1
    assert (out / "model.safetensors").is_file()


def test_notebook_builder_pins_code_and_uses_no_secrets(tmp_path):
    out = tmp_path / "rl.ipynb"
    sha = "a" * 40
    subprocess.run([sys.executable, str(ROOT / "notebooks" / "build_chat04_rl_notebook.py"), sha, str(out)],
                   check=True, capture_output=True)
    nb = json.loads(out.read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for c in code:
        compile(c, str(out), "exec")
    joined = "\n".join(code)
    assert 'CODE_REF = "%s"' % sha in joined
    assert "UPLOAD = False" in joined
    assert "UserSecretsClient" not in joined
