"""Build the Bloom Chat 0.4 RL notebook pinned to a merged main commit.

Usage: python notebooks/build_chat04_rl_notebook.py <40-character merge commit> [output.ipynb]
"""
import json
import re
import sys
import uuid
from pathlib import Path

if len(sys.argv) < 2 or not re.fullmatch(r"[0-9a-f]{40}", sys.argv[1]):
    raise SystemExit("Pass the full 40-character SHA of a merged main commit.")
CODE_REF = sys.argv[1]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "bloom-chat-04-rl.ipynb"

md = """# Bloom Chat 0.4 — reinforcement learning (GRPO)

Starts from **Centauri-Bloom/Bloom-Chat-0.4**, revision **refs/pr/1** (197,655,552 parameters).

- **Prompts:** generated arithmetic (35% multiplication, 25% subtraction with negative answers, 10% addition and other subtraction), generated word problems (5%), GSM8K train (15%), and Dolly, OASST1 and Jaron chat prompts (10%).
- **Rewards:** exact final answers, clean stopping, and penalties for repetition and rambling. A KL penalty keeps the model close to the frozen parent. A small auxiliary loss teaches correct arithmetic answers when none of the sampled answers is correct.
- **Schedule:** up to 1,000 steps, 16 prompts x 8 answers per step; training stops after 3 hours from the start so the final evaluations fit within about 4 hours.
- **Evals:** parent vs candidate on the locked 205 arithmetic questions, locked eval, the SFT validation windows, Bloom Benchmark v0.1 (raw outputs for manual grading), and 100 GSM8K test questions.

Kaggle settings: **GPU T4 x2**, **Internet on**, **Private**, **no inputs**. No secret is needed: all downloads are public and nothing is uploaded. Outputs are saved under `/kaggle/working/centauri-bloom-runs/`.
"""

settings = '''#@title 1. Settings
STEPS = 1000 #@param {type:"integer"}
GROUP_SIZE = 8 #@param {type:"integer"}
PROMPTS_PER_STEP = 16 #@param {type:"integer"}
TRAIN_HOURS = 3.0 #@param {type:"number"}
#@markdown Stop RL this many hours after the pipeline starts, then run the final evaluations.
CHECKPOINT_EVERY = 100 #@param {type:"integer"}
UPLOAD = False #@param {type:"boolean"}
#@markdown Must stay False. Download the result and upload it separately as a new Hugging Face PR if it beats the parent.
CODE_REF = "CODEREF" #@param {type:"string"}
PARENT_REPO = "Centauri-Bloom/Bloom-Chat-0.4"
PARENT_REVISION = "refs/pr/1"

if UPLOAD:
    raise ValueError("This notebook only trains and evaluates. Leave UPLOAD = False.")
if type(STEPS) is not int or not 1 <= STEPS <= 5000:
    raise ValueError("STEPS must be an integer from 1 to 5,000.")
if type(GROUP_SIZE) is not int or GROUP_SIZE < 2 or type(PROMPTS_PER_STEP) is not int or PROMPTS_PER_STEP < 1:
    raise ValueError("GROUP_SIZE must be at least 2 and PROMPTS_PER_STEP at least 1.")
if not 0 < TRAIN_HOURS <= 3.25:
    raise ValueError("TRAIN_HOURS must be greater than 0 and at most 3.25.")
print("Chat 0.4 RL | parent:", PARENT_REPO, PARENT_REVISION, "| steps:", STEPS,
      "|", PROMPTS_PER_STEP, "x", GROUP_SIZE, "| upload:", UPLOAD, "| code:", CODE_REF)
'''

setup = r'''#@title 2. Set up the environment (public downloads only)
import os, sys, subprocess, json, shutil
from pathlib import Path

IN_KAGGLE = Path("/kaggle/working").is_dir()
if not IN_KAGGLE:
    raise RuntimeError("This notebook is set up for Kaggle. Locally, run python -m bloom.chat04_rl.")

def checked(args, **kw):
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)
    if p.stdout.strip():
        print(p.stdout, flush=True)
    if p.returncode:
        raise RuntimeError(f"Command failed (exit {p.returncode}): {' '.join(map(str, args))}")
    return p.stdout

REPO = Path("/tmp/centauri-bloom-rl")
BASE = Path("/kaggle/working/centauri-bloom-runs")
if REPO.exists():
    shutil.rmtree(REPO)
REPO.mkdir(parents=True)
checked(["git", "init", "-q", str(REPO)])
checked(["git", "-C", str(REPO), "remote", "add", "origin", "https://github.com/Centauri-Bloom/centauri-bloom.git"])
checked(["git", "-C", str(REPO), "fetch", "-q", "--depth", "1", "origin", CODE_REF])
checked(["git", "-C", str(REPO), "checkout", "-q", "--detach", "FETCH_HEAD"])
CODE_SHA = checked(["git", "-C", str(REPO), "rev-parse", "HEAD"]).strip()
if CODE_SHA != CODE_REF:
    raise RuntimeError("Checked-out code does not match CODE_REF.")
print("Code commit:", CODE_SHA)
os.chdir(REPO)
BASE.mkdir(parents=True, exist_ok=True)

checked([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."])
checked([sys.executable, "-m", "pip", "install", "-q", "tokenizers", "datasets", "huggingface_hub", "safetensors"])

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ.pop("HF_TOKEN", None)
os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
from bloom.notebook_workflow import preflight
import torch
preflight("cuda" if torch.cuda.is_available() else "cpu")
if not torch.cuda.is_available():
    raise RuntimeError("Enable a GPU accelerator (T4 x2) in the Kaggle notebook settings, then restart.")
checked(["nvidia-smi", "-L"])
print("Public downloads only; upload is off.")
'''

train = r'''#@title 3. Train with GRPO, then evaluate parent and candidate
if UPLOAD:
    raise ValueError("This notebook only trains and evaluates. Leave UPLOAD = False.")
RL = dict(steps=STEPS, group_size=GROUP_SIZE, prompts_per_step=PROMPTS_PER_STEP,
          train_hours=float(TRAIN_HOURS), checkpoint_every=CHECKPOINT_EVERY)
env = dict(os.environ)
env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
result = subprocess.run([sys.executable, "-u", "-m", "bloom.chat04_rl", "--base", str(BASE),
                         "--device", "cuda", "--code-ref", CODE_SHA, "--settings", json.dumps(RL)],
                        cwd=str(REPO), env=env)
if result.returncode:
    raise RuntimeError("RL run failed; see the log above. Any saved checkpoints are under " + str(BASE))
OUT_DIR = Path(json.loads((BASE / "latest-chat04-rl.json").read_text())["out_dir"])
print("Run folder:", OUT_DIR)
'''

final = r'''#@title 4. Show the saved verdict and output files
print((OUT_DIR / "verdict.txt").read_text())
for path in sorted(OUT_DIR.rglob("*")):
    if path.is_file():
        print("%10.2f MB  %s" % (path.stat().st_size / 1e6, path.relative_to(OUT_DIR)))
print("UPLOAD is off; nothing was sent to Hugging Face.")
'''

def cell(kind, text, i):
    text = text.replace("CODEREF", CODE_REF)
    c = {"cell_type": kind, "id": uuid.uuid5(uuid.NAMESPACE_URL, "bloom-chat04-rl-%d" % i).hex[:12],
         "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c

parts = [("markdown", md), ("code", settings), ("code", setup), ("code", train), ("code", final)]
nb = {"cells": [cell(kind, text, i) for i, (kind, text) in enumerate(parts)],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(OUT)
