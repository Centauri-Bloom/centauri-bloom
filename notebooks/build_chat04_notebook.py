
import json
import sys
from pathlib import Path

CODE_REF = sys.argv[1] if len(sys.argv) > 1 else "alcor/chat-04-sft"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "bloom-chat-04-sft.ipynb"

md = """# Bloom Chat 0.4 — supervised fine-tune (SFT)

Fine-tunes **Bloom-Text-0.4** (197,655,552 parameters, 26 layers x 768, context 1,024) into **Bloom Chat 0.4**.

1. **Parent:** the newest Bloom 0.4 pretraining checkpoint on CENTAURI/Bloom-Text-0.4, searched across main and every PR (including draft WIP backups, where Offstage stores training/session-N/checkpoints/step-XXXXXXX/). By default it refuses to start unless that checkpoint is the finished **step 61,036**. The checkpoint is verified against the hashes in its state.json and pinned to its exact commit.
2. **Data:** Jaron's cleaned v2 instruction file (bloom_instruction_expanded_v2.json, 99,971 rows, downloaded from the public dataset Centauri-Bloom/Bloom-Text-Instructions and hash-checked) mixed with the open instruct sources (Dolly-15k, OASST1, GSM8K): the **Instruct mix v2** recipe used for Chat 0.3.
3. **Recipe:** same as Chat 0.3 SFT: 3,000 steps, batch 8 x grad-accum 4 (32 examples per step, about two passes over the 48,000-example mix), peak lr 5e-5 with warmup and cosine decay, loss on assistant tokens only.
4. **Evals:** parent vs candidate on the same validation windows (assistant-token loss), the locked eval (chat arithmetic exact match, format, repetition), and the output pilot.
5. **Upload (off by default):** opens a **new pull request** on Centauri-Bloom/Bloom-Chat-0.4 only if the candidate beats the parent on validation loss and locked chat arithmetic. Never writes to main.

Code is cloned from Centauri-Bloom/centauri-bloom at CODE_REF below.
"""

settings = '''#@title 1. Settings
STEPS = 3000 #@param {type:"integer"}
PARENT_REVISION = "auto" #@param {type:"string"}
#@markdown auto = highest-step checkpoint across main and all PRs on Bloom-Text-0.4. Or pin e.g. refs/pr/15.
MIN_PARENT_STEP = 61036 #@param {type:"integer"}
#@markdown Refuse to start unless the parent is at least this step (the finished 4B-token run ends at 61,036).
RUN_EVALS = True #@param {type:"boolean"}
UPLOAD = False #@param {type:"boolean"}
#@markdown Leave False to train and evaluate only. Set True only after Bloom-Chat-0.4 exists and you want a candidate PR.
FORCE_UPLOAD = False #@param {type:"boolean"}
CODE_REF = "CODEREF" #@param {type:"string"}
#@markdown Git branch or commit of centauri-bloom that holds the Chat 0.4 SFT code.

DATASET = "Instruct mix v2 (Jaron v2 + open)"
TEXT_REPO = "Centauri-Bloom/Bloom-Text-0.4"
CHAT_REPO = "Centauri-Bloom/Bloom-Chat-0.4"
if type(STEPS) is not int or not 1 <= STEPS <= 10000:
    raise ValueError("STEPS must be an integer from 1 to 10,000.")
print("Chat 0.4 SFT:", DATASET, "|", STEPS, "steps | parent:", PARENT_REVISION, "| min step:", MIN_PARENT_STEP,
      "| upload:", UPLOAD, "| code:", CODE_REF)
'''

setup = r'''#@title 2. Set up the environment
import os, sys, subprocess, json, shutil
from pathlib import Path
from datetime import datetime, timezone

IN_KAGGLE = Path("/kaggle/working").is_dir()
IN_COLAB = False
if not IN_KAGGLE:
    try:
        import google.colab  # noqa: F401
        IN_COLAB = True
    except ImportError:
        IN_COLAB = False

def checked(args, **kw):
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)
    print(p.stdout, flush=True)
    if p.returncode:
        raise RuntimeError(f"Command failed (exit {p.returncode}): {' '.join(map(str, args))}")
    return p.stdout

def find_repo(start):
    cur = Path(start).resolve()
    for p in [cur, *cur.parents]:
        if (p / "pyproject.toml").is_file() and (p / "bloom" / "model.py").is_file():
            return p
    return None

if IN_KAGGLE or IN_COLAB:
    REPO = Path("/kaggle/working/centauri-bloom" if IN_KAGGLE else "/content/centauri-bloom")
    BASE = Path("/kaggle/working/centauri-bloom-runs" if IN_KAGGLE else "/content/centauri-bloom-runs")
    if REPO.exists():
        shutil.rmtree(REPO)
    checked(["git", "clone", "-q", "https://github.com/Centauri-Bloom/centauri-bloom.git", str(REPO)])
    checked(["git", "-C", str(REPO), "checkout", "-q", CODE_REF])
else:
    REPO = find_repo(Path.cwd())
    if REPO is None:
        raise RuntimeError("Run on Kaggle or Colab, or from a centauri-bloom checkout.")
    BASE = REPO.parent / "runs"
CODE_SHA = checked(["git", "-C", str(REPO), "rev-parse", "HEAD"]).strip()
print("Code commit:", CODE_SHA)
os.chdir(REPO)
BASE.mkdir(parents=True, exist_ok=True)
checked([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."])
checked([sys.executable, "-m", "pip", "install", "-q", "tokenizers", "datasets", "huggingface_hub", "safetensors", "gguf"])

from bloom.notebook_workflow import pick_device, preflight, sha256
DEVICE = pick_device()
if IN_KAGGLE and DEVICE != "cuda":
    raise RuntimeError("Enable a GPU accelerator (T4 x2) in the Kaggle notebook settings, then restart.")
if DEVICE == "cuda" and shutil.which("nvidia-smi"):
    checked(["nvidia-smi", "-L"])
preflight(DEVICE)
print("Device:", DEVICE)
'''

auth = r'''#@title 3. Hugging Face token (optional unless UPLOAD is on)
token = None
try:
    if IN_KAGGLE:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")
    else:
        token = os.environ.get("HF_TOKEN")
except Exception as exc:
    print("No Kaggle secret HF_TOKEN available:", type(exc).__name__)
if not token and UPLOAD:
    from getpass import getpass
    token = getpass("Hugging Face write token: ")
if token:
    os.environ["HF_TOKEN"] = token
from huggingface_hub import HfApi
API = HfApi(token=token or None)
print("HF token:", "found" if token else "not found (public downloads only)")
CHAT_REPO_EXISTS = True
try:
    API.model_info(CHAT_REPO)
    print("Target repo exists:", CHAT_REPO)
except Exception:
    CHAT_REPO_EXISTS = False
    print("Target repo does not exist yet:", CHAT_REPO, "- training and evals still work; create it on Hugging Face before uploading.")
if UPLOAD and not CHAT_REPO_EXISTS:
    raise RuntimeError("UPLOAD is on but " + CHAT_REPO + " does not exist. Create the public repo first, or set UPLOAD = False.")
del token
'''

parent = r'''#@title 4. Prepare the Bloom 0.4 parent checkpoint and Jaron's data
from bloom.chat04 import prepare_parent, fetch_jaron
PARENT_DIR = BASE / "chat04-parent"
PARENT_DIR, PARENT_METRICS = prepare_parent(API, PARENT_DIR, TEXT_REPO, PARENT_REVISION.strip() or "auto",
                                            MIN_PARENT_STEP, token=API.token)
print(json.dumps(PARENT_METRICS, indent=1))
JARON_PATH, JARON_ROWS = fetch_jaron(BASE / "jaron", token=API.token)
'''

train = r'''#@title 5. Fine-tune
OUT_DIR = BASE / ("bloom-chat-0.4-sft-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"))
payload = json.dumps(dict(recipe=DATASET, steps=STEPS, repo_dir=str(REPO), out_dir=str(OUT_DIR),
                          jaron_path=[str(JARON_PATH)], recover=False, model_size="200M", device=DEVICE,
                          parent_run_dir=str(PARENT_DIR), stage="sft", locked_eval=bool(RUN_EVALS)))
script = ("import json,sys,os; from huggingface_hub import HfApi; from bloom.notebook_workflow import preflight; "
          "from bloom.trainer import run_training; args=json.loads(sys.argv[1]); preflight(args['device']); "
          "run_training(HfApi(token=os.environ.get('HF_TOKEN') or None), **args)")
t0 = datetime.now(timezone.utc)
result = subprocess.run([sys.executable, "-u", "-c", script, payload])
if result.returncode:
    raise RuntimeError("Training failed; see the log above. Partial checkpoints are in " + str(OUT_DIR))
metrics = json.loads((OUT_DIR / "metrics.json").read_text())
print("Run folder:", OUT_DIR, "| wall time:", datetime.now(timezone.utc) - t0)
'''

evals = r'''#@title 6. Compare candidate with parent
print("Validation loss (assistant tokens, same windows): parent %.4f -> candidate %.4f" % (
    metrics["parent_val_loss_same_windows"], metrics["val_loss"]))
print("Per-source validation loss:", json.dumps(metrics.get("source_val_losses"), indent=1))
for key in ("parent_locked_eval", "candidate_locked_eval"):
    if metrics.get(key):
        m = metrics[key]
        print(key, "|", json.dumps({k: v for k, v in m.items() if not isinstance(v, (list, dict))}))
CHAT_EVAL = None
if RUN_EVALS:
    from bloom.chat04 import evaluate_chat
    CHAT_EVAL = evaluate_chat(PARENT_DIR, OUT_DIR, STEPS, device=DEVICE)
    print("Output pilot parent:   ", json.dumps(CHAT_EVAL["output_pilot"]["parent"]))
    print("Output pilot candidate:", json.dumps(CHAT_EVAL["output_pilot"]["candidate"]))
    print("Regressed categories:", CHAT_EVAL["output_pilot"]["regressed_categories"])
ev = json.loads((OUT_DIR / "evaluation.json").read_text())
print(json.dumps(ev.get("candidate_samples"), indent=1))
'''

upload = r'''#@title 7. Optional: open the candidate PR (never main), then scrub tokenized data
from bloom.posttrain import assert_upload_clean, scrub_private_artifacts, provenance_is_private_safe
from bloom.notebook_workflow import submit_candidate, upload_base_revision
prov = json.loads((OUT_DIR / "data-provenance.json").read_text())
if not provenance_is_private_safe(prov):
    raise RuntimeError("data-provenance.json contains raw example fields; refusing to upload.")
worse = metrics["val_loss"] > metrics["parent_val_loss_same_windows"]
locked_worse = False
if metrics.get("parent_locked_eval") and metrics.get("candidate_locked_eval"):
    locked_worse = metrics["candidate_locked_eval"]["arithmetic_exact"] < metrics["parent_locked_eval"]["arithmetic_exact"]
if not UPLOAD:
    print("UPLOAD is off; nothing was sent to Hugging Face.")
elif (worse or locked_worse) and not FORCE_UPLOAD:
    print("Candidate did not beat its parent (val loss worse: %s, locked arithmetic worse: %s); not uploading." % (worse, locked_worse))
else:
    assert_upload_clean(["model.safetensors", "config.json", "tokenizer.json", "metrics.json",
                         "data-provenance.json", "evaluation.json", "bloom-f32.gguf"])
    if metrics["additional_steps"] != STEPS or metrics["dataset"] != DATASET or metrics["target_repo"] != CHAT_REPO:
        raise RuntimeError("Run settings differ from the completed candidate.")
    submit_candidate(API, CHAT_REPO, OUT_DIR, STEPS, upload_base_revision(metrics), metrics["run_name"])
    print("A PR was opened on", CHAT_REPO, "- review it before merging. Main was not touched.")
print("Scrubbed:", scrub_private_artifacts(OUT_DIR))
'''

def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c

settings = settings.replace("CODEREF", CODE_REF)
nb = {"cells": [cell("markdown", md), cell("code", settings), cell("code", setup), cell("code", auth),
                cell("code", parent), cell("code", train), cell("code", evals), cell("code", upload)],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
OUT.write_text(json.dumps(nb, indent=1))
print(OUT)
