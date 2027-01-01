"""Generates the universal Kaggle training notebook: notebooks/train.ipynb.

Usage: python notebooks/build_train_notebook.py [REPO_SHA]
Re-run after editing this file so notebooks/train.ipynb stays in sync with it."""
import json
import sys
from pathlib import Path

SHA = sys.argv[1] if len(sys.argv) > 1 else "a4b1bac19c7e96cf7b5fd36c2c0068886deb46dd"
REF = "main"
HERE = Path(__file__).resolve().parent

_ids = iter(range(10**6))


def md(s):
    return {"cell_type": "markdown", "id": f"cell-{next(_ids)}", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "id": f"cell-{next(_ids)}", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}


# ---- Universal Contributor Session Notebook (bloom-session.ipynb) ----
SESSION_MD_0 = """# Centauri Bloom — Universal Text Training Session

One universal Kaggle notebook for training **any Centauri Bloom Text model** (`0.4` 200M, `0.3` 100M, or a custom config/HF repo) and **any session** (auto-resuming the latest published Hugging Face checkpoint, resuming a specific session/step, or starting Session 1 from scratch).

**How it works (4 cells):**
1. **Cell 1 — Setup & Authorization (run first):** Configure your model, session mode, duration, shard dataset (including **exact cursor-resume** vs **`--allow-data-switch`**), tokens (`HF_TOKEN` and optional `BLOOM_TELEMETRY_GITHUB_TOKEN`), live telemetry, and explicit run authorization — before anything is downloaded or executed. Works both **interactively** (widget form with masked token inputs) and in **background Commit mode** (`Save Version -> Save & Run All`, using Kaggle Secrets + Cell 1 defaults without ever hanging).
2. **Cell 2 — Prepare & Verify:** Checks authorization and GPU, verifies the attached shard dataset, clones the pinned training code to `/tmp`, and either pulls + SHA-256 verifies the target Hugging Face checkpoint or initializes Session 1 from scratch.
3. **Cell 3 — Train & Verify:** Runs bounded training (DDP on multi-GPU, single-process on 1 GPU / MPS / CPU), sends live telemetry pings to [westonrosch.com/projects/centauri-bloom/training/](https://westonrosch.com/projects/centauri-bloom/training/) when enabled, and verifies the saved resumable checkpoint.
4. **Cell 4 — Publish as Hugging Face PR:** Opens a pull request (`create_pr=True`) on Hugging Face with the verified checkpoint, manifest, recipe, log, and training summary. Publishing and live telemetry are opt-in; public checkpoint downloads and local training need no tokens. Never writes directly to `main`. If upload fails, rerun **Cell 4 only** (training is never rerun).

**Contributor runs:** Set `AUTHORIZE_RUN` after reviewing the configuration. Checkpoints stay in the run output when publishing is off. Use your own credentials in Kaggle Secrets or environment variables only if you opt into publishing or live telemetry. Never put tokens in cells or commits.

**Hardware, Kaggle & Colab settings:** Chip-agnostic — auto-detects CUDA/ROCm GPUs, MPS, or CPU and scales gradient accumulation to preserve the global batch size. On **Kaggle**, use Internet **On**, Persistence **Off**, and any GPU accelerator (e.g. **GPU T4 x2** or **P100**). On **Google Colab**, checkpoints persist to Google Drive (`COLAB_DRIVE_DIR`) when mounted, and setting `HF_BACKUP_EVERY_MIN` periodically backs up checkpoints to a Hugging Face PR during training. Input: attach a Bloom shard dataset (e.g. `westonrosch/bloom-100m-shards-s5` or your own shard dataset built by ``python -m bloom.pretrain.build_data``), or set `SHARD_DATASET` in Cell 1 to a Hugging Face dataset id to download it instead · Secrets: `HF_TOKEN` (write token for the target HF repo) and optionally `BLOOM_TELEMETRY_GITHUB_TOKEN` (GitHub PAT with `Contents: write` on `Centauri-Bloom/centauri-bloom` for live monitor pings).
"""

SESSION_CELL_1 = f'''# Cell 1 — Setup, Tokens, Dataset/Resume Policy & Explicit Authorization.
# ALL configuration happens here BEFORE any checkpoint download, repo clone, or shard verification.
import os

# ---- 1. Model & Session Target ----
MODEL_PRESET = "0.4"           # "0.4" (197.7M Text 0.4), "0.3" (98.4M Text 0.3), "0.5" (355M Llama-style), or "custom"
START_MODE = "resume_hf_latest"  # "resume_hf_latest" | "resume_hf_specific" | "from_scratch"

HF_REPO = ""                   # blank = preset default ("Centauri-Bloom/Bloom-Text-0.4" for 0.4, "Centauri-Bloom/Bloom-Text-0.3" for 0.3)
CONFIG_PATH = ""               # blank = preset default ("configs/bloom-0.4-200m.json" for 0.4, "configs/bloom-0.3-100m.json" for 0.3)
PARENT_SESSION = None          # None = auto-discover newest training/session-*/checkpoints/step-* on HF main (or set e.g. 5)
PARENT_STEP = None             # None = newest step in that session (or set e.g. 22888)
PARENT_REVISION = ""           # HF revision to resume from: "" = main, or an unmerged PR such as "refs/pr/4"
REPO_REF = "{REF}"
REPO_SHA = "{SHA}"
CODE_REPO = "https://github.com/Centauri-Bloom/centauri-bloom.git"  # where the pinned training code is fetched

# ---- 2. Training Budget & Hyperparameters (blank/0 = preset or checkpoint defaults) ----
TARGET_STEP = 0           # stop at this global step (e.g. 30,518 = 2.0B exposures on 0.4); 0 = time-budget only
TRAIN_HOURS = 10.2             # training budget from loop start (hours)
HARD_STOP_HOURS = 10.6         # hard wall-clock stop before Kaggle's 12h cap (leaves time for verify + HF PR)
TOTAL_TOKENS = 0               # 0 = preset default (4B for 0.4, 3B for 0.3)
MICRO_BATCH = 0                # 0 = preset default (2 for 0.4, 4 for 0.3)
GRAD_ACCUM = 0                 # 0 = preset default (16 for 0.4, 8 for 0.3)
NPROC = 0                      # 0 = auto-detect (all visible GPUs, or 1 on MPS/CPU); set e.g. 1, 2, 4, 8 to override
PEAK_LR = 0.0006
WARMUP_STEPS = 300
SEED = 1003
CKPT_EVERY_STEPS, CKPT_EVERY_S = 400, 1800
EVAL_EVERY_STEPS, EVAL_WINDOWS, LOG_EVERY = 400, 8, 1

# ---- 3. Shard Dataset & Cursor-Resume vs --allow-data-switch Policy ----
# Exact cursor-resume: when the attached shard dataset's manifest.json SHA-256 matches the parent checkpoint,
#   training resumes from the exact saved data cursors without passing --allow-data-switch.
# Data switch (--allow-data-switch): when using a DIFFERENT shard manifest (e.g. switching from s5 to s6 shards),
#   --allow-data-switch resets data cursors to 0 while preserving model weights, optimizer state, step counter, and RNG.
SHARD_DATASET = ""             # blank = auto-detect the one attached Bloom shard dataset under /kaggle/input;
                               # a folder name selects one attached dataset; "owner/name" (or "owner/name@revision")
                               # downloads that Hugging Face dataset instead, so nothing needs attaching in Kaggle
DATA_SWITCH_MODE = "auto"      # "auto" (exact cursor-resume if manifest matches, --allow-data-switch if different)
                               # "require-exact" (fail fast if manifest differs from parent checkpoint)
                               # "allow-switch" (explicitly permit --allow-data-switch on a new manifest)
WORK_NAME = ""                 # blank = bloom-<preset>-s<session>
COLAB_DRIVE_DIR = "bloom-runs" # on Google Colab, save runs under /content/drive/MyDrive/<COLAB_DRIVE_DIR> ("" = local only)

# ---- 4. Live Telemetry & Hugging Face PR Upload ----
TELEMETRY = False
TELEMETRY_SITE_URL = "https://westonrosch.com/projects/centauri-bloom/training/"
TELEMETRY_MODEL = ""           # blank = preset default ("bloom-text-0.4" or "bloom-text-0.3")
TELEMETRY_LINEAGE = ""         # blank = preset default
TELEMETRY_GITHUB_REPO = "Centauri-Bloom/centauri-bloom"
TELEMETRY_PUSH_EVERY_S = 30    # heartbeat commits to the training-telemetry branch at most this often;
                               # checkpoints, validation and failures still push immediately
PUBLISH_AS_HF_PR = False        # open a Hugging Face PR (create_pr=True) when finished; never writes directly to main
HF_BACKUP_EVERY_MIN = 60        # when PUBLISH_AS_HF_PR & HF_TOKEN are set, back up latest checkpoint to the HF PR every N min (0 = off)
ALLOW_PUBLISH_ON_MOVED_MAIN = False  # refuse to open a PR if HF main moved while training

# ---- 5. Explicit Run Authorization ----
# In interactive mode, tick the "Authorize training run" checkbox in the form below.
# In non-interactive Kaggle "Save Version -> Save & Run All (Commit)" mode, set AUTHORIZE_RUN = True here
# (or set environment variable BLOOM_AUTHORIZE_RUN=1) before committing so the run never hangs.
AUTHORIZE_RUN = os.environ.get("BLOOM_AUTHORIZE_RUN", "").strip().lower() in ("1", "true", "yes")


def _apply_env_overrides(ns):
    """Headless runs (CI, Offstage, scripts) set BLOOM_<SETTING> instead of editing this cell."""
    import ast
    for name, default in list(ns.items()):
        if not name.isupper() or name.startswith("_") or name == "AUTHORIZE_RUN":
            continue
        raw = os.environ.get("BLOOM_" + name)
        if raw is None or not isinstance(default, (str, int, float, bool, type(None))):
            continue
        if isinstance(default, bool):
            ns[name] = raw.strip().lower() in ("1", "true", "yes", "on")
        elif isinstance(default, str):
            ns[name] = raw
        else:
            try:
                ns[name] = ast.literal_eval(raw.strip()) if raw.strip() else default
            except (ValueError, SyntaxError):
                raise ValueError(f"BLOOM_{{name}}={{raw!r}} is not a valid value for {{name}}") from None


_apply_env_overrides(globals())

MODEL_PRESETS = {{
    "0.4": {{
        "hf_repo": "Centauri-Bloom/Bloom-Text-0.4",
        "config_path": "configs/bloom-0.4-200m.json",
        "expected_parameters": 197_655_552,
        "total_tokens": 4_000_000_000,
        "micro_batch": 2,
        "grad_accum": 16,
        "telemetry_model": "bloom-text-0.4",
        "telemetry_lineage": "bloom04-text-from-scratch",
    }},
    "0.3": {{
        "hf_repo": "Centauri-Bloom/Bloom-Text-0.3",
        "config_path": "configs/bloom-0.3-100m.json",
        "expected_parameters": 98_425_344,
        "total_tokens": 3_000_000_000,
        "micro_batch": 4,
        "grad_accum": 8,
        "telemetry_model": "bloom-text-0.3",
        "telemetry_lineage": "bloom03-text-from-scratch",
    }},
    "0.5": {{
        "hf_repo": "Centauri-Bloom/Bloom-Text-0.5",
        "config_path": "configs/bloom-0.5-355m.json",
        "expected_parameters": 355_005_440,
        "total_tokens": 7_000_000_000,
        "micro_batch": 1,
        "grad_accum": 16,
        "telemetry_model": "bloom-text-0.5",
        "telemetry_lineage": "bloom05-text-from-scratch",
    }},
    "custom": {{
        "hf_repo": "Centauri-Bloom/Bloom-Text-0.4",
        "config_path": "configs/bloom-0.4-200m.json",
        "expected_parameters": None,
        "total_tokens": 4_000_000_000,
        "micro_batch": 2,
        "grad_accum": 16,
        "telemetry_model": "bloom-custom",
        "telemetry_lineage": "bloom-custom-from-scratch",
    }},
}}

# Secrets entered via interactive masked Password fields live ONLY in memory here (never printed or written to disk).
_RUNTIME_SECRETS = {{}}
_SESSION_WIDGETS = None


def get_secret(name, fallback_labels=()):
    """Resolve a secret from interactive masked input -> environment -> Kaggle Secrets, without ever printing it."""
    val = str(_RUNTIME_SECRETS.get(name) or "").strip()
    if val:
        return val
    val = os.environ.get(name, "").strip()
    if val:
        return val
    try:
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
    except Exception:
        return ""
    for label in (name, *fallback_labels):
        try:
            got = client.get_secret(label)
        except Exception:
            got = None
        if got and str(got).strip():
            return str(got).strip()
    return ""


def _parse_optional_int(raw):
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() == "none":
        return None
    return int(s)


def _resolve_nproc(nproc_val):
    n = int(nproc_val)
    if n > 0:
        return n
    try:
        import torch
        if torch.cuda.is_available():
            return max(1, int(torch.cuda.device_count()))
    except Exception:
        pass
    return 1


def get_session_config():
    """Return the resolved configuration from interactive widgets (if rendered) or Cell 1 defaults."""
    w = _SESSION_WIDGETS
    preset_key = (w["model_preset"].value if w else MODEL_PRESET).strip().lower()
    if preset_key not in MODEL_PRESETS:
        raise ValueError(f"Unknown MODEL_PRESET={{preset_key!r}}; expected one of {{sorted(MODEL_PRESETS)}}")
    preset = MODEL_PRESETS[preset_key]

    start_mode = (w["start_mode"].value if w else START_MODE).strip()
    hf_repo = ((w["hf_repo"].value if w else HF_REPO) or "").strip() or preset["hf_repo"]
    config_path = ((w["config_path"].value if w else CONFIG_PATH) or "").strip() or preset["config_path"]
    parent_session = _parse_optional_int(w["parent_session"].value) if w else PARENT_SESSION
    parent_step = _parse_optional_int(w["parent_step"].value) if w else PARENT_STEP
    target_step = int(w["target_step"].value) if w else int(TARGET_STEP)
    train_hours = float(w["train_hours"].value) if w else float(TRAIN_HOURS)
    hard_stop_hours = float(w["hard_stop_hours"].value) if w else float(HARD_STOP_HOURS)
    shard_dataset = ((w["shard_dataset"].value if w else SHARD_DATASET) or "").strip()
    data_switch_mode = (w["data_switch_mode"].value if w else DATA_SWITCH_MODE).strip()
    telemetry = bool(w["telemetry"].value) if w else bool(TELEMETRY)
    publish_pr = bool(w["publish_pr"].value) if w else bool(PUBLISH_AS_HF_PR)
    allow_moved = bool(w["allow_moved"].value) if w else bool(ALLOW_PUBLISH_ON_MOVED_MAIN)
    authorize = (bool(w["authorize"].value) if w else bool(AUTHORIZE_RUN)) or bool(AUTHORIZE_RUN) \
        or os.environ.get("BLOOM_AUTHORIZE_RUN", "").strip().lower() in ("1", "true", "yes") \
        or get_secret("BLOOM_AUTHORIZE_RUN").strip().lower() in ("1", "true", "yes")

    if w:
        if w["hf_token"].value.strip():
            _RUNTIME_SECRETS["HF_TOKEN"] = w["hf_token"].value.strip()
        if w["telemetry_token"].value.strip():
            _RUNTIME_SECRETS["BLOOM_TELEMETRY_GITHUB_TOKEN"] = w["telemetry_token"].value.strip()

    nproc = _resolve_nproc(NPROC)
    micro_batch = int(MICRO_BATCH) or preset["micro_batch"]
    target_global_seqs = preset["micro_batch"] * preset["grad_accum"] * 2
    if int(GRAD_ACCUM):
        grad_accum = int(GRAD_ACCUM)
    else:
        denom = micro_batch * nproc
        grad_accum = max(1, (target_global_seqs + denom - 1) // denom)

    return {{
        "MODEL_PRESET": preset_key,
        "START_MODE": start_mode,
        "HF_REPO": hf_repo,
        "CONFIG_PATH": config_path,
        "EXPECTED_PARAMETERS": preset["expected_parameters"],
        "PARENT_SESSION": parent_session,
        "PARENT_STEP": parent_step,
        "PARENT_REVISION": (PARENT_REVISION or "").strip(),
        "CODE_REPO": CODE_REPO.strip(),
        "REPO_REF": REPO_REF,
        "REPO_SHA": REPO_SHA,
        "TARGET_STEP": target_step,
        "TRAIN_HOURS": train_hours,
        "HARD_STOP_HOURS": hard_stop_hours,
        "TOTAL_TOKENS": int(TOTAL_TOKENS) or preset["total_tokens"],
        "MICRO_BATCH": micro_batch,
        "GRAD_ACCUM": grad_accum,
        "NPROC": nproc,
        "PEAK_LR": float(PEAK_LR),
        "WARMUP_STEPS": int(WARMUP_STEPS),
        "SEED": int(SEED),
        "CKPT_EVERY_STEPS": int(CKPT_EVERY_STEPS),
        "CKPT_EVERY_S": int(CKPT_EVERY_S),
        "EVAL_EVERY_STEPS": int(EVAL_EVERY_STEPS),
        "EVAL_WINDOWS": int(EVAL_WINDOWS),
        "LOG_EVERY": int(LOG_EVERY),
        "SHARD_DATASET": shard_dataset,
        "DATA_SWITCH_MODE": data_switch_mode,
        "WORK_NAME": WORK_NAME.strip(),
        "COLAB_DRIVE_DIR": COLAB_DRIVE_DIR.strip(),
        "TELEMETRY": telemetry,
        "TELEMETRY_SITE_URL": TELEMETRY_SITE_URL,
        "TELEMETRY_MODEL": TELEMETRY_MODEL.strip() or preset["telemetry_model"],
        "TELEMETRY_LINEAGE": TELEMETRY_LINEAGE.strip() or preset["telemetry_lineage"],
        "TELEMETRY_GITHUB_REPO": TELEMETRY_GITHUB_REPO.strip(),
        "TELEMETRY_PUSH_EVERY_S": max(10, int(TELEMETRY_PUSH_EVERY_S)),
        "PUBLISH_AS_HF_PR": publish_pr,
        "HF_BACKUP_EVERY_MIN": max(0, int(HF_BACKUP_EVERY_MIN)),
        "ALLOW_PUBLISH_ON_MOVED_MAIN": allow_moved,
        "AUTHORIZE_RUN": authorize,
    }}


def print_authorization_summary(cfg=None):
    cfg = cfg or get_session_config()
    hf_ok = bool(get_secret("HF_TOKEN"))
    tel_ok = bool(get_secret("BLOOM_TELEMETRY_GITHUB_TOKEN", fallback_labels=("bloom-training-metrics", "bloom-trading-metrics")))
    ckpt_desc = (
        "from scratch (Session 1 random init)"
        if cfg["START_MODE"] == "from_scratch"
        else f"auto-latest on {{cfg['HF_REPO']}} main"
        if cfg["START_MODE"] == "resume_hf_latest" and cfg["PARENT_SESSION"] is None and cfg["PARENT_STEP"] is None
        else f"{{cfg['HF_REPO']}} session={{cfg['PARENT_SESSION']}} step={{cfg['PARENT_STEP']}}"
    )
    print("=== BLOOM SESSION CONFIGURATION & AUTHORIZATION SUMMARY ===", flush=True)
    print(f"  Model preset      : {{cfg['MODEL_PRESET']}} ({{cfg['CONFIG_PATH']}})", flush=True)
    print(f"  Start mode        : {{cfg['START_MODE']}} -> {{ckpt_desc}}", flush=True)
    print(f"  Duration / target : {{cfg['TRAIN_HOURS']}}h train / {{cfg['HARD_STOP_HOURS']}}h hard stop | target_step={{cfg['TARGET_STEP'] or 'time-budget'}}", flush=True)
    print(f"  Batch / processes : {{cfg['NPROC']}} proc x micro_batch={{cfg['MICRO_BATCH']}} x grad_accum={{cfg['GRAD_ACCUM']}} (global_seqs={{cfg['NPROC'] * cfg['MICRO_BATCH'] * cfg['GRAD_ACCUM']}})", flush=True)
    print(f"  Shard dataset     : {{cfg['SHARD_DATASET'] or 'auto-detect single dataset under /kaggle/input'}}", flush=True)
    print(f"  Data-switch mode  : {{cfg['DATA_SWITCH_MODE']}} (matching manifest = exact cursor-resume; new manifest = --allow-data-switch resets data cursors)", flush=True)
    print(f"  Live telemetry    : {{'ON' if cfg['TELEMETRY'] else 'OFF'}} -> {{cfg['TELEMETRY_SITE_URL']}} (GitHub token: {{'configured' if tel_ok else 'not set (local only)'}})", flush=True)
    _bk = f", backup every {{cfg['HF_BACKUP_EVERY_MIN']}}m" if cfg['PUBLISH_AS_HF_PR'] and cfg['HF_BACKUP_EVERY_MIN'] > 0 else ""
    print(f"  HF PR upload      : {{'ON' if cfg['PUBLISH_AS_HF_PR'] else 'OFF'}} -> {{cfg['HF_REPO']}} (HF_TOKEN: {{'configured' if hf_ok else 'not set'}}{{_bk}})", flush=True)
    print(f"  Authorization     : {{'AUTHORIZED' if cfg['AUTHORIZE_RUN'] else 'NOT AUTHORIZED — tick Authorize in the form or set AUTHORIZE_RUN = True'}}", flush=True)
    print("===========================================================", flush=True)


# Render interactive configuration widgets when running interactively (skipped in headless Kaggle Commit mode so it never hangs).
_is_batch_commit = (os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "").strip().lower() == "batch"
                    or os.environ.get("BLOOM_HEADLESS", "").strip().lower() in ("1", "true", "yes"))
if not _is_batch_commit:
    try:
        import ipywidgets as widgets
        from IPython.display import display
        _layout = widgets.Layout(width="520px")
        _style = {{"description_width": "185px"}}
        _hf_present = bool(get_secret("HF_TOKEN"))
        _tel_present = bool(get_secret("BLOOM_TELEMETRY_GITHUB_TOKEN", fallback_labels=("bloom-training-metrics", "bloom-trading-metrics")))
        _SESSION_WIDGETS = {{
            "model_preset": widgets.Dropdown(options=[("Bloom Text 0.4 (200M)", "0.4"), ("Bloom Text 0.3 (100M)", "0.3"), ("Bloom Text 0.5 (355M Llama)", "0.5"), ("Custom", "custom")], value=MODEL_PRESET, description="Model preset:", style=_style, layout=_layout),
            "start_mode": widgets.Dropdown(options=[("Auto-resume latest HF checkpoint", "resume_hf_latest"), ("Resume specific HF session/step", "resume_hf_specific"), ("Start Session 1 from scratch", "from_scratch")], value=START_MODE, description="Session mode:", style=_style, layout=_layout),
            "hf_repo": widgets.Text(value=HF_REPO, placeholder="Leave blank for preset HF repo", description="HF repo:", style=_style, layout=_layout),
            "config_path": widgets.Text(value=CONFIG_PATH, placeholder="Leave blank for preset config", description="Config path:", style=_style, layout=_layout),
            "parent_session": widgets.Text(value="" if PARENT_SESSION is None else str(PARENT_SESSION), placeholder="Blank = auto-latest", description="Parent session:", style=_style, layout=_layout),
            "parent_step": widgets.Text(value="" if PARENT_STEP is None else str(PARENT_STEP), placeholder="Blank = newest step", description="Parent step:", style=_style, layout=_layout),
            "target_step": widgets.IntText(value=int(TARGET_STEP), description="Target step (0=time):", style=_style, layout=_layout),
            "train_hours": widgets.FloatText(value=float(TRAIN_HOURS), description="Train budget (hours):", style=_style, layout=_layout),
            "hard_stop_hours": widgets.FloatText(value=float(HARD_STOP_HOURS), description="Hard stop (hours):", style=_style, layout=_layout),
            "shard_dataset": widgets.Text(value=SHARD_DATASET, placeholder="Blank = auto-detect attached shard dataset", description="Shard dataset:", style=_style, layout=_layout),
            "data_switch_mode": widgets.Dropdown(options=[("auto (exact resume if same manifest, --allow-data-switch if new)", "auto"), ("require-exact (fail if manifest differs)", "require-exact"), ("allow-switch (permit --allow-data-switch)", "allow-switch")], value=DATA_SWITCH_MODE, description="Data-switch policy:", style=_style, layout=_layout),
            "hf_token": widgets.Password(value="", placeholder="Loaded from Kaggle Secrets / env (enter to override)" if _hf_present else "Optional if set in Kaggle Secrets HF_TOKEN", description="HF_TOKEN:", style=_style, layout=_layout),
            "telemetry_token": widgets.Password(value="", placeholder="Loaded from Kaggle Secrets / env (enter to override)" if _tel_present else "Optional: GitHub PAT for live site telemetry", description="Telemetry GitHub PAT:", style=_style, layout=_layout),
            "telemetry": widgets.Checkbox(value=bool(TELEMETRY), description="Enable live telemetry pings (westonrosch.com/projects/centauri-bloom/training/)", indent=False),
            "publish_pr": widgets.Checkbox(value=bool(PUBLISH_AS_HF_PR), description="Open Hugging Face PR when finished (never writes directly to main)", indent=False),
            "allow_moved": widgets.Checkbox(value=bool(ALLOW_PUBLISH_ON_MOVED_MAIN), description="Allow opening HF PR even if main moved mid-run", indent=False),
            "authorize": widgets.Checkbox(value=bool(AUTHORIZE_RUN), description="AUTHORIZE RUN: I have reviewed model, duration, shard policy, and upload settings", indent=False),
        }}
        _status_out = widgets.Output()
        _apply_btn = widgets.Button(description="Apply & Preview Authorization Summary", button_style="primary")
        def _on_apply(_):
            with _status_out:
                _status_out.clear_output()
                print_authorization_summary()
        _apply_btn.on_click(_on_apply)
        display(widgets.VBox([
            widgets.HTML("<h3>Centauri Bloom — Pre-Run Configuration &amp; Authorization</h3>"
                         "<p>Configure model, session, duration, shards (<b>exact cursor-resume</b> vs <b><code>--allow-data-switch</code></b>), "
                         "and tokens below, then tick <b>AUTHORIZE RUN</b> before running Cell 2.</p>"),
            *_SESSION_WIDGETS.values(),
            _apply_btn,
            _status_out,
        ]))
    except Exception:
        _SESSION_WIDGETS = None

print_authorization_summary()
'''

SESSION_CELL_2 = '''# Cell 2 — Verify Authorization, Pull Latest HF Checkpoint (or Init Session 1), and Verify Shards.
import hashlib, json, math, os, platform, re, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
import torch

T0 = time.time()
CFG = get_session_config()
print_authorization_summary(CFG)

if not CFG["AUTHORIZE_RUN"]:
    raise RuntimeError(
        "Run is NOT authorized. In Cell 1, tick the 'AUTHORIZE RUN' checkbox (interactive mode) "
        "or set AUTHORIZE_RUN = True / BLOOM_AUTHORIZE_RUN=1 (Kaggle Save & Run All Commit mode), "
        "then rerun from Cell 2."
    )

if CFG["TELEMETRY"] and not get_secret("BLOOM_TELEMETRY_GITHUB_TOKEN", fallback_labels=("bloom-training-metrics", "bloom-trading-metrics")):
    raise RuntimeError("Live telemetry is enabled. Set BLOOM_TELEMETRY_GITHUB_TOKEN or turn TELEMETRY off in Cell 1.")

HF_REPO = CFG["HF_REPO"]
START_MODE = CFG["START_MODE"]
REPO_SHA = CFG["REPO_SHA"]
TARGET_STEP = CFG["TARGET_STEP"]
TOTAL_TOKENS = CFG["TOTAL_TOKENS"]
MICRO_BATCH = CFG["MICRO_BATCH"]
GRAD_ACCUM = CFG["GRAD_ACCUM"]
NPROC = CFG["NPROC"]
PEAK_LR = CFG["PEAK_LR"]
WARMUP_STEPS = CFG["WARMUP_STEPS"]
SEED = CFG["SEED"]
SHARD_DATASET = CFG["SHARD_DATASET"]
DATA_SWITCH_MODE = CFG["DATA_SWITCH_MODE"]
IS_KAGGLE = Path("/kaggle/working").is_dir()
IS_COLAB = Path("/content").is_dir() and not IS_KAGGLE
RUN_PLATFORM = os.environ.get("BLOOM_PLATFORM_LABEL") or ("Kaggle" if IS_KAGGLE else "Colab" if IS_COLAB else "local")
DEVICE = "cuda" if torch.cuda.is_available() else (
    "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
INPUT = Path("/kaggle/input") if IS_KAGGLE else Path(os.environ.get("BLOOM_SHARDS", "data/shards")).expanduser().resolve()
if IS_KAGGLE:
    WORK_ROOT = Path("/kaggle/working")
elif os.environ.get("BLOOM_RUNS"):
    WORK_ROOT = Path(os.environ["BLOOM_RUNS"]).expanduser().resolve()
elif IS_COLAB and CFG["COLAB_DRIVE_DIR"]:
    _drive_root = Path("/content/drive/MyDrive")
    if not _drive_root.is_dir():
        try:
            from google.colab import drive
            drive.mount("/content/drive")
        except Exception as exc:
            print("Google Drive mount unavailable; saving runs locally:", type(exc).__name__, flush=True)
    WORK_ROOT = (_drive_root / CFG["COLAB_DRIVE_DIR"]) if _drive_root.is_dir() else Path("runs").resolve()
else:
    WORK_ROOT = Path("runs").resolve()
WORK_ROOT.mkdir(parents=True, exist_ok=True)
print("Run output root:", WORK_ROOT, flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def http_download(url, dst, expected_sha=None):
    import http.client
    dst = Path(dst)
    if dst.is_file() and (expected_sha is None or sha256_file(dst) == expected_sha):
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")

    def transfer():
        req = urllib.request.Request(url, headers={"User-Agent": "bloom-session-kaggle/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            got = 0
            next_report = time.time() + 30
            while True:
                chunk = resp.read(8 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                got += len(chunk)
                if time.time() >= next_report:
                    pct = f" ({100 * got / total:.0f}%)" if total else ""
                    print(f"  {dst.name}: {got / 2**20:.0f} MiB{pct}", flush=True)
                    next_report = time.time() + 30
            if total and got != total:
                raise http.client.IncompleteRead(b"", max(0, total - got))

    try:
        _network_retry(f"download {dst.name}", transfer)
        actual = sha256_file(tmp)
        if expected_sha is not None and actual != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch for {dst.name}: expected {expected_sha}, got {actual}")
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    print(f"Downloaded {dst.name} ({dst.stat().st_size:,} bytes, sha256 {actual[:12]}...)", flush=True)
    return dst


def _fetch_training_code(repo, code_repo, repo_sha):
    cmd = ["git", "-C", str(repo), "fetch", "--depth=1", "--quiet", code_repo, repo_sha]

    def fetch():
        try:
            result = subprocess.run(cmd, timeout=180, stderr=subprocess.PIPE, text=True)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError("Timed out while fetching the training code from GitHub") from exc
        if result.stderr:
            sys.stderr.write(result.stderr)
        if result.returncode:
            error = subprocess.CalledProcessError(result.returncode, cmd, stderr=result.stderr)
            text = (result.stderr or "").lower()
            permanent = ("authentication failed", "repository not found", "could not read username",
                         "couldn't find remote ref", "not our ref", "403", "404", "401")
            transient = ("connection reset", "connection timed out", "could not resolve host",
                         "failed to connect", "recv failure", "send failure", "early eof",
                         "unexpected disconnect", "remote end hung up", "tls connection",
                         "ssl", "http 429", "error: 429", "http 500", "http 502", "http 503",
                         "http 504", "returned error: 5", "temporary failure", "network is unreachable")
            if not any(s in text for s in permanent) and any(s in text for s in transient):
                raise ConnectionError(f"Git fetch failed: {' '.join((result.stderr or '').split())}") from error
            raise error

    _network_retry("fetch training code", fetch)


if DEVICE == "cuda":
    assert torch.cuda.device_count() >= NPROC, "Insufficient CUDA devices"
elif NPROC != 1:
    raise RuntimeError("CPU and MPS require NPROC=1")
print("Device:", DEVICE, "| processes:", NPROC, flush=True)
if re.fullmatch(r"[\\w.-]+/[\\w.-]+(@[\\w./-]+)?", SHARD_DATASET or "") and not (INPUT / SHARD_DATASET).exists():
    from huggingface_hub import snapshot_download
    _hf_shards, _, _hf_rev = SHARD_DATASET.partition("@")
    # Outside /kaggle/working so multi-GB shards never land in the Kaggle output.
    INPUT = Path(tempfile.gettempdir()) / "bloom-shards" / _hf_shards.replace("/", "--")
    print(f"Downloading shard dataset {_hf_shards}@{_hf_rev or 'main'} from Hugging Face -> {INPUT}", flush=True)
    _network_retry("download shard dataset", lambda: snapshot_download(
        _hf_shards, repo_type="dataset", revision=_hf_rev or None, local_dir=str(INPUT),
        token=get_secret("HF_TOKEN") or None))
    SHARD_DATASET = ""
assert INPUT.is_dir(), f"Shard input directory not found: {INPUT}. Set BLOOM_SHARDS locally."
entry_names = sorted(p.name for p in INPUT.iterdir())
print("Shard input:", INPUT, "| entries:", entry_names, flush=True)
manifest_paths = sorted(INPUT.rglob("manifest.json"))
candidates, rejected = [], []
for m in manifest_paths:
    d = m.parent
    rel = d.relative_to(INPUT).as_posix()
    if SHARD_DATASET and SHARD_DATASET not in rel:
        rejected.append((rel, f"does not match SHARD_DATASET={SHARD_DATASET!r}"))
        continue
    if not (d / "tokenizer.json").is_file():
        rejected.append((rel, "missing tokenizer.json next to manifest.json"))
        continue
    try:
        meta_json = json.loads(m.read_text())
    except Exception as exc:
        rejected.append((rel, f"manifest.json is not valid JSON: {exc}"))
        continue
    if not isinstance(meta_json.get("sources"), dict) or "train_tokens_total" not in meta_json:
        rejected.append((rel, "manifest.json is not a Bloom shard manifest"))
        continue
    candidates.append(d)
print(f"shard manifests found: {len(manifest_paths)}; valid Bloom shard datasets: {len(candidates)}", flush=True)
for rel, why in rejected[:10]:
    print(f"  skipped {rel}: {why}", flush=True)
if not candidates:
    raise RuntimeError(
        "No Bloom shard dataset is attached under /kaggle/input. "
        f"Top-level inputs: {entry_names}. "
        "Open Kaggle's Input panel -> + Add Input -> Datasets -> attach westonrosch/bloom-100m-shards-s5 "
        "(or your own Bloom shard dataset), then rerun Cell 2."
    )
if len(candidates) != 1:
    print("Found multiple shard datasets:", [str(d) for d in candidates], flush=True)
    raise RuntimeError("Attach exactly one Bloom shard dataset, or set SHARD_DATASET in Cell 1 to its folder name.")
shards = candidates[0]
manifest = shards / "manifest.json"
tok = shards / "tokenizer.json"
tok_sha = sha256_file(tok)
man_sha = sha256_file(manifest)
man = json.loads(manifest.read_text())
assert man.get("tokenizer_sha256") == tok_sha, "manifest tokenizer_sha256 does not match tokenizer.json"
print(f"shards: {shards} | tokenizer {tok_sha[:12]} | manifest {man_sha[:12]} | train tokens {man['train_tokens_total']:,}", flush=True)

# ---- Fetch pinned training code into /tmp (never part of Kaggle output) ----
repo = Path(tempfile.mkdtemp(prefix="bloom-code-"))
subprocess.run(["git", "init", "-q", str(repo)], check=True)
_fetch_training_code(repo, CFG["CODE_REPO"], REPO_SHA)
subprocess.run(["git", "-C", str(repo), "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
assert subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip() == REPO_SHA
code = repo
sys.path.insert(0, str(code))
from bloom.pretrain.model import load_config, param_count, browser_problems
from bloom.pretrain.shards import verify_files
from bloom.pretrain.train import find_latest
print("code:", code, "| commit", REPO_SHA, flush=True)

# ---- Resolve parent checkpoint (HF resume vs from_scratch) ----
resume_dir = None
PARENT_REVISION = None
BASE_MAIN_REVISION = None
parent_session_no = 0
parent_step = 0
PARENT_STATE_SHA = None
state = None
ckpt_prefix = None
ALLOW_DATA_SWITCH = False

if START_MODE == "from_scratch":
    session_no = 1
    config_src = repo / CFG["CONFIG_PATH"]
    assert config_src.is_file(), f"Config not found in repo: {CFG['CONFIG_PATH']}"
    EXPECTED_CONFIG_SHA = sha256_file(config_src)
    EXPECTED_TOKENIZER_SHA = tok_sha
    cfg = load_config(config_src)
    EXPECTED_PARAMETERS = CFG["EXPECTED_PARAMETERS"] or param_count(cfg)
    assert param_count(cfg) == EXPECTED_PARAMETERS and not browser_problems(cfg), "config/architecture check failed"
    tokens_per_step = MICRO_BATCH * GRAD_ACCUM * NPROC * int(cfg.context)
    total_steps = math.ceil(TOTAL_TOKENS / tokens_per_step)
    expected_settings = {
        "config_sha256": EXPECTED_CONFIG_SHA,
        "tokenizer_sha256": EXPECTED_TOKENIZER_SHA,
        "manifest_sha256": man_sha,
        "seed": SEED,
        "global_seqs": MICRO_BATCH * GRAD_ACCUM * NPROC,
        "context": int(cfg.context),
        "peak_lr": PEAK_LR,
        "warmup_steps": WARMUP_STEPS,
        "decay_frac": 0.15,
        "final_frac": 0.1,
        "weight_decay": 0.1,
        "total_steps": total_steps,
    }
    mix = str((man.get("plan") or {}).get("mix") or "custom")
    data_stage = f"session-1 {mix} ({RUN_PLATFORM})"
else:
    from huggingface_hub import HfApi
    hf_public = HfApi()
    # These metadata requests are not retried by huggingface_hub.
    BASE_MAIN_REVISION = _network_retry("read HF main revision", lambda: hf_public.model_info(HF_REPO)).sha
    PARENT_REVISION = (_network_retry("read HF parent revision",
                                      lambda: hf_public.model_info(HF_REPO, revision=CFG["PARENT_REVISION"])).sha
                       if CFG["PARENT_REVISION"] else BASE_MAIN_REVISION)
    print(f"Resuming from {HF_REPO}@{CFG['PARENT_REVISION'] or 'main'} ({PARENT_REVISION[:12]})", flush=True)
    repo_files = _network_retry("list HF checkpoint files", lambda: hf_public.list_repo_files(HF_REPO, revision=PARENT_REVISION))
    found = []
    for repo_path in repo_files:
        m = re.fullmatch(r"training/session-(\d+)/checkpoints/step-(\d+)/state\.json", repo_path)
        if m:
            found.append((int(m.group(1)), int(m.group(2)), repo_path))
    if CFG["PARENT_SESSION"] is not None:
        found = [x for x in found if x[0] == CFG["PARENT_SESSION"]]
    if CFG["PARENT_STEP"] is not None:
        found = [x for x in found if x[1] == CFG["PARENT_STEP"]]
    if not found:
        raise RuntimeError(
            f"No resumable training/session-*/checkpoints/step-*/state.json found in {HF_REPO}@{PARENT_REVISION[:12]}"
            + (f" for session/step filters {CFG['PARENT_SESSION']}/{CFG['PARENT_STEP']}" if CFG["PARENT_SESSION"] or CFG["PARENT_STEP"] else "")
        )
    parent_session_no, parent_step, state_path = max(found)
    ckpt_prefix = state_path.rsplit("/", 1)[0]
    ckpt_name = f"step-{parent_step:07d}"
    session_no = parent_session_no + 1
    print(f"Latest HF checkpoint: {HF_REPO}@{PARENT_REVISION[:12]} | Session {parent_session_no} step {parent_step:,}", flush=True)

    parent_root = Path(tempfile.mkdtemp(prefix="bloom-parent-"))
    assert shutil.disk_usage(parent_root).free > 6 * 2**30, "At least 6 GiB free disk is required under /tmp"
    resume_dir = parent_root / "checkpoints"
    ckpt = resume_dir / ckpt_name
    ckpt.mkdir(parents=True)

    HF_BASE = f"https://huggingface.co/{HF_REPO}/resolve/{PARENT_REVISION}"
    http_download(f"{HF_BASE}/{state_path}", ckpt / "state.json")
    PARENT_STATE_SHA = sha256_file(ckpt / "state.json")
    state = json.loads((ckpt / "state.json").read_text())
    assert int(state["step"]) == parent_step, f"state step {state.get('step')} != {parent_step}"
    settings = state["settings"]
    EXPECTED_PARAMETERS = CFG["EXPECTED_PARAMETERS"] or int(state["params"])
    assert int(state["params"]) == EXPECTED_PARAMETERS, f"HF checkpoint params {state.get('params')} != {EXPECTED_PARAMETERS}"
    if int(state["world"]) != NPROC:
        print(f"Resuming {int(state['world'])}-process checkpoint on {NPROC} process(es) (global batch preserved).", flush=True)
    EXPECTED_CONFIG_SHA = settings["config_sha256"]
    EXPECTED_TOKENIZER_SHA = settings["tokenizer_sha256"]
    PARENT_MANIFEST_SHA = settings["manifest_sha256"]
    tokens_per_step = MICRO_BATCH * GRAD_ACCUM * NPROC * int(settings["context"])
    assert int(state["tokens_seen"]) == parent_step * tokens_per_step, "unexpected HF token counter"
    total_steps = int(settings["total_steps"])
    expected_settings = {
        "config_sha256": EXPECTED_CONFIG_SHA,
        "tokenizer_sha256": EXPECTED_TOKENIZER_SHA,
        "manifest_sha256": PARENT_MANIFEST_SHA,
        "seed": SEED,
        "global_seqs": MICRO_BATCH * GRAD_ACCUM * NPROC,
        "context": int(settings["context"]),
        "peak_lr": PEAK_LR,
        "warmup_steps": WARMUP_STEPS,
        "decay_frac": settings["decay_frac"],
        "final_frac": settings["final_frac"],
        "weight_decay": settings["weight_decay"],
        "total_steps": total_steps,
    }
    for key, expected in expected_settings.items():
        assert settings.get(key) == expected, f"HF checkpoint setting mismatch for {key}: {settings.get(key)!r} != {expected!r}"
    config_src = parent_root / "config.json"
    tok_parent = parent_root / "tokenizer.json"
    http_download(f"{HF_BASE}/config.json", config_src, expected_sha=EXPECTED_CONFIG_SHA)
    http_download(f"{HF_BASE}/tokenizer.json", tok_parent, expected_sha=EXPECTED_TOKENIZER_SHA)
    for filename, state_key in (("model.safetensors", "weights_sha256"),
                                ("optimizer.pt", "optimizer_sha256"),
                                ("rng.pt", "rng_sha256")):
        expected = state[state_key]
        assert isinstance(expected, str) and len(expected) == 64, state_key
        http_download(f"{HF_BASE}/{ckpt_prefix}/{filename}", ckpt / filename, expected_sha=expected)
    (resume_dir / "latest.json").write_text(json.dumps({"checkpoint": ckpt_name, "step": state["step"]}))
    assert tok_sha == EXPECTED_TOKENIZER_SHA, (
        f"Attached shards use tokenizer {tok_sha[:12]}..., but resuming {HF_REPO} Session {parent_session_no} "
        f"requires {EXPECTED_TOKENIZER_SHA[:12]}..."
    )
    same_data = man_sha == PARENT_MANIFEST_SHA
    if not same_data and DATA_SWITCH_MODE == "require-exact":
        raise RuntimeError(
            f"DATA_SWITCH_MODE='require-exact' rejected attached manifest {man_sha[:12]}... "
            f"(parent checkpoint used {PARENT_MANIFEST_SHA[:12]}...). Attach the exact parent shard dataset "
            "or set DATA_SWITCH_MODE='auto' / 'allow-switch' in Cell 1."
        )
    ALLOW_DATA_SWITCH = not same_data
    mix = str((man.get("plan") or {}).get("mix") or ("same" if same_data else "new"))
    data_stage = f"session-{parent_session_no} manifest ({RUN_PLATFORM})" if same_data else f"Bloom shards {mix} ({RUN_PLATFORM})"
    print(
        "data policy: EXACT CURSOR-RESUME (manifest matches parent; --allow-data-switch NOT passed)"
        if same_data else
        "data policy: DATA SWITCH (--allow-data-switch will reset data cursors to 0 while preserving weights, optimizer, step and RNG)",
        flush=True,
    )

# ---- Verify every shard file hash & prepare workspace ----
t = time.time()
assert verify_files(shards, man), "Shard hash verification failed"
print(f"all shard hashes OK ({time.time() - t:.0f}s)", flush=True)

WORK = WORK_ROOT / (CFG["WORK_NAME"] or f"bloom-{CFG['MODEL_PRESET']}-s{session_no}")
if WORK.exists():
    if CFG["WORK_NAME"]:
        raise RuntimeError(f"{WORK} already exists; start a fresh session or set a new WORK_NAME in Cell 1.")
    WORK = WORK_ROOT / f"bloom-{CFG['MODEL_PRESET']}-s{session_no}-{time.strftime('%Y%m%d-%H%M%S')}"
assert shutil.disk_usage(WORK_ROOT).free > 8 * 2**30, "At least 8 GiB free disk is required under /kaggle/working"
WORK.mkdir(parents=True)
shutil.copy2(manifest, WORK / "manifest.json")
tok_work = WORK / "tokenizer.json"
shutil.copy2(tok, tok_work)
config = WORK / "config.json"
shutil.copy2(config_src, config)
assert sha256_file(tok_work) == EXPECTED_TOKENIZER_SHA
assert sha256_file(config) == EXPECTED_CONFIG_SHA
cfg = load_config(config)
assert param_count(cfg) == EXPECTED_PARAMETERS and not browser_problems(cfg), "config/architecture check failed"
print(f"Verified architecture: {param_count(cfg):,} parameters | config {EXPECTED_CONFIG_SHA[:12]} | "
      f"tokenizer {EXPECTED_TOKENIZER_SHA[:12]} | total schedule {total_steps:,} steps", flush=True)
print(f"PREPARED Session {session_no} (parent step {parent_step:,} -> target {TARGET_STEP or 'time-budget'}) in {WORK}", flush=True)
'''

_HF_PR_REF_HELPER = r"""def _hf_pr_ref(commit, pr_url=None):
    import re as _re
    revision = getattr(commit, "pr_revision", None)
    if revision:
        return revision
    num = getattr(commit, "pr_num", None)
    if num:
        return f"refs/pr/{num}"
    url = pr_url or getattr(commit, "pr_url", None)
    match = _re.search(r"/discussions/([0-9]+)(?=$|[/?#])", str(url or ""))
    return f"refs/pr/{match.group(1)}" if match else None


"""

SESSION_CELL_3 = '''# Cell 3 — Run Bounded DDP Training with Live Telemetry and Verify Saved Checkpoint.
run = WORK / "run"
deadline = T0 + CFG["HARD_STOP_HOURS"] * 3600
if TARGET_STEP and TARGET_STEP > parent_step:
    max_steps = TARGET_STEP - parent_step
elif TARGET_STEP:
    raise RuntimeError(f"Parent step {parent_step:,} already meets TARGET_STEP {TARGET_STEP:,}. Choose a higher target.")
else:
    max_steps = None

launch = (
    [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", str(NPROC), "--master_port", "29562"]
    if NPROC > 1 else [sys.executable]
)
cmd = launch + [
    "-m", "bloom.pretrain.train",
    "--config", str(config), "--tokenizer", str(tok_work), "--data", str(shards), "--out", str(run),
    "--total-tokens", str(TOTAL_TOKENS),
    "--micro-batch", str(MICRO_BATCH), "--grad-accum", str(GRAD_ACCUM),
    "--seed", str(SEED), "--peak-lr", str(PEAK_LR), "--warmup-steps", str(WARMUP_STEPS),
    "--time-budget-s", str(CFG["TRAIN_HOURS"] * 3600), "--deadline-unix", str(deadline),
    "--ckpt-every-steps", str(CFG["CKPT_EVERY_STEPS"]), "--ckpt-every-s", str(CFG["CKPT_EVERY_S"]),
    "--eval-every-steps", str(CFG["EVAL_EVERY_STEPS"]), "--eval-windows", str(CFG["EVAL_WINDOWS"]),
    "--log-every", str(CFG["LOG_EVERY"]), "--keep-checkpoints", "2",
]
cmd += ["--device", DEVICE]
if resume_dir is not None:
    cmd += ["--resume", str(resume_dir)]
if ALLOW_DATA_SWITCH:
    cmd += ["--allow-data-switch"]
if max_steps:
    cmd += ["--max-steps-this-session", str(max_steps)]

train_env = {**os.environ, "OMP_NUM_THREADS": "2"}
live_push = False
if CFG["TELEMETRY"]:
    cmd += [
        "--telemetry",
        "--telemetry-model", CFG["TELEMETRY_MODEL"],
        "--telemetry-lineage", CFG["TELEMETRY_LINEAGE"],
        "--telemetry-session", f"bloom-{CFG['MODEL_PRESET']}-s{session_no}",
        "--telemetry-session-number", str(session_no),
        "--telemetry-dataset-stage", data_stage,
        "--telemetry-hardware", (f"{NPROC}x {torch.cuda.get_device_name(0)}" if DEVICE == "cuda" else
                                 f"Apple {platform.machine()} (MPS)" if DEVICE == "mps" else DEVICE),
        "--telemetry-git-revision", REPO_SHA,
    ]
    tel_token = get_secret("BLOOM_TELEMETRY_GITHUB_TOKEN", fallback_labels=("bloom-training-metrics", "bloom-trading-metrics"))
    if tel_token and CFG["TELEMETRY_GITHUB_REPO"]:
        train_env["BLOOM_TELEMETRY_GITHUB_TOKEN"] = tel_token
        del tel_token
        cmd += ["--telemetry-github-repo", CFG["TELEMETRY_GITHUB_REPO"],
                "--telemetry-push-interval-s", str(CFG["TELEMETRY_PUSH_EVERY_S"])]
        live_push = True
        print(f"live telemetry: pushing updates to {CFG['TELEMETRY_GITHUB_REPO']} -> {CFG['TELEMETRY_SITE_URL']}", flush=True)
    else:
        print("live telemetry: no BLOOM_TELEMETRY_GITHUB_TOKEN set; telemetry stays local", flush=True)

import platform
recipe = dict(
    hardware={"device": DEVICE, "processes": NPROC, "platform": platform.system(),
              "machine": platform.machine(), "torch_version": str(torch.__version__),
              "hip_version": torch.version.hip, "cuda_version": torch.version.cuda,
              "gpu_name": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None},
    git_revision=REPO_SHA,
    model_preset=CFG["MODEL_PRESET"],
    start_mode=START_MODE,
    hf_repo=HF_REPO,
    hf_revision=PARENT_REVISION,
    hf_checkpoint=ckpt_prefix,
    parent_session=parent_session_no,
    parent_step=parent_step,
    parent_weights_sha256=state["weights_sha256"] if state else None,
    parent_optimizer_sha256=state["optimizer_sha256"] if state else None,
    parent_rng_sha256=state["rng_sha256"] if state else None,
    parent_state_sha256=PARENT_STATE_SHA,
    total_steps=total_steps,
    target_step=TARGET_STEP or None,
    session_max_steps=max_steps,
    command=cmd,
    data_manifest_sha256=man_sha,
    data_mix=mix,
    data_switch_mode=DATA_SWITCH_MODE,
    allow_data_switch=ALLOW_DATA_SWITCH,
    live_telemetry=bool(live_push),
)
(WORK / "recipe.json").write_text(json.dumps(recipe, indent=2))

import threading
backup_stop = threading.Event()
backup_thread = None
_hf_backup_token = get_secret("HF_TOKEN") if (CFG["PUBLISH_AS_HF_PR"] and CFG["HF_BACKUP_EVERY_MIN"] > 0) else ""
if _hf_backup_token:
    def _hf_backup_worker(token, interval_s):
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        del token
        last_step = parent_step
        last_upload_t = time.monotonic()
        backup_meta_path = WORK / "backup-pr.json"
        pr_rev = None
        pr_url = None
        while not backup_stop.wait(30):
            if time.monotonic() - last_upload_t < interval_s:
                continue
            ckpt_dir = find_latest(run / "checkpoints")
            if ckpt_dir is None:
                continue
            try:
                st = json.loads((ckpt_dir / "state.json").read_text())
                step_now = int(st["step"])
                if step_now <= last_step:
                    continue
                for fn, sk in (("model.safetensors", "weights_sha256"), ("optimizer.pt", "optimizer_sha256"), ("rng.pt", "rng_sha256")):
                    if sha256_file(ckpt_dir / fn) != st[sk]:
                        raise RuntimeError(f"hash mismatch on {fn}")
                stage_dir = Path(tempfile.mkdtemp(prefix=f"bloom-bk-s{session_no}-"))
                try:
                    for fn in ("config.json", "tokenizer.json"):
                        shutil.copy2(WORK / fn, stage_dir / fn)
                    shutil.copy2(ckpt_dir / "model.safetensors", stage_dir / "model.safetensors")
                    tdir = stage_dir / "training" / f"session-{session_no}"
                    cstage = tdir / "checkpoints" / ckpt_dir.name
                    cstage.mkdir(parents=True, exist_ok=True)
                    for fn in ("model.safetensors", "optimizer.pt", "rng.pt", "state.json"):
                        shutil.copy2(ckpt_dir / fn, cstage / fn)
                    shutil.copy2(run / "checkpoints" / "latest.json", tdir / "checkpoints" / "latest.json")
                    for fn in ("manifest.json", "recipe.json"):
                        if (WORK / fn).is_file():
                            shutil.copy2(WORK / fn, tdir / fn)
                    upload_kw = dict(
                        repo_id=HF_REPO, repo_type="model", folder_path=str(stage_dir), path_in_repo="",
                        commit_message=f"WIP backup: Bloom Session {session_no} step {step_now:,}",
                    )
                    def _remember_backup_pr(recovered_rev, recovered_url, recovered_step=step_now):
                        nonlocal pr_rev, pr_url
                        pr_rev, pr_url = recovered_rev, recovered_url
                        backup_meta_path.write_text(json.dumps({"pr_url": pr_url, "pr_rev": pr_rev, "step": recovered_step}, indent=2))

                    if pr_rev:
                        commit = _hf_upload_with_retry(api, "[hf-backup] upload", upload_kw, revision=pr_rev,
                                                       stop_event=backup_stop)
                    else:
                        commit = _hf_upload_with_retry(api, "[hf-backup] create PR", upload_kw,
                                                       stop_event=backup_stop, on_recover=_remember_backup_pr)
                        pr_url = getattr(commit, "pr_url", None)
                        pr_rev = _hf_pr_ref(commit, pr_url)
                        if pr_rev:
                            backup_meta_path.write_text(json.dumps({"pr_url": pr_url, "pr_rev": pr_rev, "step": step_now}, indent=2))
                    last_step = step_now
                    last_upload_t = time.monotonic()
                    print(f"[hf-backup] backed up step {step_now:,} -> {pr_url or pr_rev}", flush=True)
                finally:
                    shutil.rmtree(stage_dir, ignore_errors=True)
            except Exception as exc:
                last_upload_t = time.monotonic()
                print(f"[hf-backup] warning: {type(exc).__name__}: {exc}", flush=True)

    backup_thread = threading.Thread(
        target=_hf_backup_worker, args=(_hf_backup_token, CFG["HF_BACKUP_EVERY_MIN"] * 60), daemon=True
    )
    del _hf_backup_token
    backup_thread.start()
    print(f"HF periodic backup: every {CFG['HF_BACKUP_EVERY_MIN']} min -> {HF_REPO}", flush=True)
print(f"Starting Session {session_no} from step {parent_step:,}:", " ".join(cmd), flush=True)
p = subprocess.Popen(cmd, cwd=str(code), env=train_env,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
train_env.pop("BLOOM_TELEMETRY_GITHUB_TOKEN", None)
with (WORK / "train.log").open("w") as f:
    for line in p.stdout:
        print(line, end="", flush=True)
        f.write(line)
        f.flush()
rc = p.wait()
if backup_thread is not None:
    backup_stop.set()
    backup_thread.join(timeout=600)
assert rc == 0, f"Training failed (exit {rc}); inspect {WORK / 'train.log'}"

# ---- Verify saved checkpoint ----
ckpt_out = find_latest(run / "checkpoints")
assert ckpt_out is not None, "No checkpoint saved"
st_out = json.loads((ckpt_out / "state.json").read_text())
for filename, state_key in (("model.safetensors", "weights_sha256"),
                            ("optimizer.pt", "optimizer_sha256"),
                            ("rng.pt", "rng_sha256")):
    assert sha256_file(ckpt_out / filename) == st_out[state_key], f"saved {filename} hash mismatch"
step_out = int(st_out["step"])
assert step_out > parent_step, "training ended before adding a step"
assert int(st_out["tokens_seen"]) == step_out * tokens_per_step, "unexpected token counter"
assert st_out["settings"]["manifest_sha256"] == man_sha, "saved manifest mismatch"
for key, expected in expected_settings.items():
    if key == "manifest_sha256" and ALLOW_DATA_SWITCH:
        continue
    assert st_out["settings"].get(key) == expected, f"saved setting mismatch for {key}: {st_out['settings'].get(key)!r} != {expected!r}"
sess_files = sorted(run.glob("session-*.json"), key=lambda q: q.stat().st_mtime)
assert sess_files, "No session JSON written"
sess = json.loads(sess_files[-1].read_text())
assert sess["started_step"] == parent_step and sess["ended_step"] == step_out, "session JSON step mismatch"

# A portable record for the model card, reviewer and future sessions.
# Older checkpoints may lack summaries. Never infer missing historical runtimes.
previous_summary = None
if PARENT_REVISION and parent_session_no:
    try:
        from huggingface_hub import hf_hub_download
        previous_path = _network_retry("download previous training summary", lambda: hf_hub_download(
            repo_id=HF_REPO, revision=PARENT_REVISION,
            filename=f"training/session-{parent_session_no}/training-summary.json",
        ))
        previous_summary = json.loads(Path(previous_path).read_text())
    except Exception as exc:
        print("Prior summary unavailable; historical runtime coverage is incomplete:", type(exc).__name__, flush=True)

prior_seconds = (previous_summary or {}).get("known_training_seconds", 0)
prior_count = (previous_summary or {}).get("sessions_with_runtime", 0)
if not isinstance(prior_seconds, (int, float)) or prior_seconds < 0:
    prior_seconds, prior_count = 0, 0
if not isinstance(prior_count, int) or prior_count < 0:
    prior_seconds, prior_count = 0, 0
summary = {
    "schema_version": 1,
    "model_preset": CFG["MODEL_PRESET"],
    "session": session_no,
    "parent_session": parent_session_no,
    "parent_revision": PARENT_REVISION,
    "git_revision": REPO_SHA,
    "start_step": parent_step,
    "end_step": step_out,
    "steps_this_session": step_out - parent_step,
    "scheduled_total_steps": total_steps,
    "tokens_seen": int(st_out["tokens_seen"]),
    "tokens_this_session": int(st_out["tokens_seen"]) - (int(state["tokens_seen"]) if state else 0),
    "training_seconds_this_session": float(sess["seconds"]),
    "known_training_seconds": prior_seconds + float(sess["seconds"]),
    "sessions_with_runtime": prior_count + 1,
    "runtime_history_complete": bool(not parent_session_no or (
        previous_summary and previous_summary.get("runtime_history_complete")
        and prior_count == parent_session_no
    )),
    "tokens_per_second": sess.get("tokens_per_second_this_session"),
    "stop_reason": sess.get("stop_reason"),
    "final_validation": sess.get("final_val"),
    "best_validation": sess.get("best"),
    "hardware": recipe["hardware"],
    "data": {
        "manifest_sha256": man_sha,
        "mix": mix,
        "sources": man.get("sources", {}),
        "data_switch_mode": DATA_SWITCH_MODE,
        "allow_data_switch": ALLOW_DATA_SWITCH,
    },
}
(WORK / "training-summary.json").write_text(json.dumps(summary, indent=2))

publish_meta = {
    "model_preset": CFG["MODEL_PRESET"],
    "hf_repo": HF_REPO,
    "parent_revision": PARENT_REVISION,
    "base_main_revision": BASE_MAIN_REVISION,
    "parent_session": parent_session_no,
    "parent_step": parent_step,
    "session": session_no,
    "expected_parameters": EXPECTED_PARAMETERS,
    "expected_config_sha256": EXPECTED_CONFIG_SHA,
    "expected_tokenizer_sha256": EXPECTED_TOKENIZER_SHA,
    "repo_sha": REPO_SHA,
}
(WORK / "publish-meta.json").write_text(json.dumps(publish_meta, indent=2))
print("VERIFIED_RESUMABLE_CHECKPOINT", ckpt_out, step_out, st_out["tokens_seen"], flush=True)
print(f"TRAIN session {session_no}: steps {sess['started_step']:,} -> {sess['ended_step']:,} of "
      f"{st_out['settings']['total_steps']:,} | tokens seen {st_out['tokens_seen']:,} | "
      f"{sess['tokens_per_second_this_session']:,.0f} tok/s | {sess['seconds'] / 3600:.2f} h | "
      f"stopped by {sess['stop_reason']} | exit code {rc}", flush=True)
print("NEXT: run Cell 4 to publish the verified checkpoint as a Hugging Face pull request.", flush=True)
'''

SESSION_CELL_4 = '''# Cell 4 — Upload the completed checkpoint as a Hugging Face pull request (create_pr=True).
# Rerun this cell alone to retry an upload; training is never rerun here.
import hashlib, json, os, shutil
from pathlib import Path


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _stage_file(src, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(str(src), str(dst))
    except OSError:
        shutil.copy2(src, dst)


def _resolve_hf_token():
    if "get_secret" in globals():
        return get_secret("HF_TOKEN")
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    try:
        from kaggle_secrets import UserSecretsClient
        return (UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
    except Exception:
        return ""


if "WORK" not in globals() or not (Path(WORK) / "run").is_dir():
    root = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path(os.environ.get("BLOOM_RUNS", "runs"))
    cands = sorted(root.glob("bloom-*-s*/run/checkpoints/latest.json"))
    if not cands:
        cands = sorted(Path("/kaggle/input").rglob("bloom-*-s*/run/checkpoints/latest.json"))
    if len(cands) != 1:
        raise RuntimeError(f"Could not uniquely locate a finished bloom session run; found {len(cands)}. Set WORK to its folder.")
    WORK = cands[0].parents[2]
WORK = Path(WORK)
meta = json.loads((WORK / "publish-meta.json").read_text())
HF_REPO = meta["hf_repo"]
PARENT_REVISION = meta.get("parent_revision")
PARENT_STEP = int(meta["parent_step"])
SESSION_NO = int(meta["session"])

run = WORK / "run"
ptr = json.loads((run / "checkpoints" / "latest.json").read_text())
ckpt_out = run / "checkpoints" / ptr["checkpoint"]
st_out = json.loads((ckpt_out / "state.json").read_text())
step_out = int(st_out["step"])
assert step_out > PARENT_STEP, "checkpoint did not advance past the parent step"
for filename, state_key in (("model.safetensors", "weights_sha256"),
                            ("optimizer.pt", "optimizer_sha256"),
                            ("rng.pt", "rng_sha256")):
    assert _sha256(ckpt_out / filename) == st_out[state_key], f"checkpoint {filename} hash mismatch"
assert _sha256(WORK / "config.json") == meta["expected_config_sha256"], "workspace config hash mismatch"
assert _sha256(WORK / "tokenizer.json") == meta["expected_tokenizer_sha256"], "workspace tokenizer hash mismatch"
assert _sha256(WORK / "manifest.json") == st_out["settings"]["manifest_sha256"], "workspace manifest hash mismatch"
for required_file in (WORK / "recipe.json", WORK / "train.log", ckpt_out / "state.json"):
    assert required_file.is_file(), f"missing required artifact: {required_file}"
print(f"Verified completed Session {SESSION_NO}: step {step_out:,} | {st_out['tokens_seen']:,} exposures | "
      f"weights {st_out['weights_sha256'][:12]}...", flush=True)

cfg_now = get_session_config() if "get_session_config" in globals() else {}
publish_enabled = cfg_now.get("PUBLISH_AS_HF_PR", globals().get("PUBLISH_AS_HF_PR", True))
allow_moved = cfg_now.get("ALLOW_PUBLISH_ON_MOVED_MAIN", globals().get("ALLOW_PUBLISH_ON_MOVED_MAIN", False))

if not publish_enabled:
    print("PUBLISH_DISABLED: PUBLISH_AS_HF_PR is False; completed checkpoint remains in", WORK, flush=True)
else:
    receipt_path = WORK / "upload-result.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        print("Already submitted:", json.dumps(receipt, indent=2), flush=True)
        if receipt.get("pr_url"):
            print("PUBLISHED_AS_HF_PR", receipt["pr_url"], flush=True)
    else:
        hf_token = _resolve_hf_token()
        if not hf_token:
            print("PUBLISH_SKIPPED: HF_TOKEN is not set. Add it in Cell 1 or Kaggle Secrets, then rerun Cell 4 only; "
                  "the completed checkpoint stays in", WORK, flush=True)
        else:
            from huggingface_hub import HfApi
            stage = None
            try:
                api = HfApi(token=hf_token)
                del hf_token
                who = _network_retry("verify HF account", api.whoami)
                print("Authenticated to Hugging Face as:", who.get("name") or who.get("fullname") or "account verified", flush=True)
                info = _network_retry("read HF repository info", lambda: api.repo_info(HF_REPO, repo_type="model"))
                base_main = meta.get("base_main_revision") or PARENT_REVISION
                if base_main and info.sha != base_main and not allow_moved:
                    print(f"PUBLISH_SKIPPED_MAIN_MOVED: {HF_REPO} main is now {info.sha[:12]} but was "
                          f"{base_main[:12]} when training started. Inspect the new main; set ALLOW_PUBLISH_ON_MOVED_MAIN = True in Cell 1 "
                          "to open the PR anyway.", flush=True)
                else:
                    stage = WORK_ROOT / f".bloom-s{SESSION_NO}-hf-stage"
                    if stage.exists():
                        shutil.rmtree(stage)
                    stage.mkdir(parents=True)
                    _stage_file(WORK / "config.json", stage / "config.json")
                    _stage_file(WORK / "tokenizer.json", stage / "tokenizer.json")
                    _stage_file(ckpt_out / "model.safetensors", stage / "model.safetensors")
                    train_dir = stage / "training" / f"session-{SESSION_NO}"
                    ckpt_stage = train_dir / "checkpoints" / ckpt_out.name
                    ckpt_stage.mkdir(parents=True, exist_ok=True)
                    for filename in ("model.safetensors", "optimizer.pt", "rng.pt", "state.json"):
                        _stage_file(ckpt_out / filename, ckpt_stage / filename)
                    _stage_file(run / "checkpoints" / "latest.json", train_dir / "checkpoints" / "latest.json")
                    for filename in ("manifest.json", "recipe.json", "train.log", "training-summary.json"):
                        _stage_file(WORK / filename, train_dir / filename)
                    _stage_file(sess_files[-1], train_dir / "session-events.json")
                    model_card = f"""---
license: apache-2.0
library_name: transformers
---
# Centauri Bloom — {HF_REPO.split("/")[-1]}

Pretrained base text model checkpoint from the Centauri Bloom project (not an instruction-tuned chat model).

## Model details
- Parameters: {meta['expected_parameters']:,}
- Training checkpoint: Session {SESSION_NO}, step {step_out:,}
- Cumulative training token exposures: {st_out['tokens_seen']:,}
- Steps this session: {summary['steps_this_session']:,} ({parent_step:,} → {step_out:,})
- Training time this session: {summary['training_seconds_this_session'] / 3600:.2f} hours
- Recorded training time: {summary['known_training_seconds'] / 3600:.2f} hours across {summary['sessions_with_runtime']} sessions (history complete: {summary['runtime_history_complete']})
- Dataset mix: {mix}
- Dataset manifest SHA-256: {man_sha}
- Architecture/configuration and tokenizer: included in this repository

## Files
- `model.safetensors`, `config.json`, `tokenizer.json`: model snapshot
- `training/session-{SESSION_NO}/`: complete resumable checkpoint (including optimizer and RNG state), training log, manifest, recipe, training-summary.json, and session-events.json
"""
                    (stage / "README.md").write_text(model_card)
                    staged = [p for p in stage.rglob("*") if p.is_file()]
                    print("Prepared HF PR payload:", len(staged), "files,", f"{sum(p.stat().st_size for p in staged) / 2**30:.2f} GB", flush=True)
                    backup_pr_path = WORK / "backup-pr.json"
                    backup_pr = json.loads(backup_pr_path.read_text()) if backup_pr_path.is_file() else {}
                    target_pr_rev = backup_pr.get("pr_rev")
                    upload_args = dict(
                        repo_id=HF_REPO,
                        repo_type="model",
                        folder_path=str(stage),
                        path_in_repo="",
                        commit_message=f"Publish verified Bloom Session {SESSION_NO} checkpoint (step {step_out:,})",
                        commit_description=(
                            f"Publishes verified Session {SESSION_NO} step {step_out:,} ({st_out['tokens_seen']:,} token exposures)"
                            + (f", continued from {PARENT_REVISION[:12]} step {PARENT_STEP:,}." if PARENT_REVISION else " (from scratch).")
                            + " Includes model snapshot and resumable optimizer/RNG state."
                        ),
                    )
                    recovered = {}

                    def _remember_final_pr(recovered_rev, recovered_url):
                        recovered.update(pr_rev=recovered_rev, pr_url=recovered_url)
                        # Preserve the PR so rerunning Cell 4 continues into the same one.
                        backup_pr_path.write_text(json.dumps(recovered, indent=2))

                    commit = _hf_upload_with_retry(api, "publish final checkpoint", upload_args,
                                                   revision=target_pr_rev, on_recover=_remember_final_pr)
                    target_pr_rev = target_pr_rev or recovered.get("pr_rev")
                    pr_url = getattr(commit, "pr_url", None) or recovered.get("pr_url") or backup_pr.get("pr_url")
                    receipt = {
                        "session": SESSION_NO,
                        "step": step_out,
                        "tokens_seen": int(st_out["tokens_seen"]),
                        "hf_repo": HF_REPO,
                        "parent_revision": PARENT_REVISION,
                        "base_revision": info.sha,
                        "commit_url": getattr(commit, "commit_url", None) or getattr(commit, "url", None),
                        "pr_url": pr_url,
                        "oid": getattr(commit, "oid", None),
                        "pr_rev": _hf_pr_ref(commit, pr_url) or target_pr_rev,
                    }
                    receipt_path.write_text(json.dumps(receipt, indent=2))
                    print("Pull request URL:", pr_url or receipt["commit_url"] or commit, flush=True)
                    if pr_url:
                        print("PUBLISHED_AS_HF_PR", pr_url, flush=True)
            except Exception as exc:
                print("PUBLISH_FAILED:", type(exc).__name__, str(exc), flush=True)
                print("The completed checkpoint is preserved under", WORK, "— retry Cell 4 only; do not retrain.", flush=True)
            finally:
                if stage is not None:
                    shutil.rmtree(stage, ignore_errors=True)
'''

# Retry helpers are embedded so downloads work before the training code is fetched,
# and Cell 4 can publish on its own.
_NETWORK_RETRY_HELPERS = r'''def _is_transient_network_error(exc):
    import errno, http.client, socket, ssl, urllib.error
    transient_types = (urllib.error.URLError, ConnectionError, TimeoutError, socket.timeout,
                       ssl.SSLError, http.client.IncompleteRead, http.client.RemoteDisconnected,
                       http.client.BadStatusLine)
    transient_errnos = {errno.ECONNRESET, errno.ECONNABORTED, errno.ECONNREFUSED, errno.ETIMEDOUT,
                        errno.EPIPE, errno.ENETUNREACH, errno.ENETDOWN, errno.EHOSTUNREACH,
                        errno.ENETRESET, errno.EAGAIN}
    queue = [exc]
    seen = set()
    transient = False
    while queue:
        err = queue.pop(0)
        if err is None or id(err) in seen:
            continue
        seen.add(id(err))
        name = type(err).__name__
        if isinstance(err, ssl.SSLCertVerificationError):
            return False
        if name == "OfflineModeIsEnabled":
            return False
        response = getattr(err, "response", None)
        status = None
        if isinstance(err, urllib.error.HTTPError):
            status = err.code
        elif response is not None:
            status = getattr(response, "status_code", None)
        if isinstance(status, int) and status >= 400:
            # An explicit HTTP response decides the outcome, even if an earlier error is chained to it.
            return status == 429 or 500 <= status <= 599

        classes = type(err).__mro__
        class_names = {(c.__module__.split(".")[0], c.__name__) for c in classes}
        if isinstance(err, urllib.error.URLError):
            reason = err.reason
            if isinstance(reason, ssl.SSLCertVerificationError):
                return False
            if isinstance(reason, str) and reason.startswith("unknown url type"):
                return False
            transient = True
        elif isinstance(err, transient_types):
            transient = True
        elif isinstance(err, OSError) and err.errno in transient_errnos:
            transient = True
        elif isinstance(err, socket.gaierror):
            transient = True
        elif class_names & {
            ("httpx", "TransportError"), ("httpx2", "TransportError"),
            ("requests", "ConnectionError"), ("requests", "Timeout"),
            ("requests", "ChunkedEncodingError"),
            ("urllib3", "ProtocolError"), ("urllib3", "ReadTimeoutError"),
            ("urllib3", "ConnectTimeoutError"), ("urllib3", "NewConnectionError"),
            ("urllib3", "SSLError"), ("urllib3", "MaxRetryError"),
        }:
            transient = True
        elif isinstance(err, (OSError, RuntimeError)) and not isinstance(
                err, (PermissionError, FileNotFoundError, FileExistsError, IsADirectoryError, NotADirectoryError)):
            # The native Xet client can surface network failures as generic OSError/RuntimeError.
            text = str(err).lower()
            if name == "XetDownloadError" or any(s in text for s in (
                "connection reset", "connection aborted", "connection refused", "connection closed",
                "broken pipe", "timed out", "timeout", "error sending request", "temporary failure in name resolution",
                "unexpected eof", "network is unreachable", "too many requests",
            )):
                if any(s in text for s in ("401", "403", "404", "unauthorized", "forbidden", "not found")):
                    return False
                transient = True

        if err.__cause__ is not None:
            queue.append(err.__cause__)
        elif not err.__suppress_context__ and err.__context__ is not None and name in (
                "LocalEntryNotFoundError", "IncompleteSnapshotError", "FileMetadataError", "XetDownloadError"):
            queue.append(err.__context__)
    return transient


def _retry_delay(exc, attempt):
    import random, urllib.error
    base = min(60.0, 3.0 * (2 ** (attempt - 1)))
    delay = random.uniform(base * 0.75, base * 1.25)
    headers = None
    if isinstance(exc, urllib.error.HTTPError):
        headers = exc.headers
    else:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None) if response is not None else None
    if headers is not None:
        try:
            retry_after = float(headers.get("Retry-After"))
            if retry_after >= 0:
                delay = max(delay, min(retry_after, 120.0))
        except (TypeError, ValueError):
            pass
    return delay


def _network_retry(label, fn, *, attempts=8, stop_event=None):
    import re as _retry_re, time as _retry_time, urllib.error
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt >= attempts or not _is_transient_network_error(exc):
                raise
            if stop_event is not None and stop_event.is_set():
                raise
            delay = _retry_delay(exc, attempt)
            if isinstance(exc, urllib.error.HTTPError):
                try:
                    exc.close()
                except Exception:
                    pass
            # Signed download URLs can appear in Hub errors; keep only the URL without its query.
            detail = _retry_re.sub(r"(https?://[^\s?#'\"]+)[?#][^\s'\"]*", r"\1", str(exc))
            detail = " ".join(detail.split())[:300]
            detail = _retry_re.sub(r"\b(?:hf_|ghp_|gho_|github_pat_)[A-Za-z0-9_]+", "[redacted]", detail)
            print(f"[retry] {label}: attempt {attempt}/{attempts} failed ({type(exc).__name__}: {detail}); "
                  f"retrying in {delay:.1f}s", flush=True)
            if stop_event is not None:
                if stop_event.wait(delay):
                    raise
            else:
                _retry_time.sleep(delay)


def _hf_upload_with_retry(api, label, upload_kwargs, *, revision=None, stop_event=None, on_recover=None):
    """Retry backup/final uploads, resuming into a PR if the previous attempt already created one."""
    if revision:
        return _network_retry(
            label,
            lambda: api.upload_folder(**upload_kwargs, revision=revision, create_pr=False),
            stop_event=stop_event,
        )

    repo_id = upload_kwargs["repo_id"]
    repo_type = upload_kwargs.get("repo_type", "model")
    state = {"failed": False, "baseline": None, "recovered": None}

    def list_prs():
        return [
            d for d in api.get_repo_discussions(repo_id, repo_type=repo_type, discussion_type="pull_request",
                                                discussion_status="all")
            if getattr(d, "is_pull_request", True)
        ]

    def attempt():
        if state["failed"]:
            if state["recovered"] is None:
                discussions = list_prs()
                candidates = [
                    d for d in discussions
                    if d.num not in state["baseline"] and d.title == upload_kwargs["commit_message"]
                    and d.status in ("open", "draft")
                ]
                if len(candidates) > 1:
                    raise RuntimeError(
                        f"Multiple new Hugging Face pull requests match {upload_kwargs['commit_message']!r}; "
                        "inspect them before retrying the upload."
                    )
                if candidates:
                    state["recovered"] = candidates[0]
                    d = candidates[0]
                    print(f"[retry] {label}: resuming existing pull request {d.url}", flush=True)
                    if on_recover is not None:
                        on_recover(f"refs/pr/{d.num}", d.url)
            d = state["recovered"]
        else:
            d = None
        try:
            if d is not None:
                commit = api.upload_folder(**upload_kwargs, revision=f"refs/pr/{d.num}", create_pr=False)
                from types import SimpleNamespace
                return SimpleNamespace(
                    commit_url=getattr(commit, "commit_url", None),
                    oid=getattr(commit, "oid", None),
                    pr_url=d.url,
                    pr_revision=f"refs/pr/{d.num}",
                    pr_num=d.num,
                )
            return api.upload_folder(**upload_kwargs, create_pr=True)
        except Exception as exc:
            if _is_transient_network_error(exc):
                state["failed"] = True
            raise

    state["baseline"] = {d.num for d in _network_retry(label + " (list pull requests)", list_prs, stop_event=stop_event)}
    return _network_retry(label, attempt, stop_event=stop_event)


'''

SESSION_CELL_2 = SESSION_CELL_2.replace("def http_download(url, dst, expected_sha=None):",
                                        _NETWORK_RETRY_HELPERS + "def http_download(url, dst, expected_sha=None):", 1)
SESSION_CELL_3 = SESSION_CELL_3.replace("import threading", _NETWORK_RETRY_HELPERS + "import threading", 1)
SESSION_CELL_4 = SESSION_CELL_4.replace("def _sha256(path):", _NETWORK_RETRY_HELPERS + "def _sha256(path):", 1)

# Cell 4 can be run on its own to retry publishing, so include the same helper in both cells.
SESSION_CELL_3 = SESSION_CELL_3.replace("import threading", _HF_PR_REF_HELPER + "import threading", 1)
SESSION_CELL_4 = SESSION_CELL_4.replace("def _sha256(path):", _HF_PR_REF_HELPER + "def _sha256(path):", 1)

session_nb = {
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True},
    },
    "nbformat": 4, "nbformat_minor": 5,
    "cells": [md(SESSION_MD_0), code(SESSION_CELL_1), code(SESSION_CELL_2), code(SESSION_CELL_3), code(SESSION_CELL_4)],
}
(HERE / "train.ipynb").write_text(json.dumps(session_nb, indent=1))
print("wrote notebooks/train.ipynb pinned to", SHA)


