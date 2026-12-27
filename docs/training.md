# Training Guide

## Primary contributor entrypoint: `notebooks/train.ipynb`

Use the single universal Kaggle notebook [`notebooks/train.ipynb`](../notebooks/train.ipynb) for any Centauri Bloom Text model (`0.4`, `0.3`, or custom) and any session (auto-resuming the latest Hugging Face checkpoint, resuming a specific session/step, or starting Session 1 from scratch).

### Getting the notebook onto Kaggle

1. Download `notebooks/train.ipynb` from this repository.
2. On Kaggle, create a notebook and import that file (**File → Import Notebook**).
3. In **Session options**, set Accelerator to **GPU T4 x2** and turn **Internet On**. Attach the shard dataset under **Input**.
4. Attach secrets in the **web editor**: **Add-ons → Secrets**. Create or attach `HF_TOKEN` and, for live telemetry, `BLOOM_TELEMETRY_GITHUB_TOKEN` or the label `bloom-training-metrics`. The Kaggle CLI and API cannot attach secrets, and `kernel-metadata.json` has no secrets field.
5. There is no separate hosted Bloom training notebook; import this file.

**Save Version → Save & Run All** starts a fresh batch session. That batch can wait in Kaggle's queue even when an interactive editor session starts immediately. Queue time and GPU availability are Kaggle-side and are not controlled by this repository. The editor Internet toggle can also disagree with a previously saved version; confirm Session options for the session you are about to run. Cell 2 checks that `huggingface.co` and `github.com` are reachable before cloning or downloading.

### Cell 1 — All setup & authorization before anything runs

Everything is configured in **Cell 1** before any checkpoint download, repository clone, or shard verification runs:

- **Model & session target:** `MODEL_PRESET` (`"0.4"`, `"0.3"`, or `"custom"`), `START_MODE` (`"resume_hf_latest"`, `"resume_hf_specific"`, or `"from_scratch"`), optional `HF_REPO`, `CONFIG_PATH`, `PARENT_SESSION`, `PARENT_STEP`.
- **Training budget:** `TRAIN_HOURS` (default `10.2`), `HARD_STOP_HOURS` (default `10.6`, safely inside Kaggle's 12h cap), `TARGET_STEP` (default `0`), and `SESSION_TOKEN_BUDGET` (default `0`). Leave both stop settings at `0` to train until the time budget. To set a token budget up front, put the session token count in `SESSION_TOKEN_BUDGET` in Cell 1 before running. Cell 2 converts it with the actual parent step and tokens per step: `TARGET_STEP = parent_step + ceil(SESSION_TOKEN_BUDGET / tokens_per_step)`. Bloom 0.4 uses **65,536 tokens per step** (`micro_batch 2 * grad_accum 16 * 2 GPUs * context 1024`). Example: `SESSION_TOKEN_BUDGET = 5_000_000` is 77 steps. `TARGET_STEP` still works when you already know the global stop step. Do not set both. Bloom 0.3 uses 32,768 tokens per step with its notebook defaults. Editing Cell 1 after Cell 2 has started does not change that run; set the budget before Cell 2, including in Save & Run All.
- **Shard dataset & resume policy (`SHARD_DATASET` and `DATA_SWITCH_MODE`):**
  - **Published `s5` shards:** attach Kaggle dataset `westonrosch/bloom-100m-shards-s5`, or download the public Hugging Face mirror [InterstellarNerd8760/bloom-shards-s5](https://huggingface.co/datasets/InterstellarNerd8760/bloom-shards-s5). Details are in [`docs/datasets.md`](datasets.md).
  - **Exact cursor-resume:** when the attached shard dataset's `manifest.json` SHA-256 matches the parent checkpoint, training resumes from the exact saved data cursors without passing `--allow-data-switch`.
  - **Data switch (`--allow-data-switch`):** when switching to a different shard manifest (for example, moving from `s5` to `s6` shards), `--allow-data-switch` resets data cursors to `0` while preserving model weights, optimizer state, step counter, and RNG.
  - Set `DATA_SWITCH_MODE` to `"auto"` (default), `"require-exact"` (fail fast if manifest differs), or `"allow-switch"`.
- **Tokens & secrets:** `HF_TOKEN` authenticates the Hugging Face pull-request upload (`create_pr=True`). It must be able to read the target repo and open a pull request. It does not need write access to that repo's `main` branch. A classic read token cannot open a pull request; a classic write token can, including when the account cannot push to the target repo. A fine-grained token needs read access to the repository and permission to open a pull request. Optional `BLOOM_TELEMETRY_GITHUB_TOKEN` is a GitHub PAT with `Contents: write` for live telemetry. The notebook also accepts the Kaggle secret label `bloom-training-metrics`. Supports interactive masked `ipywidgets.Password` inputs when running interactively, plus **Kaggle Secrets** (`UserSecretsClient`) and environment variables so headless Kaggle **Save Version -> Save & Run All (Commit)** never hangs. Secrets can only be attached in the Kaggle web editor. Secrets are never printed or written to disk.
- **Trainer code selection:** Cell 2 clones `REPO_REF` (`main` by default) and accepts the clone only when `bloom.pretrain` and the other trainer files match the SHA-256 hashes baked into the notebook. That survives squash or rebase merges, which rewrite commit SHAs. The configured `REPO_SHA` pin stays separate from the commit Cell 2 actually cloned, so rerunning Cell 2 still honors `REPO_REF`. Set `REPO_SHA` only when an exact commit pin is required. Until a matching trainer change is on `main`, set `REPO_REF` to the review branch and rerun Cell 2.
- **Explicit authorization:** tick **AUTHORIZE RUN** in the interactive form (or set `AUTHORIZE_RUN = True` / `BLOOM_AUTHORIZE_RUN=1` for headless Commit mode). Cell 2 refuses to start unless authorized.

Cells 2-4 then verify shards and pull/hash-verify the checkpoint, run bounded DDP fp16 training with live telemetry pings (see [`docs/telemetry.md`](telemetry.md)), verify the saved checkpoint, and open a Hugging Face pull request (`create_pr=True`) in a standalone rerunnable upload cell.

Regenerate `notebooks/train.ipynb` after editing its generator:

```sh
python notebooks/build_train_notebook.py
```

The generator hashes the trainer files in the working tree into the notebook. After changing `bloom/pretrain/` or `bloom/hf_model_card.py`, regenerate and commit the notebook with those files.

## Local CLI training & shard building

Install the unified package with training and test extras:

```sh
python -m pip install -e ".[train,test]"
```

Run DDP pretraining locally or on Kaggle:

```sh
torchrun --nproc_per_node 2 -m bloom.pretrain.train \
  --config configs/bloom-0.4-200m.json \
  --tokenizer DATA/tokenizer.json --data DATA --out runs/s6 \
  --total-tokens 4000000000 --micro-batch 2 --grad-accum 16 \
  --resume PARENT/checkpoints
```

### Local `bloom.pretrain.build_data --mix s5` caveat (downloads & RAM)

When running `python -m bloom.pretrain.build_data --mix s5 ...` locally, **any source not overridden with `--local name=path` downloads from Hugging Face**. Large upstream sources such as `youtube-commons` can pull large parquet files and spike RAM above 10 GB. For offline or low-RAM local smoke tests, override every non-generated `s5` source with `--local` (`arithmetic` is generated locally):

```sh
python -m bloom.pretrain.build_data --mix s5 --out /tmp/s5-smoke \
  --total-train-tokens 50000 --val-tokens 5000 --min-frequency 1 \
  --local fineweb-edu=local/fineweb.jsonl --local wikipedia=local/wiki.jsonl \
  --local cosmopedia-v2=local/cosmo.jsonl --local finemath=local/math.jsonl \
  --local youtube-commons=local/yt.jsonl --local stackexchange=local/se.jsonl \
  --local tinystories=local/ts.jsonl
```

## CPU smoke & verification commands

```sh
python -m pytest -q
python -m bloom.smoke
python -m bloom.dataset build tests/fixtures/text/sources.json runs/text-fixture
python -m bloom.text_smoke runs/text-fixture
```
