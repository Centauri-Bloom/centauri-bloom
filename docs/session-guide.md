# Training session guide

## Choose a workflow

Use [the universal notebook](../notebooks/train.ipynb) for Bloom Text pretraining. The notebook contains setup, preparation, training, and HF submission cells. Keep one notebook in Git and create new notebook versions for sessions.

| Workflow | Configuration |
| --- | --- |
| Continue latest | Select a preset and `resume_hf_latest`. Reads the newest resumable checkpoint on HF main. |
| Continue a specific session | Set `resume_hf_specific`, `PARENT_SESSION` and `PARENT_STEP`. Merge the intended HF PR first. |
| Start from scratch | Select `from_scratch` and the intended config and tokenizer shards. This creates a new lineage. |
| Custom base model | Select `custom` and set `HF_REPO`, `CONFIG_PATH`, token budget, batch settings and public telemetry identifiers. Check browser compatibility. |
| Change data | Use `require-exact` to reject a changed manifest or `allow-switch` to permit a cursor reset. Review the tokenizer hash. |
| Retry submission | Preserve the run folder and rerun the upload cell with the verified completed artifacts. Never retrain solely to retry an upload. |

The built-in pretraining presets are 0.3, 0.4, and 0.5. The 0.3 preset expects the 98.4M architecture. The 0.4 preset expects 197.7M parameters. A custom preset needs explicit settings and a compatible shard manifest. The notebook does not cover chat fine-tuning or RL.

## Hardware and inputs

- Kaggle uses two CUDA GPUs. Enable Internet, attach a single compatible Bloom shard dataset and grant the notebook access to the required secrets.
- Local CUDA, Apple MPS and CPU use one process in the proposed portable notebook. Set `BLOOM_SHARDS` to the shard directory and `BLOOM_RUNS` to a persistent output directory. Install `.[train]` and Jupyter in a Python 3.11 virtual environment.
- Offstage Mac sandboxes can use the local path if MPS is available. Verify GPU access and durable storage first. Run a short benchmark before paying for a long session.
- A shard directory contains `manifest.json`, `tokenizer.json` and the files named by the manifest. The tokenizer must match the parent checkpoint. Use the exact manifest for cursor-resume.
- The global batch must match the checkpoint. A switch from two processes to one changes the default accumulation count to preserve the batch. The RNG trajectory can differ across devices.

## Before starting

1. Check the latest merged HF checkpoint and whether another run is active.
2. Choose the model, parent, data, token schedule and session time budget in Cell 1. The global token target comes from the model schedule. A positive `TARGET_STEP` adds a session cap.
3. Set `HF_TOKEN` for PR submission. If live telemetry is enabled, set `BLOOM_TELEMETRY_GITHUB_TOKEN` with Contents write access to the telemetry repository. Use Kaggle Secrets or environment variables and never commit token values.
4. Authorize the run in Cell 1. For Kaggle background execution set `AUTHORIZE_RUN = True` in the notebook copy or configure the documented environment variable.
5. Run the preparation cell and inspect the resolved parent, shard hash and settings. Run training and verify the saved checkpoint. Check the telemetry branch for a fresh event.

## What gets submitted

The upload cell creates an HF pull request containing the model snapshot, config, tokenizer, resumable checkpoint with optimizer and RNG state, manifest, recipe and training log. Review the parent revision, hashes, step, token count and validation results before merging. The trainer does not overwrite HF main directly. If upload fails, retain the Kaggle output or local run directory and retry the upload from the completed artifacts.

## Adding 0.5

The notebook preset "0.5" selects `configs/bloom-0.5-355m.json`: the Llama-style decoder (RoPE, RMSNorm, SwiGLU, no biases, tied embeddings, GQA), 355,005,440 parameters, width 1,024, 30 layers, context 2,048. A config without `arch`, or with `arch` set to `gpt2`, still loads the GPT-2-style block used by 0.4. The default preset remains 0.4.

The 0.5 preset points at `Centauri-Bloom/Bloom-Text-0.5` and uses 7B tokens as a placeholder while the 7B vs 14B choice is still open. Do not start a published 0.5 session until that repo and the token budget are confirmed. Its batch is micro-batch 1 and grad-accum 16, which keeps 65,536 tokens per step on two GPUs at context 2,048 (32 sequences).

Speed and sanity check (uploads nothing, writes no checkpoints):

```
python -m bloom.pretrain.speedcheck --config configs/bloom-0.5-355m.json --data DATA_DIR --tokenizer TOKENIZER.json --steps 20
```

It trains a few steps at context 2,048 and at context 1,024 and prints tokens/sec, peak memory, and the first and last loss. CUDA uses fp16 autocast. MPS and CPU stay fp32. Use a small `--steps` only for a smoke test; the roadmap check is a few hours, not a full run.

## Sequential sessions

The Air coordinator can poll Kaggle and prepare a new notebook version after a completed run and a new merged checkpoint. It does not merge HF PRs. Preserve its launch journal and stop on ambiguous or failed runs. Kaggle quotas still apply. Use the coordinator only with a dedicated notebook slug.
