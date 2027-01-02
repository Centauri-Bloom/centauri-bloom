# ![Centauri Bloom](docs/assets/bloom-readme-banner.svg)

**One model. Many contributors. Built from scratch.**

An independent, open-source experiment in training small language models from random initialization on volunteer compute. Original project code and documentation are licensed under [Apache License 2.0](LICENSE). Not affiliated with BigScience BLOOM.

[Try Bloom Hub](https://chat.westonrosch.com/) · [Training Telemetry](https://github.com/Centauri-Bloom/centauri-bloom/blob/training-telemetry/status.json) · [Project Page](https://westonrosch.com/projects/centauri-bloom/) · [Benchmarks](https://westonrosch.com/projects/centauri-bloom/benchmarks/) · [Contribute](CONTRIBUTING.md) · [Discord](https://discord.gg/mThAEaEgWf)

## Current status & models

Bloom Text 0.4 (**197,655,552 parameters**) finished pretraining on Offstage on January 2, 2027, at **step 61,036** after **4,000,055,296 tokens**, with a final validation score of **0.8192 bits per byte**. The final checkpoint is [Session 19 on Hugging Face](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.4/discussions/16).

**Bloom Chat 0.4** is released as [Hugging Face PR #1](https://huggingface.co/Centauri-Bloom/Bloom-Chat-0.4/discussions/1) under Apache-2.0 and is the default model on [Bloom Hub](https://chat.westonrosch.com/); older versions remain selectable. It is a 3,000-step supervised fine-tune of the final Text 0.4 checkpoint (12,191,684 input tokens) on [Jaron's instruction dataset](https://huggingface.co/datasets/Centauri-Bloom/Bloom-Text-Instructions), Dolly-15k, OpenAssistant OASST1 and GSM8K. See [Chat 0.4 SFT](docs/chat-04-sft.md).

| Check | Text 0.4 (parent) | Chat 0.4 |
|---|---:|---:|
| Validation loss, same windows (not a scored benchmark; lower is better) | 2.1364 | 1.4153 |
| Locked eval (210 items): arithmetic exact match (200 questions) | 1% | 66% |
| Locked eval: expected format rate | 61.4% | 100% |
| Locked eval: repetition rate (lower is better) | 100% | 0.48% |
| Harder output pilot (20 prompts) | 2/20 | 1/20 |

Scored benchmarks for Chat 0.4: 19/48 on Bloom Benchmark v0.1 (assistant-graded; November 25 baseline on the 14M model: 9/48) and 136/205 on the Chat 0.3 locked arithmetic test (Chat 0.3 session 5: 147/205). See the [Chat 0.4 benchmark report](docs/benchmarks/chat-0.4.md) for these results and the public benchmarks.

The harder output pilot regressed in the reasoning category. Chat 0.4 is still a small model: it makes up facts and writes incorrect code.

**Bloom 0.5 is next.** Its code is in [PR #120](https://github.com/Centauri-Bloom/centauri-bloom/pull/120), which is open for review and not merged. Bloom 0.1 through 0.4 are GPT-2-style models. **Bloom 0.5** will be a Llama-style model with about **355M parameters** (width 1,024), trained with 2,048-token context; a 1B model will follow when compute allows. See the [Bloom 0.5 and beyond roadmap](docs/architecture/bloom-0.5-and-beyond.md).

| Generation | Base model | Instruction-tuned variant |
|---|---|---|
| 0.1 | [Text 0.1](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.1) (~14.0M) | Historical experiments |
| 0.2 | [Text 0.2](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.2) (~50M) | [Chat 0.2](https://huggingface.co/Centauri-Bloom/Bloom-Chat-0.2) |
| 0.3 | [Text 0.3, session 5](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.3/discussions/8) (98.4M) | [Chat 0.3, session 5](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.3/discussions/9) |
| 0.4 | [Text 0.4, session 19](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.4/discussions/16) (197.7M, final step 61,036 / 4,000,055,296 tokens) | [Chat 0.4](https://huggingface.co/Centauri-Bloom/Bloom-Chat-0.4/discussions/1) (default on Bloom Hub) |
| 0.5 | Next: Llama-style, about 355M; [code under review](https://github.com/Centauri-Bloom/centauri-bloom/pull/120) | — |

## Contribute

Start with the [contribution guide](CONTRIBUTING.md) and [open issues](https://github.com/Centauri-Bloom/centauri-bloom/issues). Useful entry points include [CPU GGUF inference verification](https://github.com/Centauri-Bloom/centauri-bloom/issues/72), [dataset audits](https://github.com/Centauri-Bloom/centauri-bloom/issues/11), and [Wikipedia stage preparation](https://github.com/Centauri-Bloom/centauri-bloom/issues/83). These tasks do not require a GPU. Coordinate any training run before starting it.

## Train Bloom (primary contributor entrypoint)

Open the universal Kaggle training notebook [`notebooks/train.ipynb`](notebooks/train.ipynb) (GPU T4 x2, Internet On). Everything is configured in **Cell 1** before anything runs:
- Model preset (`0.4`, `0.3`, or custom) and session mode (auto-resume latest Hugging Face checkpoint, specific session/step, or from scratch)
- Duration (`TRAIN_HOURS`, `HARD_STOP_HOURS`, `TARGET_STEP`)
- Shard dataset & exact cursor-resume vs `--allow-data-switch` policy
- Tokens (`HF_TOKEN`, optional `BLOOM_TELEMETRY_GITHUB_TOKEN`) with masked interactive inputs + Kaggle Secrets fallback (never hangs in Save & Run All Commit mode)
- Explicit run authorization gate, live telemetry pings to the [training telemetry branch](docs/telemetry.md), and PR-only Hugging Face upload (`create_pr=True`).

Coordinate with the maintainer and check the [training telemetry](https://github.com/Centauri-Bloom/centauri-bloom/blob/training-telemetry/status.json) before starting or resuming a training session.

See the [training session guide](docs/session-guide.md) for supported presets, local hardware, checkpoint selection, and submission requirements.

See the [candidate reviewer](docs/candidate-review.md) and [hardware support](docs/hardware.md) for local evaluation and backend status.

## Quick start (local)

Python 3.11 recommended.

```sh
git clone https://github.com/Centauri-Bloom/centauri-bloom.git
cd centauri-bloom
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[train,test]"
python -m pytest -q
python -m bloom.smoke
```

## Documentation & repository layout

- [`docs/benchmarks/chat-0.4.md`](docs/benchmarks/chat-0.4.md) — Bloom Chat 0.4 benchmark results; [`evals/bloom-benchmark-v0.1/`](evals/bloom-benchmark-v0.1/README.md) describes how to run evaluations.
- [`docs/chat-04-sft.md`](docs/chat-04-sft.md) — Bloom Chat 0.4 supervised fine-tuning and evaluation.
- [`docs/architecture.md`](docs/architecture.md) — model configs (`configs/`), unified `bloom/` + `bloom/pretrain/` layout, and browser parity.
- [`docs/architecture/bloom-0.5-and-beyond.md`](docs/architecture/bloom-0.5-and-beyond.md) — design and roadmap for the wider Bloom 0.5 (about 355M parameters) and later models.
- [`docs/training.md`](docs/training.md) — universal `notebooks/train.ipynb` workflow, cursor-resume vs `--allow-data-switch`, and local CLI training / `build_data --mix s5` caveats.
- [`docs/datasets.md`](docs/datasets.md) — `s4`/`s5`/`s6` corpus mixtures and datasets hosted on Hugging Face.
- [`docs/telemetry.md`](docs/telemetry.md) — live training monitor and `training-telemetry` branch contract.
- [`web/`](web/) — Bloom Hub browser chat app and JS/WASM inference engine.
- [`AGENTS.md`](AGENTS.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`GOVERNANCE.md`](GOVERNANCE.md) · [`DESIGN.md`](DESIGN.md)
