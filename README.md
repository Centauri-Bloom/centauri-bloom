# ![Centauri Bloom](docs/assets/bloom-readme-banner.svg)

**One model. Many contributors. Built from scratch.**

An independent, open-source experiment in training small language models from random initialization on volunteer compute. Original project code and documentation are licensed under [Apache License 2.0](LICENSE). Not affiliated with BigScience BLOOM.

[Try Bloom Hub](https://chat.westonrosch.com/) · [Training Telemetry](https://github.com/Centauri-Bloom/centauri-bloom/blob/training-telemetry/status.json) · [Project Page](https://westonrosch.com/projects/centauri-bloom/) · [Contribute](CONTRIBUTING.md) · [Discord](https://discord.gg/mThAEaEgWf)

## Current status & models

Bloom Text 0.4 (**197,655,552 parameters**, 4B-token exposure target / 61,036 steps) is an experimental base model, training on an Offstage Mac Studio (Apple MPS). The latest merged public checkpoint is **Session 15**, at **step 51,748** (**3,391,356,928** cumulative token exposures, held-out **0.899850** bits per byte), on [Hugging Face](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.4/tree/f079c57c6ab5d269529f15f183fbc6a67448f955). The target is provisional and subject to evaluation and available compute. Check the [training telemetry](https://github.com/Centauri-Bloom/centauri-bloom/blob/training-telemetry/status.json) for recorded progress.

After 0.4 finishes, the next step is to fine-tune it into Bloom Chat 0.4 using [Jaron's instruction dataset](https://huggingface.co/datasets/Centauri-Bloom/Bloom-Text-Instructions). Bloom 0.1 through 0.4 are GPT-2-style models. **Bloom 0.5** will be a Llama-style model with about **355M parameters** (width 1,024), trained with 2,048-token context; a 1B model will follow when compute allows. See the [Bloom 0.5 and beyond roadmap](docs/architecture/bloom-0.5-and-beyond.md).

| Generation | Base model | Instruction-tuned variant |
|---|---|---|
| 0.1 | [Text 0.1](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.1) (~14.0M) | Historical experiments |
| 0.2 | [Text 0.2](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.2) (~50M) | [Chat 0.2](https://huggingface.co/Centauri-Bloom/Bloom-Chat-0.2) |
| 0.3 | [Text 0.3, session 5](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.3/discussions/8) (98.4M) | [Chat 0.3, session 5](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.3/discussions/9) |
| 0.4 | [Text 0.4, session 15](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.4/tree/f079c57c6ab5d269529f15f183fbc6a67448f955) (197.7M, step 51,748 / 3.391B exposures) | Planned after base pretraining |

## Contribute

Start with the [contribution guide](CONTRIBUTING.md) and [open issues](https://github.com/Centauri-Bloom/centauri-bloom/issues). Useful entry points include [CPU GGUF inference verification](https://github.com/Centauri-Bloom/centauri-bloom/issues/72), [dataset audits](https://github.com/Centauri-Bloom/centauri-bloom/issues/11), and [Wikipedia stage preparation](https://github.com/Centauri-Bloom/centauri-bloom/issues/83). These tasks do not require a GPU. Coordinate any training run before starting it.

## Train Bloom (primary contributor entrypoint)

Open the universal Kaggle training notebook [`notebooks/train.ipynb`](notebooks/train.ipynb) (GPU T4 x2, Internet On). Everything is configured in **Cell 1** before anything runs:
- Model preset (`0.4`, `0.3`, or custom) and session mode (auto-resume latest Hugging Face checkpoint, specific session/step, or from scratch)
- Duration (`TRAIN_HOURS`, `HARD_STOP_HOURS`, `TARGET_STEP`)
- Shard dataset & exact cursor-resume vs `--allow-data-switch` policy
- Tokens (`HF_TOKEN`, optional `BLOOM_TELEMETRY_GITHUB_TOKEN`) with masked interactive inputs + Kaggle Secrets fallback (never hangs in Save & Run All Commit mode)
- Explicit run authorization gate, live telemetry pings to the [training telemetry branch](docs/telemetry.md), and PR-only Hugging Face upload (`create_pr=True`).

Coordinate with the maintainer and check the [training telemetry](https://github.com/Centauri-Bloom/centauri-bloom/blob/training-telemetry/status.json) before starting or resuming an active 0.4 session.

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

- [`docs/architecture.md`](docs/architecture.md) — model configs (`configs/`), unified `bloom/` + `bloom/pretrain/` layout, and browser parity.
- [`docs/architecture/bloom-0.5-and-beyond.md`](docs/architecture/bloom-0.5-and-beyond.md) — design and roadmap for the wider Bloom 0.5 (about 355M parameters) and later models.
- [`docs/training.md`](docs/training.md) — universal `notebooks/train.ipynb` workflow, cursor-resume vs `--allow-data-switch`, and local CLI training / `build_data --mix s5` caveats.
- [`docs/datasets.md`](docs/datasets.md) — `s4`/`s5`/`s6` corpus mixtures and datasets hosted on Hugging Face.
- [`docs/telemetry.md`](docs/telemetry.md) — live training monitor and `training-telemetry` branch contract.
- [`web/`](web/) — Bloom Hub browser chat app and JS/WASM inference engine.
- [`AGENTS.md`](AGENTS.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`GOVERNANCE.md`](GOVERNANCE.md) · [`DESIGN.md`](DESIGN.md)
