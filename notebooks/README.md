# Centauri Bloom Notebooks

- [`train.ipynb`](train.ipynb) — **Universal Kaggle training notebook** for any Bloom Text model (`0.4`, `0.3`, or custom) and any session (auto-resume latest Hugging Face checkpoint, specific session/step, or from scratch). All setup, tokens, shard/data-switch policy, live telemetry, HF PR upload, and explicit authorization happen in Cell 1. Attach Kaggle dataset `westonrosch/bloom-100m-shards-s5`, or use the public Hugging Face mirror [InterstellarNerd8760/bloom-shards-s5](https://huggingface.co/datasets/InterstellarNerd8760/bloom-shards-s5). Import this `.ipynb` into Kaggle; attach secrets in the web editor (**Add-ons → Secrets**). The Kaggle CLI/API cannot attach secrets. See [`docs/training.md`](../docs/training.md).
- [`build_train_notebook.py`](build_train_notebook.py) — generator script for `train.ipynb`. Edit this script and run `python notebooks/build_train_notebook.py` so `train.ipynb` stays in sync. After trainer-side changes, commit those files, regenerate with that commit SHA, then commit the notebook.

Historical per-session and legacy notebooks are preserved in git history under tag `archive/pre-cleanup`.
