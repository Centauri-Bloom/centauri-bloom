# Bloom Chat 0.4 RL

GRPO from **Centauri-Bloom/Bloom-Chat-0.4**, `refs/pr/1`, pinned commit `8ff665cce91c17ed44793e2140d3b823b066bf5e`.
Code: `bloom/chat04_rl.py`. The notebook is generated against a merged main commit:

```sh
python notebooks/build_chat04_rl_notebook.py <merged-main-commit> /path/to/bloom-chat-04-rl.ipynb
```

Kaggle: GPU T4 x2, Internet on, Private, no inputs. Downloads are public and upload is always off.
The policy runs on the first GPU and the frozen parent on the second; the final parent and candidate evaluations run in parallel.

## Training

- Up to 1,000 steps, 16 prompts x 8 sampled answers, temperature 1.0, microbatch 8.
- Learning rate 3e-6, 20 warmup steps, cosine decay to 25%.
- Adaptive KL penalty to the parent, starting at 0.05 (target 0.03 per token).
- Prompt mix: multiplication 35%, subtraction with a negative answer 25%, addition 5%, other subtraction 5%, generated word problems 5%, GSM8K train 15%, chat prompts from Dolly-15k, OASST1 and Jaron 10%.
- Reward 1 for an exact final answer, plus a reward for stopping cleanly at EOS and penalties for rambling and repetition.
- The parent rarely samples negative answers, so when every sample for a generated arithmetic problem is wrong, a small auxiliary loss (weight 0.10) uses that training problem's generated correct answer. Chat replay uses weight 0.05.
- All held-out prompts are excluded: the locked eval, reworded versions of its calculations, Bloom Benchmark v0.1, GSM8K test, and the SFT validation split. The run checks for overlap before and after training.
- Checkpoints every 100 steps (the two latest are kept). Training stops after 3 hours from the start to leave time for evaluation. Recovery checkpoints are removed after the final candidate and evaluations are saved.

## Outputs

`/kaggle/working/centauri-bloom-runs/bloom-chat-0.4-rl-*/` contains `model.safetensors`, `config.json`, `tokenizer.json`, metadata, `evaluation.json`, per-item files in `evals/`, and `verdict.txt`.
Bloom Benchmark v0.1 outputs are raw and need manual grading.
Upload a candidate only as a new Hugging Face PR, and only if it beats its parent.

## CPU smoke test

```sh
python -m bloom.chat04_rl --base /tmp/chat04-rl-smoke --smoke
python -m pytest -q tests/test_chat04_rl.py
```
