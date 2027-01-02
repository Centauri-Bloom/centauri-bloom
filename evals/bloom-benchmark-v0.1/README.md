# Bloom benchmarks

Reusable evaluation scripts for Bloom checkpoints. Everything here is inference only.

## Bloom Benchmark v0.1

The 24 prompts from [issue #21](https://github.com/Centauri-Bloom/centauri-bloom/issues/21)
(6 categories x 4 prompts: conversation, knowledge, mathematics, reasoning, coding, instructions).
Each answer is scored by hand: 0 incorrect, 1 partial, 2 correct, for 48 points.
The Nov 25, 2026 baseline (step 18,200, 14M) scored 9/48.

This is a development benchmark. Do not train on these prompts or answers.

```sh
python evals/bloom-benchmark-v0.1/run_bloom_benchmark.py \
  --model-dir <folder with config.json and tokenizer.json> \
  --weights <model.safetensors or step-XXXXXX.safetensors> \
  --label "Bloom Chat 0.5" --revision "<HF repo revision @ commit>" \
  --out results/bloom-benchmark-v0.1-chat-0.5.json
```

Defaults: chat template `User: {prompt}\nAssistant:`, greedy decoding, stop at `<|endoftext|>`
or 128 new tokens. Use `--template plain` to feed the bare prompt to a base model.
The script writes JSON (token ids, raw output, empty `score` fields) and a `.txt` transcript
in the same layout as the baseline. Fill in the scores by hand.

## Locked arithmetic (Chat 0.3 protocol, 205 items)

Same items, prompt, decoding and scoring as the Chat 0.3 session 5 reproduction
(147/205, PR #66 / issue #60): `task == "exact-number"` from
`datasets/rft-eval-v1/locked-eval.json` in file order, `User: {prompt}\nAssistant:`, greedy,
stop at `<|endoftext|>` or 96 new tokens, last number before a new `User:` turn.

```sh
python evals/bloom-benchmark-v0.1/run_locked_arithmetic.py \
  --model-dir <folder> --weights <weights> --label "Bloom Chat 0.5" --out results/locked-arithmetic-chat-0.5.json
```

## External benchmarks (lm-evaluation-harness)

`convert_to_gpt2.py` rewrites a Bloom checkpoint as a Hugging Face `GPT2LMHeadModel`
(exact GELU, pre-norm, tied embeddings) so lm-evaluation-harness can load it.

```sh
python evals/bloom-benchmark-v0.1/convert_to_gpt2.py --model-dir <folder> --weights <weights> --out hf-bloom
lm_eval --model hf --model_args pretrained=hf-bloom,dtype=float32 \
  --tasks hellaswag,arc_easy,arc_challenge,piqa,winogrande,lambada_openai,boolq,sciq --batch_size 16 --device cpu
```

Check the conversion by comparing greedy generations with the native loader before trusting scores.

Results for Bloom Chat 0.4 are in [`docs/benchmarks/chat-0.4.md`](../../docs/benchmarks/chat-0.4.md).

## Publish results to the benchmarks page

After grading, export a model's results with export_web_data.py (see --help).
It writes docs/benchmarks/results/<id>.json and adds the model to docs/benchmarks/index.json.
[The benchmarks page](https://westonrosch.com/projects/centauri-bloom/benchmarks/) reads that index and those files from main, so new models appear there after the result is merged.
Leave out any test that was not run on a model.
