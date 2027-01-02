# Bloom 0.5 and beyond: architecture design

Status: **Bloom 0.5 architecture, size, and context plan decided by Weston on 2026-12-31:** a Llama-style transformer at about 355M parameters (width 1,024), with no bake-off. Other open questions are listed in [Section 10](#10-roadmap-and-open-questions). Bloom 0.4 has finished pretraining and Bloom Chat 0.4 has been released; Bloom 0.5 is next. Its implementation is in [PR #120](https://github.com/Centauri-Bloom/centauri-bloom/pull/120) for review.

## Summary

- **Bloom 0.4 finished as planned.** This GPT-2-style transformer completed pretraining at step 61,036 (4,000,055,296 tokens, final validation 0.8192 bits per byte). Nothing in this document changes it.
- **Jaron is right that the GPT-2 design is dated.** The usual replacement today is the Llama-style transformer: rotary position embeddings (RoPE), RMSNorm, a SwiGLU feed-forward layer, no biases, and grouped-query attention (GQA). Recent small models such as SmolLM2 (135M and 360M) use exactly this block.
- **Mamba-2 remains background for a possible later experiment.** It is not a clear upgrade at our size. Pure state-space models match transformers on many tasks but lag on copying and recall. The strongest published hybrids are mostly Mamba layers with a few attention layers. Mamba-2's fast kernels are written in Triton for NVIDIA GPUs, so on the Offstage Macs (Apple MPS) it would run a plain-PyTorch path whose speed we have not measured.
- **Bloom 0.5 is Llama-style:** RoPE, RMSNorm, SwiGLU, no biases, tied embeddings, and GQA; width 1,024, 30 layers, 16 query / 4 KV heads, head dim 64, ffn 2,816, **355,005,440 parameters**. The same 16k tokenizer is recommended. Mamba-2 and Mamba-2/attention hybrids are not the fallback for 0.5.
- **No bake-off.** Now that 0.4 has finished pretraining and Chat 0.4 has been fine-tuned, run a **short speed and sanity check of the 355M Llama-style model** (a few hours, not weeks) on an Offstage Mac and Kaggle T4.
- **Context: more is better.** Pretrain 0.5 at context **2,048 with RoPE**, falling back to 1,024 only if the speed check shows a big slowdown. After pretraining, extend to **4,096–8,192** with a short long-context phase.
- **Do not change the tokenizer for 0.5.** Changing it means rebuilding every shard and breaks comparisons with 0.4 and the browser chat.
- All speeds, times, and costs below are **estimates** unless marked as measured. No benchmark scores are claimed for any architecture.

## Contents

1. [Where Bloom 0.4 is today](#1-where-bloom-04-is-today)
2. [Architecture options](#2-architecture-options)
3. [Tokenizer](#3-tokenizer)
4. [Context length and position encoding](#4-context-length-and-position-encoding)
5. [Training recipe](#5-training-recipe)
6. [Data and curriculum points that interact with architecture](#6-data-and-curriculum-points-that-interact-with-architecture)
7. [Compute plan](#7-compute-plan)
8. [Speed and sanity check](#8-speed-and-sanity-check)
9. [Compatibility](#9-compatibility)
10. [Roadmap and open questions](#10-roadmap-and-open-questions)
11. [Sources](#11-sources)
12. [Appendix: earlier bake-off plan (not planned)](#appendix-earlier-bake-off-plan-not-planned)

## 1. Where Bloom 0.4 is today

Specs from [`configs/bloom-0.4-200m.json`](../../configs/bloom-0.4-200m.json) and [`bloom/pretrain/model.py`](../../bloom/pretrain/model.py):

| Item | Bloom 0.4 |
|---|---|
| Parameters | 197,655,552 (tied embedding and output head counted once) |
| Block | `nn.TransformerEncoderLayer`, pre-norm (`norm_first=True`), GELU MLP of 4 × width, LayerNorm, dropout 0, biases on |
| Layers / width / heads | 26 / 768 / 12 (head dim 64) |
| Positions | Learned absolute position embeddings (`positions.weight`, 1,024 × 768) |
| Context | 1,024 tokens |
| Tokenizer | 16,384-token byte-level BPE, digits kept as single tokens ([`bloom/pretrain/tokenizer.py`](../../bloom/pretrain/tokenizer.py)) |
| Embeddings | Input embedding tied to the output head |
| Initialization | GPT-2 style: N(0, 0.02), residual projections scaled by 1/sqrt(2 × layers) |
| Optimizer | AdamW, betas (0.9, 0.95), weight decay 0.1 on matrices only, gradient clip 1.0 |
| Schedule | Warmup-stable-decay (WSD): peak LR 6e-4, 300 warmup steps, linear decay over the last 15% to 10% of peak |
| Batch | 64 sequences × 1,024 = 65,536 tokens per step |
| Target | 61,036 steps × 65,536 = 4,000,055,296 tokens (about 20 tokens per parameter) |
| Precision | fp16 autocast with GradScaler on CUDA; **fp32 on MPS** (autocast is only enabled for CUDA in `train.py`) |
| Hardware | Offstage Mac Studio (MPS), about 5,400–5,600 tok/s measured; Kaggle 1×T4 about 7,640 tok/s, 2×T4 about 13,500 tok/s measured |

Final checkpoint: pretraining completed at step 61,036 after 4,000,055,296 tokens, with final validation **0.8192 bits per byte** ([Session 19](https://huggingface.co/Centauri-Bloom/Bloom-Text-0.4/discussions/16)). [Bloom Chat 0.4](https://huggingface.co/Centauri-Bloom/Bloom-Chat-0.4/discussions/1) was fine-tuned from this checkpoint and is the default on [Bloom Hub](https://chat.westonrosch.com/).

Earlier progress check (historical training telemetry, Dec 30, 2026, 8:22 PM PT): Session 14 running, step 48,000 validation **0.9145 bits per byte** overall. By source: arithmetic 0.363, finemath 0.712, tinystories 0.734, cosmopedia-v2 0.751, stackexchange 0.933, wikipedia 1.145, youtube-commons 1.176, fineweb-edu 1.184.

### What is dated, and what is not

One correction to the shorthand "GPT-2 architecture": 0.4 is GPT-2-*style*, but it is not the original GPT-2 block. It already uses **pre-norm** (normalize before attention and MLP), which GPT-2 itself did not, and it already uses **tied embeddings**. Also, in a quick CPU check with the repo's PyTorch, `nn.TransformerEncoderLayer` called `scaled_dot_product_attention` (PyTorch's fused-attention entry point) whether or not `is_causal=True` was passed, and passing the flag did not change the output. So "switch to fused attention" is probably not a big win by itself; it should be measured, not assumed.

What is dated:

| 0.4 choice | Modern replacement | Why it matters |
|---|---|---|
| Learned absolute positions | RoPE (rotary embeddings) | Learned positions cannot go past the trained length. RoPE encodes relative position and can be extended later (for example with YaRN). |
| LayerNorm (with bias) | RMSNorm (no bias, no mean subtraction) | Slightly cheaper, standard in Llama-style models. |
| GELU MLP, 4 × width | SwiGLU, about 8/3 × width | Gated MLPs generally do better at the same parameter count. |
| Biases in attention and MLP | No biases | Fewer parameters, standard practice. |
| Multi-head attention (12 KV heads) | Grouped-query attention (for example 4 KV heads) | Smaller KV cache at inference, fewer parameters in K and V. Quality is close to full multi-head attention. |
| fp32 on MPS | bf16 autocast on MPS, if it is faster and stable | Possible speed-up on the Offstage Macs. Unmeasured. |

## 2. Architecture options

### 2.1 Llama-style transformer (chosen for 0.5)

Same overall shape as 0.4 (stacked blocks of attention + MLP), with the replacements in the table above:

- **RoPE** on queries and keys ([RoFormer](https://arxiv.org/abs/2104.09864)).
- **RMSNorm**, pre-norm.
- **SwiGLU** MLP ([GLU variants](https://arxiv.org/abs/2002.05202)).
- **No biases**, **tied embeddings**.
- **GQA** ([GQA paper](https://arxiv.org/abs/2305.13245)): fewer key/value heads than query heads.
- Optional **QK-norm** (RMSNorm on queries and keys before attention), which helps stability in some large runs. Treat it as an optional extra, not a default.

Evidence it is the mainstream small-model choice: the [SmolLM2](https://arxiv.org/abs/2502.02737) 135M and 360M configs are `LlamaForCausalLM` with GQA (9 query / 3 KV heads and 15 / 5), tied embeddings, and no attention bias. The design comes from [LLaMA](https://arxiv.org/abs/2302.13971).

Pros: runs on plain PyTorch on both CUDA and MPS, easy to write and debug, supported by llama.cpp and most inference tools once exported in Llama format, easy long-context extension.
Cons: attention cost grows with the square of context length (fine at 1–4k).

### 2.2 Mamba-2 (state-space model; background for a possible later experiment)

[Mamba-2](https://arxiv.org/abs/2405.21060) replaces attention with a selective state-space layer. Its cost grows linearly with sequence length, and generation keeps a fixed-size state instead of a growing KV cache. The paper reports the Mamba-2 core layer is 2–8× faster than Mamba-1's and competitive with transformers on language modeling.

Limits that matter for Bloom:

- **Recall and copying.** [Zoology](https://arxiv.org/abs/2312.04927) found attention beats gated-convolution models mostly because of associative recall. [Repeat After Me](https://arxiv.org/abs/2402.01032) showed state-space models are limited on copying from context. NVIDIA's [controlled 8B study](https://arxiv.org/abs/2406.07887) found pure Mamba and Mamba-2 "lag behind Transformer models on tasks which require strong copying or in-context learning abilities ... or long-context reasoning."
- **Hardware.** The official [`mamba-ssm`](https://github.com/state-spaces/mamba) Mamba-2 path uses Triton kernels (`ssd_combined.py` imports Triton), and Triton targets NVIDIA (and some AMD) GPUs, not Apple MPS. A plain-PyTorch Mamba-2 exists in Hugging Face `transformers`, which falls back to ordinary PyTorch when the kernels are missing. There are unofficial macOS ports. **We have not measured any of these on the Offstage Macs.**
- **Tooling.** Browser chat, the GGUF exporter, and KV-cached generation in this repo all assume the current transformer block.

### 2.3 Hybrids (mostly Mamba-2, a few attention layers; background for a possible later experiment)

Hybrids mix Mamba-2 layers, attention layers, and MLP layers. In the NVIDIA 8B study, a hybrid with 43% Mamba-2, 7% attention, and 50% MLP layers beat the transformer on all 12 standard tasks (+2.65 points on average). [Nemotron-H](https://arxiv.org/abs/2504.03624) uses the same idea at 8B and 56B for cheaper inference. [Hymba](https://arxiv.org/abs/2411.13676) runs attention and SSM heads in parallel inside a layer, aimed at small models.

Pros: keeps some exact recall from attention, cheaper inference at long context.
Cons: same kernel problem on MPS, more code, more ways to get the layer pattern wrong, and weaker ecosystem support. Most published speedups are about **inference** on NVIDIA hardware, not training speed on Macs.

### 2.4 Decision

| Choice | Pick |
|---|---|
| **Bloom 0.5 (decided 2026-12-31)** | **Llama-style transformer** |
| Possible later experiment, not planned for 0.5 | **Mamba-2/attention hybrid** (Nemotron-H style: Mamba-2, MLP, and a few attention layers) |
| Not recommended alone | Pure Mamba-2 (recall weakness, kernel problem) |
| Reference | Current 0.4 block and its measured results |

Why: the Llama-style block fixes everything in 0.4 that is actually dated, runs well on both of our machines, and keeps export and tooling simple. The hybrid is the only alternative with strong published evidence of beating transformers, so its analysis is kept here in case we revisit it later.

### 2.5 Concrete configs and parameter counts

Every count below was computed from the module definitions and **checked by instantiating the modules in PyTorch on CPU**. Vocabulary is 16,384 everywhere. Mamba-2 settings are the `mamba-ssm` defaults: expand 2, head dim 64, state size 128, 1 group, conv width 4. Hybrid pattern letters: **M** = Mamba-2 mixer, **\*** = attention, **-** = SwiGLU MLP, each with its own pre-norm, in the Nemotron-H style.

Parameter formulas used:

- 0.4 block: `vocab×width + context×width + layers×(12×width² + 13×width) + 2×width`
- Llama-style: embedding `vocab×width`; per layer attention `width² + 2×width×(kv_heads×head_dim) + width²`, MLP `3×width×ffn`, two RMSNorms `2×width`; final RMSNorm `width`.
- Mamba-2 mixer: `in_proj` `width×(2×d_inner + 2×groups×state + heads)`, depthwise conv, three per-head vectors, gated RMSNorm, `out_proj`.

#### About 50M (earlier bake-off configs, not planned)

| ID | Architecture | Shape | Parameters |
|---|---|---|---:|
| A | Current 0.4 block (control) | width 512, 13 layers, 8 heads, context 1,024, learned positions | 49,894,912 |
| B | Llama-style | width 512, 14 layers, 8 query / 4 KV heads, head dim 64, SwiGLU ffn 1,408, RoPE | 49,691,136 |
| C | Pure Mamba-2 | width 512, 24 Mamba-2 layers | 49,671,808 |
| D | Hybrid | width 512, 10 M + 3 \* + 10 -, ffn 1,408; pattern `M-M*-M-M-M-*M-M-M-*M-M-` | 49,583,072 |

The four are within 0.7% of each other.

#### Bloom 0.5 (about 355M, width 1,024)

| Architecture | Shape | Parameters |
|---|---|---:|
| 0.4 today (for comparison) | width 768, 26 layers, 12 heads | 197,655,552 |
| **Llama-style (chosen for 0.5)** | **width 1,024**, **30 layers**, 16 query / **4 KV** heads, head dim 64, SwiGLU ffn 2,816, RoPE, context 2,048 | **355,005,440** |
| Hybrid (possible later experiment only) | width 1,024, 21 M + 4 \* + 21 -, ffn 2,816 | 347,577,568 |

On 2026-12-31, Weston decided that Bloom 0.5 will be this wider model, about 350M parameters, instead of the smaller width-768 alternative. The Llama-style config splits the 1,024 width into 16 query heads × 64 dimensions. Both the Llama-style and hybrid parameter counts in this table were rechecked on 2026-12-31 by instantiating the modules in PyTorch on CPU.

#### Smaller alternative (about 200M, width 768; not selected for 0.5)

| Architecture | Shape | Parameters |
|---|---|---:|
| Llama-style | width 768, 30 layers, 12 query / 4 KV heads, head dim 64, SwiGLU ffn 2,048, RoPE, context 2,048 | 201,373,440 |
| Hybrid | width 768, 21 M + 4 \* + 21 -, ffn 2,048 | 197,056,488 |
| Pure Mamba-2 | width 768, 50 layers | 200,849,680 |

Why this alternative had 30 layers: with GQA, no biases, and no position table, a Llama-style block is smaller than a 0.4 block, so matching 0.4's parameter count at width 768 takes more layers.

#### About 1B

| Architecture | Shape | Parameters |
|---|---|---:|
| Llama-style | width 2,048, 22 layers, 16 query / 8 KV heads, head dim 128, ffn 5,632 | 1,071,736,832 |
| Hybrid | width 1,536, 27 M + 6 \* + 27 -, ffn 4,096 | 967,965,744 |

At 1B the 16k embedding is only about 34M parameters, so a larger vocabulary (Section 3) would be worth testing then.

## 3. Tokenizer

Current: 16,384-token byte-level BPE with digit merges removed, so numbers are always split into single digits. The browser engine re-tokenizes with the fixed GPT-2 regex, and the digit rule is what keeps Python and browser tokenization identical.

| Option | Pros | Cons |
|---|---|---|
| **Keep 16k (recommended for 0.5)** | Shards can be reused; results comparable with 0.3 and 0.4; browser and GGUF paths keep working; embedding is 16.8M parameters at width 1,024 (16,384 × 1,024 = 16,777,216) | Slightly less efficient per token than a larger vocabulary; 16k is small for a 1B model |
| 32k | Fewer tokens per byte, so more text per step | Rebuild all shards; new embedding; 0.4 comparisons need bits-per-byte, not loss |
| 49k (SmolLM2 uses 49,152) | Common for small modern models | Same migration costs, bigger embedding (about 50.3M at width 1,024: 49,152 × 1,024 = 50,331,648) |

[Scaling laws with vocabulary](https://arxiv.org/abs/2407.13623) found larger models benefit from larger vocabularies. At about 355M the gain is likely modest compared with the migration cost. **Proposal:** keep 16k and the digit rule for 0.5; revisit at 1B, where a 32k–49k vocabulary can be tested as its own small experiment. Keep bits-per-byte as the main comparison metric, since it does not depend on vocabulary size.

## 4. Context length and position encoding

- 0.4 uses learned positions and 1,024 tokens. A learned table has one row per position, so it cannot be used past 1,024.
- RoPE has no length limit built in, but a model still does poorly past the length it was trained on. Long-context extension methods such as [YaRN](https://arxiv.org/abs/2309.00071) continue training at a longer length with rescaled RoPE frequencies, using far fewer tokens than training long from scratch.

Plan (decided by Weston on 2026-12-31; more context is better):

1. **0.5: pretrain at context 2,048 with RoPE.** Cost: attention is a minority of compute at width 1,024, so the slowdown should be small, but it must be measured in the speed check. Memory grows with sequence length, so the micro-batch may need to drop from 2 to 1 on MPS with more gradient accumulation, keeping 65,536 tokens per step.
2. **Context fallback: 1,024**, only if the speed check shows a big slowdown at 2,048.
3. **After pretraining: extend to 4,096 or 8,192** with a short continued-training phase using RoPE base scaling or [YaRN](https://arxiv.org/abs/2309.00071). Evaluate on long documents and check that short-context quality does not regress. Keep the pretrained 0.5 checkpoint so the extension can start from it again.

Note: the browser engine stores a KV cache sized to `context` and rejects longer inputs, and its WebGPU path has a workgroup-memory limit tied to context (`browser_problems` in `bloom/pretrain/model.py`). A longer context also needs browser work if browser chat must support it. Save the RoPE settings with the config, and export the scaled RoPE settings for the extended model.

## 5. Training recipe

| Item | 0.4 today | Proposal for 0.5 | Notes |
|---|---|---|---|
| Optimizer | AdamW (0.9, 0.95), wd 0.1 | **AdamW, same settings** | Known to work with our chained resumes. |
| Alternative optimizer | — | **Muon** as a later 50M experiment | [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982) reports about 2× compute efficiency versus AdamW in its scaling-law experiments. Promising, but it changes optimizer state in checkpoints and needs its own resume tests. Do not combine it with the architecture change in the same run. |
| LR schedule | WSD, 15% decay | **Keep WSD** | [MiniCPM](https://arxiv.org/abs/2404.06395) introduced WSD for continued training; it suits chained sessions because the stable phase can be extended before decay starts (`can_extend` in `schedule.py`). |
| Peak LR | 6e-4 | Start at 6e-4; optionally check 3e-4 and 1e-3 at 50M | [muP](https://arxiv.org/abs/2203.03466) lets you tune on a small model and transfer, but only if the parametrization is set up for it. Optional. |
| Batch | 65,536 tokens/step | Keep 65,536 | Keeps step counts and telemetry comparable. |
| Precision, CUDA (T4) | fp16 + GradScaler | Same | T4 (Turing) has no bf16 tensor cores. |
| Precision, MPS | fp32 | **Try bf16 autocast** in a speed test | bf16 on MPS needs macOS 14 or later. Measure speed and check loss matches fp32 over a few hundred steps before using it. |
| Initialization | GPT-2 style | N(0, 0.02), residual projections scaled by 1/sqrt(2 × layers) | Same idea as today, applied to the new projection names. |
| Logit stability | none | Optional **z-loss** (small penalty on squared log-sum-exp of logits) | Cheap guard against logit growth. 0.4 has had 13 skipped steps so far, so this is optional. |
| Gradient clipping | 1.0 | 1.0 | |

## 6. Data and curriculum points that interact with architecture

This is not a data plan. These are the places where architecture choices and data meet.

- **Same data for every speed and sanity check.** Use one fixed shard set (the current 0.4 mixture, `s5`: FineWeb-Edu 62%, Wikipedia 12%, Cosmopedia v2 7%, FineMath 7%, YouTube-Commons 4.5%, Stack Exchange 4%, arithmetic 2.5%, TinyStories 1%) so the context-length comparison is not affected by differences in data.
- **Per-source validation matters.** If Mamba-2 or the hybrid is tried in a later experiment and is weaker at recall, it may show up on sources that depend on repeating earlier text. Report bits-per-byte per source, not just the average.
- **Arithmetic uses single-digit tokens.** Keep that rule in any tokenizer change, because the arithmetic data and locked eval depend on it.
- **Decay-phase data.** With WSD, the decay phase is a good place to raise the share of high-quality data (as SmolLM2 does with staged mixtures). This is independent of architecture but should be decided before 0.5 starts.
- **Corpus size.** The telemetry reports about 2.98B corpus tokens. A 0.5 run of 7B tokens sees the corpus about 7 / 2.98 = 2.35 times, and 14B tokens about 14 / 2.98 = 4.70 times; longer runs repeat data more. Repetition is a data question, but it affects how many tokens are worth spending.
- **Jaron's instruction data** (cleaned v2, 99,971 rows) is for fine-tuning after pretraining, not for choosing the architecture.

## 7. Compute plan

Measured speeds for the 0.4 model (197.7M):

| Machine | Measured tok/s |
|---|---:|
| Offstage Mac Studio (MPS) | about 5,550 (live telemetry about 5,560) |
| Kaggle 1×T4 | about 7,640 |
| Kaggle 2×T4 | about 13,500 |

**Estimate method:** training compute is roughly proportional to parameters × tokens (about 6 × parameters × tokens FLOPs). So speed for another size is estimated as `0.4 speed × 197.7M / new parameters`. This ignores that smaller models have relatively larger embedding and overhead costs, and that Mamba or hybrid layers may run at different speeds. Treat every number in this section as an estimate until a speed test measures it.

| Size | Parameters | Est. Offstage tok/s | Est. 1×T4 tok/s | Est. 2×T4 tok/s |
|---|---:|---:|---:|---:|
| Earlier bake-off (50M, not planned) | about 50M | about 22,000 | about 30,000 | about 54,000 |
| Smaller alternative (200M, not selected) | 201.4M | about 5,450 | about 7,500 | about 13,300 |
| **0.5** | **355.0M** | about 3,090 | about 4,250 | about 7,520 |
| 1B | 1,071.7M | about 1,020 | about 1,410 | about 2,490 |

Full runs on Offstage, at $1.10/hour list price (covered by the open-source credits):

| Run | Tokens | Est. tok/s | Hours | Days | Est. cost |
|---|---:|---:|---:|---:|---:|
| 0.4 (for comparison) | 4B | 5,550 measured | 200 | 8.3 | $220 |
| **0.5, 20 tokens/param** | 7B | 3,090 | 629 | 26.2 | $692 |
| **0.5, longer** | 14B | 3,090 | 1,258 | 52.4 | $1,384 |
| 1B, 20 tokens/param | 20B | 1,020 | 5,427 | 226 | $5,970 |
| 1B, longer | 40B | 1,020 | 10,855 | 452 | $11,940 |
| Smaller alternative (200M, not selected), same budget as 0.4 | 4B | 5,450 | 204 | 8.5 | $224 |
| Smaller alternative (200M, not selected), longer | 8B | 5,450 | 408 | 17.0 | $449 |

Math check for 0.5 (estimates):

- Tokens: 20 × 355,005,440 = 7,100,108,800, rounded to about 7B.
- Speed: 5,550 × 197.7M / 355.0M = about 3,090 tok/s.
- 7B: 7,000,000,000 / 3,090 / 3,600 = about 629 hours; 629 / 24 = 26.2 days; 629 × $1.10 = about $692.
- 14B: 14,000,000,000 / 3,090 / 3,600 = about 1,258 hours; 1,258 / 24 = 52.4 days; 1,258 × $1.10 = about $1,384.

These estimates use the Llama-style parameter count and the existing estimate method. The run will also need enough memory for the larger model on its training machine; check peak memory in the speed test. These estimates do not separately account for the context length; the speed and sanity check will measure the difference between 2,048 and 1,024. The later long-context phase is additional and has not been estimated.

What this means:

- **0.5 at about 355M is possible but slow** on Offstage alone: an estimated 26.2 days for 7B tokens, or 52.4 days for 14B, not counting interruptions between sessions.
- **The smaller width-768 alternative (about 200M)** would take roughly the same time as 0.4 on Offstage at 4B tokens, but it was not selected for 0.5.
- **1B needs GPUs.** On Offstage it would take most of a year for a 20-token-per-parameter run. This supports keeping 1B deferred until GPU grants come through. Modern GPUs would be much faster than these estimates, which are scaled from a Mac and T4s.

Where things run:

- **Speed and sanity check:** an Offstage Mac (MPS) and Kaggle (free, T4).
- **0.5 pretraining:** Offstage, same chained-session setup as 0.4, unless GPUs become available.
- **Speed tests:** `bloom.pretrain.speedtest` on each machine before committing to a long run.

## 8. Speed and sanity check

There is **no bake-off** (decided 2026-12-31). Instead, run a short speed and sanity check on the **355M Llama-style model**, taking a few hours in total, not weeks. Do it on each machine before committing to the full run:

1. **Throughput:** measure real training tok/s on an Offstage Mac (MPS) and on Kaggle T4, and record peak memory.
2. **Context:** compare throughput at context **2,048** and **1,024** on both machines, keeping tokens per step the same. Use 2,048 unless it causes a big slowdown; only then fall back to 1,024.
3. **Loss:** run a short training check and confirm the loss drops normally, with no non-finite values or abnormal gradient spikes.
4. **Resume:** save a checkpoint, stop, and resume from it. Confirm the model and training state restore correctly and the loss continues consistently.

Keep this check's checkpoints separate from the 0.4 checkpoints, and use a separate HF repo if uploading anything, so nothing writes to the 0.4 repo. If the check passes, use its measured speeds to revisit the compute estimates in Section 7 before starting 0.5.

The earlier bake-off plan is kept, **not planned**, in the [appendix](#appendix-earlier-bake-off-plan-not-planned) as a reference for a possible later experiment.

## 9. Compatibility

### What depends on the 0.4 block today

| File | Dependency |
|---|---|
| `bloom/pretrain/model.py` | The 0.4 block, GPT-2 init, parameter formula, browser shape checks |
| `bloom/model.py` | Same block for the older trainer and post-training |
| `bloom/fastgen.py` | KV-cached generation that reads `in_proj_weight`, biases, LayerNorm, learned positions |
| `bloom/gguf_export.py` | Maps 0.4 tensor names to GPT-2 GGUF names, including `position_embd.weight` |
| `bloom/pretrain/export.py` | Writes `config.json` and checks the 0.4 identity |
| `bloom/trainer.py`, `bloom/local_instruction.py` | Build `Config` from JSON and load `bloom.model.Bloom` |
| `web/bloom/*.js` | Browser engines expect `positions.weight`, `blocks.layers.N.*` names, GELU, LayerNorm; heads are inferred from width |

### Plan

- **Keep 0.4 loadable forever.** Do not change `bloom/pretrain/model.py` or `bloom/model.py` behavior. Add new files, for example `bloom/pretrain/model_llama.py` (and `model_mamba2.py` only if a later experiment needs it), and pick the model from an `"arch"` field in the config. A missing `arch` means the current block.
- **Checkpoint format:** keep `model.safetensors`, `optimizer.pt`, `rng.pt`, `state.json`. Record `arch` in the config and in `state.json` settings so a resume cannot load the wrong architecture.
- **HF layout:** same file names; new repo for 0.5 (for example `Bloom-Text-0.5`). For a Llama-style 0.5, also export a standard `LlamaForCausalLM` version so llama.cpp, transformers, and other tools can load it. Name note: an older removed `Bloom-Chat-0.5` was a 98M instruction-tuned 0.3 model (see `docs/hardware.md`), so pick 0.5 repo names carefully.
- **Chat and inference:** fine-tuning and chat code must load models through the architecture switch. The browser chat keeps serving 0.4 until the JS engines get RoPE, RMSNorm, SwiGLU, and GQA. Until then, 0.5 chat can run server-side or through llama.cpp.
- **Bloom Chat 0.4**, fine-tuned from 0.4 using Jaron's data and other instruction datasets, uses the current block and is not affected.
- **Tests:** add a parameter-count test per architecture, a causal-mask test, a save/load round trip, and a resume test. Keep `tests/pretrain/test_engine_parity.py` passing for 0.4.

## 10. Roadmap and open questions

### Roadmap

1. **Finish 0.4** pretraining (4B tokens). No architecture changes during the run.
2. **Fine-tune 0.4** on Jaron's new data.
3. **Speed and sanity check** of the 355M Llama-style model, taking a few hours ([Section 8](#8-speed-and-sanity-check)): measure real tok/s on an Offstage Mac (MPS) and Kaggle T4, compare context 2,048 vs 1,024 throughput, check that the loss drops normally, and check that checkpoints resume.
4. **Bloom 0.5**: the Llama-style transformer (355,005,440 parameters, width 1,024, 30 layers), 16k tokenizer (recommended). Pretrain at context 2,048 with RoPE; fall back to 1,024 only if the speed check shows a big slowdown.
5. **Extend 0.5 context** to 4,096–8,192 after pretraining, with a short long-context phase using RoPE base scaling or YaRN.
6. **Beyond**: 1B when GPUs/compute or more contributors are available; revisit tokenizer size and long context at that point; consider Muon, or a Mamba-2/attention hybrid, as separate experiments.

### Decided

- **Bloom 0.5 size:** on 2026-12-31, Weston decided that Bloom 0.5 is the wider model at about 355M parameters (width 1,024), not the smaller 201M model at width 768.
- **Bloom 0.5 architecture:** on 2026-12-31, Weston chose the Llama-style transformer: RoPE, RMSNorm, SwiGLU, no biases, tied embeddings, and GQA; width 1,024, 30 layers, 16 query / 4 KV heads, head dim 64, ffn 2,816, 355,005,440 parameters. Hybrid and Mamba-2 are not fallbacks for 0.5; they remain possible later experiments.
- **No bake-off:** on 2026-12-31, Weston decided to skip the bake-off, including all of its candidate runs, and instead run a short speed and sanity check of the 355M Llama-style model. This closes the questions about which architectures to include and the bake-off token budget.
- **Context:** on 2026-12-31, Weston decided that more context is better. Target 2,048 for 0.5 pretraining (falling back to 1,024 only if the speed check shows a big slowdown), then extend to 4,096–8,192 after pretraining.

### Open questions for Weston and Jaron

1. Keep the 16k tokenizer for 0.5? (Recommended.)
2. Is browser chat support required for 0.5 at launch, or can it come later?
3. Should 0.5 train for 7B tokens (about 20 tokens per parameter), or longer (14B)?
4. When should the new model code, now in [PR #120](https://github.com/Centauri-Bloom/centauri-bloom/pull/120), be merged and used for training?

## 11. Sources

- Dao and Gu, [Transformers are SSMs: Structured State Space Duality (Mamba-2)](https://arxiv.org/abs/2405.21060)
- [state-spaces/mamba](https://github.com/state-spaces/mamba) (Triton kernels for Mamba-2; Mamba-2 module defaults)
- Touvron et al., [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)
- Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
- Ainslie et al., [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)
- Allal et al., [SmolLM2: When Smol Goes Big](https://arxiv.org/abs/2502.02737) and the [SmolLM2-135M config](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json)
- Waleffe et al., [An Empirical Study of Mamba-based Language Models](https://arxiv.org/abs/2406.07887)
- NVIDIA, [Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models](https://arxiv.org/abs/2504.03624)
- Dong et al., [Hymba: A Hybrid-head Architecture for Small Language Models](https://arxiv.org/abs/2411.13676)
- Arora et al., [Zoology: Measuring and Improving Recall in Efficient Language Models](https://arxiv.org/abs/2312.04927)
- Jelassi et al., [Repeat After Me: Transformers are Better than State Space Models at Copying](https://arxiv.org/abs/2402.01032)
- Hu et al., [MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies](https://arxiv.org/abs/2404.06395) (WSD schedule)
- Liu et al., [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)
- Yang et al., [Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer (muP)](https://arxiv.org/abs/2203.03466)
- Tao et al., [Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies](https://arxiv.org/abs/2407.13623)
- Peng et al., [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071)

## Appendix: earlier bake-off plan (not planned)

**Not planned.** Weston decided on 2026-12-31 to use the Llama-style architecture for Bloom 0.5 and skip this bake-off. The earlier plan below is preserved as a reference for a possible later experiment.

Goal: pick the 0.5 architecture with a fair, small, cheap comparison.

#### Experiment matrix

| ID | Model | Parameters | Data | Tokens |
|---|---|---:|---|---:|
| A | Current 0.4 block | 49,894,912 | fixed `s5` shards, 16k tokenizer | 1B |
| B | Llama-style | 49,691,136 | same | 1B |
| C | Pure Mamba-2 | 49,671,808 | same | 1B |
| D | Hybrid | 49,583,072 | same | 1B |

Same seed, same batch (65,536 tokens/step), same WSD schedule, same optimizer. Context 1,024 for all four in the bake-off, so context length is not a confound; test 2,048 separately for the winner.

Optional extras, only if time allows: B with context 2,048; B with Muon; a second seed for the top two.

#### Budget

At an estimated 30,000 tok/s on one T4 for a 50M model, 1B tokens takes about 1e9 / 30,000 / 3,600 = **9.3 hours**; four runs take about **37 T4-hours**. On 2×T4 (estimated 54,000 tok/s) it is about 5.2 hours per run, about 21 GPU-hours. Kaggle's free GPU quota is about 30 hours per week, so the bake-off fits in roughly one to two weeks of quota. If 50M models turn out slower than estimated, cut to **0.5B tokens per run** (about half the time) and compare curves at equal tokens.

#### Metrics

- Validation bits-per-byte overall and **per source**, at the same token counts.
- Training speed (tok/s) on Kaggle T4 **and** on an Offstage Mac (MPS), including the plain-PyTorch Mamba-2 path on MPS.
- Peak memory.
- Small task checks: the locked arithmetic eval, and a simple copy/recall probe (for example, repeat a short random string or key-value pairs from the prompt), since recall is where state-space models are known to lag.
- Stability: skipped steps, gradient-norm spikes, non-finite losses.

#### Decision rule (proposed)

1. Drop any candidate that is more than **2× slower** than B on the machine that will train 0.5 (Offstage MPS), unless it is clearly better on quality.
2. Among the rest, pick the lowest validation bits-per-byte at equal tokens. If two are within about **0.005 bits-per-byte**, pick the simpler and faster one, which favors Llama-style.
3. Check per-source bits-per-byte and the recall probe so a win on average does not hide a recall weakness.
4. Weston and Jaron make the final call.

#### How it runs on Kaggle

- Add the new model code behind a config field such as `"arch": "llama" | "mamba2" | "hybrid"`, defaulting to the current block so 0.4 is unaffected.
- Use the universal notebook with a custom preset, or a small bake-off notebook, with HF upload to a separate repo (for example `Centauri-Bloom/Bloom-bakeoff`) so nothing writes to the 0.4 repo.
- Mamba-2 on Kaggle: try `mamba-ssm` with its Triton kernels; if installation fails, use the plain-PyTorch path and record that speed separately.

#### Timeline (proposed)

| When | What |
|---|---|
| Now until 0.4 finishes | Review this document. 0.4 keeps training untouched. |
| After 0.4 | Fine-tune 0.4 on Jaron's data. In parallel, write the new model code and tests on a branch. |
| Then | Speed tests on Kaggle and Offstage, then the four bake-off runs. |
| After the bake-off | Decide, then train 0.5. |
