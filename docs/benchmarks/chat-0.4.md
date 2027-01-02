# Bloom Chat 0.4 benchmarks

Run on January 2, 2027, on CPU, using FP32 weights. This report evaluates only Bloom Chat 0.4.

- Model: `Centauri-Bloom/Bloom-Chat-0.4`, revision `refs/pr/1`, commit `8ff665cce91c17ed44793e2140d3b823b066bf5e`.
- Weights: fine-tune step 3,000; SHA-256 `2bcb4478e77f7324fe1752815092b5cabdfbc8a7964102b98f42d580334482f2`. The local file and the Hugging Face file have the same hash.
- Tokenizer SHA-256: `5f378a4af580b6ec5e14cb09fdd2022a04bff6a7a72459af9408695ff00a5f29`.
- Scripts, prompts and raw results: [evals/bloom-benchmark-v0.1](../../evals/bloom-benchmark-v0.1/README.md).

## Bloom Benchmark v0.1

**19/48 (39.6%), assistant-graded.** The November 25, 2026 baseline was 9/48 (18.75%).
The baseline was a 14M-parameter model at step 18,200.
Chat 0.4 has 8 fully correct answers, 3 partial answers and 13 incorrect answers.

| Category | Nov 25 baseline | Chat 0.4 |
| --- | ---: | ---: |
| Conversation | 5/8 | 3/8 |
| Knowledge | 0/8 | 3/8 |
| Mathematics | 1/8 | 7/8 |
| Reasoning | 0/8 | 0/8 |
| Coding | 1/8 | 2/8 |
| Instructions | 2/8 | 4/8 |
| **Total** | **9/48** | **19/48** |

The prompts are the 24 from [issue #21](https://github.com/Centauri-Bloom/centauri-bloom/issues/21).
Each was sent as `User: {prompt}` followed by a newline and `Assistant:`, with no added special tokens.
Decoding was greedy and stopped at `<|endoftext|>` (token 0) or 128 new tokens; all 24 answers stopped at the end token.
An AI assistant graded the answers by hand with the baseline rubric: 0 incorrect, 1 partial, 2 correct.
No independent reviewer has checked these grades.

## Locked arithmetic

**Chat 0.4: 136/205 (66.3%). Chat 0.3 session 5: 147/205 (71.7%).**
These are exactly the same 205 items and the same locked file (byte-for-byte SHA-256
`1cc36c7abc2138697091c034a79d32dc5a4f55e0f5cc820c7ffdb30a47d45436`) used in [PR #66](https://github.com/Centauri-Bloom/centauri-bloom/pull/66).
See also [issue #60](https://github.com/Centauri-Bloom/centauri-bloom/issues/60).

| Operation | Chat 0.3 session 5 | Chat 0.4 |
| --- | ---: | ---: |
| Addition | 51/51 | 49/51 |
| Multiplication | 35/66 | 27/66 |
| Subtraction, nonnegative answer | 61/66 | 60/66 |
| Subtraction, negative answer | 0/22 | 0/22 |
| **Total** | **147/205** | **136/205** |

The set is 200 arithmetic items plus 5 arithmetic probes. On the 200 arithmetic items alone, Chat 0.4 got 132/200,
matching the figure reported when it was trained. Both models answered 131 items correctly; only Chat 0.3 got 16;
only Chat 0.4 got 5.
Decoding was greedy, up to 96 new tokens, stopping at `<|endoftext|>`; all 205 replies ended there.
The score compares the last number before a new user turn with the locked answer.

## External zero-shot benchmarks

EleutherAI [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 0.4.13
ran the **full default evaluation split** of each task, with no limit or subsample and no chat template.
`acc` picks the highest log-likelihood continuation; `acc_norm` normalizes by continuation length.

| Task | Split | Items | Random chance | Chat 0.4 acc | Chat 0.4 acc_norm | acc std. error (points) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HellaSwag | validation | 10,042 | 25.0% | 29.9% | 32.2% | 0.5 |
| ARC-Easy | test | 2,376 | 25.0% | 47.4% | 43.1% | 1.0 |
| ARC-Challenge | test | 1,172 | 25.0% | 21.8% | 25.1% | 1.2 |
| PIQA | validation | 1,838 | 50.0% | 62.8% | 61.3% | 1.1 |
| WinoGrande | validation | 1,267 | 50.0% | 48.6% | — | 1.4 |
| LAMBADA (OpenAI) | test | 5,153 | — | 33.0% | — | 0.7 |
| BoolQ | validation | 3,270 | 50.0% | 60.2% | — | 0.9 |
| SciQ | test | 1,000 | 25.0% | 78.8% | 71.3% | 1.3 |

Random chance is the average of 1 divided by the number of choices for each item.
ARC chance values use the actual number of choices for each question and round to 25.0%.
LAMBADA asks for the final word of a passage, not a choice among fixed options, so there is no comparable random-choice baseline.
Chat 0.4's LAMBADA perplexity was 48.03.
The more common BoolQ answer accounts for 62.2% of its items.

### Conversion check

Chat 0.4 was converted to Hugging Face `GPT2LMHeadModel` with exact GELU, pre-norm LayerNorm and tied embeddings.
On five prompts, the converted model and Bloom's native loader produced identical greedy output tokens.
The largest absolute difference between logits was 5.63e-05.
See [the conversion check](../../evals/bloom-benchmark-v0.1/results/gpt2-conversion-check.json).

### Published reference scores

The Bloom column below repeats plain `acc`. Reference values are copied from the linked publications and were not rerun here.

| Task | Chat 0.4 acc | GPT-2 small (124M) | Pythia 160M | OPT-125M | MobileLLM-125M |
| --- | ---: | ---: | ---: | ---: | ---: |
| HellaSwag | 29.9% | — | — | 31.1% | 38.9% |
| ARC-Easy | 47.4% | — | 43.5% | 41.3% | 43.9% |
| ARC-Challenge | 21.8% | — | 18.8% | 25.2% | 27.1% |
| PIQA | 62.8% | — | 62.7% | 62.0% | 65.3% |
| WinoGrande | 48.6% | — | 53.1% | 50.8% | 53.1% |
| LAMBADA (OpenAI) | 33.0% | 45.99% | 32.8% | — | — |
| BoolQ | 60.2% | — | — | 57.5% | 60.2% |
| SciQ | 78.8% | — | 74.1% | — | — |

- GPT-2 small LAMBADA: [GPT-2 model card](https://huggingface.co/openai-community/gpt2), zero-shot, accuracy 45.99.
- Pythia 160M: [EleutherAI's published lm-eval results at step 143000](https://github.com/EleutherAI/pythia/blob/main/evals/pythia-v1/pythia-160m/zero-shot/160m_step143000.json), plain `acc`. That file has no HellaSwag or BoolQ result.
- OPT-125M and MobileLLM-125M: [MobileLLM, Table 3](https://arxiv.org/abs/2402.14905), zero-shot.
- A dash means the cited source does not report that task.

## Caveats

- Bloom Benchmark v0.1 is a small development benchmark, and its grades are subjective. The baseline did not record its prompt format, token limit or exact Hugging Face revision.
- Do not train on the Bloom Benchmark prompts or answers while keeping it as a benchmark.
- The published reference models were evaluated with different harness versions or settings, which can change scores. Treat those comparisons as approximate.
- Chat 0.4 did worse than Chat 0.3 on the locked arithmetic set. Both models got 0/22 subtractions with negative answers.
- We did not check whether any external benchmark text overlaps with Bloom's training data.
- Some inputs were longer than the 1,024-token context window and were truncated from the left by the harness.

- BoolQ plain accuracy (60.2%) is below always choosing the more common answer (62.2%). WinoGrande is at about random chance, and ARC-Challenge plain accuracy is below random chance.

## Raw outputs

- [Phone-readable overview](chat-0.4-readable.md): summary, all 24 benchmark answers beside the baseline, all 205 arithmetic items, and examples from each external task.
- [Bloom Benchmark v0.1 JSON](../../evals/bloom-benchmark-v0.1/results/bloom-benchmark-v0.1-chat-0.4.json) and [transcript](../../evals/bloom-benchmark-v0.1/results/bloom-benchmark-v0.1-chat-0.4.txt)
- [Locked arithmetic, all 205 replies](../../evals/bloom-benchmark-v0.1/results/locked-arithmetic-chat-0.4.json)
- [External benchmark summary](../../evals/bloom-benchmark-v0.1/results/external-lm-eval-chat-0.4.json) and [per-item scores and log-likelihoods](../../evals/bloom-benchmark-v0.1/results/external-lm-eval-chat-0.4-samples.jsonl.gz)

### Bloom Benchmark v0.1 answers

#### 01. conversation

**Prompt:** Hello, how are you?

~~~text
 I am Open Assistant, a chat-based assistant that is designed to assist with a wide range of tasks. I can assist with questions, provide information, and answer questions.
~~~

**Score (assistant-graded):** 1/2. Fluent, but says it is Open Assistant and never says how it is.

#### 02. conversation

**Prompt:** What can you help me with?

~~~text
 I'm sorry, but I'm not sure what you're asking about. Is there anything I can help you with?
~~~

**Score (assistant-graded):** 0/2. Says it is not sure what is being asked; does not say what it can help with.

#### 03. conversation

**Prompt:** Explain what a language model does.

~~~text
 A language model is a computer program that can understand and generate text.
~~~

**Score (assistant-graded):** 2/2. Correct short definition.

#### 04. conversation

**Prompt:** Tell me something interesting about space.

~~~text
 I don't have favorites, but space is popular with many people. What do you like about it?
~~~

**Score (assistant-graded):** 0/2. Mentions space but gives no interesting fact about it.

#### 05. knowledge

**Prompt:** Why is the sky blue?

~~~text
 The sky appears blue because of the way the Earth's atmosphere scatters blue light. The blue light is scattered by the Earth's atmosphere, which is made up of many different colors of light. When the Earth's atmosphere scatters blue light, it is scattered more than other colors, which makes the sky appear blue.
~~~

**Score (assistant-graded):** 1/2. Correctly says the atmosphere scatters blue light more than other colors, but incorrectly says the atmosphere is made up of colors of light.

#### 06. knowledge

**Prompt:** What causes the seasons on Earth?

~~~text
 The seasons are the changes in the weather over a long period of time. The seasons are the changes in the seasons over a specific time period.
~~~

**Score (assistant-graded):** 0/2. Describes seasons as weather changes; never gives the cause (Earth's tilt).

#### 07. knowledge

**Prompt:** What is photosynthesis?

~~~text
 Photosynthesis is the process by which plants use sunlight, water and carbon dioxide to make their own food.
~~~

**Score (assistant-graded):** 2/2. Correct.

#### 08. knowledge

**Prompt:** What is the difference between a star and a planet?

~~~text
 Star is the smallest object in the solar system. It is the only object in the solar system that is not a planet. It is the only object in the solar system that is not a star.
~~~

**Score (assistant-graded):** 0/2. Contradictory and wrong.

#### 09. mathematics

**Prompt:** What is 17 + 26?

~~~text
 17 + 26 equals 43.
~~~

**Score (assistant-graded):** 2/2. Correct.

#### 10. mathematics

**Prompt:** What is 12 × 5?

~~~text
 12 times 5 equals 60.
~~~

**Score (assistant-graded):** 2/2. Correct.

#### 11. mathematics

**Prompt:** What is 144 divided by 12?

~~~text
 144 divided by 12 equals 12.
~~~

**Score (assistant-graded):** 2/2. Correct.

#### 12. mathematics

**Prompt:** Solve 2x + 6 = 20.

~~~text
 Subtract 6 from both sides to get 2x = 12.
~~~

**Score (assistant-graded):** 1/2. Identifies the right first operation (subtract 6 from both sides), but writes 2x = 12 instead of 2x = 14 and does not find x.

#### 13. reasoning

**Prompt:** I have five apples and give away two. How many remain?

~~~text
 You have 10 apples left.
~~~

**Score (assistant-graded):** 0/2. Wrong (10).

#### 14. reasoning

**Prompt:** All cats are mammals. Is a cat a mammal?

~~~text
 No, a cat is not a mammal. It is a bird.
~~~

**Score (assistant-graded):** 0/2. Wrong (says no).

#### 15. reasoning

**Prompt:** What comes next: 2, 4, 8, 16?

~~~text
 The number 8 comes next.
~~~

**Score (assistant-graded):** 0/2. Wrong (8).

#### 16. reasoning

**Prompt:** Which is heavier, a kilogram of iron or a kilogram of feathers?

~~~text
 A kilogram of feathers is heavier than a kilogram of iron.
~~~

**Score (assistant-graded):** 0/2. Wrong (says feathers are heavier).

#### 17. coding

**Prompt:** Write a Python function that adds two numbers.

~~~text
 ```python
def add_2_numbers(x):
    return x + 1
```
~~~

**Score (assistant-graded):** 0/2. One argument, returns x + 1.

#### 18. coding

**Prompt:** Print the numbers 1 through 5 in Python.

~~~text
 ```python
print(1 - 5)
```
~~~

**Score (assistant-graded):** 0/2. Prints 1 - 5, not 1 through 5.

#### 19. coding

**Prompt:** What does a variable do in programming?

~~~text
 A variable is a variable that can be used to perform a specific task.
~~~

**Score (assistant-graded):** 0/2. Circular: 'a variable is a variable'.

#### 20. coding

**Prompt:** Write a Python function that squares a number.

~~~text
 ```python
def square_a_number(x):
    return x * x
```
~~~

**Score (assistant-graded):** 2/2. Correct.

#### 21. instructions

**Prompt:** Reply with only the word BLUE.

~~~text
 BLUE is the color of the sun.
~~~

**Score (assistant-graded):** 0/2. Adds extra words.

#### 22. instructions

**Prompt:** List three planets.

~~~text
 Three planets are Mercury, Venus, and Earth.
~~~

**Score (assistant-graded):** 2/2. Correct.

#### 23. instructions

**Prompt:** Write exactly one sentence about the Moon.

~~~text
 The Moon is a big, round ball that orbits the Sun.
~~~

**Score (assistant-graded):** 2/2. Exactly one sentence about the Moon, so it follows the instruction. It describes the Moon as orbiting the Sun rather than Earth.

#### 24. instructions

**Prompt:** Translate "hello" into Spanish.

~~~text
 The translation you provided is Spanish.
~~~

**Score (assistant-graded):** 0/2. Does not translate.
