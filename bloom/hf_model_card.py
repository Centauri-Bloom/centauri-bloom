"""Preserve an existing Hugging Face model card while updating session fields."""
from __future__ import annotations

import re

COMPATIBILITY_NOTE = (
    "This repository contains the project's native Bloom checkpoint format. "
    "Do not assume that `AutoModelForCausalLM.from_pretrained()` can load it "
    "without the matching Centauri Bloom implementation and conversion path."
)


def default_model_card(*, repo_name, parameters, session, step, tokens):
    return f"""---
license: apache-2.0
library_name: transformers
---
# Centauri Bloom {repo_name}

Bloom {repo_name} is a pretrained text foundation model from the Centauri Bloom project. This is a **base model, not an instruction-tuned chat model**. It is not represented as ready for general-purpose assistant use.

## Model details
- Parameters: {int(parameters):,}
- Training checkpoint: Session {int(session)}, step {int(step):,}
- Cumulative training token exposures: {int(tokens):,}
- Architecture/configuration and tokenizer: included in this repository

## Files
- `model.safetensors`, `config.json`, `tokenizer.json`: model snapshot
- `training/session-{int(session)}/`: complete resumable checkpoint (including optimizer and RNG state), training log, manifest, and recipe

## Important compatibility note
{COMPATIBILITY_NOTE}

## Training and evaluation
See `training/session-{int(session)}/train.log`, `recipe.json`, and checkpoint `state.json` for run details. Training artifacts are provided for reproducibility; the presence of a checkpoint does not imply chat or instruction-following capability.
"""


def update_model_card(existing, *, repo_name, parameters, session, step, tokens):
    """Return a model card that keeps prior prose and refreshes session-specific lines."""
    text = (existing or "").strip()
    if not text:
        return default_model_card(
            repo_name=repo_name, parameters=parameters, session=session, step=step, tokens=tokens
        )
    session_i, step_i, tokens_i, params_i = int(session), int(step), int(tokens), int(parameters)
    replacements = (
        (r"(?im)^(- Parameters:\s*).*$", rf"\g<1>{params_i:,}"),
        (r"(?im)^(- Training checkpoint:\s*).*$", rf"\g<1>Session {session_i}, step {step_i:,}"),
        (r"(?im)^(- Cumulative training token exposures:\s*).*$", rf"\g<1>{tokens_i:,}"),
        (
            r"`training/session-\d+/`",
            f"`training/session-{session_i}/`",
        ),
        (
            r"training/session-\d+/train\.log",
            f"training/session-{session_i}/train.log",
        ),
    )
    updated = text
    for pattern, repl in replacements:
        updated = re.sub(pattern, repl, updated)
    if "Training checkpoint:" not in updated:
        updated = updated.rstrip() + (
            f"\n\n## Model details\n- Parameters: {params_i:,}\n"
            f"- Training checkpoint: Session {session_i}, step {step_i:,}\n"
            f"- Cumulative training token exposures: {tokens_i:,}\n"
        )
    if "Important compatibility note" not in updated:
        updated = updated.rstrip() + f"\n\n## Important compatibility note\n{COMPATIBILITY_NOTE}\n"
    if not updated.endswith("\n"):
        updated += "\n"
    return updated
