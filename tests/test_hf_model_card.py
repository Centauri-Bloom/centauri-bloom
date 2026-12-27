from bloom.hf_model_card import COMPATIBILITY_NOTE, update_model_card

EXISTING = """---
license: apache-2.0
library_name: transformers
---
# Centauri Bloom Text 0.4 — 200M

Bloom Text 0.4 is a pretrained text foundation model from the Centauri Bloom project. This is a **base model, not an instruction-tuned chat model**. It is not represented as ready for general-purpose assistant use.

## Model details
- Parameters: 197,655,552
- Training checkpoint: Session 6, step 30,455
- Cumulative training token exposures: 1,995,898,880
- Architecture/configuration and tokenizer: included in this repository

## Files
- `model.safetensors`, `config.json`, `tokenizer.json`: model snapshot
- `training/session-6/`: complete resumable checkpoint (including optimizer and RNG state), training log, manifest, and recipe

## Important compatibility note
This repository contains the project's native Bloom checkpoint format. Do not assume that `AutoModelForCausalLM.from_pretrained()` can load it without the matching Centauri Bloom implementation and conversion path.

## Training and evaluation
See `training/session-6/train.log`, `recipe.json`, and checkpoint `state.json` for run details. Training artifacts are provided for reproducibility; the presence of a checkpoint does not imply chat or instruction-following capability.
"""


def test_update_model_card_preserves_compatibility_note_and_refreshes_session_fields():
    updated = update_model_card(
        EXISTING, repo_name="Bloom-Text-0.4", parameters=197655552,
        session=7, step=30532, tokens=2000945152,
    )
    assert "Session 7, step 30,532" in updated
    assert "2,000,945,152" in updated
    assert "`training/session-7/`" in updated
    assert "training/session-7/train.log" in updated
    assert "Important compatibility note" in updated
    assert COMPATIBILITY_NOTE in updated
    assert "instruction-tuned chat model" in updated
    assert "Session 6, step 30,455" not in updated


def test_missing_model_card_still_includes_compatibility_note():
    card = update_model_card(
        "", repo_name="Bloom-Text-0.4", parameters=197655552,
        session=7, step=30532, tokens=2000945152,
    )
    assert "Important compatibility note" in card
    assert COMPATIBILITY_NOTE in card
    assert "Session 7, step 30,532" in card
