"""Bloom Chat 0.4 SFT support: parent discovery and 200M trainer wiring."""
import json
from types import SimpleNamespace

import pytest

from bloom import chat04, trainer


def ckpt(session, step):
    return f"training/session-{session}/checkpoints/step-{step:07d}/state.json"


class FakeApi:
    def __init__(self, revs, statuses=None):
        self.revs = revs  # {revision: [files]}
        self.statuses = statuses or {}

    def get_repo_discussions(self, repo, **kw):
        return [SimpleNamespace(num=int(r.split("/")[-1]), status=self.statuses.get(r, "draft"))
                for r in self.revs if r.startswith("refs/pr/")]

    def list_repo_files(self, repo, revision="main"):
        return self.revs[revision]

    def model_info(self, repo, revision="main"):
        return SimpleNamespace(sha="sha-" + revision.replace("/", "-"))


def test_auto_picks_highest_step_including_draft_backups():
    api = FakeApi({"main": ["model.safetensors", ckpt(15, 51748)],
                   "refs/pr/15": [ckpt(15, 51748), ckpt(18, 61036)],
                   "refs/pr/14": [ckpt(17, 57000)]})
    best = chat04.find_parent(api)
    assert best["step"] == 61036 and best["revision"] == "refs/pr/15" and best["session"] == 18


def test_refuses_parent_older_than_final_step():
    api = FakeApi({"main": ["model.safetensors"], "refs/pr/15": [ckpt(18, 58554)]})
    with pytest.raises(RuntimeError, match="below the required step"):
        chat04.find_parent(api)
    assert chat04.find_parent(api, min_step=0)["step"] == 58554


def test_explicit_revision_is_respected():
    api = FakeApi({"main": [], "refs/pr/15": [ckpt(18, 61036)], "refs/pr/12": [ckpt(15, 51748)]})
    best = chat04.find_parent(api, revision="refs/pr/12", min_step=0)
    assert best["revision"] == "refs/pr/12" and best["step"] == 51748


def test_200m_targets_chat_04_and_is_sft_only():
    assert trainer.target_repo("200M", "Instruct mix v2 (Jaron v2 + open)") == "Centauri-Bloom/Bloom-Chat-0.4"
    assert trainer.TEXT_REPOS["200M"] == "Centauri-Bloom/Bloom-Text-0.4"
    # Existing sizes keep their targets.
    assert trainer.target_repo("98M", "Instruct mix v2 (Jaron v2 + open)") == "Centauri-Bloom/Bloom-Chat-0.3"
    assert trainer.target_repo("50M", "FineWeb-Edu") == "Centauri-Bloom/Bloom-Text-0.2"
    with pytest.raises(ValueError, match="SFT\) only"):
        trainer.run_training(None, "FineWeb-Edu", 1, ".", "unused", model_size="200M")


def test_200m_config_matches_param_count():
    torch = pytest.importorskip("torch")
    from bloom.model import Bloom, Config
    cfg = json.loads(open("configs/bloom-0.4-200m.json").read())
    model = Bloom(Config(**{k: cfg[k] for k in chat04.ARCH_200M}))
    assert sum(p.numel() for p in model.parameters()) == trainer.PARAM_COUNT_200M == chat04.PARAMS_200M
