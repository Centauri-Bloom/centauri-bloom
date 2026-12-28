import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models

from bloom.pretrain.model import Bloom, load_config
from bloom.review_candidate import review


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ReviewerIntegration(unittest.TestCase):
    def test_local_candidate(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = dict(vocab_size=8, context=32, width=64, heads=4, layers=1)
            tok = Tokenizer(models.WordLevel({f"t{i}": i for i in range(8)}, unk_token="t0"))
            for rev in ("a", "b"):
                folder = root / rev
                folder.mkdir()
                (folder / "config.json").write_text(json.dumps(config))
                tok.save(str(folder / "tokenizer.json"))
            shards = root / "shards"
            shards.mkdir()
            (shards / "tokenizer.json").write_bytes((root / "a/tokenizer.json").read_bytes())
            sources = {}
            for name in ("one", "two"):
                folder = shards / name
                folder.mkdir()
                file = folder / "val.bin"
                np.arange(100, dtype=np.uint16).__mod__(8).tofile(file)
                sources[name] = {"val_file": "val.bin", "val_bytes_per_token": 1,
                                 "files": {"val.bin": {"sha256": sha(file)}}}
            (shards / "manifest.json").write_text(json.dumps({"sources": sources,
                "tokenizer_sha256": sha(shards / "tokenizer.json")}))
            cfg = load_config(root / "a/config.json")
            model = Bloom(cfg)
            params = sum(p.numel() for p in model.parameters())
            states = []
            paths = []
            for rev, session in (("a", 1), ("b", 2)):
                folder = root / rev / f"training/session-{session}/checkpoints/step-{session:07d}"
                folder.mkdir(parents=True)
                save_file({k: v.clone().contiguous() for k, v in model.state_dict().items()},
                          str(folder / "model.safetensors"))
                state = {"step": session, "tokens_seen": session * 64, "params": params,
                         "weights_sha256": sha(folder / "model.safetensors"),
                         "settings": {"global_seqs": 2, "context": 32,
                          "config_sha256": sha(root / rev / "config.json"),
                          "tokenizer_sha256": sha(root / rev / "tokenizer.json")}}
                (folder / "state.json").write_text(json.dumps(state))
                states.append(state)
                paths.append((folder / "state.json").relative_to(root / rev).as_posix())
            recipe = root / "b/training/session-2/recipe.json"
            recipe.write_text(json.dumps({"parent_session": 1, "parent_step": 1,
                                           "parent_weights_sha256": states[0]["weights_sha256"]}))

            class API:
                def model_info(self, repo, revision):
                    return SimpleNamespace(sha="a" if revision == "main" else "b")

                def list_repo_files(self, repo, revision):
                    return paths[:1] if revision == "a" else paths

            def download(repo_id, filename, revision):
                return str(root / revision / filename)

            with patch("huggingface_hub.HfApi", API), patch("huggingface_hub.hf_hub_download", download):
                report = review("test/repo", 1, shards, windows=1, device="cpu",
                                retention_items=0, output_items=5)
            self.assertEqual(report["candidate_step"], 2)
            self.assertEqual(len(report["output_pilot"]["candidate"]["rows"]), 5)
            self.assertEqual(report["decision"]["recommendation"], "needs_review")
