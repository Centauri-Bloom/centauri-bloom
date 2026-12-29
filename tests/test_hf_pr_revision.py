import ast
import importlib.util
import json
import sys
import tempfile
import time
import shutil
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from huggingface_hub import CommitInfo

ROOT = Path(__file__).resolve().parents[1]
URL = "https://huggingface.co/Centauri-Bloom/Bloom-Text-0.4/discussions/7"


def cells():
    nb = json.loads((ROOT / "notebooks" / "train.ipynb").read_text())
    return [
        "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        for c in nb["cells"] if c["cell_type"] == "code"
    ]


def real_commit(pr_url=URL):
    return CommitInfo(
        commit_url="https://huggingface.co/Centauri-Bloom/Bloom-Text-0.4/commit/" + "a" * 40,
        commit_message="test",
        commit_description=None,
        oid="a" * 40,
        pr_url=pr_url,
    )


def helper_ns(cell):
    tree = ast.parse(cells()[cell - 1])
    names = {"_hf_pr_ref", "_is_transient_network_error", "_retry_delay", "_network_retry", "_hf_upload_with_retry"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert [n.name for n in nodes].count("_hf_pr_ref") == 1
    ns = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "train.ipynb", "exec"), ns)
    return ns


@pytest.mark.parametrize("cell", [3, 4])
@pytest.mark.parametrize("commit,url,expected", [
    (real_commit(), URL, "refs/pr/7"),
    (real_commit(), None, "refs/pr/7"),
    (SimpleNamespace(pr_revision="refs/pr/1", pr_num=2), URL, "refs/pr/1"),
    (SimpleNamespace(pr_num=8), URL, "refs/pr/8"),
    (SimpleNamespace(pr_url=URL), None, "refs/pr/7"),
    (SimpleNamespace(), URL + "/", "refs/pr/7"),
    (real_commit(None), None, None),
    (SimpleNamespace(), "https://huggingface.co/Centauri-Bloom/Bloom-Text-0.4", None),
    (SimpleNamespace(), URL.replace("/7", "/invalid"), None),
])
def test_notebook_pr_ref(cell, commit, url, expected):
    assert helper_ns(cell)["_hf_pr_ref"](commit, url) == expected


def source(node):
    return ast.unparse(node)


@pytest.mark.parametrize("backup", [False, True])
def test_cell4_records_pr_revision(tmp_path, backup):
    ns = helper_ns(4)
    tree = ast.parse(cells()[3])
    body = next(
        n.orelse for n in ast.walk(tree)
        if isinstance(n, ast.If)
        and any(isinstance(x, ast.Assign) and source(x.targets[0]) == "receipt" for x in n.orelse)
    )
    end = next(
        i for i, x in enumerate(body)
        if isinstance(x, ast.Expr) and source(x.value) == "receipt_path.write_text(json.dumps(receipt, indent=2))"
    )
    start = next(
        i for i, x in enumerate(body)
        if isinstance(x, ast.Assign) and source(x.targets[0]) == "pr_url"
    )
    receipt_path = tmp_path / "upload-result.json"
    ns.update(
        recovered={},
        commit=real_commit(None if backup else URL),
        backup_pr={"pr_url": URL, "pr_rev": "refs/pr/7"} if backup else {},
        target_pr_rev="refs/pr/7" if backup else None,
        SESSION_NO=10, step_out=39724, st_out={"tokens_seen": 1},
        HF_REPO="Centauri-Bloom/Bloom-Text-0.4", PARENT_REVISION="",
        info=SimpleNamespace(sha="b" * 40), receipt_path=receipt_path, json=json,
    )
    exec(compile(ast.Module(body=body[start:end + 1], type_ignores=[]), "train.ipynb", "exec"), ns)
    receipt = json.loads(receipt_path.read_text())
    assert receipt["pr_url"] == URL
    assert receipt["pr_rev"] == "refs/pr/7"


def test_backup_worker_reuses_initial_pr(tmp_path, monkeypatch):
    work = tmp_path / "work"
    run = work / "run"
    ckpt = run / "checkpoints" / "step-1"
    ckpt.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "manifest.json", "recipe.json"):
        (work / name).write_text("{}")
    digest = hashlib.sha256(b"x").hexdigest()
    for name in ("model.safetensors", "optimizer.pt", "rng.pt"):
        (ckpt / name).write_bytes(b"x")
    (run / "checkpoints" / "latest.json").write_text("{}")

    steps = iter([1, 2])
    calls = []

    def latest(_):
        step = next(steps)
        (ckpt / "state.json").write_text(json.dumps({
            "step": step,
            "weights_sha256": digest, "optimizer_sha256": digest, "rng_sha256": digest,
        }))
        return ckpt

    class Stop:
        count = 0

        def wait(self, _):
            self.count += 1
            return self.count > 2

    class Api:
        def __init__(self, token):
            pass

        def get_repo_discussions(self, *args, **kw):
            return []

        def upload_folder(self, **kw):
            calls.append(kw)
            return real_commit() if kw.get("create_pr") else real_commit(None)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=Api))
    ticks = iter(range(0, 100000, 100))
    ns = helper_ns(3)
    ns.update(
        WORK=work, run=run, parent_step=0, session_no=10, HF_REPO="owner/model",
        backup_stop=Stop(), find_latest=latest, json=json, tempfile=tempfile,
        shutil=shutil, Path=Path, sha256_file=lambda _: digest,
        time=SimpleNamespace(monotonic=lambda: next(ticks)),
    )
    worker = next(
        n for n in ast.walk(ast.parse(cells()[2]))
        if isinstance(n, ast.FunctionDef) and n.name == "_hf_backup_worker"
    )
    exec(compile(ast.Module(body=[worker], type_ignores=[]), "train.ipynb", "exec"), ns)
    ns["_hf_backup_worker"]("unused", 1)
    meta = json.loads((work / "backup-pr.json").read_text())
    assert meta["pr_rev"] == "refs/pr/7"
    assert len(calls) == 2
    assert calls[1]["revision"] == "refs/pr/7"
    assert calls[1]["create_pr"] is False


@pytest.mark.parametrize("receipt,expected", [
    ({"pr_url": URL, "pr_rev": None}, "refs/pr/7"),
    ({"pr_url": URL}, "refs/pr/7"),
    ({"pr_url": URL, "pr_rev": "refs/pr/9"}, "refs/pr/9"),
    ({"pr_url": None, "pr_rev": None}, None),
    ({"pr_url": "https://huggingface.co/Centauri-Bloom/Bloom-Text-0.4", "pr_rev": None}, None),
    (None, None),
])
def test_headless_pr_revision(tmp_path, monkeypatch, capsys, receipt, expected):
    spec = importlib.util.spec_from_file_location("bloom_run_headless", ROOT / "notebooks" / "run_headless.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    notebook = tmp_path / "train.ipynb"
    notebook.write_text(json.dumps({"cells": [{
        "cell_type": "code",
        "source": f"WORK = {str(tmp_path)!r}\ndef get_session_config():\n    return {{'PUBLISH_AS_HF_PR': True}}\n",
    }]}))
    if receipt is not None:
        (tmp_path / "upload-result.json").write_text(json.dumps(receipt))
    result_file = tmp_path / "result.json"
    monkeypatch.setattr(module, "NOTEBOOK", notebook)
    monkeypatch.setenv("BLOOM_HEADLESS", "1")
    monkeypatch.setenv("BLOOM_RESULT_FILE", str(result_file))
    if expected:
        module.main()
    else:
        with pytest.raises(SystemExit, match="Publishing was requested but no Hugging Face PR was recorded"):
            module.main()
    assert json.loads(result_file.read_text())["pr_rev"] == expected
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("RESULT "))
    assert json.loads(line[len("RESULT "):])["pr_rev"] == expected
