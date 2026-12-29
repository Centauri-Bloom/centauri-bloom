import ast
import hashlib
import http.client
import io
import json
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

ROOT = Path(__file__).resolve().parents[1]
URL = "https://huggingface.co/Centauri-Bloom/Bloom-Text-0.4/resolve/main/optimizer.pt"
HELPERS = {
    "sha256_file", "http_download", "_fetch_training_code", "_is_transient_network_error",
    "_retry_delay", "_network_retry", "_hf_upload_with_retry", "_hf_pr_ref",
}


def tree(cell):
    nb = json.loads((ROOT / "notebooks" / "train.ipynb").read_text())
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    src = cells[cell - 1]["source"]
    return ast.parse("".join(src) if isinstance(src, list) else src)


def run_nodes(nodes, ns):
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "train.ipynb", "exec"), ns)


@pytest.fixture
def sleeps(monkeypatch):
    delays = []
    monkeypatch.setattr(time, "sleep", delays.append)
    return delays


def load(cell=2, **extra):
    import os
    ns = dict(os=os, sys=sys, Path=Path, time=time, hashlib=hashlib, urllib=urllib,
              subprocess=subprocess, json=json, tempfile=tempfile, shutil=shutil)
    nodes = [n for n in tree(cell).body if isinstance(n, ast.FunctionDef) and n.name in HELPERS]
    assert "_network_retry" in {n.name for n in nodes}
    run_nodes(nodes, ns)
    ns.update(extra)
    return ns


class Response(io.BytesIO):
    def __init__(self, data, *, length=None, fail_after_first=None):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data) if length is None else length)}
        self.fail_after_first = fail_after_first
        self.reads = 0

    def read(self, size=-1):
        self.reads += 1
        if self.fail_after_first is not None:
            if self.reads == 1:
                return super().read(2)
            raise self.fail_after_first
        return super().read(size)


def http_error(code, headers=None):
    return urllib.error.HTTPError(URL, code, "error", headers or {}, io.BytesIO(b""))


def hub_error(code):
    req = httpx2.Request("POST", "https://huggingface.co/api/models/owner/model")
    return HfHubHTTPError("hub error", response=httpx2.Response(code, request=req))


def mock_open(monkeypatch, outcomes):
    calls = []

    def fake(req, timeout=None):
        calls.append(req.full_url)
        item = outcomes[min(len(calls) - 1, len(outcomes) - 1)]
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return calls


def test_download_retries_twice_then_succeeds(tmp_path, monkeypatch, sleeps, capsys):
    reset = urllib.error.URLError(ConnectionResetError(54, "Connection reset by peer"))
    calls = mock_open(monkeypatch, [reset, reset, Response(b"complete")])
    dst = tmp_path / "optimizer.pt"
    ns = load()
    assert ns["http_download"](URL, dst, hashlib.sha256(b"complete").hexdigest()) == dst
    assert dst.read_bytes() == b"complete"
    assert len(calls) == 3
    assert len(sleeps) == 2
    assert 3 * .75 <= sleeps[0] <= 3 * 1.25
    assert 6 * .75 <= sleeps[1] <= 6 * 1.25
    assert not (tmp_path / "optimizer.pt.part").exists()
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[retry]")]
    assert len(lines) == 2


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_download_does_not_retry_permanent_http_errors(tmp_path, monkeypatch, sleeps, code):
    calls = mock_open(monkeypatch, [http_error(code)])
    with pytest.raises(urllib.error.HTTPError) as caught:
        load()["http_download"](URL, tmp_path / "file")
    assert caught.value.code == code
    assert len(calls) == 1
    assert sleeps == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("error", [
    ConnectionResetError(54, "reset"),
    TimeoutError("timed out"),
    socket.timeout("timed out"),
    ssl.SSLError("handshake failed"),
    http.client.IncompleteRead(b"ab"),
    http.client.RemoteDisconnected("closed"),
    http_error(429),
    http_error(500),
    http_error(503),
    http_error(599),
])
def test_download_restarts_whole_file_after_transient_error(tmp_path, monkeypatch, sleeps, error):
    dst = tmp_path / "file"
    dst.write_bytes(b"old")
    calls = mock_open(monkeypatch, [
        Response(b"partial-data", fail_after_first=error),
        Response(b"new complete content"),
    ])
    ns = load()
    ns["http_download"](URL, dst, hashlib.sha256(b"new complete content").hexdigest())
    assert len(calls) == 2
    assert dst.read_bytes() == b"new complete content"
    assert not (tmp_path / "file.part").exists()


def test_download_retries_truncated_response(tmp_path, monkeypatch, sleeps):
    calls = mock_open(monkeypatch, [Response(b"ab", length=8), Response(b"abcdefgh")])
    dst = tmp_path / "state.json"
    load()["http_download"](URL, dst)
    assert dst.read_bytes() == b"abcdefgh"
    assert len(calls) == 2


def test_download_gives_up_after_bounded_attempts(tmp_path, monkeypatch, sleeps):
    calls = mock_open(monkeypatch, [ConnectionResetError("reset")])
    with pytest.raises(ConnectionResetError):
        load()["http_download"](URL, tmp_path / "file")
    assert len(calls) == 8
    assert len(sleeps) == 7
    assert 120 <= sum(sleeps) <= 300
    assert list(tmp_path.iterdir()) == []


def test_hash_mismatch_is_not_retried(tmp_path, monkeypatch, sleeps):
    calls = mock_open(monkeypatch, [Response(b"bad")])
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        load()["http_download"](URL, tmp_path / "file", "0" * 64)
    assert len(calls) == 1
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("cell", [2, 3, 4])
def test_hub_error_classification(cell, sleeps, capsys):
    ns = load(cell)
    classify = ns["_is_transient_network_error"]
    for code in (401, 403, 404, 412):
        assert not classify(hub_error(code))
    for code in (429, 500, 502, 503, 504):
        assert classify(hub_error(code))
    assert classify(httpx2.ConnectError("reset"))
    assert classify(httpx2.ReadTimeout("timeout"))
    assert classify(httpx2.RemoteProtocolError("disconnected"))
    try:
        raise LocalEntryNotFoundError("offline") from httpx2.ConnectError("reset")
    except LocalEntryNotFoundError as wrapped:
        assert classify(wrapped)
    assert not classify(LocalEntryNotFoundError("missing local file"))
    assert not classify(OSError(28, "No space left on device"))
    assert not classify(ValueError("bad input"))
    assert not classify(urllib.error.URLError(ssl.SSLCertVerificationError("bad certificate")))

    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise httpx2.ConnectError("failed https://cdn.example/file?X-Amz-Signature=secret")
        return "ok"

    assert ns["_network_retry"]("hub call", flaky) == "ok"
    output = capsys.readouterr().out
    assert "X-Amz-Signature" not in output
    assert len(output.splitlines()) == 2


def test_retry_after_is_respected(sleeps):
    ns = load()
    assert ns["_retry_delay"](http_error(429, {"Retry-After": "30"}), 1) == 30
    assert ns["_retry_delay"](http_error(429, {"Retry-After": "9999"}), 1) == 120


class FakeHub:
    def __init__(self, failures=(), *, create_before_failure=False):
        self.failures = list(failures)
        self.create_before_failure = create_before_failure
        self.calls = []
        # An older PR with the same title must not be reused.
        self.prs = [self.pr(1)]

    @staticmethod
    def pr(num):
        return SimpleNamespace(
            num=num, title="Publish checkpoint", status="open", is_pull_request=True,
            url=f"https://huggingface.co/owner/model/discussions/{num}",
        )

    def get_repo_discussions(self, *args, **kw):
        return iter(list(self.prs))

    def create(self, title="Publish checkpoint"):
        d = self.pr(len(self.prs) + 1)
        d.title = title
        self.prs.append(d)
        return d

    def upload_folder(self, **kw):
        self.calls.append(dict(kw))
        created = None
        if self.failures:
            failure = self.failures.pop(0)
            if self.create_before_failure and kw.get("create_pr"):
                self.create(kw["commit_message"])
            if failure is not None:
                raise failure
        if kw.get("create_pr"):
            created = self.create(kw["commit_message"])
        return SimpleNamespace(
            commit_url="https://huggingface.co/owner/model/commit/" + "a" * 40,
            oid="a" * 40,
            pr_url=created.url if created else None,
        )


ARGS = dict(repo_id="owner/model", repo_type="model", folder_path="unused",
            path_in_repo="", commit_message="Publish checkpoint")


@pytest.mark.parametrize("cell", [3, 4])
@pytest.mark.parametrize("created", [False, True])
def test_upload_retry_creates_only_one_pr(cell, created, sleeps):
    api = FakeHub([httpx2.ReadTimeout("lost response"), None], create_before_failure=created)
    recovered = []
    result = load(cell)["_hf_upload_with_retry"](
        api, "upload", ARGS, on_recover=lambda rev, url: recovered.append(rev))
    assert len(api.prs) == 2
    assert result.pr_url == "https://huggingface.co/owner/model/discussions/2"
    assert len(api.calls) == 2
    if created:
        assert api.calls[1]["revision"] == "refs/pr/2"
        assert api.calls[1]["create_pr"] is False
        assert recovered == ["refs/pr/2"]
    else:
        assert api.calls[1]["create_pr"] is True
        assert recovered == []


def test_existing_pr_upload_retries_same_revision(sleeps):
    api = FakeHub([hub_error(503), ConnectionResetError("reset")])
    load(4)["_hf_upload_with_retry"](api, "upload", ARGS, revision="refs/pr/1")
    assert len(api.calls) == 3
    assert all(c["revision"] == "refs/pr/1" and not c["create_pr"] for c in api.calls)


@pytest.mark.parametrize("code", [401, 403, 404])
def test_upload_does_not_retry_auth_or_missing_errors(code, sleeps):
    api = FakeHub([hub_error(code)])
    with pytest.raises(HfHubHTTPError):
        load(4)["_hf_upload_with_retry"](api, "upload", ARGS)
    assert len(api.calls) == 1
    assert sleeps == []


def test_backup_stops_retrying_when_training_ends(sleeps):
    import threading
    stop = threading.Event()
    api = FakeHub([ConnectionResetError("reset")])
    stop.set()
    with pytest.raises(ConnectionResetError):
        load(3)["_hf_upload_with_retry"](api, "backup", ARGS, revision="refs/pr/1", stop_event=stop)
    # Stop only interrupts waiting; the initial attempt still happens.
    assert len(api.calls) == 1


def checkpoint_workspace(tmp_path):
    work = tmp_path / "work"
    run = work / "run"
    ckpt = run / "checkpoints" / "step-1"
    ckpt.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "manifest.json", "recipe.json"):
        (work / name).write_text("{}")
    digest = hashlib.sha256(b"x").hexdigest()
    for name in ("model.safetensors", "optimizer.pt", "rng.pt"):
        (ckpt / name).write_bytes(b"x")
    (ckpt / "state.json").write_text(json.dumps({
        "step": 1, "weights_sha256": digest, "optimizer_sha256": digest, "rng_sha256": digest,
    }))
    (run / "checkpoints" / "latest.json").write_text("{}")
    return work, run, ckpt, digest


def test_periodic_backup_worker_retries_upload(tmp_path, monkeypatch, sleeps):
    work, run, ckpt, digest = checkpoint_workspace(tmp_path)
    api = FakeHub([ConnectionResetError("reset")], create_before_failure=True)

    class Stop:
        entered = False

        def wait(self, delay):
            if not self.entered:
                self.entered = True
                return False
            # Extraction of the loop and retry waits: finish once the upload has succeeded.
            if len(api.calls) >= 2:
                return True
            sleeps.append(delay)
            return False

        def is_set(self):
            return False

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=lambda token: api))
    ticks = iter(range(0, 100000, 100))
    ns = load(3, WORK=work, run=run, parent_step=0, session_no=10, HF_REPO="owner/model",
              backup_stop=Stop(), find_latest=lambda _: ckpt,
              sha256_file=lambda _: digest, time=SimpleNamespace(monotonic=lambda: next(ticks)))
    worker = next(n for n in ast.walk(tree(3))
                  if isinstance(n, ast.FunctionDef) and n.name == "_hf_backup_worker")
    run_nodes([worker], ns)
    ns["_hf_backup_worker"]("unused", 1)
    assert len(api.calls) == 2
    assert api.calls[1]["revision"] == "refs/pr/2"
    assert json.loads((work / "backup-pr.json").read_text())["pr_rev"] == "refs/pr/2"


@pytest.mark.parametrize("existing", [False, True])
def test_final_publish_block_retries_and_records_pr(tmp_path, sleeps, existing):
    api = FakeHub([hub_error(502)])
    if existing:
        (tmp_path / "backup-pr.json").write_text(json.dumps({
            "pr_rev": "refs/pr/1", "pr_url": api.prs[0].url,
        }))
    blocks = []
    for n in ast.walk(tree(4)):
        for _, value in ast.iter_fields(n):
            if isinstance(value, list) and any(
                isinstance(x, ast.Assign) and ast.unparse(x.targets[0]) == "backup_pr_path" for x in value
            ):
                blocks.append(value)
    block = blocks[0]
    start = next(i for i, x in enumerate(block)
                 if isinstance(x, ast.Assign) and ast.unparse(x.targets[0]) == "backup_pr_path")
    end = next(i for i, x in enumerate(block)
               if isinstance(x, ast.Assign) and ast.unparse(x.targets[0]) == "pr_url")
    ns = load(4, api=api, WORK=tmp_path, HF_REPO="owner/model", stage=tmp_path,
              SESSION_NO=10, step_out=1, st_out={"tokens_seen": 1}, PARENT_REVISION="")
    run_nodes(block[start:end + 1], ns)
    assert len(api.calls) == 2
    assert ns["pr_url"] == f"https://huggingface.co/owner/model/discussions/{1 if existing else 2}"
    if existing:
        assert all(c["revision"] == "refs/pr/1" for c in api.calls)


def test_git_fetch_retries_network_failure_but_not_auth_failure(tmp_path, monkeypatch, sleeps):
    ns = load()
    results = [
        subprocess.CompletedProcess([], 128, stderr="fatal: Recv failure: Connection reset by peer"),
        subprocess.CompletedProcess([], 0, stderr=""),
        subprocess.CompletedProcess([], 128, stderr="fatal: Authentication failed"),
    ]
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return results.pop(0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    ns["_fetch_training_code"](tmp_path, "https://github.com/example/repo.git", "a" * 40)
    assert len(calls) == 2
    with pytest.raises(subprocess.CalledProcessError):
        ns["_fetch_training_code"](tmp_path, "https://github.com/example/repo.git", "a" * 40)
    assert len(calls) == 3
