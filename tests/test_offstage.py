import json
import pytest

from bloom.offstage import OffstageError, Sandbox, verify


def test_create_requires_valid_key(monkeypatch):
    monkeypatch.delenv("OFFSTAGE_API_KEY", raising=False)
    with pytest.raises(OffstageError) as exc:
        Sandbox.create()
    assert exc.value.code == "missing-api-key"


def test_verify_lifecycle_mocked(monkeypatch, capsys):
    monkeypatch.setenv("OFFSTAGE_API_KEY", "sk_offstage_test_dummy")
    calls = []

    def fake_call(key, base, method, path, body=None, raw=None, query=None, headers=None, timeout=90):
        calls.append((method, path, body))
        if method == "POST" and path == "/v1/sandboxes":
            return json.dumps({"id": "sbx_test123", "state": "pending"}).encode()
        if method == "GET" and path == "/v1/sandboxes/sbx_test123":
            return json.dumps({"id": "sbx_test123", "state": "ready"}).encode()
        if method == "POST" and path == "/v1/sandboxes/sbx_test123/commands":
            if "sw_vers" in body["cmd"]:
                return json.dumps({"commandId": "cmd_1", "state": "done", "stdout": "27.2\n", "stderr": "", "exitCode": 0}).encode()
            return json.dumps({"commandId": "cmd_2", "state": "done", "stdout": "hello from a mac\n", "stderr": "", "exitCode": 0}).encode()
        if method == "DELETE" and path == "/v1/sandboxes/sbx_test123":
            return b"{}"
        raise AssertionError(f"unexpected call: {method} {path}")

    monkeypatch.setattr(Sandbox, "_call", staticmethod(fake_call))
    verify()
    out = capsys.readouterr().out
    assert "sandbox sbx_test123" in out
    assert "macOS 27.2 exit 0" in out
    assert "hello from a mac exit 0" in out
    assert "killed sbx_test123" in out
    assert calls[-1][0] == "DELETE"
