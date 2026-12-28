"""offstage.py: a standard-library client for the offstage cloud sandbox API."""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


class OffstageError(Exception):
    def __init__(self, status, code, message, fix=None, request_id=None):
        super().__init__(f"{status} {code}: {message}" + (f" (fix: {fix})" if fix else ""))
        self.status, self.code, self.fix, self.request_id = status, code, fix, request_id


class Sandbox:
    def __init__(self, info, key, base):
        self.id, self.info, self._key, self._base = info["id"], info, key, base

    @staticmethod
    def _call(key, base, method, path, body=None, raw=None, query=None, headers=None, timeout=90):
        url = base.rstrip("/") + path + ("?" + urllib.parse.urlencode(query) if query else "")
        h = {"authorization": "Bearer " + key, **(headers or {})}
        data = None
        if body is not None:
            data, h["content-type"] = json.dumps(body).encode(), "application/json"
        elif raw is not None:
            data, h["content-type"] = raw, "application/octet-stream"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data, h, method=method), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            try:
                err = json.loads(e.read()).get("error", {})
            except ValueError:
                err = {}
            raise OffstageError(
                e.code,
                err.get("code", f"http-{e.code}"),
                err.get("message", e.reason),
                err.get("fix"),
                err.get("requestId"),
            ) from None

    @classmethod
    def create(cls, timeout_ms=None, session="headless", api_key=None, base_url=None, idle_timeout_ms=None):
        key = api_key or os.environ.get("OFFSTAGE_API_KEY", "")
        if not key.startswith(("sk_offstage_", "oc_live_")):
            raise OffstageError(0, "missing-api-key", "OFFSTAGE_API_KEY must be set to a key starting with sk_offstage_")
        base = base_url or os.environ.get("OFFSTAGE_API_URL", "https://api.offstage.cloud")
        body = {"session": session}
        if timeout_ms is not None:
            body["timeoutMs"] = timeout_ms
        if idle_timeout_ms is not None:
            body["idleTimeoutMs"] = idle_timeout_ms
        info = cls._call(key, base, "POST", "/v1/sandboxes", body, headers={"idempotency-key": str(uuid.uuid4())})
        return cls(json.loads(info), key, base)

    def ready(self, timeout_s=900):
        """Wait for startup with reads only. Keep the wait inside try/finally with kill()."""
        deadline = time.monotonic() + timeout_s
        while self.info["state"] == "pending":
            left = deadline - time.monotonic()
            if left <= 0:
                break
            self.info = json.loads(
                self._call(
                    self._key,
                    self._base,
                    "GET",
                    f"/v1/sandboxes/{self.id}",
                    query={"wait": min(25, left)},
                    timeout=min(35, left),
                )
            )
        if time.monotonic() >= deadline:
            raise OffstageError(0, "wait-timeout", f"Stopped waiting for {self.id}. Check it or call kill().")
        if self.info["state"] == "closed":
            raise OffstageError(409, "sandbox-closed", f"{self.id} closed ({self.info['closeReason']})")
        if self.info["state"] != "ready":
            raise OffstageError(0, "bad-response", "Unknown sandbox state")
        return self.info

    def run(self, cmd, cwd=None, envs=None, timeout_ms=0):
        """Returns {commandId, stdout, stderr, exitCode, timedOut, truncated, durationMs}. Non-zero exit does not raise."""
        self.ready()
        body = {"cmd": cmd, "timeoutMs": timeout_ms, **({"cwd": cwd} if cwd else {}), **({"envs": envs} if envs else {})}
        path = f"/v1/sandboxes/{self.id}/commands"
        out = json.loads(self._call(self._key, self._base, "POST", path, body))
        while out.get("state") == "running":
            out = json.loads(self._call(self._key, self._base, "GET", f"{path}/{out['commandId']}", query={"wait": 50}))
        return out

    def write(self, path, data):
        """Up to 2 GiB. A large write answers once all of it is on the Mac, so it takes as long as the upload."""
        self.ready()
        raw = data.encode() if isinstance(data, str) else data
        return json.loads(
            self._call(self._key, self._base, "PUT", f"/v1/sandboxes/{self.id}/files", raw=raw, query={"path": path}, timeout=660)
        )

    def read(self, path, binary=False):
        """Up to 2 GiB, byte-exact. A large read takes as long as the Mac takes to send it."""
        self.ready()
        data = self._call(self._key, self._base, "GET", f"/v1/sandboxes/{self.id}/files", query={"path": path})
        return data if binary else data.decode()

    def kill(self):
        self._call(self._key, self._base, "DELETE", f"/v1/sandboxes/{self.id}")


def verify():
    sandbox = Sandbox.create(timeout_ms=10 * 60_000)
    try:
        print("sandbox", sandbox.id)
        sandbox.ready()
        version = sandbox.run("sw_vers -productVersion")
        print("macOS", version["stdout"].strip(), "exit", version["exitCode"])
        hello = sandbox.run('echo "hello from a mac"')
        print(hello["stdout"].strip(), "exit", hello["exitCode"])
    finally:
        sandbox.kill()
        print("killed", sandbox.id)


def account():
    """Print billing and capacity for the key's team (no secrets)."""
    key = os.environ.get("OFFSTAGE_API_KEY", "")
    base = os.environ.get("OFFSTAGE_API_URL", "https://api.offstage.cloud")
    for path in ("/v1/billing", "/v1/capacity"):
        try:
            print(path, json.dumps(json.loads(Sandbox._call(key, base, "GET", path)), indent=1))
        except OffstageError as exc:
            print(path, "error:", exc)


if __name__ == "__main__":
    import sys
    {"account": account, "verify": verify}[sys.argv[1] if len(sys.argv) > 1 else "verify"]()
