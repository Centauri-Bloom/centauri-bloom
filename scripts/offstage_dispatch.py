#!/usr/bin/env python3
"""Queue the next Offstage session through GitHub's REST API (standard library only)."""
import json
import os
import re
import subprocess
import sys
import tempfile
import time


def call(method, url, token, payload=None):
    with tempfile.TemporaryDirectory() as tmp:
        body = os.path.join(tmp, "response")
        headers = os.path.join(tmp, "headers")
        with open(headers, "w") as f:
            f.write(
                f"Authorization: Bearer {token}\n"
                "Accept: application/vnd.github+json\n"
                "X-GitHub-Api-Version: 2022-11-28\n"
                "Content-Type: application/json\n"
            )
        cmd = [
            "curl", "--silent", "--show-error", "--connect-timeout", "15", "--max-time", "60",
            "-X", method, url, "-H", f"@{headers}",
            "--output", body, "--write-out", "%{http_code}",
        ]
        if payload is not None:
            request = os.path.join(tmp, "request")
            with open(request, "w") as f:
                json.dump(payload, f)
            cmd += ["--data-binary", f"@{request}"]
        p = subprocess.run(cmd, text=True, capture_output=True)
        text = ""
        if os.path.exists(body):
            with open(body, errors="replace") as f:
                text = f.read()
        try:
            code = int(p.stdout.strip())
        except ValueError:
            code = 0
        if p.stderr.strip():
            print(p.stderr.strip().replace(token, "***") if token else p.stderr.strip(), file=sys.stderr)
        return p.returncode, code, text.replace(token, "***") if token else text


def fail(message):
    print(f"::error::{message}", file=sys.stderr)
    return 1


def main():
    env = os.environ
    token = env.get("GH_TOKEN", "")
    if not token:
        return fail("GH_TOKEN is empty; cannot queue the next session.")
    with open(env["RESULT"]) as f:
        result = json.load(f)
    step, total = int(result["step"]), int(result["total_steps"])
    target = env.get("TARGET_STEP") or "0"
    remaining = int(env.get("CHAIN_REMAINING") or "0")
    if step >= total or (int(target) and step >= int(target)):
        print(f"Reached step {step}; not queueing another session.")
        return 0
    if remaining <= 0:
        print("Chain counter reached zero; not queueing another session.")
        return 0
    rev = result.get("pr_rev")
    if not isinstance(rev, str) or not re.fullmatch(r"refs/pr/[0-9]+", rev):
        return fail("Published result has no valid Hugging Face PR revision.")

    payload = {
        "ref": env["GITHUB_REF_NAME"],
        "inputs": {
            "parent_revision": rev,
            "train_hours": env.get("TRAIN_HOURS") or "10",
            "target_step": target,
            "chain_remaining": str(remaining - 1),
        },
    }
    api = (
        f"{env.get('GITHUB_API_URL') or 'https://api.github.com'}/repos/"
        f"{env['GITHUB_REPOSITORY']}/actions/workflows/train-offstage.yml"
    )
    current = int(env["GITHUB_RUN_ID"])

    def newer():
        rc, code, text = call("GET", api + "/runs?per_page=20", token)
        if rc or not 200 <= code < 300:
            return None
        try:
            runs = json.loads(text)["workflow_runs"]
            found = [int(r["id"]) for r in runs if int(r["id"]) > current]
        except (ValueError, KeyError, TypeError):
            return None
        return found[0] if found else 0

    ambiguous = False
    for attempt in range(1, 6):
        existing = newer()
        if existing:
            print(f"Training run {existing} already exists; not queueing a duplicate.")
            return 0
        if ambiguous and existing is None:
            print("Previous dispatch result is uncertain; waiting for GitHub run status.")
        else:
            rc, code, text = call("POST", api + "/dispatches", token, payload)
            if rc == 0 and 200 <= code < 300:
                print(f"Queued next session from {rev}; chain_remaining={remaining - 1} (HTTP {code}).")
                return 0
            print(f"Dispatch attempt {attempt} failed: curl exit {rc}, HTTP {code}. {text[:1000]}", file=sys.stderr)
            if rc or code == 0 or code == 408 or 500 <= code < 600 or 200 <= code < 300:
                ambiguous = True
            elif code != 429:
                if not ambiguous:
                    return fail(f"GitHub rejected the next training session (HTTP {code}).")
        if attempt < 5:
            time.sleep(attempt * 10)

    existing = newer()
    if existing:
        print(f"Training run {existing} exists; the next session is queued.")
        return 0
    return fail("Could not queue the next training session after 5 attempts. The Offstage watchdog will try to recover.")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        sys.exit(fail(f"Could not queue the next training session: {type(exc).__name__}: {exc}"))
