"""Run notebooks/train.ipynb top to bottom without Jupyter (CI, Offstage Macs, servers).

Configure it with BLOOM_<SETTING> environment variables, which override Cell 1
(for example BLOOM_TRAIN_HOURS=10 or BLOOM_PARENT_REVISION=refs/pr/4). Output
streams live. Exits non-zero if any cell fails, or if publishing was requested
and no Hugging Face PR receipt was written.

    BLOOM_AUTHORIZE_RUN=1 python notebooks/run_headless.py
"""
import json
import os
import re
import sys
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parent / "train.ipynb"


def main():
    os.environ["BLOOM_HEADLESS"] = "1"
    cells = [c for c in json.loads(NOTEBOOK.read_text())["cells"] if c["cell_type"] == "code"]
    ns = {"__name__": "__main__"}
    for i, cell in enumerate(cells, 1):
        src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        print(f"\n===== train.ipynb code cell {i}/{len(cells)} =====", flush=True)
        exec(compile(src, f"train.ipynb:cell{i}", "exec"), ns)

    receipt_path = Path(ns["WORK"]) / "upload-result.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.is_file() else None
    result = {
        "session": ns.get("SESSION_NO"),
        "step": ns.get("step_out"),
        "total_steps": int(ns["st_out"]["settings"]["total_steps"]) if "st_out" in ns else None,
        "work": str(ns["WORK"]),
        "pr_url": (receipt or {}).get("pr_url"),
        "pr_rev": (receipt or {}).get("pr_rev"),
    }
    if not result["pr_rev"] and result["pr_url"]:
        match = re.search(r"/discussions/([0-9]+)(?=$|[/?#])", str(result["pr_url"]))
        if match:
            result["pr_rev"] = f"refs/pr/{match.group(1)}"
    print("RESULT", json.dumps(result), flush=True)
    if os.environ.get("BLOOM_RESULT_FILE"):
        Path(os.environ["BLOOM_RESULT_FILE"]).write_text(json.dumps(result, indent=2))
    if ns["get_session_config"]()["PUBLISH_AS_HF_PR"] and not result["pr_rev"]:
        sys.exit("Publishing was requested but no Hugging Face PR was recorded; see PUBLISH_* lines above.")


if __name__ == "__main__":
    main()
