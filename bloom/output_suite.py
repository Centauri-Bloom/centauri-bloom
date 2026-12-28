"""Small deterministic pilot for comparing generated answers on identical prompts."""
import hashlib
import json
from pathlib import Path
import re

SUITE = Path(__file__).resolve().parent.parent / "datasets" / "output-pilot-v1.json"


def score_answer(text, rule):
    text = text.strip()
    kind = rule["type"]
    if kind == "exact":
        return text.casefold() in [s.casefold() for s in rule["answers"]]
    if kind == "json":
        try:
            return json.loads(text) == rule["value"]
        except (ValueError, TypeError):
            return False
    if kind == "patterns":
        return (all(re.search(p, text, re.I) for p in rule["required"])
                and not any(re.search(p, text, re.I) for p in rule.get("forbidden", [])))
    raise ValueError(f"Unknown scoring rule {kind}")


def load_suite(path=SUITE):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if data["version"] != "output-pilot-v1" or not data["items"]:
        raise ValueError("Invalid output suite")
    ids = [item["id"] for item in data["items"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate test IDs")
    return data["items"], hashlib.sha256(raw).hexdigest()


def evaluate_outputs(model, tokenizer, context, items, generate):
    rows = []
    for item in items:
        prompt = "User: " + item["prompt"] + "\nAssistant:"
        ids = tokenizer.encode(prompt).ids
        out = generate(model, ids, context, 48, temperature=0.0)
        text = tokenizer.decode(out)
        rows.append({"id": item["id"], "category": item["category"], "output": text,
                     "passed": bool(score_answer(text, item["rule"]))})
    categories = {}
    for row in rows:
        group = categories.setdefault(row["category"], {"passed": 0, "total": 0})
        group["total"] += 1
        group["passed"] += int(row["passed"])
    return {"categories": categories, "rows": rows}


def regressions(parent, candidate):
    p, c = parent["categories"], candidate["categories"]
    if not p or set(p) != set(c):
        raise ValueError("Incomparable output categories")
    result = []
    for name in p:
        if p[name]["total"] != c[name]["total"] or p[name]["total"] < 1:
            raise ValueError("Incomparable output counts")
        if c[name]["passed"] < p[name]["passed"]:
            result.append(name)
    return result


def select_items(items, limit):
    if limit < 0:
        raise ValueError("Output item limit must be nonnegative")
    groups = {}
    for item in items:
        groups.setdefault(item["category"], []).append(item)
    return [group[i] for i in range(max(map(len, groups.values()), default=0))
            for group in groups.values() if i < len(group)][:limit]
