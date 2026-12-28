"""Deterministic, dependency-free candidate review policy."""
import math


def assess(parent, candidate, *, max_relative_regression=0.02):
    """Compare identical source sets. A passing result remains a recommendation."""
    if not math.isfinite(max_relative_regression) or max_relative_regression < 0:
        raise ValueError("Invalid regression threshold")
    if not parent or set(parent) != set(candidate) or "_all" not in parent or len(parent) < 2:
        raise ValueError("Expected matching aggregate and per-source evaluations")
    rows, regressions = {}, []
    for name in sorted(parent):
        p, c = parent[name]["loss"], candidate[name]["loss"]
        if (not math.isfinite(p) or not math.isfinite(c) or p <= 0 or c < 0
                or parent[name]["tokens"] <= 0 or parent[name]["tokens"] != candidate[name]["tokens"]):
            raise ValueError(f"Invalid or incomparable metrics for {name}")
        delta = (c - p) / p
        rows[name] = {"parent_loss": p, "candidate_loss": c, "relative_change": delta,
                      "tokens": parent[name]["tokens"]}
        if delta > max_relative_regression:
            regressions.append(name)
    improved = rows["_all"]["relative_change"] < 0
    return {"recommendation": "eligible_for_review" if improved and not regressions else "needs_review",
            "aggregate_improved": improved, "regressions": regressions, "sources": rows,
            "relative_regression_limit": max_relative_regression}
