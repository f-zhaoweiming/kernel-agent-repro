"""One independent comparison for promising, inconclusive P800 timings.

A nomination is not a promotion. The confirmation gate uses the original
(per-process, two-sided quartile separation) timing rule. It never uses the
final holdout as a source of new winners.
"""

import math
from statistics import geometric_mean


def deployable(row):
    return not row.get("probe_only") and "error" not in row and "effect" in row


def _paired(effect):
    pairs = effect.get("per_process", ())
    if len(pairs) != 2 or len({p["process"] for p in pairs}) != 2:
        raise ValueError("two distinct measurement processes required")
    noise = effect["noise"]
    if not math.isfinite(noise) or noise < 0:
        raise ValueError("invalid timing floor")
    for p in pairs:
        if not all(
            math.isfinite(p[k]) and p[k] > 0 for k in ("old", "new", "q", "ratio")
        ):
            raise ValueError("invalid timing")
        if not math.isclose(p["ratio"], p["old"] / p["new"], rel_tol=1e-10):
            raise ValueError("inconsistent paired ratio")
        if not (0 <= p["won"] <= p["blocks"] and p["blocks"] > 0):
            raise ValueError("invalid block counts")
    if not math.isclose(
        effect["speedup"], geometric_mean(p["ratio"] for p in pairs), rel_tol=1e-10
    ):
        raise ValueError("inconsistent aggregate")
    if bool(effect["stable"]) != all(
        p["ratio"] > 1 + noise and p["q"] > 1 for p in pairs
    ):
        raise ValueError("inconsistent stability")
    return pairs


def borderline(row):
    """Only consider candidates with a reproducible direction of improvement."""
    if not deployable(row) or row.get("confirmation") or row["effect"].get("stable"):
        return False
    effect = row["effect"]
    return effect["speedup"] > 1 + effect["noise"] and all(
        p["ratio"] > 1 and p["won"] * 2 > p["blocks"] for p in _paired(effect)
    )


def nominate(trials):
    """At most one fresh candidate per contract, never repeated until success."""
    eligible = [tag for tag, t in trials.items() if borderline(t)]
    return min(
        eligible, key=lambda tag: (-trials[tag]["effect"]["speedup"], tag), default=None
    )


def confirm(row, measured, *, parent, candidate, enabled):
    """Attach an independent decision without overwriting the original measurements."""
    if (
        not borderline(row)
        or not candidate
        or candidate != row["identity"]
        or candidate == parent
    ):
        raise ValueError("wrong or ineligible challenger")
    if row.get("screen_parent", parent) != parent:
        raise ValueError("parent changed after screening")
    original = row["effect"]
    newer = _paired(measured)
    if original["noise"] != measured["noise"]:
        raise ValueError("timing threshold changed")
    if {p["process"] for p in original["per_process"]}.intersection(
        p["process"] for p in newer
    ):
        raise ValueError("confirmation requires fresh processes")
    receipt = dict(parent=parent, candidate=candidate, enabled=enabled, effect=measured)
    return dict(row, confirmation=receipt)


def qualifying_effect(row):
    if not deployable(row):
        return None
    if row["effect"].get("stable"):
        return row["effect"]
    c = row.get("confirmation")
    if not c or not c["enabled"]:
        return None
    # Reconcile the stored receipt on resume as well as on the first decision.
    confirm(
        {k: v for k, v in row.items() if k != "confirmation"},
        c["effect"],
        parent=c["parent"],
        candidate=c["candidate"],
        enabled=True,
    )
    return c["effect"] if c["effect"]["stable"] else None


def winner(trials):
    scores = {
        tag: e["speedup"] for tag, t in trials.items() if (e := qualifying_effect(t))
    }
    return max(scores, key=scores.get, default=None)
