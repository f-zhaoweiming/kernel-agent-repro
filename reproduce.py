"""Recompute the paper from the released measurements. Requires Python >= 3.10."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean as gm
from statistics import mean, median, quantiles

from agent import confirmation as gate
from agent import math_graph, periodic
from agent.rebuild import rebuild, specialize

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARMS = ("off", "on")


def verify():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        checksum, rel = line.split("  ", 1)
        if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Checksum failed for {rel}")


def read(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def obj(name):
    return json.loads((DATA / (name + ".json")).read_bytes())


def packed(name):
    with gzip.open(DATA / (name + ".json.gz"), "rt") as f:
        return json.load(f)


def save_table(dest, rows):
    with dest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def classify(a, b):
    if min(a, b) > 1.05:
        return "win"
    if max(a, b) < 0.95:
        return "loss"
    return "mixed"


def pair(spec, study, ps, ref, agent, combine):
    assert len(ps) == len(set(ps)) == len(ref) == len(agent) == 2
    assert all(math.isfinite(t) and t > 0 for t in ref + agent)
    a, b = [r / t for r, t in zip(ref, agent)]
    return dict(
        study=study,
        spec=spec,
        ref1=ref[0],
        ref2=ref[1],
        agent1=agent[0],
        agent2=agent[1],
        speed1=a,
        speed2=b,
        ref_us=combine(ref),
        agent_us=combine(agent),
        speedup=combine(ref) / combine(agent),
        verdict=classify(a, b),
    )


def summarize(records):
    a = list(records)
    v = [x["speedup"] for x in a]
    c = Counter(x["verdict"] for x in a)
    trim = len(v) // 20
    middle = sorted(v)[trim : len(v) - trim]
    return dict(
        trimmed=gm(middle),
        trim_per_side=trim,
        above_one=sum(x > 1 for x in v),
        n=len(v),
        gm=gm(v),
        median=median(v),
        wins=c["win"],
        losses=c["loss"],
        mixed=c["mixed"],
        proc1=gm(x["speed1"] for x in a),
        proc2=gm(x["speed2"] for x in a),
        sum_ratio=sum(x["ref_us"] for x in a) / sum(x["agent_us"] for x in a),
    )


def catalog():
    registry = read("cuda_scope")
    assert len({x["spec"] for x in registry}) == len(registry)
    passed = [v for v in registry if v["status"] == "passed"]
    native = {v["spec"]: v for v in passed if v["reference"] == "aten_cuda"}
    samples = packed("cuda_blocks")
    assert set(native) == set(samples)
    cuda = {}
    for s, procs in samples.items():
        assert all(
            len(p[k]) == 11 and p["calls"] > 0 and min(p[k]) > 0
            for p in procs
            for k in ("reference", "agent")
        )
        cuda[s] = pair(
            s,
            "cuda",
            [p["process"] for p in procs],
            *[[median(p[k]) for p in procs] for k in ("reference", "agent")],
            mean,
        )
    pscope = read("p800_scope")
    timed = {v["spec"] for v in pscope if v["timed"] == "1"}
    extra = {v["spec"]: v["extra_reference"] for v in pscope if v["extra_reference"]}
    assert len({v["spec"] for v in pscope}) == len(pscope)
    p800 = {}
    initial = {}
    evolution = {}
    procs = defaultdict(list)
    for r in read("p800_pairs"):
        procs[r["spec"]].append(r)
    assert set(procs) == set(extra) <= timed
    for s, runs in procs.items():
        times = []
        for key in ("reference", "agent", "before"):
            for r in runs:
                lo, mid, hi = [
                    float(r[f"{key}_{x}_us"]) for x in ("p25", "median", "p75")
                ]
                assert 0 < lo <= mid <= hi
            times.append([float(r[key + "_median_us"]) for r in runs])
        ps = [v["process"] for v in runs]
        official, selected, before = times
        p800[s] = pair(s, "p800", ps, official, selected, gm)
        initial[s] = pair(s, "initial", ps, official, before, gm)
        evolution[s] = pair(s, "evolution", ps, before, selected, gm)
    rows = (
        list(cuda.values())
        + list(p800.values())
        + list(initial.values())
        + list(evolution.values())
    )
    groups = dict(
        cuda=list(cuda.values()),
        slow=[v for s, v in cuda.items() if native[s]["prior_slow"] == "1"],
        p800=list(p800.values()),
        initial=list(initial.values()),
        evolution=list(evolution.values()),
        strict=[v for s, v in p800.items() if extra[s] == "pass"],
    )
    coverage = dict(
        cuda=len(registry),
        cuda_valid=len(passed),
        cuda_cpp=sum(t["entry"] == "cpp" for t in native.values()),
        prior=sum(t["prior_slow"] == "1" for t in passed),
        p800=len(pscope),
        p800_timed=len(timed),
    )
    ab = read("retrieval")
    assert len(ab) == len({x["spec"] for x in ab}) and all(
        x["spec"] in cuda for x in ab
    )
    for arm, ref, impl in [
        ("on", "torch", "on"),
        ("off", "torch", "off"),
        ("paired", "off", "on"),
        ("control", "parent", "control"),
        ("on_parent", "parent", "on"),
        ("off_parent", "parent", "off"),
    ]:
        name = "retrieval_" + arm
        groups[name] = [
            pair(
                v["spec"],
                name,
                [v["process1"], v["process2"]],
                *[[float(v[f"{k}_us{p}"]) for p in (1, 2)] for k in (ref, impl)],
                mean,
            )
            for v in ab
        ]
        rows += groups[name]
    coverage.update(
        {arm + "_attempts": sum(int(x[arm + "_attempts"]) for x in ab) for arm in ARMS}
    )
    for row in rows:
        row["prior_slow"] = int(
            row["study"] == "cuda" and native[row["spec"]]["prior_slow"] == "1"
        )
        row["extra_reference"] = (
            extra.get(row["spec"], "")
            if row["study"] in ("p800", "initial", "evolution")
            else ""
        )
    result = {k: summarize(v) for k, v in groups.items()}
    flow = Counter((initial[s]["verdict"], p800[s]["verdict"]) for s in p800)
    transitions = {
        a: {b: flow[a, b] for b in ("win", "mixed", "loss")}
        for a in ("win", "mixed", "loss")
    }
    unchanged = sum(
        all(r["ref" + k] == r["agent" + k] for k in ("1", "2"))
        for r in evolution.values()
    )
    return (
        dict(
            coverage=coverage,
            groups=result,
            transitions=transitions,
            identical_pairs=unchanged,
        ),
        rows,
    )


def compare(runs, spec, base, trial, noise):
    """Match by block index before counting wins. Quartiles are inclusive."""
    ps = []
    for run in runs:
        roles = run["data"][spec]
        old, new = [
            [median(x) for x in roles[name]["samples"]] for name in (base, trial)
        ]
        q1 = quantiles(old, method="inclusive")[0]
        q3 = quantiles(new, method="inclusive")[2]
        ps.append(
            dict(
                process=run["process"],
                old=median(old),
                new=median(new),
                ratio=median(old) / median(new),
                q=q1 / q3,
                q25=q1,
                q75=q3,
                gap=q1 - q3,
                won=sum(a > b for a, b in zip(old, new, strict=True)),
                blocks=len(old),
            )
        )
    return dict(
        per_process=ps,
        noise=noise,
        speedup=gm(p["ratio"] for p in ps),
        stable=all(p["ratio"] > 1 + noise and p["q"] > 1 for p in ps),
    )


def validate_runs(runs, n, sizes):
    assert len(runs) == 2
    for r in runs:
        for roles in r["data"].values():
            m = len(roles)
            count = len(next(iter(roles.values()))["samples"])
            assert count in sizes
            for v in roles.values():
                assert len(v["samples"]) == len(v["position"]) == count
                assert all(
                    len(x) == n and min(x) > 0 and all(map(math.isfinite, x))
                    for x in v["samples"]
                )
            for i in range(count):
                assert sorted(v["position"][i] for v in roles.values()) == list(
                    range(m)
                )


def budgets(config):
    calls = read("calls")
    stats = {}
    terms = (
        "inputTokens",
        "outputTokens",
        "cachedInputTokens",
        "reasoningOutputTokens",
    )
    for arm in ARMS:
        rs = [v for v in calls if v["arm"] == arm]
        assert sorted(int(r["iteration"]) for r in rs) == config["rounds"]
        assert len(rs) == config["limits"]["calls_per_arm"]
        assert all(r[k] == config[k] for r in rs for k in ("model", "effort", "speed"))
        b = {k: sum(int(r[k]) for r in rs) for k in terms}
        b.update(
            total=b["inputTokens"] + b["outputTokens"],
            slots=0,
            compiled=0,
            correct=0,
            graphs=0,
            cross=0,
            promotions=0,
            reviews=0,
        )
        stats[arm] = b
    assert (
        len(
            {
                v["request"]
                for v in calls
                if int(v["iteration"]) == min(config["rounds"])
            }
        )
        == 1
    )
    return stats


def check_graphs(config, samples, stats, emit=None):
    proposals = obj("proposals")
    contracts = obj("kernel_index")
    bounds = {(r["arm"], int(r["iteration"])): r for r in read("hypotheses")}
    counts = []
    counters = {(r["arm"], int(r["iteration"]), r["id"]): r for r in read("counters")}
    for s, task in config["tasks"].items():
        math_graph.verify(task, config["logical"][s])
    for g in obj("schedules"):
        arm, n, s = g["arm"], g["iteration"], g["id"]
        ctr = counters.pop((arm, n, s))
        proposal = proposals[f"{arm}/{n}"]
        assert all(
            all(b[k] == v for k, v in row.items() if k != "implements")
            and b.get("implements", []) == row["implements"]
            for b, row in zip(proposal["graph"]["blocks"], g["blocks"], strict=True)
        )
        body = specialize(
            rebuild(proposal, config["logical"][s], g), contracts[s + "-before"]
        )
        assert hashlib.sha256(body.encode()).hexdigest() == g["body_sha"]
        if emit is not None:
            emit.mkdir(exist_ok=True, parents=True)
            (emit / f"{s}-{arm}-{n}.inc").write_text(body, encoding="utf-8")
        pt = g["point"]
        names = g["schedule"]["blocks"]
        record = periodic.issue_profile(names, pt)
        assert {k: pt[k] // pt[periodic.II] for k in names} == g["offsets"]
        assert record["cross_iteration"] == (ctr["cross_iteration"] == "True")
        stats[arm]["graphs"] += 1
        stats[arm]["cross"] += int(record["cross_iteration"])
        eff = compare(
            samples[str(n)]["screen"],
            s,
            arm + "_parent",
            arm + "_" + g["trial"],
            config["noise"][s],
        )
        bound = float(bounds[(arm, n)][s])
        assert f"{bound:.1f} µs" in bounds[(arm, n)]["hypothesis"]
        observed = gm(p["new"] for p in eff["per_process"])
        counts.append(
            dict(
                arm=arm,
                iteration=n,
                spec=s,
                model_bound_us=bound,
                met_bound=observed < bound,
                cross=record["cross_iteration"],
                period=record["period"],
                lag=record["max_lag"],
                predicted=g["predicted_us"],
                parent_us=gm(p["old"] for p in eff["per_process"]),
                trial_us=gm(p["new"] for p in eff["per_process"]),
                speedup=eff["speedup"],
                **{
                    k: float(v)
                    for k, v in ctr.items()
                    if k.startswith(("parent_", "scheduled_"))
                },
            )
        )
    assert not counters
    return counts


def train(config, samples):
    """Only the three training rounds and the R68 archive are visible here."""
    stats = budgets(config)
    records = read("candidates")
    assert len({v["source"] for v in records}) == len(records)
    reviews = []
    scores = []
    requests = {
        (row["arm"], int(row["iteration"])): row["request"] for row in read("calls")
    }
    links = {
        (r["arm"], int(r["iteration"]) - 1, r["id"], r["trial"]): r
        for r in read("feedback")
    }
    profiles = packed("profiles")
    winning = {}
    for arm in ARMS:
        b = stats[arm]
        winners = config["initial"]["incumbents"].copy()
        for n in config["rounds"]:
            screen, confirm = [
                samples[str(n)][name] for name in ("screen", "confirmation")
            ]
            validate_runs(screen, 5, {18, 20})
            validate_runs(confirm, 5, {48})
            for s, noise in config["noise"].items():
                group = [
                    v
                    for v in records
                    if v["id"] == s and int(v["iteration"]) == n and v["arm"] == arm
                ]
                assert len(group) == config["limits"]["per_round_per_spec"]
                assert len({v["label"] for v in group}) == len(group)
                parent = winners[s]
                trials = {}
                for r in group:
                    tag = r["label"]
                    b["slots"] += 1
                    b["compiled"] += int(r["compiled"] == "True")
                    if r["verified"] != "True":
                        assert all(
                            arm + "_" + tag not in run["data"][s] for run in screen
                        )
                        continue
                    b["correct"] += 1
                    effect = compare(screen, s, arm + "_parent", arm + "_" + tag, noise)
                    profile = profiles.pop(f"{arm}/{n}/{s}/{tag}")
                    assert all(
                        run["data"][s][arm + "_" + tag]["images"] == profile["image"]
                        for run in screen
                    )
                    assert (
                        profile["parent"] == parent
                        and profile["identity"] == r["identity"]
                    )
                    assert math.isclose(
                        gm(t["new"] for t in effect["per_process"]),
                        profile["eager_us"],
                        abs_tol=0.0000051,
                    )
                    if n < max(config["rounds"]):
                        f = links.pop((arm, n, s, tag))
                        assert requests[arm, n + 1] == f["request"]
                        canonical = json.dumps(
                            profile["steps"], sort_keys=True, separators=(",", ":")
                        ).encode()
                        assert hashlib.sha256(canonical).hexdigest() == f["pmu"]
                        assert (
                            abs(float(f["eager_us"]) - profile["eager_us"]) <= 5.01e-6
                        )
                    trials[tag] = dict(
                        identity=r["identity"],
                        effect=effect,
                        screen_parent=parent,
                        probe_only=r["probe"] == "True",
                    )
                    scores.append(
                        dict(
                            arm=arm,
                            iteration=n,
                            spec=s,
                            trial=tag,
                            speed=effect["speedup"],
                            stable=effect["stable"],
                            border=gate.borderline(trials[tag]),
                        )
                    )
                # Control retests are deliberately masked. An archive has a separate slot.
                if arm == "on":
                    fresh = gate.nominate(trials)
                    archived = config["initial"]["records"][s]
                    saved = (
                        gate.nominate(archived) if n == min(config["rounds"]) else None
                    )
                    for slot, tag in (("review", fresh), ("archive", saved)):
                        if tag is None:
                            continue
                        if slot == "archive":
                            assert parent == config["initial"]["incumbents"][s]
                            trials["archive"] = archived[tag]
                        key = "archive" if slot == "archive" else tag
                        entry = trials[key]
                        expected = (
                            screen[0]["data"][s][arm + "_" + tag]["images"]
                            if slot == "review"
                            else [
                                obj("kernel_index")[s + "-r68-" + tag]["image_sha256"]
                            ]
                        )
                        assert all(
                            r["data"][s][arm + "_" + slot]["images"] == expected
                            for r in confirm
                        )
                        measured = compare(
                            confirm, s, arm + "_parent", arm + "_" + slot, noise
                        )
                        trials[key] = gate.confirm(
                            entry,
                            measured,
                            parent=parent,
                            candidate=entry["identity"],
                            enabled=True,
                        )
                        reviews.append(
                            dict(
                                spec=s,
                                round=n,
                                slot=slot,
                                trial=tag,
                                first=entry["effect"]["speedup"],
                                **measured,
                            )
                        )
                        b["reviews"] += 1
                choice = gate.winner(trials)
                if choice:
                    winners[s] = trials[choice]["identity"]
                    b["promotions"] += 1
                assert [v["label"] for v in group if v["promoted"] == "True"] == (
                    [choice] if choice else []
                )
        winning[arm] = winners
    assert not profiles and not links
    assert len(records) == sum(b["slots"] for b in stats.values())
    return stats, reviews, scores, winning


def final_test(runs, config, winning):
    validate_runs(runs, 11, {24})
    result = {}
    for s, noise in config["noise"].items():
        frozen = config["freeze"][s]
        for arm in ARMS:
            assert winning[arm][s] == frozen[arm]["id"]
        for run in runs:
            roles = run["data"][s]
            assert set(roles) == set(frozen) | {"vendor"}
            for k, t in frozen.items():
                assert roles[k]["images"] == t["images"]
            positions = Counter()
            for k, v in roles.items():
                positions.update((k, a) for a in v["position"])
            assert len(positions) == len(roles) ** 2 and set(positions.values()) == {3}
            preceding = Counter()
            for block in range(24):
                order = sorted(roles, key=lambda role: roles[role]["position"][block])
                preceding.update(zip(order, order[1:]))
            assert len(preceding) == len(roles) * (len(roles) - 1) and set(
                preceding.values()
            ) == {3}
        results = {}
        for role in sorted(roles):
            groups = compare(runs, s, "vendor", role, noise)
            results[role] = dict(
                us=gm(p["new"] for p in groups["per_process"]),
                vs_vendor=groups["speedup"],
                vs_start=compare(runs, s, "before", role, noise),
                vendor_stable=groups["stable"],
            )
        result[s] = results
    return result


def replay(emit=None):
    samples = packed("bmm_blocks")
    test = samples.pop("test")
    config = obj("protocol")
    ids = [
        r["process"] for v in samples.values() for part in v.values() for r in part
    ] + [r["process"] for r in test]
    assert len(set(ids)) == len(ids) == 14
    training = {k: v for k, v in config.items() if k != "freeze"}
    stats, reviews, scores, winning = train(training, samples)
    graph = check_graphs(config, samples, stats, emit)
    final = final_test(test, config, winning)
    for arm in ARMS:
        stats[arm]["vs_vendor"] = gm(d[arm]["vs_vendor"] for d in final.values())
    token_change = stats["on"]["total"] / stats["off"]["total"] - 1
    return (
        dict(
            forecasts_met=sum(g["met_bound"] for g in graph),
            feedback_links=len(read("feedback")),
            budget=stats,
            reviews=reviews,
            final=final,
            token_change=token_change,
        ),
        graph,
        scores,
    )


def main():
    if not __debug__:
        raise RuntimeError("Assertions are required. Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    out = parser.parse_args().out
    verify()
    summary, rows = catalog()
    ablation, graphs, scores = replay(out / "generated")
    out.mkdir(parents=True, exist_ok=True)
    save_table(out / "cases.csv", rows)
    save_table(out / "schedules.csv", graphs)
    save_table(out / "screen.csv", scores)
    report = {**summary, **ablation}
    (out / "tables.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    for key, row in summary["groups"].items():
        print(
            f"{key:17} {row['n']:4}  GM {row['gm']:.4f}  median {row['median']:.4f}  W/L/M {row['wins']}/{row['losses']}/{row['mixed']}  pooled {row['sum_ratio']:.4f}"
        )
    for arm, b in ablation["budget"].items():
        print(
            f"{arm:>3}  {b['correct']}/{b['slots']} correct  {b['cross']}/{b['graphs']} crossing  {b['promotions']} promotions  {b['total']:,} tokens  {b['vs_vendor']:.4f}x vendor"
        )
    for s, table in ablation["final"].items():
        print(
            s,
            "  ".join(
                f"{k} {table[k]['us']:.3f} us"
                for k in ["vendor", "before", "off", "on", "retained"]
            ),
        )
    print(
        f"Rebuilt {len(graphs)} graph kernels. {ablation['forecasts_met']} met the model target. Verified {ablation['feedback_links']} feedback records."
    )
    print("Tables and per-signature measurements saved in", out)


if __name__ == "__main__":
    main()
