"""Reconstruct graph candidates from the model replies and TileLang plans."""

import hashlib
import json

from . import dataflow, math_graph, schedule


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def rebuild(proposal, logical, record):
    program, _ = math_graph.project({"steps": [proposal]}, logical)
    step = program["steps"][0]
    region, stages = schedule.normalize(step["graph"])
    region.update(template=step["body"], num_stages=stages)
    region, analysis = dataflow.infer(region, split=record["split"])
    effects, tiles = schedule.effects(region, analysis)
    assert digest(effects) == record["expected_effects"]
    base = record["schedule"]
    plan = {k: base[k] for k in ("order", "stage", "num_stages")}
    for bound, pt, receipt in schedule.schedules(
        region, (effects, tiles, [plan]), physical_search=record["arm"] == "on"
    ):
        if pt != record["point"]:
            continue
        assert receipt["mode"] == base["mode"]
        flow = dataflow.compose(bound, pt, record["factor"])
        assert digest(flow) == record["expected_flow"]
        return dataflow.lower(bound, pt, flow)
    raise ValueError("Recorded schedule not present in the reconstructed search space")


def specialize(body, contract):
    import re

    values = {}
    for prefix, tensors in [("X", contract["inputs"]), ("Y", contract["outputs"])]:
        for i, t in enumerate(tensors):
            values[f"{prefix}{i}_T"] = {"float16": "__fp16", "float32": "float"}[
                t["dtype"]
            ]
            for kind, key in [("D", "shape"), ("S", "strides")]:
                for j, x in enumerate(t[key]):
                    values[f"{prefix}{i}_{kind}{j}"] = str(x)
    return re.sub(r"\b[XY]\d+_(?:T|[DS]\d+)\b", lambda m: values[m[0]], body)
