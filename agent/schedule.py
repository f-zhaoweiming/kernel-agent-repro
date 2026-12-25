"""Native scheduling using frozen TileLang compiler outputs."""

from . import periodic


def _names(names):
    if (
        not isinstance(names, list)
        or not all(map(periodic._name, names))
        or len(set(names)) != len(names)
    ):
        raise ValueError("expected distinct block or buffer names")
    return names


def normalize(graph):
    """Infer edges and a serial reference from the unscheduled block ABI."""
    if set(graph) != {"fence", "blocks", "loop"}:
        raise ValueError("expected fence, blocks and loop")
    loop, blocks = graph["loop"], graph["blocks"]
    if not isinstance(loop, dict) or set(loop) != {
        "count",
        "carries",
        "buffers",
        "num_stages",
    }:
        raise ValueError("expected count, carries, buffers and num_stages")
    depths = periodic._domain(loop["num_stages"])
    if not isinstance(blocks, list) or not 2 <= len(blocks) <= 64:
        raise ValueError("expected 2..64 blocks")
    if not isinstance(loop["buffers"], list) or not loop["buffers"]:
        raise ValueError("missing tile declarations")
    if any(not isinstance(b, dict) or "id" not in b for b in blocks):
        raise ValueError("unnamed block")
    buffers = {}
    for b in loop["buffers"]:
        if not isinstance(b, dict) or set(b) != {"id", "slots"} or b["id"] in buffers:
            raise ValueError("invalid tile declaration")
        buffers[b["id"]] = dict(b, readers=[])
    _names(list(buffers))
    ids = _names([b["id"] for b in blocks])
    for block in blocks:
        if set(block) != {"id", "code", "reads", "writes", "after"}:
            raise ValueError("expected id, code, reads, writes, after")
        for name in _names(block["writes"]):
            if name not in buffers or "writer" in buffers[name]:
                raise ValueError("expected one writer per declared tile")
            buffers[name]["writer"] = block["id"]
        for name in _names(block["reads"]):
            if name not in buffers:
                raise ValueError("undeclared tile read")
            buffers[name]["readers"].append(block["id"])
    if any("writer" not in b or not b["readers"] for b in buffers.values()):
        raise ValueError("tile missing producer or consumer")
    # Keep model statement order as a deterministic topological tiebreaker.
    pending = {}
    for b in blocks:
        deps = set(_names(b["after"])) | {buffers[t]["writer"] for t in b["reads"]}
        if not deps.issubset(ids):
            raise ValueError("undeclared block dependency")
        pending[b["id"]] = (b["code"], deps)
    nodes, done = [], set()
    while pending:
        ready = next((u for u, (_, deps) in pending.items() if deps <= done), None)
        if ready is None:
            raise ValueError("cyclic same-iteration block graph")
        code, deps = pending.pop(ready)
        nodes.append(dict(id=ready, after=sorted(deps), phases=[len(nodes)], code=code))
        done.add(ready)
    serial = dict(
        count=loop["count"],
        buffers=list(buffers.values()),
        carries=loop["carries"],
        periods=[len(nodes)],
    )
    return dict(fence=graph["fence"], nodes=nodes, loop=serial), depths


def effects(region, analysis):
    """Canonical RAW graph with conservative tokens for additional order edges.

    Back edges and ring capacities belong to the native legality pass. The
    compiler sees no code, filenames, model text, identifiers or user data.
    """
    names = [n["id"] for n in region["nodes"]]
    reads = {name: set() for name in names}
    writes = {name: [] for name in names}
    tiles = []
    for b in region["loop"]["buffers"]:
        idx = len(tiles)
        tiles.append(b["id"])
        writes[b["writer"]].append(idx)
        for consumer in b["readers"]:
            reads[consumer].add(idx)
    for node in region["nodes"]:
        for pred in node["after"]:
            if not writes[pred]:
                writes[pred].append(len(tiles))
                tiles.append(None)
            if not reads[node["id"]].intersection(writes[pred]):
                reads[node["id"]].add(writes[pred][0])
    result = []
    for name in names:
        r, w = sorted(reads[name]), writes[name]
        ops = analysis["operations"][name]
        kind = "native"
        if len(ops) == 1:
            engine = ops[0].partition("_")[0]
            if engine == "dmai" and not r and len(w) == 1 and tiles[w[0]] is not None:
                kind = "copy_in"
            elif engine == "dmao" and len(r) == 1 and not w and tiles[r[0]] is not None:
                kind = "copy_out"
            elif engine in ("mac", "ds", "dmai", "dmao"):
                kind = engine
        result.append((kind, tuple(r), tuple(w)))
    return tuple(result), tiles


def _exact(region, stage, order):
    """Bind a compiler placement only if all declared carries and rings allow it."""
    period = max(order) + 1
    if period > 64:
        return None
    point = {periodic.II: period}
    origin = min(stage)
    nodes = []
    for node, lag, slot in zip(region["nodes"], stage, order, strict=True):
        # The 0..63 phase limit is for hand-specified legacy domains only.
        # No empty leading iterations when all native blocks have equal lag.
        phase = (lag - origin) * period + slot
        point[node["id"]] = phase
        nodes.append(dict(node, phases=[phase]))
    for b in region["loop"]["buffers"]:
        need = periodic._minimum(b, point)
        size = min((s for s in b["slots"] if s >= need), default=None)
        if size is None:
            return None
        point[periodic.capacity(b["id"])] = size
    bound = dict(
        region, nodes=nodes, default=point, loop=dict(region["loop"], periods=[period])
    )
    try:
        periodic.groups(bound, point)
    except ValueError:
        return None
    return bound, point


def _placements(region, plan):
    """A TileLang order is serial. Allow concurrent issue only after revalidation."""
    stage, order = plan["stage"], plan["order"]
    exact = _exact(region, stage, order)
    if exact:
        yield (*exact, "exact")
    # Contract neighboring positions without crossing an explicit dependency.
    # Re-check every merge, including next-iteration WAR and WAW constraints.
    compact, pos = order, 1
    while pos <= max(compact):
        attempt = [s - int(s >= pos) for s in compact]
        if _exact(region, stage, attempt):
            compact = attempt
        else:
            pos += 1
    if compact != order:
        yield (*_exact(region, stage, compact), "coissue")


def _domain(region):
    """Bounded legacy projection. Never widen the previous model's phase domains."""
    baseline = region["default"]
    yield baseline
    for period in region["loop"]["periods"]:
        for times, rings in periodic._points(region, period, baseline, [512]):
            x = {**times, **{k: min(values) for k, values in rings.items()}}
            periodic.groups(region, x)
            yield x


def _distance(candidate, target):
    # Normalize away empty ticks and changes to the time origin. Compare
    # relative iteration lags, then the rank of each issue in its period.
    return (
        sum(abs(a - b) for (a, _), (b, _) in zip(candidate, target, strict=True)),
        sum(abs(a - b) for (_, a), (_, b) in zip(candidate, target, strict=True)),
    )


def schedules(region, compiled, *, physical_search=False):
    graph, tiles, plans = compiled
    names = [n["id"] for n in region["nodes"]]
    direct = "num_stages" in region
    domain = (
        {} if direct else {periodic.schedule_key(region, x): x for x in _domain(region)}
    )
    seen = set()
    for plan in plans:
        if "error" in plan:
            continue
        if direct:
            placements = _placements(region, plan)
            if physical_search:
                from itertools import chain

                placements = chain(placements, _retime(region, plan))
        else:
            target = {periodic.II: len(names)}
            for n, lag, order in zip(names, plan["stage"], plan["order"], strict=True):
                target[n] = lag * len(names) + order
            target = periodic.order_key(region, target)
            best = min(domain, key=lambda k: (_distance(k[0], target), sum(k[1]), k))
            mode = "exact" if best[0] == target else "projected"
            placements = [(region, domain[best], mode)]
        for current, point, mode in placements:
            key = periodic.schedule_key(current, point)
            if key in seen:
                continue
            seen.add(key)
            yield current, point, dict(
                **plan,
                mode=mode,
                blocks=names,
                tiles=tiles,
                effects=graph,
                native_order=key[0],
                slots=key[1],
            )
    if not seen:
        raise ValueError("no legal schedule meets the declared lifetimes and carries")


def _retime(region, plan):
    """Close difference constraints over interleaved iterations.

    For an edge u(i) -> v(i+d), phase[v] >= phase[u] + 1 - d*II.
    Storage reuse adds a reverse edge at the declared maximum ring size.
    The final legality pass chooses the smallest sufficient allowed sizes.
    Explore only the supplied block graph, never synthesize new operations.
    """
    n = len(region["nodes"])
    depth = plan["num_stages"]
    if depth < 2 or n < 2:
        return
    names = [t["id"] for t in region["nodes"]]
    index = {name: i for i, name in enumerate(names)}
    edges = {(index[u], index[v], d) for u, v, d in periodic._edges(region)}
    for b in region["loop"]["buffers"]:
        edges.update(
            (index[r], index[b["writer"]], max(b["slots"])) for r in b["readers"]
        )
    edges = sorted(edges)
    # Anchoring at a source and sink is sufficient for a nonzero span.
    roots = set(range(n)) - {v for _, v, d in edges if not d}
    sinks = set(range(n)) - {u for u, _, d in edges if not d}
    order = plan["order"]
    pairs = sorted(
        ((u, v) for u in roots for v in sinks if u != v),
        key=lambda p: (order[p[0]] - order[p[1]], p),
    )
    # Every occupied band contains a node. Empty bands may be compressed.
    intervals = sorted(range(1, n + 1), key=lambda i: (abs(i - (n - 1)), i))
    work = 0
    seen = set()
    for period in intervals:
        for u, v in pairs:
            for lead in range(1, min(depth, n)):
                work += 1
                if work > 512:
                    return
                time = [0] * n
                arcs = [
                    (u, v, lead * period),
                    *((a, b, 1 - d * period) for a, b, d in edges),
                ]
                # Longest paths from the common zero origin. A positive
                # cycle or a required lag outside the contract is infeasible.
                for _ in range(n):
                    changed = False
                    for a, b, w in arcs:
                        if time[b] < time[a] + w:
                            time[b] = time[a] + w
                            changed = True
                    if max(time) >= period * depth or not changed:
                        break
                if changed:
                    continue
                phases = [divmod(t, period) for t in time]
                ticks = {r: i for i, r in enumerate(sorted({v for _, v in phases}))}
                stages = [q for q, _ in phases]
                slots = [ticks[r] for _, r in phases]
                if not max(stages):
                    continue
                key = (tuple(stages), tuple(slots))
                if key in seen:
                    continue
                seen.add(key)
                bound = _exact(region, stages, slots)
                if bound:
                    yield (*bound, "retimed")
                if len(seen) >= 16:
                    return
