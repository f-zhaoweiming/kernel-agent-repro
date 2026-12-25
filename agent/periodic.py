"""Periodic, model-declared schedule constraints for an inline XTDK loop.

At integer time period * iteration + phase, a node is issued once. All
inequalities are strict because work issued in the same group can overlap.
One logical value owns its physical slot through its final consumer.
"""

import itertools
import re

_NAME = re.compile(r"[a-zA-Z_]\w*", re.ASCII)
_TOKEN = re.compile(r"\b(KA_SLOTS?)\s*\(\s*([A-Za-z_]\w*)\s*\)")
_RESERVED = re.compile(r"\bka_pg_\w+|\bKA_(?:ITER|SLOTS?)\b")
II = "$period"


def capacity(name):
    return "$slots:" + name


def _domain(values):
    if (
        not isinstance(values, list)
        or not values
        or any(type(i) is not int or not 1 <= i <= 64 for i in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError("expected distinct integers from 1 to 64")
    return values


def _name(x):
    return isinstance(x, str) and _NAME.fullmatch(x) and not _RESERVED.fullmatch(x)


def bind(region, loop):
    """Check symbols before building search seeds, including disabled-search defaults."""
    if not isinstance(loop, dict) or set(loop) != {
        "count",
        "periods",
        "carries",
        "buffers",
    }:
        raise ValueError("expected loop count, periods, carries, buffers")
    if not _name(loop["count"]):
        raise ValueError("count must name the loop trip count")
    code = {t["id"]: t["code"] for t in region["nodes"]}
    if not all(map(_name, code)):
        raise ValueError("invalid periodic node name")
    point = region["default"]
    point[II] = _domain(loop["periods"])[0]
    if not isinstance(loop["carries"], list):
        raise ValueError("expected carry edges")
    for edge in loop["carries"]:
        if not isinstance(edge, list) or len(edge) != 3:
            raise ValueError("expected source, target, distance")
        u, v, d = edge
        if u not in code or v not in code or type(d) is not int or not 1 <= d <= 63:
            raise ValueError("invalid carry edge")
    buffers = loop["buffers"]
    if not isinstance(buffers, list) or not buffers:
        raise ValueError("missing lifetime declarations")
    users = {}
    for b in buffers:
        if not isinstance(b, dict) or set(b) != {"id", "writer", "readers", "slots"}:
            raise ValueError("expected buffer id, writer, readers and slots")
        name, w, reads = b["id"], b["writer"], b["readers"]
        if (
            not _name(name)
            or name in users
            or w not in code
            or not isinstance(reads, list)
            or not reads
            or any(t not in code or t == w for t in reads)
            or len(set(reads)) != len(reads)
        ):
            raise ValueError("invalid buffer writer or readers")
        point[capacity(name)] = _domain(b["slots"])[0]
        users[name] = {w, *reads}
    for node, text in list(code.items()) + [
        (None, region["template"]),
        (None, region["fence"]),
    ]:
        referenced = set()
        for token, name in _TOKEN.findall(text):
            if name not in users:
                raise ValueError("unknown buffer " + name)
            if token == "KA_SLOT":
                if node not in users[name]:
                    raise ValueError("undeclared buffer access " + name)
                referenced.add(name)
        rest = _TOKEN.sub("", text)
        if node is not None:
            rest = re.sub(r"\bKA_ITER\b", "", rest)
        if _RESERVED.search(rest):
            raise ValueError("invalid periodic placeholder or reserved symbol")
        for b in buffers:
            if (
                node in users[b["id"]]
                and b["id"] not in referenced
                and b["slots"] != [1]
            ):
                raise ValueError("missing KA_SLOT for " + b["id"] + " in " + node)
    region["loop"] = loop
    groups(region, point)


def _edges(region):
    for row in region["nodes"]:
        for src in row["after"]:
            yield src, row["id"], 0
    for b in region["loop"]["buffers"]:
        for reader in b["readers"]:
            yield b["writer"], reader, 0
    yield from region["loop"]["carries"]


def _minimum(b, x):
    first = x[b["writer"]]
    last = max(x[r] for r in b["readers"])
    return (last - first) // x[II] + 1


def groups(region, x):
    """Check all iterations symbolically and return ordered (node, lag) groups."""
    if x.keys() != region["default"].keys() or any(
        type(v) is not int for v in x.values()
    ):
        raise ValueError("incomplete or noninteger periodic point")
    period = x[II]
    if period not in region["loop"]["periods"]:
        raise ValueError("undeclared initiation interval")
    grouped = {}
    for row in region["nodes"]:
        name = row["id"]
        if x[name] not in row["phases"]:
            raise ValueError("undeclared phase for " + name)
        lag, residue = divmod(x[name], period)
        grouped.setdefault(residue, []).append((name, lag))
    for u, v, d in _edges(region):
        if x[u] >= x[v] + d * period:
            raise ValueError(f"dependency {u}->{v} distance {d} violated")
    for b in region["loop"]["buffers"]:
        size = x[capacity(b["id"])]
        need = _minimum(b, x)
        if size not in b["slots"] or size < need:
            raise ValueError(f"unsafe reuse of {b['id']}, need {need} slots")
    return tuple(tuple(grouped[k]) for k in sorted(grouped))


def lifetimes(region, x):
    groups(region, x)
    rows = []
    for b in region["loop"]["buffers"]:
        born = x[b["writer"]]
        last = max(x[r] for r in b["readers"])
        slots = x[capacity(b["id"])]
        rows.append(
            dict(
                id=b["id"],
                born=born,
                last_read=last,
                reuse=born + slots * x[II],
                minimum=_minimum(b, x),
                slots=slots,
            )
        )
    return rows


def emit(region, x):
    """Software pipeline over logical iterations, including short and empty loops."""
    bands = groups(region, x)
    depth = max(lag for band in bands for _, lag in band)
    code = {n["id"]: n["code"] for n in region["nodes"]}

    def expand(text):
        def slot(m):
            size = x[capacity(m[2])]
            if m[1] == "KA_SLOTS":
                return str(size)
            return "0" if size == 1 else f"(ka_pg_i % {size})"

        return re.sub(r"\bKA_ITER\b", "ka_pg_i", _TOKEN.sub(slot, text))

    # The trip count is a nonnegative int. Use an unsigned induction variable
    # so adding the drain length cannot overflow a signed 32-bit int.
    n = region["loop"]["count"]
    out = [
        "{",
        f"const unsigned ka_pg_n = ({n} > 0) ? (unsigned){n} : 0u;",
        f"for (unsigned ka_pg_t = 0; ka_pg_t < ka_pg_n + {depth}u; ++ka_pg_t) {{",
    ]
    for band in bands:
        for name, lag in band:
            cond = []
            if lag:
                cond.append(f"ka_pg_t >= {lag}u")
            if lag != depth:
                cond.append(f"ka_pg_t < ka_pg_n + {lag}u")
            gate = "if (" + " && ".join(cond) + ") " if cond else ""
            out.extend(
                [
                    gate + "{",
                    f"const int ka_pg_i = (int)(ka_pg_t - {lag}u);",
                    expand(code[name]),
                    "}",
                ]
            )
        out.append(expand(region["fence"]))
    out.extend(["}", "}"])
    return expand(region["template"]), "\n".join(out)


def _points(region, period, anchor, work):
    """Propagate earliest/latest issue times including back edges before branching."""
    buffers = region["loop"]["buffers"]
    edges = [(u, v, 1 - d * period) for u, v, d in _edges(region)]
    for b in buffers:
        for r in b["readers"]:
            edges.append((r, b["writer"], 1 - period * max(b["slots"])))
    domains = {t["id"]: tuple(sorted(t["phases"])) for t in region["nodes"]}
    default = region["default"]

    def walk(dom):
        # Every tightening removes at least one value. No partial assignment
        # is accepted without rechecking the exact ring length at a leaf.
        changed = True
        while changed:
            changed = False
            for u, v, delta in edges:
                if u == v:
                    if delta > 0:
                        return
                    continue
                lo, hi = dom[u][0] + delta, dom[v][-1] - delta
                if lo > dom[v][-1]:
                    return
                if dom[v][0] < lo:
                    dom[v] = tuple(x for x in dom[v] if x >= lo)
                    changed = True
                if dom[u][-1] > hi:
                    dom[u] = tuple(x for x in dom[u] if x <= hi)
                    changed = True
        open_names = [k for k, v in dom.items() if len(v) > 1]
        if open_names:
            name = min(open_names, key=lambda k: len(dom[k]))
            # Once the default has been recorded, seek coordinated changes
            # before sweeping the closest single-axis neighborhood.
            for phase in sorted(
                dom[name], key=lambda a: (a == default[name], abs(a - anchor[name]))
            ):
                if work[0] <= 0:
                    return
                work[0] -= 1
                yield from walk({**dom, name: (phase,)})
            return
        q = {k: v[0] for k, v in dom.items()}
        q[II] = period
        slots = {}
        for b in buffers:
            k = capacity(b["id"])
            need = _minimum(b, q)
            slots[k] = [v for v in b["slots"] if v >= need]
        # Defer extra capacities. A large ring domain must not exhaust the
        # search window before another relative order has been considered.
        for name, domain in slots.items():
            domain.sort(key=lambda v: (v != anchor[name], v))
        work[0] -= 1
        yield q, slots

    yield from walk(domains)


def order_key(region, x):
    """Canonical issue order, including simultaneous issue across iterations.

    Subtract the first event, then compress empty ticks in one period. For
    any nodes a,b and integer distance d this retains the sign of
    phase[a]-phase[b]-d*period. Equal residues mean co-issue at the relative
    lag, including at nonzero distances. No absolute clock origin remains.
    """
    phases = [x[n["id"]] for n in region["nodes"]]
    start = min(phases)
    stamps = [divmod(t - start, x[II]) for t in phases]
    rank = {v: i for i, v in enumerate(sorted({t[1] for t in stamps}))}
    return tuple((lag, rank[r]) for lag, r in stamps)


def schedule_key(region, x):
    """Scope to one graph. The order and ring sizes determine every slot reuse."""
    return order_key(region, x), tuple(
        x[capacity(b["id"])] for b in region["loop"]["buffers"]
    )


def changes(region, x, reference=None):
    """Count changed pair relations once, including which iterations can co-issue."""
    reference = reference or region["default"]
    old, new = order_key(region, reference), order_key(region, x)
    order = concurrent = 0
    for i, (u, v) in enumerate(zip(old, new, strict=True)):
        for j in range(i):
            # Floor of the phase difference divided by period and equality
            # to an integer specify all relative iteration comparisons.
            a, b = old[j], new[j]
            past = u[0] - a[0] - (u[1] < a[1])
            now = v[0] - b[0] - (v[1] < b[1])
            together = u[1] == a[1]
            joint = v[1] == b[1]
            if past != now or together != joint:
                order += 1
                concurrent += int(together or joint)
    reuse = sum(
        (x[capacity(b["id"])], _minimum(b, x))
        != (reference[capacity(b["id"])], _minimum(b, reference))
        for b in region["loop"]["buffers"]
    )
    return dict(order_pairs=order, coissue_pairs=concurrent, reused_buffers=reuse)


def coissues(region, x):
    """Concurrent issue pairs, including the distance between their iterations."""
    stamps = order_key(region, x)
    return frozenset(
        (j, i, lag - stamps[j][0])
        for i, (lag, r) in enumerate(stamps)
        for j in range(i)
        if stamps[j][1] == r
    )


def options(region, anchor, count, observations=()):
    """Prefer distinct issue orders, then explore additional safe ring layouts."""
    default = region["default"]
    anchor = anchor or default
    groups(region, anchor)
    reference = order_key(region, default)
    found = {}

    def add(q):
        k = schedule_key(region, q)
        if k not in found:
            found[k] = (q, groups(region, q))

    add(default)
    add(anchor)
    work = [max(4096, 64 * count)]
    streams = [_points(region, p, anchor, work) for p in region["loop"]["periods"]]
    limit = max(128, 8 * count)
    alternatives = {}
    for row in itertools.zip_longest(*streams):
        for entry in row:
            if entry is None:
                continue
            q, slots = entry
            order = order_key(region, q)
            if order in alternatives:
                continue
            # The same relative order implies identical minimum lifetimes.
            choices = itertools.product(*slots.values())
            add({**q, **dict(zip(slots, next(choices), strict=True))})
            alternatives[order] = (q, slots, choices)
        if len(alternatives) >= limit:
            break
    extra = 0
    while alternatives and extra < limit:
        for k, (q, slots, stream) in list(alternatives.items()):
            choice = next(stream, None)
            if choice is None:
                del alternatives[k]
                continue
            add({**q, **dict(zip(slots, choice, strict=True))})
            extra += 1
            if extra >= limit:
                break

    first, *others = found.values()
    baseline = coissues(region, default) if observations else None

    def score(pair):
        x, _ = pair
        delta = changes(region, x, anchor)
        evidence = 0.0
        if observations:
            joint = coissues(region, x)
            added, removed = joint - baseline, baseline - joint
            for plus, minus, weight in observations:
                common = len(plus & added) + len(minus & removed)
                union = len(plus | added) + len(minus | removed)
                evidence += weight * common / max(union, 1)
        return (
            order_key(region, x) == reference,
            not delta["coissue_pairs"],
            -evidence,
            -(delta["order_pairs"] + delta["coissue_pairs"] + delta["reused_buffers"]),
            -delta["coissue_pairs"],
            -delta["order_pairs"],
            sum(x[capacity(b["id"])] for b in region["loop"]["buffers"]),
        )

    # A single order with many spare slot values should not crowd out
    # other orders. Keep the best representative of each before repeats.
    distinct, repeats = [], []
    seen = {reference}
    for pair in sorted(others, key=score):
        k = order_key(region, pair[0])
        (repeats if k in seen else distinct).append(pair)
        seen.add(k)
    return [first, *distinct, *repeats][:count]


def issue_profile(names, point):
    """Classify interleaving by the steady-state issue times of two iterations.

    The first operation of i+1 must issue no later than the last operation
    of i. A common clock shift, empty ticks, requested depth and unfolding
    multiple cannot turn an ordinary execution into an overlapped schedule.
    """
    period = point[II]
    values = [point[k] for k in names]
    if (
        not values
        or type(period) is not int
        or period <= 0
        or any(type(t) is not int for t in values)
    ):
        raise ValueError("invalid issue times")
    start = min(values)
    times = [v - start for v in values]
    pairs = sum(t >= u + period for t in times for u in times)
    same = sum(t == u + period for t in times for u in times)
    return dict(
        cross_iteration=bool(pairs),
        max_lag=max(times) // period,
        cross_pairs=pairs,
        next_iteration_coissue=same,
        relative_ticks=times,
        period=period,
    )
