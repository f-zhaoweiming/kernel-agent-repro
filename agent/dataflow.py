"""Dataflow inference and lowering from the native P800 experiment. Pure text transformations."""

import copy
import itertools
import re
from collections import defaultdict

from . import periodic

_SLOT = re.compile(r"\bKA_SLOT\s*\(\s*(\w+)\s*\)")
_IDENT = re.compile(r"\b[A-Za-z_]\w*")
_INTRINSIC = re.compile(r"\b(dmai_\w+|dmao_\w+|ds_\w+|mac_\w+)\s*(?:<[^;{}()]*>)?\s*\(")
_LAMBDA = re.compile(
    r"\bauto\s+(\w+)\s*=\s*\[.*?\]\s*\(([^()]*)\)\s*\{([^{}]*)\}\s*;", re.S
)
_MARKER = re.compile(r"\bKA_GRAPH\s*\(\s*\)\s*;")


def _args(src, start=0):
    args = []
    depth = 0
    begin = start
    for pos in range(start, len(src)):
        c = src[pos]
        if c == ")" and not depth:
            return args + [src[begin:pos].strip()]
        if c == "," and not depth:
            args.append(src[begin:pos].strip())
            begin = pos + 1
        elif c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
        if depth < 0:
            break
    raise ValueError("unbalanced invocation")


def _calls(src, wrappers):
    """Read explicit tile operands, including simple template-local lambda forwarders."""
    if wrappers:
        pat = r"\b(" + "|".join(map(re.escape, wrappers)) + r")\s*\("
        for m in re.finditer(pat, src):
            params, body = wrappers[m[1]]
            args = _args(src, m.end())
            if len(args) != len(params):
                continue
            values = dict(zip(params, args))
            yield from _calls(
                _IDENT.sub(
                    lambda x: "(" + values[x[0]] + ")" if x[0] in values else x[0], body
                ),
                {},
            )
    for m in _INTRINSIC.finditer(src):
        yield m[1], _args(src, m.end()), src


def _effects(src, wrappers):
    reads, writes = set(), set()
    operations = []
    for op, args, scope in _calls(src, wrappers):
        operations.append(op)
        # Signatures supported here have explicit source(s), then destination.
        if op.startswith(("dmai_2d", "dmao_2d", "ds_shuffle_")):
            dst = 1
        elif op == "mac_mm":
            dst = 2
        else:
            continue
        if len(args) <= dst:
            continue
        aliases = defaultdict(set)
        for block in dict.fromkeys([src, scope]):
            for m in re.finditer(r"\b([A-Za-z_]\w*)\s*=(?!=)([^;]+);", block):
                a = m[2]
                aliases[m[1]].update(_SLOT.findall(a))
                for key in _IDENT.findall(a):
                    if key in aliases:
                        aliases[m[1]].update(aliases[key])
        for j, arg in enumerate(args[: dst + 1]):
            tags = set(_SLOT.findall(arg))
            for k in _IDENT.findall(arg):
                tags.update(aliases.get(k, ()))
            (writes if j == dst else reads).update(tags)
    return reads, writes, operations


def _split(node, pure=()):
    """Slice two or more independent native effects out of a straight-line block.

    Only clone pure, immutable declarations required by each effect. Keep
    control flow, opaque operations and blocks with intervening effects whole.
    """
    code = node["code"]
    if len(list(_INTRINSIC.finditer(code))) < 2 or re.search(
        r"[{}]|\+\+|--|\b(if|for|while|volatile|return|goto)\b", code
    ):
        return [code]
    defs = []
    atoms = []
    seen = set()
    for stmt in [s.strip() + ";" for s in code.split(";") if s.strip()]:
        call = _INTRINSIC.match(stmt)
        if call:
            if not re.match(r"(dmai_2d|ds_shuffle_)", call[1]):
                return [code]
            names = set(_IDENT.findall(stmt))
            prefix = []
            for name, line in reversed(defs):
                if name in names:
                    prefix.append(line)
                    names.update(_IDENT.findall(line))
            piece = "\n".join([*reversed(prefix), stmt])
            refs = set(_SLOT.findall(piece))
            if not refs or refs & seen:
                return [code]
            seen.update(refs)
            atoms.append(piece)
        else:
            m = re.fullmatch(
                r"(?:const(?:expr)?\s+)?(?:auto|int|unsigned|long|bool)\s*\*?\s+(\w+)\s*=\s*(.+);",
                stmt,
                re.S,
            )
            if (
                not m
                or any(
                    w not in ("KA_SLOT", "KA_SLOTS", "sizeof", *pure)
                    for w in re.findall(r"\b(\w+)\s*\(", m[2])
                )
                or re.search(r"(?<![=!<>])=(?!=)", m[2])
            ):
                return [code]
            if m[1] in {d[0] for d in defs}:
                return [code]
            defs.append((m[1], stmt))
    if len(atoms) < 2 or seen != set(_SLOT.findall(code)):
        return [code]
    return atoms


def infer(region, *, split=False):
    """SSA for rotating storage, from def-use, checked against the model contract.

    Keep extra synchronization and all distance edges. Ambiguous addresses
    retain their original (conservative) access set and cannot be split.
    """
    if "loop" not in region:
        raise ValueError("no loop")
    wrappers = {}
    for m in _LAMBDA.finditer(region["template"]):
        params = [_IDENT.findall(t)[-1] for t in m[2].split(",") if _IDENT.findall(t)]
        if _INTRINSIC.search(m[3]):
            wrappers[m[1]] = (params, m[3])
    pure = set()
    for m in _LAMBDA.finditer(region["template"]):
        if re.fullmatch(
            r"\s*return\s+[\w\s&+*|%()<>!/=?:-]+;\s*", m[3]
        ) and not re.search(r"\b\w+\s*\(|\+\+|--|(?<![!=<>])=(?!=)", m[3]):
            pure.add(m[1])
    reg = copy.deepcopy(region)
    reg["nodes"] = []
    reg["default"] = {}
    mappings = {}
    details = {}
    order = {}
    modes = {}
    for node in region["nodes"]:
        name = node["id"]
        parts = _split(node, pure) if split else [node["code"]]
        names = (
            [name]
            if len(parts) == 1
            else [name + "_part_" + str(j) for j in range(len(parts))]
        )
        mappings[name] = names
        for n, part in zip(names, parts, strict=True):
            if n in order:
                raise ValueError("split symbol conflict")
            order[n] = len(order)
            r, w, ops = _effects(part, wrappers)
            details[n] = (r, w, ops)
            reg["nodes"].append(
                dict(
                    node,
                    id=n,
                    code=part,
                    after=[x for dep in node["after"] for x in mappings[dep]],
                )
            )
            reg["default"][n] = node["phases"][0]
    loop = copy.deepcopy(region["loop"])
    loop["carries"] = [
        [a, b, d]
        for u, v, d in loop["carries"]
        for a in mappings[u]
        for b in mappings[v]
    ]
    known = {b["id"] for b in loop["buffers"]}
    for rd, wr, _ in details.values():
        if not (rd | wr) <= known:
            raise ValueError("unknown address")
    deps = {n["id"]: set(n["after"]) for n in reg["nodes"]}
    for b in loop["buffers"]:
        name = b["id"]
        writers = {x for x, (r, w, _) in details.items() if name in w}
        readers = {x for x, (r, w, _) in details.items() if name in r}
        allowed = set(mappings[b["writer"]])
        consumers = {x for v in b["readers"] for x in mappings[v]}
        if not writers <= allowed or not readers <= consumers:
            raise ValueError("address role conflicts with access contract")
        complete = len(writers) == 1 and all(
            readers.intersection(mappings[v]) for v in b["readers"]
        )
        if not complete:
            if len(allowed) != 1 or len(consumers) != len(b["readers"]):
                raise ValueError("opaque split")
            writers, readers = allowed, consumers
        modes[name] = "inferred" if complete else "declared"
        b["writer"] = next(iter(writers))
        b["readers"] = sorted(readers, key=order.get)
        for x in readers:
            if order[x] <= order[b["writer"]]:
                raise ValueError("non-forward access")
            deps[x].add(b["writer"])
    for n in reg["nodes"]:
        n["after"] = sorted(deps[n["id"]], key=order.get)
    periodic.bind(reg, loop)
    ops = {n: v[2] for n, v in details.items()}
    return reg, dict(
        access=modes,
        operations=ops,
        split={k: v for k, v in mappings.items() if len(v) > 1},
    )


def graph_edges(region, x):
    """Explicit dependencies, including next-slot overwrite across iterations."""
    periodic.groups(region, x)
    edges = {(u, n["id"], 0, "order") for n in region["nodes"] for u in n["after"]}
    edges.update((u, v, d, "carry") for u, v, d in region["loop"]["carries"])
    for b in region["loop"]["buffers"]:
        w = b["writer"]
        d = x[periodic.capacity(b["id"])]
        edges.add((w, w, d, "WAW"))
        for r in b["readers"]:
            edges.update([(w, r, 0, "RAW"), (r, w, d, "WAR")])
    if any(x[u] >= x[v] + d * x[periodic.II] for u, v, d, _ in edges):
        raise ValueError("storage hazard")
    return sorted(edges)


def compose(region, x, factor):
    """Cover the infinite graph by a finite kernel of factor repeated tiles.

    Node (u,j) is issued at residue j+lag[u] of the folded period. Explicit
    loop distances are converted to distances between adjacent such periods.
    """
    if type(factor) is not int or not 1 <= factor <= 8:
        raise ValueError("invalid folding factor")
    edges = graph_edges(region, x)
    bands = periodic.groups(region, x)
    lag = {n: d for band in bands for n, d in band}
    vertices = []
    merged = []
    for j in range(factor):
        for band in bands:
            block = []
            for d, group in itertools.groupby(band, key=lambda e: e[1]):
                names = [u for u, _ in group]
                for n in names:
                    vertices.append((n, (j - d) % factor))
                block.append(dict(nodes=names, offset=j - d))
            merged.append(block)
    pos = {v: i for i, v in enumerate(vertices)}
    if len(pos) != factor * len(lag):
        raise ValueError("incomplete graph")
    arcs = []
    for u, v, d, kind in edges:
        for j in range(factor):
            a = (u, j)
            b = (v, (j + d) % factor)
            distance = (j + d + lag[v]) // factor - (j + lag[u]) // factor
            if distance < 0 or (distance == 0 and pos[a] >= pos[b]):
                raise ValueError("transformed graph not topological")
            arcs.append((pos[a], pos[b], distance, kind))
    return dict(
        vertices=vertices,
        edges=arcs,
        blocks=merged,
        depth=max(lag.values()),
        factor=factor,
        lifetimes=periodic.lifetimes(region, x),
    )


def lower(region, x, plan):
    """Fuse runs with the same iteration. Peel boundary iterations with guards.

    The steady loop can specialize all ring positions with period dividing
    factor. The schedule of physical writes and fences is unchanged even
    for count=0, a short fill, or a nonmultiple trip count.
    """
    pieces = {n["id"]: n["code"] for n in region["nodes"]}
    f = plan["factor"]
    d = plan["depth"]
    count = region["loop"]["count"]
    if re.search(r"\bka_df_\w+", region["template"]) or any(
        re.search(r"\b(?:ka_df_\w+|continue|break|goto|return|static)\b", text)
        for text in [*pieces.values(), region["fence"]]
    ):
        raise ValueError("non-local control or conflicting symbol")

    # Prove slot specialization from the actual induction-variable origin.
    def expand(code, offset=None):
        def repl(m):
            n = x[periodic.capacity(m[2])]
            if m[1] == "KA_SLOTS":
                return str(n)
            if n == 1:
                return "0"
            if offset is not None and f % n == 0:
                return str((d + offset) % n)
            return f"(ka_pg_i % {n})"

        return re.sub(r"\bKA_ITER\b", "ka_pg_i", periodic._TOKEN.sub(repl, code))

    def emit(blocks, boundary):
        code = []
        for band in blocks:
            for block in band:
                off = block["offset"]
                guard = ""
                if boundary:
                    # In a boundary pass offsets are nonpositive.
                    guard = f"if (ka_df_t >= {-off}u && ka_df_t < ka_df_n + {-off}u) "
                code.extend(
                    [guard + "{", f"const int ka_pg_i = (int)(ka_df_t + ({off}));"]
                )
                for name in block["nodes"]:
                    text = expand(pieces[name], None if boundary else off)
                    code.extend(["{", text, "}"])
                code.append("}")
            code.append(expand(region["fence"]))
        return "\n".join(code)

    one = plan["blocks"][: len(plan["blocks"]) // f]
    # Single copy of the guarded fringe for both fill and remainder/drain.
    body = f"""{{
const unsigned ka_df_n = ({count} > 0) ? (unsigned){count} : 0u;
for (unsigned ka_df_t = 0; ka_df_t < ka_df_n + {d}u;) {{
    if (ka_df_t >= {d}u && ka_df_t + {f}u <= ka_df_n) {{
        {emit(plan['blocks'], False)}
        ka_df_t += {f}u;
    }} else {{
        {emit(one, True)}
        ++ka_df_t;
    }}
}}
}}"""
    txt, n = _MARKER.subn(lambda _: body, expand(region["template"]))
    if n != 1:
        raise ValueError("graph substitution failed")
    return txt
