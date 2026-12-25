"""A pure indexed tensor equation is the source of the logical graph.

No ABI, hardware observations, source text or tuning history enters the parser.
Node numbers are the positions in the topologically ordered nodes array.
"""

import hashlib
import json
import re
from copy import deepcopy


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


_NAME = r"[A-Za-z_]\w*"
_ACCESS = re.compile(rf"({_NAME})\s*\[\s*({_NAME}(?:\s*,\s*{_NAME})*)\s*\]", re.ASCII)
_TOKEN = re.compile(rf"{_ACCESS.pattern}|({_NAME})|([()+*/-])", re.ASCII)
_OPS = {"+": "Add", "-": "Sub", "*": "Mult", "/": "Div"}


def parse(formula):
    """Parse products, sums and scoped reductions. sum_k consumes one product."""
    if not isinstance(formula, str):
        raise ValueError("missing tensor equation")
    text = formula.strip().removesuffix(".").strip()
    left, eq, rhs = text.partition("=")
    dest = _ACCESS.fullmatch(left.strip())
    if not eq or not dest:
        raise ValueError("expected one indexed tensor output")
    out = [s.strip() for s in dest[2].split(",")]
    if len(set(out)) != len(out):
        raise ValueError("non-injective output")
    suffix = re.search(rf",\s*with\s+({_NAME})\s+broadcast$", rhs)
    broadcast = []
    if suffix:
        broadcast = [suffix[1]]
        rhs = rhs[: suffix.start()]

    nodes = []
    axes = []
    reduced = []
    rhs = rhs.strip()
    pos = 0

    def emit(op, domain, **fields):
        nodes.append(dict(op=op, **fields))
        axes.append(domain)
        return len(nodes) - 1

    def expr(minimum=0):
        nonlocal pos
        match = _TOKEN.match(rhs, pos)
        if not match:
            raise ValueError("expected indexed tensor or reduction")
        name, indices, symbol, paren = match.groups()
        pos = match.end()
        while pos < len(rhs) and rhs[pos].isspace():
            pos += 1
        if name:
            index = [a.strip() for a in indices.split(",")]
            x = emit("tensor", set(index), name=name, indices=index)
        elif symbol and symbol.startswith("sum_") and symbol[4:]:
            axis = symbol[4:]
            value = expr(2)
            if axis not in axes[value]:
                raise ValueError("invalid reduction axis")
            x = emit("sum", axes[value] - {axis}, axis=axis, inputs=[value])
            reduced.append(axis)
        elif symbol in ("alpha", "beta"):
            x = emit("scalar", set(), name=symbol)
        elif paren == "(":
            x = expr()
            if rhs[pos : pos + 1] != ")":
                raise ValueError("unclosed group")
            pos += 1
        else:
            raise ValueError("unsupported tensor expression")
        while True:
            while pos < len(rhs) and rhs[pos].isspace():
                pos += 1
            op = rhs[pos : pos + 1]
            precedence = 2 if op in ("*", "/") else 1
            if op not in _OPS or precedence < minimum:
                return x
            pos += 1
            while pos < len(rhs) and rhs[pos].isspace():
                pos += 1
            y = expr(precedence + 1)
            x = emit(_OPS[op], axes[x] | axes[y], inputs=[x, y])

    try:
        result = expr()
    except RecursionError as error:
        raise ValueError("nested tensor expression too deep") from error
    if pos != len(rhs) or axes[result] != set(out) or set(out).intersection(reduced):
        raise ValueError("unbound axes or incomplete tensor equation")
    reads = {n["name"] for n in nodes if n["op"] == "tensor"}
    if not set(broadcast) <= reads or dest[1] in reads:
        raise ValueError("ambiguous input or output tensor")
    emit("store", set(out), name=dest[1], indices=out, inputs=[result])
    return dict(nodes=nodes, free=out, reduction=reduced, broadcast=broadcast)


def build(task):
    if set(task) != {"formula", "accuracy"}:
        raise ValueError("task must contain just formula and accuracy")
    graph = parse(task["formula"])
    return dict(graph, id=digest(graph))


def verify(task, graph):
    expected = build(task)
    if digest(graph) != digest(expected):
        raise ValueError("logical graph differs from tensor equation")
    return expected


def project(program, graph):
    """Project SSA edges onto model-chosen fusion groups before scheduling.

    A node's owner defines its result. Helper blocks may be unlabelled. Physical
    storage hazards and cross-iteration constraints are checked independently.
    """
    if not isinstance(program, dict) or not isinstance(program.get("steps"), list):
        raise ValueError("expected native steps")
    candidate = deepcopy(program)
    nodes = graph["nodes"]
    owners = [None] * len(nodes)
    blocks = {}
    for i, step in enumerate(candidate["steps"]):
        if not isinstance(step, dict):
            raise ValueError("expected a step object")
        region = step.get("graph")
        if region is None:
            parts = [step]
        elif (
            isinstance(region, dict) and "blocks" in region and "implements" not in step
        ):
            parts = region["blocks"]
        else:
            raise ValueError("expected node mapping on graph blocks")
        if not isinstance(parts, list):
            raise ValueError("expected a list of blocks")
        for part in parts:
            if not isinstance(part, dict):
                raise ValueError("expected block object")
            name = part["id"] if region is not None else None
            block = (i, name)
            if block in blocks:
                raise ValueError("duplicate lowering target")
            blocks[block] = part
            indices = part.pop("implements", [])
            if not isinstance(indices, list):
                raise ValueError("expected implements node list")
            for n in indices:
                if (
                    type(n) is not int
                    or not 0 <= n < len(nodes)
                    or owners[n] is not None
                ):
                    raise ValueError("unknown or multiply defined logical node")
                owners[n] = block
    if None in owners:
        raise ValueError("incomplete logical graph coverage")
    for j, node in enumerate(nodes):
        target = owners[j]
        for k in node.get("inputs", []):
            source = owners[k]
            if source[0] > target[0]:
                raise ValueError("logical producer follows consumer step")
            if source[0] == target[0] and source != target:
                deps = blocks[target]["after"]
                if not isinstance(deps, list):
                    raise ValueError("expected block dependency list")
                if source[1] not in deps:
                    deps.append(source[1])
    return candidate, dict(graph=graph["id"], owners=[list(v) for v in owners])
