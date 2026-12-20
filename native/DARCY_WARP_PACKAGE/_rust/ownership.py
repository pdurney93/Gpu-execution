# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prove which array elements each CPU lane owns before emitting a parallel loop.

A pointwise update or a whole vertical column can be owned by one lane.
Indirect writes and reductions to write-only outputs are replayed in order.
Anything that can observe another lane's writes stays serial. The generated
runtime checks the actual addresses and strides as well as this static plan.
"""

import ast
from collections import Counter, defaultdict
from dataclasses import dataclass

import warp as wp
from warp._src.codegen import Struct


def buffers(code, dtype):
    if isinstance(dtype, wp.array):
        yield code, dtype.dtype
    elif isinstance(dtype, Struct):
        for name, field in dtype.vars.items():
            yield from buffers(code + ".v_" + name, field.type)


def indices(key):
    return key.elts if isinstance(key, ast.Tuple) else [key]


def coordinates(tree, assigned):
    # Only unconditional, unmodified thread indices are proofs of ownership.
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and ast.unparse(stmt.value) == "wp.tid()":
            names = ["v_" + t.id for t in indices(stmt.targets[0])]
            if all(assigned[name] == 1 for name in names):
                return names
    if any(
        isinstance(n, ast.Call) and ast.unparse(n.func) == "wp.tid"
        for n in ast.walk(tree)
    ):
        return ["tid[0]"]
    return []


@dataclass
class Write:
    array: str
    index: str
    rhs: str
    direct: str
    action: str | None


class Access:
    def __init__(self, fn, args):
        self.kernel = isinstance(fn, wp.Kernel)
        self.directions = {"v_" + k for k in getattr(fn, "_linear_directions", ())}
        tree = fn.adj.tree.body[0]
        self.assigned = Counter(
            "v_" + n.id
            for n in ast.walk(tree)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        )
        self.coords = coordinates(tree, self.assigned) if self.kernel else []
        self.parameters = ["v_" + k for k in args]
        self.arrays = dict(
            item for k, t in args.items() for item in buffers("v_" + k, t)
        )
        self.aliases = {}
        self.accesses = set()
        self.writes = []
        self.opaque = False
        self.indirect_structs = set()
        self.signatures = {}
        self.projections = {}
        self.gathers = {}
        self.shifted = {}
        if self.kernel and len(self.coords) == 1:
            self.column_indices(tree, args)

    def column_indices(self, tree, args):
        # Only use projections defined in the outer block. The quotient
        # and remainder together uniquely identify the original flat lane.
        lane = self.coords[0]
        for stmt in tree.body:
            if not isinstance(stmt, ast.Assign) or not isinstance(
                stmt.targets[0], ast.Name
            ):
                continue
            target = "v_" + stmt.targets[0].id
            if self.assigned[target] != 1:
                continue
            expr = stmt.value
            if (
                isinstance(expr, ast.BinOp)
                and isinstance(expr.left, ast.Name)
                and isinstance(expr.right, ast.Name)
            ):
                left, right = "v_" + expr.left.id, "v_" + expr.right.id
                if isinstance(expr.op, ast.Add) and right == lane:
                    left, right = right, left
                if (
                    left != lane
                    or self.assigned[right]
                    or args.get(right[2:]) not in (int, wp.int32)
                ):
                    continue
                if isinstance(expr.op, (ast.FloorDiv, ast.Mod)):
                    self.projections[target] = (right, type(expr.op))
                elif isinstance(expr.op, ast.Add):
                    self.shifted[target] = right
            elif isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Name):
                if "v_" + expr.slice.id != lane:
                    continue
                source = "v_" + ast.unparse(expr.value).replace(".", ".v_")
                if self.arrays.get(source) is wp.int32:
                    self.gathers[target] = source

    def alias(self, target, value, source):
        # A local copy of a structure still points into its original arrays.
        # Resolve only single assignments to immutable array descriptors.
        if not any(buffers("", value.dtype)):
            return
        if not isinstance(target, ast.Name) or not isinstance(value.dtype, Struct):
            self.opaque = True
            return
        name = "v_" + target.id
        if name in self.parameters or self.assigned[name] != 1:
            self.opaque = True
            return
        origin = self.resolve(value.code)
        if (
            self.kernel
            and isinstance(source, ast.Subscript)
            and isinstance(source.value, ast.Name)
            and isinstance(source.slice, ast.Constant)
            and source.slice.value == 0
        ):
            # The heat equation binds a single struct in a device array.
            # Check the live descriptors again on every graph replay.
            parent = origin.split(".get(")[0]
            if parent not in self.arrays:
                self.opaque = True
                return
            self.indirect_structs.add(parent)
            self.arrays.update(buffers(origin, value.dtype))
        self.aliases[name] = origin

    def resolve(self, array):
        root, sep, path = array.partition(".")
        return self.aliases.get(root, root) + sep + path

    def key(self, name):
        if name in self.projections or name in self.shifted or name in self.gathers:
            return name
        if name in self.coords:
            return name
        if name == "tid[0]" and len(self.coords) == 1:
            return self.coords[0]
        if name in self.parameters and not self.assigned[name]:
            return name
        return None

    def touch(self, array, keys, write, nested=False):
        if array not in self.arrays:
            self.opaque = True
        self.accesses.add((array, tuple(self.key(k) for k in keys), write, nested))

    def keys(self, nodes):
        for n in nodes:
            if isinstance(n, ast.Name):
                yield "v_" + n.id
            elif isinstance(n, ast.Call) and ast.unparse(n) == "wp.tid()":
                yield "tid[0]"
            else:
                yield None

    def owner(self, positions):
        # For example, with (j,i)=tid(), a[k,j,i] belongs to (j,i) for
        # every k. Aliases must agree on the projection as well as the layout.
        if all(name in positions for name in self.coords):
            sig = ("direct", *(positions.index(name) for name in self.coords))
        else:
            for pos, name in enumerate(positions):
                if name in self.shifted:
                    sig = ("shift", self.shifted[name], pos)
                    break
                if name in self.projections:
                    divisor, op = self.projections[name]
                    if op is ast.FloorDiv:
                        other = next(
                            (
                                i
                                for i, key in enumerate(positions)
                                if self.projections.get(key) == (divisor, ast.Mod)
                            ),
                            None,
                        )
                        if other is not None:
                            sig = ("column", divisor, pos, other)
                            break
            else:
                return 0
        return self.signatures.setdefault(sig, len(self.signatures) + 1)

    def split_rows(self, array, writes):
        # Land routing reads lake rows and writes its own block farther
        # down the same ledger. Check every live gather index, including
        # during replay, rather than assuming a particular network layout.
        accesses = [(keys, write) for a, keys, write, _ in self.accesses if a == array]
        if any(not keys for keys, _ in accesses):
            return None
        offsets = {self.shifted.get(keys[0]) for keys, write in accesses if write}
        sources = {self.gathers.get(keys[0]) for keys, write in accesses if not write}
        if (
            len(offsets) != 1
            or None in offsets
            or None in sources
            or not sources
            or sources & writes
        ):
            return None
        offset = offsets.pop()
        return [
            f"args.{source}.outside(shape[0], args.{offset})"
            for source in sorted(sources)
        ]

    def read(self, array, keys):
        self.touch(self.resolve(array), self.keys(keys), False)

    def store(self, array, keys, index, rhs, direct, action=None):
        array = self.resolve(array)
        self.touch(array, self.keys(keys), True)
        self.writes.append(Write(array, index, rhs, direct, action))
        if not self.kernel:
            return direct
        return f"@store{len(self.writes) - 1}@"

    def helper(self, callee, args):
        # Follow scalar indices and array arguments across Warp functions.
        # This proves, for example, that a wave helper touches only its own
        # column even though it writes several entries in that column.
        self.opaque |= callee.opaque
        bindings = dict(zip(callee.parameters, (v.code for v in args), strict=True))
        for source, keys, write, _ in callee.accesses:
            root, sep, path = source.partition(".")
            if root not in bindings:
                self.opaque = True
                continue
            array = self.resolve(bindings[root] + sep + path)
            self.touch(array, (bindings.get(k) for k in keys), write, True)

    def plan(self, rank, reverse):
        if self.opaque or not self.coords or len(self.coords) != rank:
            return None
        axes = defaultdict(set)
        writes, reads, delegated = set(), set(), set()
        for a, keys, write, nested in self.accesses:
            axes[a].add(self.owner(keys))
            (writes if write else reads).add(a)
            if write and nested:
                delegated.add(a)
        if not writes or writes & self.indirect_structs:
            return None
        owners = {a: next(iter(s)) if len(s) == 1 else 0 for a, s in axes.items()}
        # Active::set reads the seed. Active::get records the gradient
        # target. Neither may observe another stencil's deferred update.
        if reverse and (
            writes & reads or any(self.arrays[a] is not wp.float64 for a in writes)
        ):
            return None
        guards = []
        guarded = set()
        if not reverse:
            for a in sorted((writes & reads) | delegated):
                if not owners[a]:
                    checks = self.split_rows(a, writes)
                    if not checks:
                        return None
                    guarded.add(a)
                    guards.extend(checks)
        regions = []
        for array, dtype in self.arrays.items():
            if reverse:
                if array not in self.directions:
                    regions.append(f"args.{array}.region(false, 0)")
                if dtype is wp.float64:
                    # Forward writes take a read-only seed in reverse mode.
                    flag = "false" if array in writes else "true"
                    regions.append(f"adj.{array}.region({flag}, 0)")
            else:
                flag = "true" if array in writes else "false"
                regions.append(f"args.{array}.region({flag}, {owners.get(array, 0)})")
        ordered = {a for a in writes if not owners[a] and a not in guarded}
        guard = "independent(&[" + ", ".join(regions) + "])"
        for parent in sorted(self.indirect_structs):
            guard = f"args.{parent}.shape[0] > 0 && !args.{parent}.data.is_null() && {guard}"
        return " && ".join([guard, *guards]), ordered

    def emit(self, module, body, params, rank):
        plan = self.plan(rank, module.reverse)
        guard, ordered = plan or ("false", set())
        variants, arms = [], []
        for i, w in enumerate(self.writes):
            text = w.direct
            if not module.reverse and w.array in ordered:
                # One variant per instruction preserves interleaved operations
                # on the same destination, including multiple atomic kinds.
                ty = module.ty(self.arrays[w.array])
                variants.append(f"W{i}(*mut {ty}, {ty})")
                if w.action:
                    update = f"let old=ptr.read_unaligned(); ptr.write_unaligned({w.action});"
                else:
                    update = "ptr.write_unaligned(rhs);"
                arms.append(f"Effect::W{i}(ptr, rhs) => unsafe {{ {update} }}")
                text = (
                    f"if let Some(out) = log.as_mut() {{ "
                    f"out.push(Effect::W{i}(args.{w.array}.ptr({w.index}), {w.rhs})); "
                    f"}} else {{ {w.direct}; }}"
                )
            body = body.replace(f"@store{i}@", text)
        lane = f"{params}\n{body}"
        if module.reverse:
            lane = f"transpose(log, || {{ {lane} }})"
        if plan is None:
            local = "let log = None;" if module.reverse else ""
            return "serial", f"launch(shape, |tid| {{ {local} {lane} }})"
        if module.reverse:
            kind, mode, decl, commit = "transpose", 2, "", "accumulate"
        elif variants:
            kind, mode = "ordered", 1
            decl = "enum Effect { " + ", ".join(variants) + " }"
            commit = "|event| match event { " + ", ".join(arms) + " }"
        else:
            kind, mode, decl, commit = "direct", 0, "", "|_: ()| {}"
        return (
            kind,
            f"""{decl}
    execute::<{rank},_>(shape, team, {mode}, || {guard}, |tid, mut log| {{
        {lane}
    }}, {commit})""",
        )
