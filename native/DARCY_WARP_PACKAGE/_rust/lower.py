# SPDX-License-Identifier: AGPL-3.0-or-later
"""Lower the numerical subset used by DarcyWarp to typed, ordinary Rust.

The installed DarcyWarp source is the only input. Use Warp's resolved annotations
(including the actual array precision for overloads), never its C++ code or JIT.
Unsupported syntax is a compilation error. Keep the emitted code readable in the
cache so equations and casts can be inspected alongside the Python definitions.
"""

import ast
import ctypes
import math
from pathlib import Path
from typing import Any, NamedTuple

import warp as wp
from warp._src.codegen import Struct
from warp._src.types import array_t

from .ownership import Access, indices

SCALAR = {
    bool: "bool",
    wp.bool: "bool",
    int: "i32",
    wp.int32: "i32",
    wp.int64: "i64",
    wp.uint64: "u64",
    float: "f32",
    wp.float32: "f32",
    wp.float64: "f64",
}
OPERATORS = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "/",
    ast.Mod: "%",
    ast.BitAnd: "&",
    ast.BitXor: "^",
    ast.LShift: "<<",
    ast.RShift: ">>",
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
}


class Value(NamedTuple):
    code: str
    dtype: object


def vector(t):
    return hasattr(t, "_wp_scalar_type_")


def layout(name, ctype):
    """Fail at compile time if the local Rust and Python ABI differ."""
    checks = [f"size_of::<{name}>() == {ctypes.sizeof(ctype)}"]
    checks.extend(
        f"offset_of!({name}, {field}) == {getattr(ctype, k).offset}"
        for k, _ in ctype._fields_
        for field in [k if ctype is array_t else "v_" + k]
    )
    return "\n".join(f"const _: () = assert!({c});" for c in checks)


def arg_layout(name, args):
    def ctype(t):
        if isinstance(t, wp.array):
            return array_t
        if isinstance(t, Struct):
            return t.ctype
        return t if vector(t) else t._type_

    fields = [(k, ctype(t)) for k, t in args.items()]
    packed = type("Parameters", (ctypes.Structure,), {"_fields_": fields})
    return layout("Args_" + name, packed)


class Module:
    def __init__(self, reverse=False):
        self.reverse = reverse
        self.defs = [
            Path(__file__).with_name("cpu.rs").read_text(),
            layout("Array<i32>", array_t),
            Path(__file__).with_name("parallel.rs").read_text(),
        ]
        if reverse:
            self.defs.append(Path(__file__).with_name("reverse.rs").read_text())
        self.structs = {}
        self.functions = {}
        self.ranks = {}
        self.plans = {}

    def ty(self, t):
        if t is None:
            return "()"
        if isinstance(t, tuple) and len(t) == 1:
            return f"[{self.ty(t[0])};1]"
        if isinstance(t, tuple):
            return "(" + ",".join(map(self.ty, t)) + ")"
        if self.reverse and t is wp.float64:
            return "Real"
        if isinstance(t, wp.array):
            if self.reverse and t.dtype is wp.float64:
                return "Active"
            return f"Array<{self.ty(t.dtype)}>"
        if isinstance(t, Struct):
            if t not in self.structs:
                name = f"S{len(self.structs)}_{t.key}"
                self.structs[t] = name
                fields = ",\n".join(
                    f"v_{key}: {self.ty(v.type)}" for key, v in t.vars.items()
                )
                self.defs.extend(
                    [
                        f"#[repr(C)] #[derive(Clone, Copy, Default)] struct {name} {{ {fields} }}",
                        layout(name, t.ctype),
                    ]
                )
            return self.structs[t]
        if vector(t):
            return f"[{self.ty(t._wp_scalar_type_)}; {t._length_}]"
        return SCALAR[t]

    def function(self, fn, types):
        key = (fn, tuple(map(self.ty, types)))
        if key not in self.functions:
            name = f"f{len(self.functions)}_{fn.func.__name__}"
            self.functions[key] = None
            args = {
                k: t if isinstance(t, wp.array) and t.dtype is not Any else actual
                for (k, t), actual in zip(fn.input_types.items(), types, strict=True)
            }
            emitter = Function(self, fn, args)
            body = emitter.body()
            params = ", ".join(f"mut v_{k}: {self.ty(t)}" for k, t in args.items())
            ty = self.ty(emitter.result)
            self.defs.append(f"fn {name}({params}) -> {ty} {{\n{body}\n}}")
            self.functions[key] = name, emitter.result, emitter.access
        return self.functions[key]

    def kernel(self, kernel, types):
        """Emit a checked launch entry point and its graph callback."""
        args = dict(zip(kernel.adj.arg_types, types, strict=True))
        emitter = Function(self, kernel, args)
        body = emitter.body()
        name = f"dw_{len(self.defs)}_{kernel.func.__name__}"
        rank = emitter.rank
        self.ranks[kernel] = rank
        if self.reverse:
            return self.adjoint(name, args, body, kernel, emitter)
        fields = ", ".join(f"v_{k}: {self.ty(t)}" for k, t in args.items())
        params = "\n".join(f"let mut v_{k} = args.v_{k};" for k in args)
        self.plans[kernel], execution = emitter.access.emit(self, body, params, rank)
        self.defs.append(f"""
// {kernel.func.__module__}.{kernel.func.__name__}
#[repr(C)]
#[derive(Clone,Copy)]
pub struct Args_{name} {{ {fields} }}
{arg_layout(name, args)}
#[no_mangle]
pub unsafe extern "C" fn {name}(shape: &[i32; 4], args: &Args_{name}, team: *const Team) -> i32 {{
    {execution}
}}
// Warp's CPU command stream stores a rank-specific launch shape and a
// contiguous argument block, both potentially unaligned during replay.
#[no_mangle]
pub unsafe extern "C" fn {name}_graph(bounds: *const i32, block: *const Args_{name}) {{
    let mut shape = [1; 4];
    shape[..{rank}].copy_from_slice(&bounds.cast::<[i32; {rank}]>().read_unaligned());
    if {name}(&shape, &block.read_unaligned(), GRAPH_TEAM.with(|slot| slot.get())) != 0 {{
        FAILED.with(|f| f.set(true));
    }}
}}""")
        return name

    def adjoint(self, name, args, body, kernel, emitter):
        # The Python argument block always has the ordinary primal ABI.
        abi = Module()
        fields = ", ".join(f"v_{k}: {abi.ty(t)}" for k, t in args.items())
        params = []
        for key, t in args.items():
            value = f"args.v_{key}"
            if t is wp.float64:
                value = f"Real::constant({value})"
            elif isinstance(t, wp.array) and t.dtype is wp.float64:
                zero = "true" if "v_" + key in emitter.access.directions else "false"
                value = f"Active {{primal:{value}, adjoint:adj.v_{key}, zero:{zero}}}"
            params.append(f"let mut v_{key} = {value};")
        self.plans[kernel], execution = emitter.access.emit(
            self, body, " ".join(params), emitter.rank
        )
        self.defs.append(f"""
#[repr(C)]
pub struct Args_{name} {{ {fields} }}
{arg_layout(name, args)}
#[no_mangle]
pub unsafe extern "C" fn {name}(shape: &[i32; 4], args: &Args_{name}, adj: &Args_{name}, team: *const Team) -> i32 {{
    {execution}
}}""")
        return name

    def source(self):
        return "\n".join(self.defs) + "\n"


class Function:
    def __init__(self, module, fn, args):
        self.mod = module
        self.fn = fn
        self.args = args
        self.locals = dict(args)
        self.access = Access(fn, args)
        self.ignored = None
        self.env = dict(fn.func.__globals__)
        self.env.update(
            zip(
                fn.func.__code__.co_freevars,
                (x.cell_contents for x in fn.func.__closure__ or ()),
            )
        )
        self.result = None
        self.lines = []
        self.level = 1
        self.rank = 1

    def body(self):
        self.block(self.fn.adj.tree.body[0].body)
        declarations = [
            f"    let mut v_{k}: {self.mod.ty(t)} = Default::default();"
            for k, t in self.locals.items()
            if k not in self.args
        ]
        return "\n".join(declarations + self.lines)

    def emit(self, line):
        self.lines.append("    " * self.level + line)

    def block(self, nodes):
        for node in nodes:
            try:
                self.statement(node)
            except Exception as exc:
                raise ValueError(
                    f"{self.fn.func.__module__}.{self.fn.func.__name__} "
                    f"line {node.lineno}: {ast.unparse(node)[:130]}"
                ) from exc

    def statement(self, n):
        if isinstance(n, ast.Expr):
            if not isinstance(n.value, ast.Constant):
                self.ignored = n.value
                self.emit(self.expr(n.value).code + ";")
                self.ignored = None
        elif isinstance(n, ast.Assign):
            (target,) = n.targets
            if isinstance(target, ast.Tuple) and ast.unparse(n.value) == "wp.tid()":
                self.rank = len(target.elts)
                self.assign(
                    target,
                    Value(
                        "("
                        + ",".join(f"tid[{i}]" for i in range(len(target.elts)))
                        + ")",
                        (int,) * len(target.elts),
                    ),
                )
            else:
                self.assign(target, self.expr(n.value), n.value)
        elif isinstance(n, ast.AugAssign):
            if self.accumulate(n):
                return
            self.assign(
                n.target, self.binary(n.op, self.expr(n.target), self.expr(n.value))
            )
        elif isinstance(n, ast.Return):
            if n.value is None:
                self.emit("return;")
            else:
                val, self.result = self.expr(n.value)
                self.emit(f"return {val};")
        elif isinstance(n, (ast.Break, ast.Continue)):
            self.emit("break;" if isinstance(n, ast.Break) else "continue;")
        elif isinstance(n, (ast.If, ast.For, ast.While)):
            if isinstance(n, ast.For):
                if ast.unparse(n.iter.func) != "range":
                    raise TypeError("Rust kernel loops require range()")
                a = [self.expr(v).code for v in n.iter.args]
                if len(a) == 1:
                    a.insert(0, "0")
                if len(a) == 2:
                    a.append("1")
                self.locals[n.target.id] = int
                self.emit(f"for iter in indices({', '.join(a)}) {{")
                self.emit(f"    v_{n.target.id} = iter;")
            else:
                keyword = "if" if isinstance(n, ast.If) else "while"
                self.emit(f"{keyword} {self.boolean(n.test)} {{")
            self.level += 1
            self.block(n.body)
            self.level -= 1
            if n.orelse:
                if not isinstance(n, ast.If):
                    raise TypeError("Loop else clauses are unsupported")
                self.emit("} else {")
                self.level += 1
                self.block(n.orelse)
                self.level -= 1
            self.emit("}")
        else:
            raise TypeError(ast.dump(n))

    def index(self, key):
        items = key.elts if isinstance(key, ast.Tuple) else [key]
        return "[" + ", ".join(f"({self.expr(i).code}) as i32" for i in items) + "]"

    def accumulate(self, n):
        # An indirect += or -= with an independent RHS can be applied in
        # lane order just like a scatter-add. Any other read of this array
        # still participates in the ownership and alias checks.
        target = n.target
        if (
            self.mod.reverse
            or not isinstance(n.op, (ast.Add, ast.Sub))
            or not isinstance(target, ast.Subscript)
        ):
            return False
        arr, t = self.expr(target.value)
        if not isinstance(t, wp.array) or t.dtype not in (wp.float32, wp.float64):
            return False
        index = self.index(target.slice)
        rhs = self.expr(n.value).code
        op = OPERATORS[type(n.op)]
        direct = f"{arr}.set({index}, ({arr}.get({index}) {op} {rhs}))"
        self.emit(
            self.access.store(
                arr, indices(target.slice), index, rhs, direct, f"old {op} rhs"
            )
            + ";"
        )
        return True

    def assign(self, target, value, source=None):
        if isinstance(target, ast.Tuple):
            for t, ty in zip(target.elts, value.dtype, strict=True):
                self.locals[t.id] = ty
            names = ", ".join("v_" + t.id for t in target.elts)
            self.emit(f"({names}) = {value.code};")
            return
        self.access.alias(target, value, source)
        if isinstance(target, ast.Name):
            self.locals[target.id] = value.dtype
        if isinstance(target, ast.Subscript):
            arr, t = self.expr(target.value)
            if isinstance(t, wp.array):
                index = self.index(target.slice)
                direct = f"{arr}.set({index}, {value.code})"
                self.emit(
                    self.access.store(
                        arr, indices(target.slice), index, value.code, direct
                    )
                    + ";"
                )
                return
        self.emit(f"{self.expr(target).code} = {value.code};")

    def boolean(self, n):
        code, t = self.expr(n)
        return code if t in (bool, wp.bool) else f"({code} != 0)"

    def binary(self, op, l, r):
        if isinstance(op, ast.Pow):
            return Value(f"({l.code}).powf({r.code})", l.dtype)
        symbol = OPERATORS[type(op)]
        if vector(l.dtype) or vector(r.dtype):
            v = l if vector(l.dtype) else r
            x = "a[i]" if vector(l.dtype) else "a"
            y = "b[i]" if vector(r.dtype) else "b"
            return Value(
                f"({{let a={l.code}; let b={r.code}; std::array::from_fn::<_,{v.dtype._length_},_>"
                f"(|i| {x} {symbol} {y})}})",
                v.dtype,
            )
        return Value(f"({l.code} {symbol} {r.code})", l.dtype)

    def constant(self, x):
        t = type(x)
        if hasattr(x, "value"):
            x = x.value
        if isinstance(x, bool):
            return Value(str(x).lower(), t)
        if isinstance(x, int) and t is int and x > 2**31 - 1:
            t = wp.uint64 if x > 2**63 - 1 else wp.int64
        if self.mod.ty(t) in ("f32", "f64"):
            x = float(x)
            if not math.isfinite(x):
                lit = (
                    "NAN"
                    if math.isnan(x)
                    else ("INFINITY" if x > 0 else "NEG_INFINITY")
                )
                return Value(f"{self.mod.ty(t)}::{lit}", t)
        return Value(f"({x!r}{self.mod.ty(t)})", t)

    def expr(self, n):
        if isinstance(n, ast.Name):
            if n.id in self.locals:
                return Value("v_" + n.id, self.locals[n.id])
            return self.constant(self.env[n.id])
        if isinstance(n, ast.Constant):
            return self.constant(n.value)
        if isinstance(n, ast.Tuple):
            items = list(map(self.expr, n.elts))
            return Value(
                "(" + ",".join(i.code for i in items) + ")",
                tuple(i.dtype for i in items),
            )
        if isinstance(n, ast.Attribute):
            if isinstance(n.value, ast.Name) and n.value.id not in self.locals:
                return self.constant(getattr(self.env[n.value.id], n.attr))
            code, t = self.expr(n.value)
            if n.attr == "shape":
                return Value(f"{code}.shape", wp.vec4i)
            return Value(f"{code}.v_{n.attr}", t.vars[n.attr].type)
        if isinstance(n, ast.Subscript):
            code, t = self.expr(n.value)
            if isinstance(t, wp.array):
                self.access.read(code, indices(n.slice))
                return Value(f"{code}.get({self.index(n.slice)})", t.dtype)
            return Value(
                f"{code}[({self.expr(n.slice).code}) as usize]",
                t[0] if isinstance(t, tuple) else t._wp_scalar_type_,
            )
        if isinstance(n, ast.Compare):
            terms = [self.expr(i) for i in [n.left, *n.comparators]]
            promote = not self.mod.reverse and any(i.dtype is wp.float64 for i in terms)
            parts = [
                f"({i.code} as f64)"
                if promote and i.dtype in (float, wp.float32)
                else i.code
                for i in terms
            ]
            conditions = [
                f"({parts[i]} {OPERATORS[type(o)]} {parts[i + 1]})"
                for i, o in enumerate(n.ops)
            ]
            return Value("(" + " && ".join(conditions) + ")", bool)
        if isinstance(n, ast.BoolOp):
            sep = " && " if isinstance(n.op, ast.And) else " || "
            return Value("(" + sep.join(map(self.boolean, n.values)) + ")", bool)
        if isinstance(n, ast.UnaryOp):
            if isinstance(n.op, ast.Not):
                return Value(f"(!{self.boolean(n.operand)})", bool)
            a, t = self.expr(n.operand)
            if vector(t):
                return Value(f"({a}).map(|x| -x)", t)
            return Value(f"(-{a})", t)
        if isinstance(n, ast.IfExp):
            a, t = self.expr(n.body)
            return Value(
                f"(if {self.boolean(n.test)} {{ {a} }} else {{ {self.expr(n.orelse).code} }})",
                t,
            )
        if isinstance(n, ast.BinOp):
            return self.binary(n.op, self.expr(n.left), self.expr(n.right))
        if isinstance(n, ast.Call):
            return self.call(n)
        raise TypeError(ast.dump(n))

    def call(self, n):
        name = ast.unparse(n.func)
        if name == "wp.static":
            return self.expr(n.args[0])
        if name == "wp.tid":
            return Value("tid[0]", int)
        if name == "wp.tile_store":
            dest = n.args[0]
            # On CPU tile width is one. A row view can be the destination.
            offset = n.keywords[0].value
            if isinstance(dest, ast.Subscript):
                offset = ast.Tuple(elts=[dest.slice, offset])
                dest = dest.value
            array = self.expr(dest).code
            index = self.index(offset)
            rhs = self.expr(n.args[1]).code + "[0]"
            direct = f"{array}.set({index}, {rhs})"
            return Value(
                self.access.store(array, indices(offset), index, rhs, direct), None
            )
        args = list(map(self.expr, n.args))
        codes = [a.code for a in args]
        joined = ", ".join(codes)
        x, t = args[0] if args else ("", None)
        if name == "wp.tile":
            return Value(f"[{x}]", (t,))
        if name in ("wp.tile_sum", "wp.tile_max"):
            return args[0]
        if name.startswith("wp.atomic_"):
            width = 2 if name == "wp.atomic_cas" else 1
            index = "[" + ",".join(codes[1:-width]) + "]"
            op = name[10:]
            keys = n.args[1:-width]
            if n is not self.ignored or op == "cas":
                self.access.opaque = True
            if self.mod.reverse:
                if op != "add":
                    raise NotImplementedError(
                        "Only scatter-add occurs in the transpose maps"
                    )
                direct = f"{x}.set({index}, {codes[-1]})"
                return Value(self.access.store(x, keys, index, codes[-1], direct), None)
            action = {
                "min": "old.min(rhs)",
                "max": "old.max(rhs)",
                "add": "old + rhs",
                "sub": "old - rhs",
                "or": "old | rhs",
                "cas": f"if old == {codes[-2]} {{ rhs }} else {{ old }}",
            }[op]
            if vector(t.dtype) and op == "add":
                action = "std::array::from_fn(|i| old[i] + rhs[i])"
            direct = f"({{let rhs={codes[-1]}; {x}.update({index}, |old| {action})}})"
            return Value(
                self.access.store(x, keys, index, codes[-1], direct, action), t.dtype
            )
        if name in (
            "wp.min",
            "wp.max",
            "wp.pow",
            "wp.abs",
            "wp.floor",
            "wp.sqrt",
            "wp.exp",
            "wp.log",
            "wp.cos",
            "wp.sin",
            "wp.isfinite",
            "wp.isnan",
            "wp.isinf",
        ):
            op = name[3:]
            method = {
                "log": "ln",
                "pow": "powf",
                "isfinite": "is_finite",
                "isnan": "is_nan",
                "isinf": "is_infinite",
            }.get(op, op)
            return Value(
                f"({x}).{method}({', '.join(codes[1:])})",
                bool if op.startswith("is") else t,
            )
        if name == "wp.clamp":
            return Value(f"({x}).max({codes[1]}).min({codes[2]})", t)
        if name == "wp.sign" and self.mod.reverse:
            return Value(f"{x}.sign()", t)
        if name == "wp.sign":
            return Value(
                f"(if {x} < 0.0 {{ -1.0{self.mod.ty(t)} }} else {{ 1.0{self.mod.ty(t)} }})",
                t,
            )
        if name == "wp.dot":
            return Value(f"dot({joined})", t._wp_scalar_type_)
        if name == "wp.where":
            return Value(
                f"(if {x} {{ {codes[1]} }} else {{ {codes[2]} }})", args[1].dtype
            )
        if name == "bool":
            return Value(self.boolean(n.args[0]), bool)
        if name == "int":
            fn = int
        elif isinstance(n.func, ast.Name):
            fn = self.env[name]
        elif name.endswith(".dtype"):
            fn = self.expr(n.func.value).dtype.dtype
        elif isinstance(n.func, ast.Call) and ast.unparse(n.func.func) == "type":
            fn = self.expr(n.func.args[0]).dtype
        else:
            fn = getattr(self.env[n.func.value.id], n.func.attr)
        if fn in SCALAR:
            if self.mod.reverse and fn is wp.float64:
                if t is wp.float64:
                    return args[0]
                if isinstance(n.args[0], ast.Constant):
                    x = repr(float(n.args[0].value))
                elif isinstance(n.args[0], ast.UnaryOp) and isinstance(
                    n.args[0].operand, ast.Constant
                ):
                    x = repr(-float(n.args[0].operand.value))
                else:
                    x = f"({x} as f64)"
                return Value(f"Real::constant({x})", fn)
            ty = self.mod.ty(fn)
            if isinstance(n.args[0], ast.Constant) and isinstance(
                n.args[0].value, float
            ):
                return Value(f"({n.args[0].value!r}{ty})", fn)
            if (
                isinstance(n.args[0], ast.UnaryOp)
                and isinstance(n.args[0].operand, ast.Constant)
                and isinstance(n.args[0].operand.value, float)
            ):
                return Value(f"(-{n.args[0].operand.value!r}{ty})", fn)
            if t in (bool, wp.bool) and ty in ("f32", "f64"):
                x = f"({x} as u8)"
            return Value(f"({x} as {ty})", fn)
        if vector(fn):
            if len(args) <= 1:
                return Value(f"[{x or 'Default::default()'}; {fn._length_}]", fn)
            return Value(f"[{joined}]", fn)
        if isinstance(fn, Struct):
            fields = [f"v_{key}: {code}" for key, code in zip(fn.vars, codes)]
            if len(fields) < len(fn.vars):
                fields.append("..Default::default()")
            return Value(f"({self.mod.ty(fn)} {{ {', '.join(fields)} }})", fn)
        if name == "_route_level_barrier" and fn.func.__module__.endswith(
            ".sfr_kernels"
        ):
            # The original function only contains a CUDA __syncwarp().
            return Value("()", None)
        for key in list(fn.input_types)[len(args) :]:
            value = self.constant(fn.defaults[key])
            args.append(value)
            joined += ", " + value.code
        ident, ty, access = self.mod.function(fn, [a.dtype for a in args])
        self.access.helper(access, args)
        return Value(f"{ident}({joined})", ty)
