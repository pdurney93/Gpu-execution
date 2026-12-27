# SPDX-License-Identifier: AGPL-3.0-only
"""Collect source declarations for explicitly constructed Warp kernels."""
import ast
import inspect
import textwrap
from functools import lru_cache
from types import SimpleNamespace


@lru_cache(None)
def get_module(name):
    return SimpleNamespace(name=name, options={})


class _FunctionType(type):
    def __instancecheck__(cls, value):
        return getattr(value, "_warp_function", False) is True


class Function(metaclass=_FunctionType):
    def __new__(cls, func, key=None, namespace="", module=None, source=None, defaults=None):
        previous = func.__globals__.get(func.__name__)
        if (source is None and isinstance(previous, Function)
                and previous.__module__ == func.__module__
                and previous.__qualname__ == func.__qualname__
                and previous.__code__.co_firstlineno < func.__code__.co_firstlineno):
            func._warp_overloads = (*getattr(previous, "_warp_overloads", ()), previous)
        func._warp_function = True
        func.func = func
        func.key = key or func.__name__
        func.source = source
        return func


def collect(function, name, source):
    """Resolve the actual helper objects referenced by each private namespace."""
    import numpy as np
    definitions = []
    emitted = {}
    active = set()

    def visit(fn, alias, code, kind):
        if alias in emitted:
            if emitted[alias] is not fn:
                raise NotImplementedError(f"Ambiguous generated declaration {alias}")
            return
        if alias in active:
            raise NotImplementedError("Recursive generated declarations")
        active.add(alias)
        if code is None:
            code = inspect.getsource(fn)
        tree = ast.parse(textwrap.dedent(code))
        if len(tree.body) != 1 or not isinstance(tree.body[0], (ast.FunctionDef, ast.ClassDef)):
            raise ValueError("Expected a single kernel, function or struct declaration")
        node = tree.body[0]
        if kind == "kernel" and (node.name != alias or fn.__name__ != alias):
            raise ValueError("Generated kernel key does not match its definition")
        scope = vars(inspect.getmodule(fn)) if kind == "struct" else fn.__globals__
        # Generated tangents may declare a constant zero inside a branch
        # and use it at the merge. Hoist only a single typed zero binding.
        if isinstance(node, ast.FunctionDef):
            params = {p.arg for p in node.args.args}
            stores = [n.id for n in ast.walk(node) if isinstance(n, ast.Name)
                      and isinstance(n.ctx, ast.Store)]
            initial = []
            for stmt in ast.walk(node):
                if not isinstance(stmt, ast.Assign) or stmt in node.body or len(stmt.targets) != 1:
                    continue
                dest = stmt.targets[0]
                if not isinstance(dest, ast.Name) or dest.id in params or stores.count(dest.id) != 1:
                    continue
                value = stmt.value
                while (isinstance(value, ast.Call) and len(value.args) == 1 and not value.keywords
                       and (ast.unparse(value.func) in ("wp.float64", "wp.float32")
                            or (isinstance(value.func, ast.Name)
                                and any(scope.get(value.func.id) is t for t in (np.float32, np.float64))))):
                    value = value.args[0]
                if value is not stmt.value and isinstance(value, ast.Constant) and value.value == 0:
                    initial.append(stmt)
            node.body[:0] = initial
        node.name = alias
        node.decorator_list = []
        for item in ast.walk(node):
            if not isinstance(item, ast.Name) or not isinstance(item.ctx, ast.Load):
                continue
            ref = item.id
            value = scope.get(ref)
            native = getattr(value, "_native_declaration", None)
            if inspect.isfunction(native):
                if ref not in emitted:
                    tree = ast.parse(textwrap.dedent(inspect.getsource(native)))
                    declaration, = tree.body
                    declaration.name = ref
                    definitions.append(ast.unparse(declaration))
                    emitted[ref] = native
            elif isinstance(value, Function):
                if ref not in emitted and ref not in active:
                    for overload in getattr(value, "_warp_overloads", ()):
                        visit(overload, ref, overload.source, "func")
                        del emitted[ref]
                visit(value.func, ref, value.source, "func")
            elif isinstance(value, type) and getattr(value, "__warp_record__", False):
                visit(value, ref, None, "struct")
            elif ref.isupper() and value is not None and ref not in emitted:
                if isinstance(value, (np.float32, np.float64)):
                    ty = type(value).__name__
                    definitions.append(f"{ref} = wp.constant(wp.{ty}({value.item()!r}))")
                    emitted[ref] = value
                elif type(value) in (int, float, bool):
                    definitions.append(f"{ref} = {value!r}")
                    emitted[ref] = value
                elif isinstance(value, type) and value.__name__ in ("float32", "float64", "int32"):
                    definitions.append(f"{ref} = wp.{value.__name__}")
                    emitted[ref] = value
        active.remove(alias)
        emitted[alias] = fn
        definitions.append(f"@wp.{kind}\n{ast.unparse(node)}")

    visit(function, name, source, "kernel")
    return "import warp as wp\n" + "\n".join(definitions)


def record_layout(columns):
    """Resolve ABI byte offsets without materializing Python objects on the device."""
    import numpy as np
    layout = np.dtype(list(columns.items()), align=True)
    fields = {name: SimpleNamespace(offset=layout.fields[name][1]) for name in columns}
    return SimpleNamespace(**fields), layout.itemsize
