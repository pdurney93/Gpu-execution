# SPDX-License-Identifier: AGPL-3.0-only
"""Discover local Warp sources without executing model code."""
import ast
from importlib.util import resolve_name
from pathlib import Path
import tokenize


def local(root, name, *, directory=False):
    path = (root / name).resolve(strict=True)
    if directory and path.is_relative_to(root) and path.is_dir():
        return path
    if not path.is_relative_to(root) or not path.is_file() or path.suffix != ".py":
        raise ValueError(f"expected a Python file inside {root}, got {path}")
    return path


def dynamic_imports(nodes, file):
    """Resolve literal importlib calls without invoking an import hook."""
    libraries = set()
    functions = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            libraries.update(a.asname or a.name for a in node.names if a.name == "importlib")
        if isinstance(node, ast.ImportFrom) and not node.level and node.module == "importlib":
            functions.update(a.asname or a.name for a in node.names if a.name == "import_module")
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        builtin = isinstance(fn, ast.Name) and fn.id == "__import__"
        if not (builtin or (isinstance(fn, ast.Name) and fn.id in functions)
                or (isinstance(fn, ast.Attribute) and fn.attr == "import_module"
                    and isinstance(fn.value, ast.Name) and fn.value.id in libraries)):
            continue
        kw = {k.arg: k.value for k in node.keywords}
        name = node.args[0] if node.args else kw.get("name")
        if not isinstance(name, ast.Constant) or not isinstance(name.value, str):
            continue
        target = name.value
        if builtin and (len(node.args) > 4 or "level" in kw):
            continue
        if target.startswith(".") and not builtin:
            package = node.args[1] if len(node.args) > 1 else kw.get("package")
            if isinstance(package, ast.Name) and package.id == "__package__":
                parent = file.parent
                parts = []
                while (parent / "__init__.py").is_file():
                    parts.insert(0, parent.name)
                    parent = parent.parent
                base = ".".join(parts)
            elif isinstance(package, ast.Constant) and isinstance(package.value, str):
                base = package.value
            else:
                continue
            try:
                target = resolve_name(target, base)
            except ImportError:
                continue
        parts = target.split(".")
        if all(part.isidentifier() for part in parts):
            yield parts


def modules(root, entry, search, precisions):
    """Follow ordinary imports, including package initializers, without executing them."""
    pending = [entry]
    seen = set()

    def resolve(bases, parts):
        for base in bases:
            files = []
            for part in parts:
                base = base / part
                init = base / "__init__.py"
                if init.is_file():
                    files.append(init)
                elif base.with_suffix(".py").is_file():
                    files.append(base.with_suffix(".py"))
                    break
                elif not base.is_dir():
                    break
            if files:
                pending.extend(local(root, path) for path in files)
                return

    while pending:
        file = pending.pop()
        if file in seen:
            continue
        seen.add(file)
        with tokenize.open(file) as source:
            tree = ast.parse(source.read(), filename=str(file))
        precisions.update(module_precisions(tree))
        nodes = [node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom, ast.Call))]
        for parts in dynamic_imports(nodes, file):
            resolve(search, parts)
        for node in nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    resolve(search, alias.name.split("."))
            elif isinstance(node, ast.ImportFrom):
                bases = search
                if node.level:
                    if node.level > len(file.relative_to(root).parts):
                        raise ValueError(f"relative import escapes repository in {file}")
                    bases = [file.parents[node.level - 1]]
                prefix = node.module.split(".") if node.module else []
                for alias in node.names:
                    resolve(bases, prefix + ([] if alias.name == "*" else [alias.name]))
    return sorted(seen)


def module_precisions(tree):
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        name, value = node.targets[0], node.value
        if (isinstance(name, ast.Name) and name.id == "WP_FLOAT"
                and isinstance(value, ast.Attribute) and value.attr in ("float32", "float64")
                and isinstance(value.value, ast.Name) and value.value.id in ("wp", "warp")):
            yield value.attr


def discover(root, entry, search, sources=()):
    precisions = set()
    packages = set()
    if sources:
        files = sorted({local(root, s, directory=True) for s in sources})
        for file in files:
            if file.is_dir():
                if (file / "__init__.py").is_file():
                    packages.add(file)
                continue
            with tokenize.open(file) as source:
                text = source.read()
            if "WP_FLOAT" in text:
                precisions.update(module_precisions(ast.parse(text, filename=str(file))))
    else:
        files = modules(root, entry, search, precisions)
    for file in files:
        parent = file.parent
        while root in parent.parents and (parent / "__init__.py").is_file():
            if parent.parent in search:
                packages.add(parent)
                break
            parent = parent.parent
    return files, sorted(packages), "f32" if precisions == {"float32"} else "f64"


def script_sources(entry):
    """Use the script's project boundary, even when launched from another directory."""
    entry = Path(entry).resolve(strict=True)
    root = next((p for p in entry.parents if (p / "pyproject.toml").is_file()
                 or (p / ".git/HEAD").is_file() or (p / ".git").is_file()), entry.parent)
    bases = [entry.parent, entry.parent / "src", root, root / "src"]
    return discover(root, entry, list(dict.fromkeys(bases)))
