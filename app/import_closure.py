"""Resolve which local modules a bundle entry point actually needs.

Chloe's ruling, build review 1: "Neither declared nor parsed alone - compute both, fail on
disagreement. Parse for the closure (transitive, from the entry point), declared list as the
manifest of record."

Why the parse must be transitive AND depth-independent: `agents.py` imports `transcript`
INSIDE A FUNCTION (it is imported lazily to keep the import graph acyclic). A top-level-only
parse misses it. This resolver walks every `ast.Import`/`ast.ImportFrom` node in the file,
whatever its depth, which is what catches that case.

Why it cross-checks instead of trusting the parse: a genuinely dynamic import -
`importlib.import_module("agentstate")`, `__import__`, a name held in a string - cannot be
resolved by reading source. The declared list names those; a module named but not parsed is
reported so a human adjudicates, rather than being silently omitted.
"""
import ast
import sys
from pathlib import Path


def local_modules_in(path):
    """Every module name this file imports, at ANY depth, including inside functions."""
    src = Path(path).read_text(encoding="utf-8", errors="replace")
    names = set()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return names
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                names.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.level == 0:
                names.add(node.module.split(".")[0])
    return names


def closure(entry, root, known):
    """The transitive set of `known` modules reachable from `entry`.

    `known` is the candidate universe (the .py files beside the entry). A name outside it is
    treated as stdlib or third-party and ignored here - the dependency floor is a separate
    check, because a bundle can import fine on the build box and die on the owner's.
    """
    root = Path(root)
    seen, stack = set(), [entry]
    while stack:
        mod = stack.pop()
        if mod in seen or mod not in known:
            continue
        seen.add(mod)
        p = root / (mod + ".py")
        if not p.is_file():
            continue
        for dep in local_modules_in(p):
            if dep in known and dep not in seen:
                stack.append(dep)
    return seen


def diff(declared, derived):
    """Both directions. Each disagreement is fatal for a different reason.

    derived-not-declared  -> a new module was written and the list was not updated. This is
                             the exact failure the build had (five modules never listed).
    declared-not-derived  -> either a dynamic import the parse cannot see (legitimate, add it
                             to the allowlist with a reason) or dead weight shipping to users
                             (remove it). A human decides; the build does not guess.
    """
    declared, derived = set(declared), set(derived)
    return {"missing_from_list": sorted(derived - declared),
            "not_reachable": sorted(declared - derived)}


def main(argv):
    if len(argv) < 3:
        print("usage: import_closure.py <entry-module> <root-dir> [declared,comma,list]")
        return 2
    entry, root = argv[1], argv[2]
    known = {p.stem for p in Path(root).glob("*.py")}
    got = closure(entry, root, known)
    print("closure of %s: %s" % (entry, ", ".join(sorted(got)) or "(none)"))
    if len(argv) > 3:
        declared = [x for x in argv[3].split(",") if x]
        d = diff(declared, got)
        for k, v in d.items():
            print("%-18s %s" % (k, v or "none"))
        return 0 if not any(d.values()) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
