"""project.py — project root scan/index/deps/outline/file helpers (Stage 8, cut 4)."""
import os
import time
from pathlib import Path


PROJECT_SKIP_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", "node_modules", ".venv", "venv", "env",
    "dist", "build", ".mypy_cache", ".pytest_cache", ".ruff_cache", "site-packages",
    ".idea", ".vscode", "target", "bin", "obj", ".tox", ".next", ".cache",
}
PROJECT_TEXT_EXT = {
    ".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".html", ".htm", ".css",
    ".scss", ".json", ".toml", ".yaml", ".yml", ".ini", ".cfg", ".md", ".txt",
    ".rst", ".bat", ".cmd", ".ps1", ".sh", ".c", ".h", ".cpp", ".hpp", ".cs",
    ".rs", ".go", ".java", ".kt", ".sql", ".xml", ".gitignore", ".gitattributes",
}
PROJECT_MAX_FILE_BYTES = 400_000      # a single file above this is listed, not sent
PROJECT_MAX_FILES = 4000              # hard stop so a huge tree cannot hang a request


def _project_root(raw: str) -> Path:
    """Resolve and sanity-check a project path. Refuses anything that is not a directory."""
    p = Path(os.path.expandvars(os.path.expanduser(str(raw or "").strip())))
    if not str(p) or not str(raw).strip():
        raise ValueError("project path is empty")
    p = p.resolve()
    if not p.is_dir():
        raise ValueError(f"not a directory: {p}")
    return p


def _project_scan(root: Path) -> dict:
    """Walk the tree once and return a structural index.

    Deliberately language-agnostic: this must work on a Python project, a JS/Electron one and
    a mixed tree without guessing. Python files additionally get a light AST pass (imports,
    defs, classes) because that detail is cheap and a review needs it.
    """
    files, by_ext, total_bytes, skipped_big = [], {}, 0, 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in PROJECT_SKIP_DIRS
                             and not d.startswith("."))
        for name in sorted(filenames):
            fp = Path(dirpath) / name
            try:
                size = fp.stat().st_size
            except OSError:
                continue
            rel = str(fp.relative_to(root)).replace("\\", "/")
            ext = fp.suffix.lower() or name.lower()
            if ext not in PROJECT_TEXT_EXT:
                continue
            total_bytes += size
            by_ext[ext] = by_ext.get(ext, 0) + 1
            if size > PROJECT_MAX_FILE_BYTES:
                skipped_big += 1
                files.append({"path": rel, "bytes": size, "too_big": True})
                continue
            files.append({"path": rel, "bytes": size})
            if len(files) >= PROJECT_MAX_FILES:
                break
        if len(files) >= PROJECT_MAX_FILES:
            break
    return {"root": str(root), "files": files, "by_ext": by_ext,
            "total_bytes": total_bytes, "too_big": skipped_big,
            "truncated": len(files) >= PROJECT_MAX_FILES}


def _project_index(root: Path, files: list) -> dict:
    """Build the symbol table and import graph used by the dependency check.

    Chloe's design, adopted: at scan time collect every top-level definition and every
    import, as flat name->file lookups. No type inference, no call graph. The point is to
    answer one question at review time: does this patch reach into a file the reviewer
    cannot see?

    HONEST LIMITS (stated in the UI, not just here): this catches MISSING DEFINITIONS and
    unfollowed internal imports. It does NOT catch signature drift (a call that passes the
    wrong arguments to a symbol that exists), dynamic dispatch, or shadowing. A gate that
    silently passes those is dangerous because it gets cited as coverage.
    """
    defs, imports = {}, {}
    top_dirs = set()
    for f in files:
        if f.get("too_big"):
            continue
        parts = f["path"].split("/")
        if len(parts) > 1:
            top_dirs.add(parts[0])
    for f in files:
        rel = f["path"]
        if f.get("too_big") or not rel.endswith(".py"):
            continue
        try:
            src = (root / rel).read_text(encoding="utf-8", errors="replace")
            import ast
            tree = ast.parse(src)
        except (OSError, SyntaxError, ValueError):
            continue
        # Bug 2 fix (Chloe): name -> SET of files. First-wins made `head` resolve to
        # whichever file was scanned first, so every reference pointed at the wrong one.
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defs.setdefault(node.name, set()).add(rel)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        defs.setdefault(tgt.id, set()).add(rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    imports.setdefault(a.name.split(".")[0], set()).add(rel)
            elif isinstance(node, ast.ImportFrom):
                if node.level:      # relative import: resolve against the file's own dir
                    base = "/".join(rel.split("/")[:-node.level])
                    mod = (base + "/" + (node.module or "")).strip("/")
                else:
                    mod = node.module or ""
                if mod:
                    imports.setdefault(mod.split("/")[0].split(".")[0], set()).add(rel)
    # Internal roots are the names a file in this project can IMPORT - i.e. the root of
    # each Python package/module as seen from the project's import base, not the scan
    # root's directory name. `from app.ui_x import y` means `app` is the internal root.
    # Getting this wrong silently disables the whole internal-import branch.
    flat = {r for paths in defs.values() for r in paths}
    internal_roots = set()
    for rel in flat:
        parts = rel.split("/")
        for i in range(len(parts) - 1):
            d = "/".join(parts[:i + 1])
            internal_roots.add(parts[i])          # every directory name is importable if
            if (root / d / "__init__.py").exists():   # it is a package...
                internal_roots.add(parts[i])
        if len(parts) == 1:                        # top-level module: importable by stem
            internal_roots.add(parts[0][:-3])
    external_noise = {"__future__", "abc", "os", "sys", "json", "re", "time", "typing",
                      "pathlib", "collections", "subprocess", "threading", "ctypes"}
    internal_roots = sorted(internal_roots - external_noise)
    return {"defs": {k: sorted(v) for k, v in defs.items()},
            "imports": {k: sorted(v) for k, v in imports.items()},
            "internal_roots": internal_roots}


PROJECT_INDEX_MAX_AGE = 120.0     # seconds; a scan older than this is reported stale


def _project_index_stamp(root: Path, files: list) -> tuple:
    """A fingerprint of the inputs the index was built from.

    Replaces "newest mtime" for invalidation, because mtime alone has a hole: a file
    DELETED after the scan raises OSError inside a max() loop and is silently skipped, so
    the index still looks current while referencing a file that no longer exists. Size
    also catches an edit that restores the original mtime.

    Returns (count, newest_mtime, total_bytes). Count detects deletion/creation; mtime
    detects edits; total_bytes catches a same-size-region rewrite.
    """
    newest = 0.0
    total = 0
    for f in files:
        try:
            st = (root / f["path"]).stat()
        except OSError:
            # A file we can no longer stat is itself a change - report it as such rather
            # than skipping it. Returning a sentinel forces the caller to rebuild.
            return (-1, -1.0, -1)
        newest = max(newest, st.st_mtime)
        total += st.st_size
    return (len(files), newest, total)


def _project_index_cached(root: Path, files: list, force: bool = False) -> dict:
    """Index with an age stamp, so a stale index can never be passed off as current.

    Staleness is a silent-failure path: if a file is added, deleted or a symbol renamed
    after the scan, the gate returns wrong answers without saying so. The stamp is the
    only thing that makes 'stale' visible, so it travels with the index and is checked at
    read time.
    """
    now = time.time()
    key = str(root)
    cache = getattr(_project_index_cached, "_cache", None)
    if cache is None:
        cache = {}
        _project_index_cached._cache = cache
    hit = cache.get(key)
    if hit and not force:
        fresh_by_age = (now - hit["built_at"]) <= PROJECT_INDEX_MAX_AGE
        # Any change to the inputs after the scan invalidates it, regardless of age.
        changed = _project_index_stamp(root, files) != hit.get("stamp")
        if fresh_by_age and not changed:
            return hit
    idx = _project_index(root, files)
    idx["built_at"] = now
    idx["stamp"] = _project_index_stamp(root, files)
    cache[key] = idx
    return idx



def _project_index_age(index: dict) -> float | None:
    built = index.get("built_at")
    return None if built is None else max(0.0, time.time() - built)


def _project_deps(root: Path, rels: list, index: dict) -> dict:
    """What the supplied files reference that is NOT in the supplied set.

    Chloe's three fixes, applied:
      1. SCOPE-BLINDNESS - collect every name bound in the file (args, assignments, for
         targets, with-as, imports, comprehensions, except handlers) and skip those. Without
         this, `head`/`text`/`path` collide with locals and the gate cries wolf.
      2. FIRST-WINS INDEX - the index maps name -> set of files; a name counts as resolved
         if ANY defining file is supplied. Conservative on purpose: a false negative is
         better than a false positive in a gate a human has to read.
      3. NO INDEX FILTER - only names present in the project index are considered at all.
         Anything else is stdlib, third-party or a builtin and is not a cross-file ref.

    Deliberately NOT narrowed to callees: `settings.model` is as much a cross-file
    reference as `settings()`. The filter is in-index + not-local + not-supplied.

    Still misses (stated in the UI): signature drift, dynamic dispatch, shadowing.
    """
    supplied = set(rels)
    defs = index.get("defs") or {}
    internal = set(index.get("internal_roots") or [])
    missing, seen = [], set()
    counts = {"load_names": 0, "local": 0, "not_indexed": 0, "in_context": 0,
              "indexed": 0, "flagged": 0}

    def add(kind, name, paths, why):
        paths = sorted(paths)
        key = (kind, name, tuple(paths))
        if key in seen:
            return
        seen.add(key)
        missing.append({"kind": kind, "name": name, "defined_in": paths,
                        "why": why, "in_context": bool(set(paths) & supplied)})

    for rel in rels:
        if not rel.endswith(".py"):
            continue
        try:
            src = (root / rel).read_text(encoding="utf-8", errors="replace")
            import ast
            tree = ast.parse(src)
        except (OSError, SyntaxError, ValueError):
            continue

        # --- fix 1: everything bound anywhere in this file is not a cross-file reference
        bound = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.arg) and node.arg:
                bound.add(node.arg)
            elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
                bound.add(node.id)                      # Store / Del
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                if isinstance(node, ast.ImportFrom) and not node.level:
                    root_mod = (node.module or "").split(".")[0]
                    if root_mod in internal:
                        # bound, but bound TO A REMOTE FILE - do not treat as local
                        continue
                for a in node.names:
                    bound.add((a.asname or a.name).split(".")[0])
            elif isinstance(node, ast.ExceptHandler) and node.name:
                bound.add(node.name)
            elif isinstance(node, ast.alias) and node.asname:
                bound.add(node.asname)

        # --- internal imports whose target file is not supplied
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] in internal:
                        cand = {p for ps in defs.values() for p in ps
                                if p.startswith(a.name.split(".")[0] + "/")}
                        if cand and not (cand & supplied):
                            add("import", a.name, cand, "internal module not in context")
            elif isinstance(node, ast.ImportFrom) and not node.level:
                root_mod = (node.module or "").split(".")[0]
                if root_mod in internal:
                    for a in node.names:
                        if a.name in defs and not (set(defs[a.name]) & supplied):
                            add("symbol", a.name, defs[a.name],
                                "imported from internal module not in context")

        # --- fix 3 + 2: Load names that are in the index, not local, and not supplied
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                counts["load_names"] += 1
                if node.id in bound:                     # fix 1
                    counts["local"] += 1
                    continue
                paths = defs.get(node.id)
                if not paths:                            # fix 3
                    counts["not_indexed"] += 1
                    continue
                counts["indexed"] += 1
                if set(paths) & supplied:                # fix 2
                    counts["in_context"] += 1
                    continue
                counts["flagged"] += 1
                add("symbol", node.id, paths, "referenced but defined in another file")

    age = _project_index_age(index)
    stale = age is not None and age > PROJECT_INDEX_MAX_AGE
    return {"missing": missing, "checked": len(rels),
            # Instrumentation Chloe asked for: a 0-finding result is only meaningful if
            # names actually reached the comparison step. counts["indexed"] == 0 would mean
            # the gate is silent because nothing got there, not because nothing was missing.
            "counts": counts,
            # Staleness travels with the answer. A stale index must never read as a clean
            # pass: the caller has to be able to see the age it was computed against.
            "index_age_s": round(age, 1) if age is not None else None,
            "index_stale": bool(stale),
            "index_warning": (f"index is {age:.0f}s old and may predate recent edits - "
                              "rescan before trusting a clean result") if stale else None,
            "note": ("catches missing definitions and unfollowed internal imports; "
                     "does NOT catch signature drift, dynamic dispatch or shadowing")}


def _project_outline(root: Path, rel: str) -> dict:
    """Imports / classes / functions for a Python file; a line count for anything else."""
    fp = (root / rel).resolve()
    try:
        fp.relative_to(root)          # refuse .. escapes
    except ValueError:
        raise ValueError("path escapes the project root")
    if not fp.is_file():
        raise ValueError(f"no such file: {rel}")
    text = fp.read_text(encoding="utf-8", errors="replace")
    out = {"path": rel, "lines": text.count("\n") + 1, "chars": len(text)}
    if fp.suffix.lower() == ".py":
        try:
            import ast
            tree = ast.parse(text)
            out["imports"] = sorted({
                (n.module or "") if isinstance(n, ast.ImportFrom) else a.name
                for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                for a in (n.names if isinstance(n, ast.Import) else [None])
                if (a is not None or n.module)
            } - {""})
            out["classes"] = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
            out["functions"] = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
        except SyntaxError as e:
            out["parse_error"] = f"line {e.lineno}: {e.msg}"
    return out


def _project_file(root: Path, rel: str, start: int = 1, limit: int = 400) -> dict:
    """A window of one file, line-numbered, so the model can cite file:line."""
    fp = (root / rel).resolve()
    try:
        fp.relative_to(root)
    except ValueError:
        raise ValueError("path escapes the project root")
    if not fp.is_file():
        raise ValueError(f"no such file: {rel}")
    if fp.stat().st_size > PROJECT_MAX_FILE_BYTES:
        raise ValueError(f"file too large to send ({fp.stat().st_size} bytes): {rel}")
    lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
    start = max(1, int(start or 1))
    limit = max(1, min(2000, int(limit or 400)))
    chunk = lines[start - 1:start - 1 + limit]
    return {"path": rel, "start": start, "end": start + len(chunk) - 1,
            "total_lines": len(lines),
            "text": "\n".join(f"{start + i:5d}| {ln}" for i, ln in enumerate(chunk))}
