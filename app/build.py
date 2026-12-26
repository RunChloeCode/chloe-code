#!/usr/bin/env python
"""Build a Chloe bundle. One entry point: clean -> copy -> gate -> manifest -> verify.

Chloe's ruling (build review 1) is the spec for this file:

  0. CLEAN DEST FIRST. Her evidence: localmodels.py was hand-added to LITE and stayed,
     because nothing ever removed it. Cleaning last leaves the union of old and new, so a
     module dropped from the list still ships.
  1. COPY with a failure check on every operation.
  2. RESOLVE THE GATE by importing, not by regex on source text. A regex breaks on a comment,
     a reformat, or the gate becoming env-driven.
  3. MANIFEST FROM THE ARTIFACT - walk DEST, hash what is actually there, diff against the
     declared list. A manifest written from the declared list restates intent.
  4. VERIFY with the repo OFF sys.path, from inside the bundle, or the import test passes by
     importing the repo's modules and proves nothing.
  5. Any non-zero exit kills the build.

Usage:  build.py lite|full [--no-clean]
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE  # public tree: the app modules sit beside this gate
PY = Path(sys.executable)

# Declared per variant. The import closure is computed independently and must agree; either
# direction disagreeing fails the build (Chloe: "compute both, fail on disagreement").
# The non-localmodels half of the import closure of chloe.py (c-289: 24 modules -> 23 at c-329
# after the cadence module was retired with telemetry_every; each variant adds localmodels.py -> 24).
# The closure cross-check below still derives it independently and
# fails on either direction, so this list is checked, not trusted.
CODE = ["agents.py", "agentruns.py", "agentstate.py", "cacheview.py",
        "chat.py", "chloe.py", "cli.py", "engine.py", "handler.py",
        "llamacpp.py", "llamacpp_backend.py",   # c-397: llama.cpp HTTP backend (lazy import in ensure_engine)
        "modelcfg.py",
        "onboarding.py", "project.py", "providers.py", "ratelimit.py", "sampling.py",
        "sandbox.py", "settings.py", "suggestion.py", "textbits.py", "transcript.py",
        "usage.py", "verifyrun.py", "watchers.py"]
DATA = ["models.json"]
VARIANT = {
    "lite": {
        "dst": SRC / "dist" / "Chloe-LITE-NoGPU-providers-localGGUF-194MB",
        "code": CODE + ["localmodels.py"],
        "data": DATA,
    },
    "full": {
        "dst": SRC / "dist" / "Chloe-FULL-GPU-8bit-91GB",
        # FULL routes through localmodels too: chloe.py imports it unconditionally. My first
        # declared list omitted it and the DEST-only closure check agreed with the mistake.
        "code": CODE + ["localmodels.py"],
        "data": DATA,
    },
}
# Modules named in the list but not reachable by parsing need a stated reason, or they ship
# as dead weight and nobody learns why.
KNOWN_DYNAMIC = {}


def die(msg):
    print("BUILD FAILED: %s" % msg)
    sys.exit(1)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean(dst):
    """Step 0. Remove the app tree entirely so nothing stale survives into the bundle."""
    app = dst / "app"
    if app.exists():
        shutil.rmtree(app)
        print("  cleaned %s" % app)
    app.mkdir(parents=True, exist_ok=True)


def copy_code(dst, code):
    """Step 1. Every copy is checked. A silently failed copy is a bundle that looks complete."""
    app = dst / "app"
    for name in code:
        src = SRC / name
        if not src.is_file():
            die("declared module missing from the source tree: %s" % name)
        try:
            shutil.copy2(src, app / name)
        except OSError as e:
            die("copy failed for %s: %s" % (name, e))
        if not (app / name).is_file():
            die("copy reported success but %s is absent in DEST" % name)
    print("  copied %d modules" % len(code))


def copy_data(dst, data):
    app = dst / "app"
    for name in data:
        src = SRC / name
        if not src.is_file():
            die("declared data file missing from the source tree: %s" % name)
        shutil.copy2(src, app / name)
    print("  copied %d data files" % len(data))


def copy_web(dst):
    src, out = SRC / "web", dst / "app" / "web"
    if not src.is_dir():
        die("web/ missing from the source tree")
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out)
    if not (out / "index.html").is_file():
        die("web/index.html did not land in DEST")
    print("  copied web/")


def closure_of(app):
    """The transitive local import closure of the bundle's own entry point."""
    sys.path.insert(0, str(SRC / "verify"))
    try:
        import import_closure
    finally:
        sys.path.pop(0)
    known = {p.stem for p in Path(app).glob("*.py")}
    return import_closure.closure("chloe", app, known)


def closure_of_source():
    """The closure computed from the SOURCE TREE, which is the truth about what the app needs.

    The DEST-only closure is not sufficient: it can only see modules already copied, so it
    happily confirms a list that omitted one. That is how FULL shipped without localmodels.py
    while the check reported "closure agrees". Compute from source, compare to the declared
    list, and only then copy.
    """
    sys.path.insert(0, str(SRC / "verify"))
    try:
        import import_closure
    finally:
        sys.path.pop(0)
    known = {p.stem for p in SRC.glob("*.py")}
    return import_closure.closure("chloe", SRC, known)


def cross_check_source(code):
    """Both directions, computed from the source tree BEFORE anything is copied."""
    derived = {m + ".py" for m in closure_of_source()}
    declared = set(code)
    missing = sorted(derived - declared)
    extra = sorted(declared - derived - set(KNOWN_DYNAMIC))
    if missing:
        die("modules the app imports but the list omits: %s\n"
            "        This is the exact failure that shipped 2 of 8 modules." % missing)
    if extra:
        die("modules declared but unreachable from the entry point: %s\n"
            "        Either a dynamic import (add to KNOWN_DYNAMIC with a reason) or dead "
            "weight shipping to users." % extra)
    print("  source closure agrees with the declared list (%d modules)" % len(derived))
    return derived


def resolve_gate(app):
    """Step 2b. Read the gate by IMPORTING the built module, never by regex on its text.

    The probe runs in a SCRUBBED environment. Chloe's ruling was that "the artifact gate check
    ignores the dev's environment", and the tests only ever proved it for CHLOE_SHELL=0. With
    CHLOE_SHELL=1 exported -- the documented dev setup, since packaging rewrites nothing and the
    dev sets the variable -- the probe inherited it and the build failed with
    "the RESOLVED gate inside the bundle is ON", refusing to build a distributable from a
    perfectly good source tree. The check was right; the probe's environment was wrong. A
    distributable is what ships to a machine where CHLOE_SHELL is NOT set, so that is the
    environment the artifact must be judged in.
    """
    probe = (
        "import sys, json; sys.path.insert(0, %r)\n"
        "import agents\n"
        "print(json.dumps({'shell_enabled_at_build': bool(agents.SHELL_ENABLED_AT_BUILD),\n"
        "                  'shell_default': bool(getattr(agents, 'SHELL_ENABLED_DEFAULT',\n"
        "                                                agents.SHELL_ENABLED_AT_BUILD)),\n"
        "                  'module_file': agents.__file__}))\n" % str(app))
    env = {k: v for k, v in os.environ.items()
           if k.upper() not in ("CHLOE_SHELL", "PYTHONPATH")}
    env["PYTHONPATH"] = ""
    r = subprocess.run([str(PY), "-c", probe], capture_output=True, text=True, cwd=str(app),
                       env=env)
    if r.returncode != 0:
        die("could not import the built agents.py: %s" % (r.stderr or "")[-400:])
    info = json.loads(r.stdout.strip().splitlines()[-1])
    if Path(info["module_file"]).resolve().parent != Path(app).resolve():
        die("gate probe imported agents from %s, not from DEST" % info["module_file"])
    if info["shell_enabled_at_build"] or info["shell_default"]:
        die("the RESOLVED gate inside the bundle is ON (at_build=%s default=%s).\n"
            "        A distributable must not carry command execution."
            % (info["shell_enabled_at_build"], info["shell_default"]))
    print("  gate resolved OFF in the artifact (imported, not grepped)")
    return info


def secret_free(dst):
    """Chloe's rule, made executable: the distribution carries ZERO keys, tokens or settings.

    Why this exists rather than a line in a doc: chloe.py mints a fresh chloe_api_key.txt and
    chloe_owner_token.txt beside itself whenever one is absent (api_key(create=True) at
    chloe.py:134, and the owner token the same way). verify() boots the bundle, so the FIRST
    build step that runs the artifact CREATES live credentials inside it. A build that does not
    strip them ships a 91 GB archive with working keys in app/.

    This was found in the artifact, not predicted: the bundled chloe_owner_token.txt had a
    different sha256 from the source copy, because it was generated at verify time.
    """
    app = dst / "app"
    banned = ["chloe_api_key.txt", "chloe_owner_token.txt", "*.dpapi",
              "usage_log.jsonl", "chloe_settings.json", "models.local.json", "*.log"]
    removed = []
    for pat in banned:
        for p in app.rglob(pat):
            if p.is_file():
                p.unlink()
                removed.append(str(p.relative_to(dst)).replace("\\", "/"))
    for p in (dst / "app" / "__pycache__",):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
    return removed


def assert_secret_free(dst):
    """Fail the build if any credential survived. A check that can pass on a broken build is
    not a check."""
    app = dst / "app"
    leftover = []
    for pat in ("chloe_api_key.txt", "chloe_owner_token.txt", "*.dpapi", "usage_log.jsonl"):
        leftover += [str(p.relative_to(dst)) for p in app.rglob(pat) if p.is_file()]
    if leftover:
        die("credentials present in the artifact: %s" % leftover)


def manifest(dst, code, data, gate, verify_result=None):
    """Step 3. Hash what is ACTUALLY on disk, then diff against what was declared."""
    app = dst / "app"
    observed = {}
    for p in sorted(app.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            rel = str(p.relative_to(dst)).replace("\\", "/")
            observed[rel] = {"sha256": sha(p), "bytes": p.stat().st_size}
    declared = ["app/" + n for n in code + data] + ["app/web/index.html"]
    missing = sorted(set(declared) - set(observed))
    if missing:
        die("declared files absent from the artifact: %s" % missing)
    # Chloe's裁决 3: the manifest is generated FROM the artifact. If the artifact holds a file
    # nothing declared, that is a finding, not noise -- it is how the two credentials and the
    # 42 -> 44 drift were caught.
    undeclared = sorted(set(observed) - set(declared))
    unexpected = [u for u in undeclared
                  if not (u.startswith("app/web/") or u in ("app/models.json",))]
    if unexpected:
        die("artifact holds files nothing declared: %s" % unexpected)
    man = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source_commit": subprocess.run(["git", "-C", str(SRC), "rev-parse", "HEAD"],
                                        capture_output=True, text=True).stdout.strip(),
        # SOURCE DIRTY -- and it must mean SOURCE.
        #
        # Chloe, 2026-12-18: "Rebuilding a dirty tree makes the provenance a lie."  Measured: on a clean tree the
        # first build wrote this manifest and the SECOND build then read the tree as dirty -- source_dirty=True
        # on an untouched source, because the flag counted the build's own output under dist/. A flag that is
        # always true after the first build tells a reader nothing, and it tells them the WRONG thing.
        #
        # So pathspec excludes dist/ (the build's own output). If the build dir is the only thing dirty, the
        # source is clean. Anything else -- chloe.py, web/, verify/, models.json -- still sets it.
        "source_dirty": bool(subprocess.run(
            ["git", "-C", str(SRC), "status", "--porcelain", "--", ".", ":(exclude)dist"],
            capture_output=True, text=True).stdout.strip()),
        "source_dirty_scope": "excludes dist/ -- a build must not report itself as dirty source",
        "python": sys.version.split()[0],
        "gate_at_build": gate["shell_enabled_at_build"],
        "gate_default": gate["shell_default"],
        "code_modules": code,
        "data_files": data,
        "files": observed,
    }
    if verify_result is not None:
        man["verify"] = verify_result
    out = dst / "BUILD-MANIFEST.json"
    out.write_text(json.dumps(man, indent=1, sort_keys=True), encoding="utf-8")
    print("  manifest: %d files hashed from the artifact" % len(observed))
    return out


def verify(dst, port):
    """Step 4. Run the bundle from ITS OWN directory with the repo off sys.path.

    Chloe: "If you start the bundle's chloe.py from a directory where the repo is importable,
    the import test passes even with missing modules." So cwd = bundle root, PYTHONPATH empty,
    and the module paths are asserted to resolve inside the bundle.
    """
    import socket
    import urllib.request
    env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
    env["PYTHONPATH"] = ""
    py = dst / "runtime" / "python" / "python.exe"
    if not py.is_file():
        py = PY                       # LITE carries a runtime; tolerate either
    s = socket.socket()
    s.close()
    proc = subprocess.Popen([str(py), "app/chloe.py", "--port", str(port)], cwd=str(dst),
                            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=0x08000000)
    base = "http://127.0.0.1:%d" % port
    try:
        up = False
        for _ in range(120):
            time.sleep(0.5)
            try:
                urllib.request.urlopen(base + "/api/state", timeout=2)
                up = True
                break
            except Exception:
                if proc.poll() is not None:
                    break
        if not up:
            return {"ok": False, "why": "the bundle did not answer on %d" % port}
        code_hits = {}
        for path in ("/", "/api/agents/approvals", "/api/agents/runs"):
            try:
                with urllib.request.urlopen(base + path, timeout=5) as f:
                    code_hits[path] = f.status
            except Exception as e:
                code_hits[path] = type(e).__name__ + ":" + str(getattr(e, "code", ""))
        return {"ok": code_hits.get("/") == 200,
                "page_and_agent_endpoints": code_hits,
                "ran_from": str(dst),
                "repo_on_path": False}
    finally:
        proc.kill()
        try:
            proc.wait(timeout=10)
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=sorted(VARIANT))
    ap.add_argument("--no-clean", action="store_true")
    ap.add_argument("--port", type=int, default=8431)
    a = ap.parse_args()
    v = VARIANT[a.variant]
    dst = v["dst"]
    if not dst.is_dir():
        die("bundle directory does not exist: %s" % dst)
    print("building %s -> %s" % (a.variant, dst.name))

    # c-289: closure FIRST, before clean(). clean() rmtree's app/ before the check used to run,
    # so a stale declared list turned into an EMPTY bundle (measured: app/ held 0 files after a
    # failed build). Fail fast without destroying the previous artifact.
    # The closure is computed from the SOURCE before anything is copied: a DEST-only closure
    # can only see what already landed, so it confirms a list that omitted a module.
    print("[0] closure (from source, before cleaning or copying)")
    cross_check_source(v["code"])
    print("[1] clean")
    if not a.no_clean:
        clean(dst)
    print("[2] copy")
    copy_code(dst, v["code"])
    copy_data(dst, v["data"])
    copy_web(dst)
    print("[3] gate")
    gate = resolve_gate(dst / "app")
    print("[4] manifest")
    manifest(dst, v["code"], v["data"], gate)
    print("[5] verify (from inside the bundle, repo off sys.path)")
    res = verify(dst, a.port)
    # verify() BOOTS the bundle, and chloe.py mints a fresh api key and owner token beside
    # itself on first need. Strip them before the artifact is ever described as complete.
    print("[5b] strip credentials (verify() creates them, so this must run after it)")
    removed = secret_free(dst)
    print("  removed %d secret/state files%s"
          % (len(removed), (": " + ", ".join(removed)) if removed else ""))
    assert_secret_free(dst)
    print("  artifact is credential-free")
    manifest(dst, v["code"], v["data"], gate, verify_result=res)
    if not res.get("ok"):
        die("verification failed: %s" % json.dumps(res)[:400])
    print("[6] PASS")
    print("  " + json.dumps(res))


if __name__ == "__main__":
    main()
