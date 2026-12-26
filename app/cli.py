"""cli.py — check_paths, main (Stage 8 final cut); ring_sample moved to watchers.py and re-exported (c-214 A1)."""
from __future__ import annotations
import argparse
import os
import time
from pathlib import Path
from http.server import ThreadingHTTPServer

from settings import HERE, api_key, owner_token
from handler import Handler


from watchers import ring_sample  # re-export: moved to watchers.py (c-214 A1)

__all__ = ["ring_sample", "check_paths", "main"]


PATH_FLAGS = ("--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--draft", "--loras")


def check_paths(cfg: dict) -> list:
    """Resolve every configured path; print OK/MISSING per entry. Returns problems."""
    bad = []

    def one(label, path, kind="file"):
        if not path:
            print(f"MISSING  {label}: (not set)")
            bad.append(label)
            return
        ok = os.path.isdir(path) if kind == "dir" else os.path.isfile(path)
        print(f"{'OK       ' if ok else 'MISSING  '}{label}: {path}")
        if not ok:
            bad.append(label)

    one("engine_default", cfg.get("engine_default"))
    if cfg.get("expert_profile"):
        one("expert_profile", cfg.get("expert_profile"))
    seen = set()
    for m in cfg.get("models") or []:
        mid = m.get("id", "?")
        if mid in seen:
            print(f"MISSING  duplicate model id: {mid}")
            bad.append(mid)
        seen.add(mid)
        if m.get("engine"):
            one(f"{mid}.engine", m["engine"])
        args = list(m.get("args") or [])
        for i, a in enumerate(args[:-1]):
            if a in PATH_FLAGS:
                kind = "dir" if a == "--pack" else "file"
                one(f"{mid}{a}", args[i + 1], kind)
        one(f"{mid}.tokenizer", m.get("tokenizer"), "dir")
        if m.get("tokenizer_gguf"):
            one(f"{mid}.tokenizer_gguf", m["tokenizer_gguf"])
    print(f"\nconfig check: {len(bad)} problem(s), {len(seen)} model(s)")
    return bad


def main():
    from chloe import Chloe, load_config
    ap = argparse.ArgumentParser(description="Chloe - private chat server for local Strata-engine models")
    ap.add_argument("--port", type=int, default=8377)
    ap.add_argument("--config", default=str(HERE / "models.json"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--allow-remote", action="store_true",
                    help="permit binding a non-loopback address (the API has no auth)")
    ap.add_argument("--check", action="store_true",
                    help="validate every configured path and exit (used by the installer)")
    a = ap.parse_args()

    if a.host not in ("127.0.0.1", "localhost", "::1") and not a.allow_remote:
        raise SystemExit(
            f"refusing to bind {a.host}: this API has no authentication and can start "
            f"a 20 GB model. Pass --allow-remote if you really mean it.")

    cfg = load_config(Path(a.config))
    if a.check:
        raise SystemExit(1 if check_paths(cfg) else 0)
    Handler.app = Chloe(cfg)
    # Create the owner token file on first run so the owner has a token to enter in the
    # Admin tab. The value is printed by the file, never in the console line.
    owner_token(create=True)
    class QuietServer(ThreadingHTTPServer):
        # Python's HTTPServer sets allow_reuse_address = 1, which on Windows lets a SECOND
        # process bind 8377 while the first is still listening. Two servers then answer as
        # "Chloe", each with its own conversation state, and a test can talk to either one:
        # it silently invalidated a whole A/B on 2026-12-14. A second start must FAIL.
        allow_reuse_address = False
        """Stay quiet when a client drops mid-request.

        ThreadingHTTPServer.handle_error() prints a full traceback for every aborted
        connection. The pane opens and discards requests constantly (navigation, reload,
        a closed tab), so that noise buried real errors. A reset/abort/broken pipe is the
        client going away - not a fault - so it is swallowed; anything else still reports.
        """
        # c-303: browser opens 6 keep-alive sockets at once on first paint; stdlib backlog 5 is
        # marginal. c-303 mechanism probe: env-gated accept log (off by default), same pattern
        # as CHLOE_NON200_LOG in handler.py.
        request_queue_size = 64

        def get_request(self):
            sock, addr = super().get_request()
            _al = os.environ.get("CHLOE_ACCEPT_LOG")
            if _al:
                try:
                    with open(_al, "a", encoding="utf-8") as fh:
                        fh.write("%.6f %s\n" % (time.time(), addr[0]))
                except Exception:
                    pass
            return sock, addr

        def handle_error(self, request, client_address):
            import sys as _sys
            exc = _sys.exc_info()[1]
            if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError,
                                TimeoutError)):
                return
            super().handle_error(request, client_address)

    srv = QuietServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    # Start the idle watcher once the app exists, so a forgotten session releases ~35 GiB RAM and ~20.5 GiB
    # VRAM instead of holding them until the process dies. 138 sessions in the log, zero released by the server.
    try:
        Handler.app.start_idle_watch()
        # PRINT THE EFFECTIVE TTL, NOT THE RAW SETTING.
        #
        # DEFECT FOUND by running the built artifact (2026-12-18): this read settings.get("engine_idle_ttl_s")
        # directly. When the key is absent -- which is the case for both shipped bundles, they carry no
        # chloe_settings.json at all -- that is None, so the line printed "disabled (ttl 0)" while
        # _idle_seconds() fell back to 600.0 and the release was in fact ACTIVE. The startup line contradicted the
        # behaviour, and a user reading the console would have believed the opposite of what the server does.
        _ttl = Handler.app._idle_seconds()
        print("engine idle release: %s" % ("disabled (ttl 0)" if not _ttl
                                           else "%.0f s after the last request%s"
                                           % (float(_ttl),
                                              "" if "engine_idle_ttl_s" in (Handler.app.settings or {})
                                              else " (default; not set in settings)")),
              flush=True)
    except Exception as _e:
        print("WARNING: idle watcher did not start (%s)" % _e, flush=True)
    print("API key for OpenAI-compatible clients (Authorization: Bearer *** %s" % api_key(),
          flush=True)
    print(f"Chloe listening on http://{a.host}:{a.port}/  (models: "
          + ", ".join(m["id"] for m in cfg["models"]) + ")", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if Handler.app.engine:
            Handler.app.engine.stop()
