"""Where agent run records and the audit chain live, and how tampering is made visible.

Chloe's ruling (2026-12-16): the store goes in %PROGRAMDATA%\\chloe\\state — machine-wide,
outside the user profile and outside the repo, because the owner may declare any of those as
an agent root.

Claim, deliberately narrow: an agent cannot SILENTLY rewrite it. Chaining is tamper-EVIDENCE,
not tamper-proof — anyone who can write the file can rebuild the chain — so the head hash is
mirrored to a second file and truncation becomes detectable too.
"""
import hashlib
import json
import os
from pathlib import Path

DECLARABLE_ROOTS = (
    "documents", "desktop", "downloads", "appdata", "localappdata", "temp", "tmp",
    "home", "userprofile", "workspace", "projects", "source", "repos",
)


def default_state_dir() -> Path:
    base = os.environ.get("PROGRAMDATA") or os.environ.get("ALLUSERSPROFILE") or ""
    if not base:
        return Path.home() / ".chloe" / "state"
    return Path(base) / "chloe" / "state"


def check_state_dir(state_dir, agent_root=None):
    """Is the store safe? (ok, code, detail, relocation_target)."""
    try:
        store = Path(state_dir).resolve()
    except OSError as e:
        return False, "state_unresolvable", str(e), default_state_dir()
    if agent_root:
        try:
            root = Path(agent_root).resolve()
        except OSError:
            root = None
        if root is not None and (store == root or root in store.parents
                                 or store in root.parents):
            return (False, "state_inside_root",
                    "the state store (%s) overlaps the declared agent root (%s)"
                    % (store, root), default_state_dir())
    low = str(store).lower().replace("/", "\\")
    for marker in DECLARABLE_ROOTS:
        if ("\\%s\\" % marker) in low or low.startswith(marker + "\\"):
            return (False, "state_in_user_area",
                    "the state store lives under a user-declarable area (%s)" % marker,
                    default_state_dir())
    return True, "", "", None


def resolve_state_dir(configured=None, agent_root=None, on_warn=None):
    candidate = Path(configured) if configured else default_state_dir()
    ok, code, detail, alt = check_state_dir(candidate, agent_root)
    if ok:
        return candidate, {"ok": True, "path": str(candidate), "relocated": False}
    target = alt or default_state_dir()
    if on_warn:
        on_warn("agent state store %s (%s: %s) -> using %s"
                % (candidate, code, detail, target))
    return target, {"ok": False, "code": code, "detail": detail,
                    "requested": str(candidate), "path": str(target), "relocated": True}


def _canon(body) -> str:
    return json.dumps(body, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


class AuditChain:
    """Append-only, hash-chained audit log. Detects edits, truncation and forged appends."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.head_path = self.path.with_suffix(self.path.suffix + ".head")

    def _head(self):
        try:
            if self.head_path.is_file():
                return self.head_path.read_text(encoding="utf-8").strip() or "genesis"
        except OSError:
            pass
        return "genesis"

    def append(self, entry):
        prev = self._head()
        body = dict(entry)
        body["prev"] = prev
        body["hash"] = hashlib.sha256(_canon(body).encode("ascii")).hexdigest()[:32]
        with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(body, sort_keys=True) + "\n")
        tmp = self.head_path.with_suffix(".tmp")
        tmp.write_text(body["hash"], encoding="utf-8")
        os.replace(tmp, self.head_path)
        return body

    def verify(self):
        prev = "genesis"
        count = 0
        if not self.path.is_file():
            return {"ok": True, "lines": 0, "detail": "no log yet"}
        with open(self.path, encoding="utf-8") as fh:
            for i, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    return {"ok": False, "lines": count, "broken_at": i,
                            "detail": "unparseable line"}
                claimed = rec.pop("hash", None)
                if rec.get("prev") != prev:
                    return {"ok": False, "lines": count, "broken_at": i,
                            "detail": "prev hash does not match the previous line"}
                want = hashlib.sha256(_canon(rec).encode("ascii")).hexdigest()[:32]
                if claimed != want:
                    return {"ok": False, "lines": count, "broken_at": i,
                            "detail": "line content does not match its hash"}
                prev = claimed
                count += 1
        head = self._head()
        if head != prev and head != "genesis":
            return {"ok": False, "lines": count,
                    "detail": "the mirrored head %s does not match the tail %s: the log was "
                              "truncated or extended outside the chain" % (head, prev)}
        return {"ok": True, "lines": count, "detail": "chain intact"}
