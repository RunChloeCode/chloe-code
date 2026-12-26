"""OpenAI-compatible provider adapter + DPAPI key storage (MVP).

Chloe's rulings, 2026-12-16 (verify/chloe-provider-mvp-1.md):
  D-P1 K1: provider token DPAPI-encrypted at rest (user scope), with a TESTED unreadable
           path, a status endpoint that names the DPAPI scope and the run-as identity, and
           an audit fingerprint (sha256[:8] + length), never the value.
  D-P2: the stub test is adversarial (split JSON across TCP segments, usage only in a final
        empty-choices chunk, non-OpenAI error bodies) and the promotion label lives in the
        record: "stub-verified" until probe_hf_live.py passes, then "live-verified".
  Provider egress is OPT-IN: chloe.py refuses provider models unless settings
  provider_enabled is true (default false - the machine's default posture stays local).
"""
import ctypes
import getpass
import hashlib
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from ctypes import wintypes
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEY_BLOB = HERE / "chloe_provider_key.dpapi"
KEY_ENV = "CHLOE_PROVIDER_KEY"          # headless override; not a storage path (K3 rejected)
CRYPTPROTECT_UI_FORBIDDEN = 0x1
STUB_LABEL = "stub-verified"
LIVE_LABEL = "live-verified"

_crypt32 = ctypes.windll.crypt32
_kernel32 = ctypes.windll.kernel32


class ProviderError(Exception):
    """Typed provider failure; .code is the wire code the server returns."""

    def __init__(self, code, message, status=None, body_head=""):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.body_head = body_head

    def as_dict(self):
        d = {"error": self.message, "type": self.code, "code": self.code}
        if self.status is not None:
            d["provider_status"] = self.status
        if self.body_head:
            d["provider_body_head"] = self.body_head
        return d


class _BLOB(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _make_blob(data: bytes):
    buf = ctypes.create_string_buffer(data, len(data))
    return _BLOB(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), buf


def dpapi_protect(data: bytes) -> bytes:
    """User-scope CryptProtectData. Raises OSError on platform failure."""
    blob_in, _keep = _make_blob(data)
    out = _BLOB()
    ok = _crypt32.CryptProtectData(ctypes.byref(blob_in), None, None, None, None,
                                   CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(out))
    if not ok:
        raise OSError(ctypes.GetLastError(), "CryptProtectData failed")
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        _kernel32.LocalFree(out.pbData)


def dpapi_unprotect(blob: bytes) -> bytes:
    """User-scope CryptUnprotectData. The failure branch here is the SAME branch a
    cross-profile restore / corrupted blob hits; the test exercises it with garbage and
    truncated blobs and says so (it proves the branch, not the cross-profile case)."""
    blob_in, _keep = _make_blob(blob)
    out = _BLOB()
    ok = _crypt32.CryptUnprotectData(ctypes.byref(blob_in), None, None, None, None,
                                     CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(out))
    if not ok:
        raise ProviderError(
            "provider_key_unreadable",
            "the provider token cannot be decrypted under this user profile; "
            "re-enter it in the Admin panel (POST /api/provider/key)")
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        _kernel32.LocalFree(out.pbData)


def _sid() -> str:
    """The account whose profile holds the DPAPI master key (named, not guessed)."""
    try:
        r = subprocess.run(["whoami", "/user"], capture_output=True, text=True, timeout=10)
        for ln in (r.stdout or "").splitlines():
            if "S-1-" in ln:
                return ln.strip().split()[-1]
    except Exception:
        pass
    return "unknown"


def run_as() -> str:
    try:
        return getpass.getuser()
    except Exception:
        return os.environ.get("USERNAME") or "unknown"


def _blob_path(provider: str = "hf") -> Path:
    """One DPAPI blob per provider. 'hf' keeps the original filename for compatibility."""
    pid = (provider or "hf").strip().lower()
    if pid == "hf":
        return KEY_BLOB
    return HERE / ("chloe_provider_key.%s.dpapi" % pid)


def key_status(provider: str = "hf") -> dict:
    """Status for one provider key. Never returns the token."""
    blob = _blob_path(provider)
    present = blob.is_file()
    readable = False
    reason = ""
    if present:
        try:
            dpapi_unprotect(blob.read_bytes())
            readable = True
        except Exception as e:
            reason = getattr(e, "code", "") or type(e).__name__
    return {"provider": provider, "present": present, "readable": readable, "path": str(blob),
            "scope": "user", "sid": _sid(), "run_as": run_as(),
            "reason": reason, "env_override": bool(os.environ.get(KEY_ENV))}


def set_key(token: str, provider: str = "hf") -> dict:
    """Encrypt and store for one provider. Returns fp + length, never the value."""
    token = (token or "").strip()
    if len(token) < 8:
        raise ProviderError("invalid_provider_key", "provider token is too short")
    blob_data = dpapi_protect(token.encode("utf-8"))
    blob = _blob_path(provider)
    tmp = blob.with_suffix(".tmp")
    tmp.write_bytes(blob_data)
    os.replace(tmp, blob)
    return {"provider": provider, "fp": hashlib.sha256(token.encode("utf-8")).hexdigest()[:8],
            "len": len(token)}


def clear_key(provider: str = "hf") -> bool:
    blob = _blob_path(provider)
    if blob.is_file():
        blob.unlink()
        return True
    return False


def read_key(provider: str = "hf") -> str:
    env = os.environ.get((KEY_ENV if provider == "hf" else KEY_ENV + "_" + provider.upper()))
    if env:
        return env.strip()
    blob = _blob_path(provider)
    if not blob.is_file():
        raise ProviderError("invalid_provider_key",
                            "no provider token set for '%s'; set one in the Admin panel"
                            % provider)
    return dpapi_unprotect(blob.read_bytes()).decode("utf-8")


def _map_http(status, head):
    if status == 401:
        return ProviderError("invalid_provider_key",
                             "the provider rejected the token (401); re-enter it in the Admin panel",
                             status, head)
    if status == 429:
        return ProviderError("provider_rate_limited",
                             "the provider is rate-limiting (429); retry later", status, head)
    if 500 <= status < 600:
        return ProviderError("provider_error", "provider server error (%d)" % status, status, head)
    return ProviderError("provider_error", "provider returned HTTP %d" % status, status, head)


class ProviderClient:
    """One OpenAI-compatible adapter (Chloe's R3 scope). Never fabricates engine fields."""

    def __init__(self, spec):
        self.base = (spec.get("base_url") or "").rstrip("/")
        self.model = spec.get("model") or ""
        if not self.base or not self.model:
            raise ProviderError("provider_misconfigured",
                                "provider spec needs base_url and model")

    def _request(self, path, body, key, timeout):
        headers = {"Content-Type": "application/json",
                   "Accept": "text/event-stream" if body.get("stream") else "application/json"}
        if key:                      # loopback llama-server takes no token; omit the header
            headers["Authorization"] = "Bearer " + key
        req = urllib.request.Request(self.base + path,
                                     data=json.dumps(body).encode("utf-8"), headers=headers)
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            head = ""
            try:
                head = e.read()[:400].decode("utf-8", "replace")
            except Exception:
                pass
            raise _map_http(e.code, head) from None
        except ProviderError:
            raise
        except Exception as e:
            raise ProviderError("provider_timeout", "provider unreachable: %s" % e) from None


    def _body(self, messages, sampling, max_tokens, stream):
        body = {"model": self.model, "messages": messages, "stream": bool(stream)}
        if stream:
            body["stream_options"] = {"include_usage": True}
        if max_tokens:
            body["max_tokens"] = int(max_tokens)
        for k in ("temperature", "top_p", "top_k", "presence_penalty", "frequency_penalty"):
            if sampling and k in sampling:
                body[k] = sampling[k]
        return body

NL = bytes([10])


def stream_chat(client, messages, key, sampling=None, max_tokens=0, timeout=180,
                on_delta=None, on_thinking=None):
    """Stream one chat completion; chunk boundaries are not event boundaries."""
    body = client._body(messages, sampling, max_tokens, True)
    t0 = time.time()
    first = None
    prev = None
    gap = 0.0
    chars = 0
    finish = None
    usage = None
    buf = b""
    resp = None
    stopped = False
    reported_model = None
    reported_provider = None
    try:
        resp = client._request("/chat/completions", body, key, timeout)
        for chunk in resp:
            buf += chunk
            while NL in buf:
                line, buf = buf.split(NL, 1)

                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload.endswith(b"DONE"):
                    stopped = True
                    break
                try:
                    obj = json.loads(payload.decode("utf-8", "replace"))
                except ValueError:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                # Which model/provider ACTUALLY answered. OpenRouter reports both on every
                # chunk and they can change between calls (StreamLake vs DeepInfra
                # observed on the same model), so this is read, never assumed.
                if obj.get("model"):
                    reported_model = obj["model"]
                if obj.get("provider"):
                    reported_provider = obj["provider"]
                for ch in obj.get("choices") or []:
                    d = ch.get("delta") or {}
                    rc = d.get("reasoning_content")
                    if rc and on_thinking:
                        on_thinking(rc)
                    c = d.get("content")
                    if c:
                        chars += len(c)
                        now = time.time()
                        if first is None:
                            first = now - t0
                        if prev is not None:
                            gap = max(gap, now - prev)
                        prev = now
                        if on_delta:
                            on_delta(c)
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
            if stopped:
                break

    except ProviderError:
        raise
    except (BrokenPipeError, ConnectionAbortedError):
        raise
    except Exception as e:
        raise ProviderError("provider_error", "provider stream failed: %s" % e) from None
    finally:
        try:
            if resp is not None:
                resp.close()
        except Exception:
            pass
    return {"finish": finish or "stop", "chars": chars, "usage": usage,
            "ttft_s": round(first, 3) if first is not None else None,
            "max_gap_ms": round(gap * 1000.0, 1),
            "reported_model": reported_model, "reported_provider": reported_provider}

def chat_once(client, messages, key, sampling=None, max_tokens=0, timeout=180):
    """Non-streaming call, used by the /v1 surface (MVP: provider streaming on /v1 is out)."""
    body = client._body(messages, sampling, max_tokens, False)
    resp = client._request("/chat/completions", body, key, timeout)
    try:
        raw = resp.read().decode("utf-8", "replace")
    finally:
        try:
            resp.close()
        except Exception:
            pass
    try:
        obj = json.loads(raw)
    except ValueError:
        raise ProviderError("provider_error", "provider returned non-JSON", None, raw[:200]) from None
    ch = ((obj.get("choices") or [{}])[0]) if isinstance(obj, dict) else {}
    return {"json": obj, "finish": ch.get("finish_reason") or "stop",
            "usage": obj.get("usage") if isinstance(obj, dict) else None,
            "reported_model": obj.get("model") if isinstance(obj, dict) else None,
            "reported_provider": obj.get("provider") if isinstance(obj, dict) else None,
            "message": ((ch.get("message") or {}).get("content") or "")}

# ---- adapter end anchor ----


