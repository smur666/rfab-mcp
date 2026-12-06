"""
Local blob cache + output budget: keeps huge payloads out of the LLM context.

Why this exists
---------------
The rfab API returns big media as inline base64 (segmentation masks, cut-outs,
layers...) and some tools return long text (pages, transcripts, guides). One such
result can be 50k-150k tokens and fill a local model's KV cache in a single call.

What it does (all applied to every tool result via ``render``)
--------------------------------------------------------------
1. Media: any ``data:`` URL longer than ``RFAB_BLOB_MAX_INLINE`` chars (1500), and
   any long raw base64 string (> ``RFAB_BLOB_MAX_RAW_B64``, 4000), is written to
   disk and replaced with a tiny pointer::

       {"blob": "blob:3fa2b1c0d9e8f7a6", "type": "image/png", "chars": 244590,
        "bytes": 183442, "localPath": ".../3fa2b1c0d9e8f7a6.png", "hint": "..."}

   The model never sees the base64. To reuse the asset it passes the string
   ``"blob:3fa2b1c0d9e8f7a6"`` as an image/mask argument; the HTTP client swaps the
   original payload back in just before the request is sent.
2. Long text: strings over ``RFAB_BLOB_MAX_TEXT`` (8000) keep their first
   ``RFAB_BLOB_TEXT_HEAD`` (3000) chars (still a string, so shapes don't change)
   plus a marker; the rest is cached and paged with the ``read_blob`` tool.
3. Hard budget: if the whole serialized result is still larger than
   ``RFAB_MAX_RESULT_CHARS`` (24000 ~ 6-8k tokens), the full JSON is cached and the
   model gets a small outline plus ``read_blob`` instructions instead. Nothing,
   whatever its shape, can exceed the budget.

Safety properties
-----------------
* Only strings of the exact form ``blob:<16 hex>`` (or the path of a file that sits
  directly inside the blob directory and is named ``<16 hex>.<ext>``) are ever
  expanded. Arbitrary local paths in tool arguments are NOT read, so a prompt
  injection cannot make the server upload ``.env``, ``id_rsa``, etc.
* Blob ids are validated with a strict regex before touching the filesystem (no
  globbing, no prefix matching, no path traversal) and reads are size-capped.
* Writes are atomic (temp file + ``os.replace``), no shared index file, so several
  server processes can share the directory safely. Content-addressed (sha256) so
  identical payloads are stored once.
* Old blobs are pruned (``RFAB_BLOB_TTL_DAYS``, default 7; total size capped by
  ``RFAB_BLOB_MAX_TOTAL_MB``, default 1024).
* If caching fails the raw payload is still withheld from the result.

Cache dir: ``RFAB_BLOB_DIR`` env, else ``<repo>/cache/blobs`` (git-ignored).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Optional


def _env_num(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


_BLOB_DIR = Path(
    os.environ.get(
        "RFAB_BLOB_DIR",
        str(Path(__file__).resolve().parent.parent.parent / "cache" / "blobs"),
    )
)

MAX_INLINE_DATA_URL = int(_env_num("RFAB_BLOB_MAX_INLINE", 1500))
MAX_RAW_BASE64 = int(_env_num("RFAB_BLOB_MAX_RAW_B64", 4000))
MAX_TEXT_STRING = int(_env_num("RFAB_BLOB_MAX_TEXT", 8000))
TEXT_HEAD_CHARS = int(_env_num("RFAB_BLOB_TEXT_HEAD", 3000))
MAX_RESULT_CHARS = int(_env_num("RFAB_MAX_RESULT_CHARS", 24000))
MAX_BLOB_CHARS = int(_env_num("RFAB_BLOB_MAX_BYTES", 32 * 1024 * 1024))
TTL_SECONDS = _env_num("RFAB_BLOB_TTL_DAYS", 7) * 86400
MAX_TOTAL_BYTES = int(_env_num("RFAB_BLOB_MAX_TOTAL_MB", 1024)) * 1024 * 1024

_ID_LEN = 16
_ID_RE = re.compile(r"^[0-9a-f]{16}$")
_REF_RE = re.compile(r"^blob:([0-9a-fA-F]{16})$")
_PATH_ID_RE = re.compile(r"([0-9a-f]{16})\.[a-z0-9]{1,5}$")
_BLOB_FILE_RE = re.compile(r"^[0-9a-f]{16}\.[a-z0-9]{1,5}(\.\d+\.tmp)?$")
_B64_RE = re.compile(r"[A-Za-z0-9+/_\-\r\n]+={0,2}")

_MIME_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/ogg": ".ogg",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
}

_last_cleanup = 0.0


# ---------------------------------------------------------------------------
# filesystem helpers
# ---------------------------------------------------------------------------

def _ensure_dir() -> None:
    _BLOB_DIR.mkdir(parents=True, exist_ok=True)


def _atomic_write(path: Path, data: bytes) -> None:
    if path.exists():
        try:
            os.utime(path, None)  # content-addressed: just refresh its age
            return
        except OSError:
            pass
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)  # binary write: no newline translation on Windows
    os.replace(tmp, path)


def _maybe_cleanup() -> None:
    """Prune expired blobs (at most once an hour per process)."""
    global _last_cleanup
    now = time.time()
    if now - _last_cleanup < 3600:
        return
    _last_cleanup = now
    try:
        files = []
        for p in _BLOB_DIR.iterdir():
            if not _BLOB_FILE_RE.match(p.name):
                continue  # never touch files we did not create
            try:
                st = p.stat()
            except OSError:
                continue
            if now - st.st_mtime > TTL_SECONDS:
                try:
                    p.unlink()
                except OSError:
                    pass
            else:
                files.append((st.st_mtime, st.st_size, p))
        total = sum(sz for _, sz, _ in files)
        for _, sz, p in sorted(files):  # oldest first
            if total <= MAX_TOTAL_BYTES:
                break
            try:
                p.unlink()
                total -= sz
            except OSError:
                pass
    except OSError:
        pass


# ---------------------------------------------------------------------------
# classification helpers
# ---------------------------------------------------------------------------

def _looks_raw_b64(s: str) -> bool:
    if not s.isascii():
        return False
    if not _B64_RE.fullmatch(s[:256]):
        return False
    return bool(_B64_RE.fullmatch(s))


def _sniff_mime(raw: bytes) -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw[4:8] == b"ftyp":
        return "video/mp4"
    return "application/octet-stream"


def _decode_b64(payload: str) -> Optional[bytes]:
    p = payload.strip().replace("-", "+").replace("_", "/")
    p = re.sub(r"[\r\n]", "", p)
    p += "=" * (-len(p) % 4)
    try:
        return base64.b64decode(p, validate=False)
    except (binascii.Error, ValueError):
        return None


def _store(s: str) -> dict[str, Any]:
    """Write ``s`` (and a decoded sidecar for base64 media) to the blob dir."""
    if len(s) > MAX_BLOB_CHARS:
        raise ValueError(f"payload too large to cache ({len(s)} chars)")
    _ensure_dir()
    _maybe_cleanup()
    bid = hashlib.sha256(s.encode("utf-8", "replace")).hexdigest()[:_ID_LEN]

    media = False
    mime: Optional[str] = None
    raw: Optional[bytes] = None
    if s.startswith("data:"):
        media = True
        comma = s.find(",", 0, 300)
        if comma > 0:
            head = s[5:comma].lower()
            mime = head.split(";")[0].strip() or "text/plain"
            if ";base64" in head:
                raw = _decode_b64(s[comma + 1:])
        else:
            mime = "application/octet-stream"
    elif _looks_raw_b64(s):
        media = True
        raw = _decode_b64(s)
        mime = _sniff_mime(raw) if raw else "application/octet-stream"

    side: Optional[Path] = None
    if raw is not None and len(raw) <= MAX_BLOB_CHARS and mime:
        ext = _MIME_EXT.get(mime, ".bin")
        side = _BLOB_DIR / f"{bid}{ext}"
        _atomic_write(side, raw)
    _atomic_write(_BLOB_DIR / f"{bid}.txt", s.encode("utf-8", "replace"))

    return {
        "id": bid,
        "media": media,
        "type": mime or "text/plain",
        "chars": len(s),
        "bytes": len(raw) if raw is not None else None,
        "sidecar": side,
    }


# ---------------------------------------------------------------------------
# sanitize: responses -> small pointers / excerpts
# ---------------------------------------------------------------------------

def _media_pointer(s: str) -> dict[str, Any]:
    try:
        m = _store(s)
    except Exception as e:  # never let the raw payload through
        return {"blob": None, "error": f"could not cache payload: {e}", "chars": len(s)}
    out: dict[str, Any] = {"blob": f"blob:{m['id']}", "type": m["type"], "chars": m["chars"]}
    if m["bytes"] is not None:
        out["bytes"] = m["bytes"]
    if m["sidecar"] is not None:
        out["localPath"] = str(m["sidecar"])
    out["hint"] = "reuse by passing this blob ref string as the image/mask argument; do not print it"
    return out


def _truncate_text(s: str) -> str:
    head = s[:TEXT_HEAD_CHARS]
    rest = len(s) - len(head)
    try:
        m = _store(s)
    except Exception:
        return head + f"\n...[truncated: {rest} more chars; could not be cached]"
    return (
        head
        + f"\n...[truncated: {rest} more chars. read_blob('{m['id']}', offset={len(head)}) returns the next part]"
    )


def _sanitize_str(s: str) -> Any:
    n = len(s)
    if n > MAX_INLINE_DATA_URL and s.startswith("data:"):
        return _media_pointer(s)
    if n > MAX_RAW_BASE64 and _looks_raw_b64(s):
        return _media_pointer(s)
    if n > MAX_TEXT_STRING:
        return _truncate_text(s)
    return s


def sanitize(value: Any, _depth: int = 0) -> Any:
    """Recursively replace oversized strings with pointers / excerpts."""
    if isinstance(value, str):
        return _sanitize_str(value)
    if _depth > 60:
        return "[nested too deeply]"
    if isinstance(value, dict):
        return {k: sanitize(v, _depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(v, _depth + 1) for v in value]
    return value


def _describe(v: Any) -> str:
    if isinstance(v, str):
        d = f"str[{len(v)}]"
    elif v is None or isinstance(v, (bool, int, float)):
        d = repr(v)
    elif isinstance(v, list):
        d = f"list[{len(v)}]"
        if v and isinstance(v[0], dict):
            d += " of {" + ",".join(str(k) for k in list(v[0])[:10]) + "}"
    elif isinstance(v, dict):
        keys = list(v)
        d = "dict{" + ",".join(str(k) for k in keys[:12]) + (",..." if len(keys) > 12 else "") + "}"
    else:
        d = type(v).__name__
    return d[:200]


def _outline(clean: Any) -> Any:
    if isinstance(clean, dict):
        return {str(k): _describe(v) for k, v in list(clean.items())[:40]}
    return _describe(clean)


def render(data: Any, indent: int = 2) -> str:
    """Sanitize ``data`` and serialize it, guaranteeing a bounded result size."""
    clean = sanitize(data)
    text = json.dumps(clean, indent=indent, default=str)
    if len(text) <= MAX_RESULT_CHARS:
        return text
    compact = json.dumps(clean, separators=(",", ":"), default=str)
    if len(compact) <= MAX_RESULT_CHARS:
        return compact
    stub: dict[str, Any] = {
        "truncated": True,
        "reason": f"result is {len(compact)} chars (limit {MAX_RESULT_CHARS}); not returned inline",
        "outline": _outline(clean),
    }
    try:
        m = _store(compact)
        stub["blob"] = f"blob:{m['id']}"
        stub["next"] = (
            "read_blob(blob, offset, limit) pages through the full JSON; "
            "or repeat the call with narrower filters / a smaller limit."
        )
    except Exception as e:
        stub["error"] = f"could not cache full result: {e}"
        stub["head"] = compact[:2000]
    return json.dumps(stub, indent=indent, default=str)


# ---------------------------------------------------------------------------
# read_blob: page through a cached text blob
# ---------------------------------------------------------------------------

def _normalize_id(blob: str) -> str:
    s = (blob or "").strip()
    m = _REF_RE.match(s)
    bid = (m.group(1) if m else s).lower()
    if not _ID_RE.match(bid):
        raise ValueError("blob must look like 'blob:<16 hex chars>' (as returned in a tool result)")
    return bid


def _blob_file(bid: str) -> Path:
    p = _BLOB_DIR / f"{bid}.txt"
    if not p.is_file() or p.resolve().parent != _BLOB_DIR.resolve():
        raise ValueError(
            f"unknown blob {bid!r}: not in the blob cache (expired, cleared, or from another machine)"
        )
    if p.stat().st_size > MAX_BLOB_CHARS * 4:
        raise ValueError("blob is too large to read")
    return p


def read_text(blob: str, offset: int = 0, limit: int = 6000) -> dict[str, Any]:
    """Return a slice of a cached *text* blob. Media blobs are refused on purpose."""
    bid = _normalize_id(blob)
    path = _blob_file(bid)
    with open(path, "rb") as f:
        head = f.read(300)
    if head.startswith(b"data:") or _looks_raw_b64(head.decode("ascii", "ignore")):
        raise ValueError(
            "this blob is media (base64). Pass 'blob:%s' as an image/mask argument of a tool "
            "instead of reading it; its decoded file path was given in the original result." % bid
        )
    text = path.read_bytes().decode("utf-8", "replace")
    cap = max(1, min(MAX_TEXT_STRING, 8000))
    offset = max(0, int(offset or 0))
    limit = max(1, min(int(limit or 6000), cap))
    piece = text[offset: offset + limit]
    end = offset + len(piece)
    return {
        "blob": f"blob:{bid}",
        "offset": offset,
        "returned": len(piece),
        "total_chars": len(text),
        "next_offset": end if end < len(text) else None,
        "text": piece,
    }


def load_media(blob: str) -> bytes:
    """Decoded bytes of a cached *media* blob (data URL or raw base64)."""
    bid = _normalize_id(blob)
    s = _load_original(bid)
    raw: Optional[bytes] = None
    if s.startswith("data:"):
        comma = s.find(",", 0, 300)
        if comma > 0 and ";base64" in s[5:comma].lower():
            raw = _decode_b64(s[comma + 1:])
    elif _looks_raw_b64(s):
        raw = _decode_b64(s)
    if not raw:
        raise ValueError(f"blob:{bid} is not a base64 media blob")
    return raw


# ---------------------------------------------------------------------------
# expand: request arguments -> original payloads
# ---------------------------------------------------------------------------

def _load_original(bid: str) -> str:
    p = _BLOB_DIR / f"{bid}.txt"
    if not p.is_file() or p.resolve().parent != _BLOB_DIR.resolve():
        raise ValueError(
            f"unknown blob ref 'blob:{bid}' - not in the blob cache ({_BLOB_DIR}). "
            "It may have expired or been cleared, or it came from another machine; "
            "re-run the tool that produced it."
        )
    if p.stat().st_size > MAX_BLOB_CHARS * 4:
        raise ValueError(f"blob:{bid} is too large to send")
    return p.read_bytes().decode("utf-8", "replace")


def expand_value(value: Any) -> Any:
    """Turn ``blob:<id>`` (or a path inside the blob dir) back into the payload.

    Everything else - including any other local file path - passes through
    untouched, so tool arguments can never be used to read arbitrary files.
    """
    if not isinstance(value, str) or len(value) > 600:
        return value
    s = value.strip()
    m = _REF_RE.match(s)
    if m:
        return _load_original(m.group(1).lower())
    if ("/" in s or "\\" in s) and _PATH_ID_RE.search(s):
        try:
            p = Path(s)
            if p.parent.resolve() == _BLOB_DIR.resolve() and p.is_file():
                return _load_original(_PATH_ID_RE.search(s).group(1))  # type: ignore[union-attr]
        except (OSError, ValueError):
            pass
    return value


def expand_body(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: expand_body(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_body(v) for v in obj]
    if isinstance(obj, str):
        return expand_value(obj)
    return obj
