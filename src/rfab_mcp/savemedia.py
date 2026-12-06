"""Save generated media (image/video/audio) to disk, safely.

rfab tools return URLs (or cached ``blob:<id>`` refs); a local agent usually wants the
file on disk. This is the one place the server writes to the user's disk on a model's
say-so, so it is deliberately narrow:

* Destination is confined to ``RFAB_OUTPUT_DIR`` (default ``<project>/output``). The model
  only picks an optional ``subdir`` and ``filename`` made of plain characters; ``..``,
  separators, drive letters, reserved Windows names and symlinked folders are refused.
* The extension always comes from the file's actual bytes (png/jpg/webp/gif, mp4/mov/
  webm, mp3/wav), never from the model. Anything else (HTML error pages, scripts, ...)
  is refused, and checked on the first bytes so junk is not downloaded.
* Downloads are https only, from an allowlist of hosts (rfab's media bucket and rfab.ai
  by default; extend with ``RFAB_SAVE_ALLOWED_HOSTS``), no redirects, no credentials in
  the URL, no IP-literal hosts, and the host must resolve to public addresses (no
  localhost / private network / cloud-metadata targets). The API key is never sent.
* Size capped (``RFAB_SAVE_MAX_MB``, default 200), written to a temp file and moved
  into place atomically; existing files are never overwritten unless asked.
"""

from __future__ import annotations

import hashlib
import ipaddress
import os
import re
import socket
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import httpx

from . import blobcache

_DEFAULT_HOSTS = (".rfab.ai", "rfab-media.s3.amazonaws.com")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ \-]{0,99}$")
_SEG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ \-]{0,63}$")
_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
_KNOWN_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".mov", ".webm", ".mp3", ".wav"}


def _out_root() -> Path:
    default = Path(__file__).resolve().parent.parent.parent / "output"
    return Path(os.environ.get("RFAB_OUTPUT_DIR", str(default))).expanduser()


def _max_bytes() -> int:
    try:
        return int(float(os.environ.get("RFAB_SAVE_MAX_MB", "200")) * 1024 * 1024)
    except ValueError:
        return 200 * 1024 * 1024


def _allowed_hosts() -> list[str]:
    extra = [h.strip().lower() for h in os.environ.get("RFAB_SAVE_ALLOWED_HOSTS", "").split(",") if h.strip()]
    return list(_DEFAULT_HOSTS) + extra


def _host_allowed(host: str) -> bool:
    host = host.lower().rstrip(".")
    for e in _allowed_hosts():
        if e.startswith("."):
            if host == e[1:] or host.endswith(e):
                return True
        elif host == e:
            return True
    return False


def detect_ext(head: bytes) -> Optional[str]:
    """File extension implied by the first bytes, or None if not allowed media."""
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if head.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return ".webp"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return ".wav"
    if head[4:8] == b"ftyp":
        return ".mov" if head[8:12] == b"qt  " else ".mp4"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return ".webm"
    if head[:3] == b"ID3" or (len(head) > 1 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0):
        return ".mp3"
    return None


# --- network guards ---------------------------------------------------------

def _resolve_ips(host: str) -> list[str]:
    return [ai[4][0] for ai in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)]


def _check_url(url: str) -> str:
    u = urlparse(url.strip())
    if u.scheme != "https":
        raise ValueError("only https:// URLs can be saved")
    host = (u.hostname or "").lower()
    if not host or u.username or u.password or "@" in u.netloc:
        raise ValueError("URL must have a plain host (no credentials)")
    if u.port not in (None, 443):
        raise ValueError("only the default https port is allowed")
    try:
        ipaddress.ip_address(host.strip("[]"))
        is_ip = True
    except ValueError:
        is_ip = False
    if is_ip:
        raise ValueError("IP-address hosts are not allowed")
    if not _host_allowed(host):
        raise ValueError(
            f"host {host!r} is not allowed. Allowed: {', '.join(_allowed_hosts())}. "
            "Add trusted hosts with RFAB_SAVE_ALLOWED_HOSTS=host1,.example.com"
        )
    try:
        ips = _resolve_ips(host)
    except OSError as e:
        raise ValueError(f"could not resolve {host}: {e}")
    if not ips or not all(ipaddress.ip_address(ip).is_global for ip in ips):
        raise ValueError(f"{host} resolves to a non-public address; refusing")
    return u.geturl()


def _make_client() -> httpx.Client:
    # No API key / auth headers here on purpose, and redirects are never followed.
    return httpx.Client(timeout=httpx.Timeout(60.0, connect=15.0), follow_redirects=False)


# --- naming / destination ---------------------------------------------------

def _clean_stem(name: str) -> str:
    n = name.strip()
    if re.search(r"[\\/:]", n) or ".." in n:
        raise ValueError("filename must be a plain name (no folders, '..' or ':')")
    p = Path(n)
    if p.suffix.lower() in _KNOWN_EXT:
        n = p.stem
    n = n.rstrip(" .")
    if not _NAME_RE.match(n) or n.lower().split(".")[0] in _RESERVED:
        raise ValueError(f"invalid filename {name!r}: use letters, digits, space, '.', '_' or '-' (max 100)")
    return n


def _default_stem(source: str, digest: str) -> str:
    base = Path(urlparse(source).path).stem if source.startswith("https:") else ""
    base = re.sub(r"[^A-Za-z0-9._\-]+", "_", base).strip("._-")[:80]
    if not base or base.lower().split(".")[0] in _RESERVED:
        base = "rfab"
    return f"{base}-{digest[:8]}"


def _dest_dir(subdir: Optional[str]) -> Path:
    root = _out_root()
    root.mkdir(parents=True, exist_ok=True)
    real_root = root.resolve()
    cur = real_root
    if subdir:
        if subdir.strip().startswith(("/", "\\", "~")):
            raise ValueError("subdir must be relative to the output folder")
        parts = [p for p in re.split(r"[\\/]+", subdir.strip()) if p]
        if len(parts) > 4:
            raise ValueError("subdir is too deep (max 4 levels)")
        for part in parts:
            if not _SEG_RE.match(part) or part.rstrip(" .") != part or part.lower().split(".")[0] in _RESERVED:
                raise ValueError(f"invalid subdir segment {part!r}")
            cur = cur / part
            if cur.is_symlink():
                raise ValueError("refusing to write through a symlinked folder")
            cur.mkdir(exist_ok=True)
    if cur.resolve() != cur or real_root not in (cur, *cur.parents):
        raise ValueError("destination escapes the output folder")
    return cur


def _unique(dest: Path, stem: str, ext: str, overwrite: bool) -> Path:
    final = dest / f"{stem}{ext}"
    if overwrite:
        if final.is_symlink() or (final.exists() and not final.is_file()):
            raise ValueError("refusing to overwrite a non-regular file")
        return final
    n = 0
    while final.exists() or final.is_symlink():
        n += 1
        if n > 999:
            raise ValueError("too many files with that name")
        final = dest / f"{stem}-{n}{ext}"
    return final


# --- main entry -------------------------------------------------------------

def save(source: str, filename: Optional[str] = None, subdir: Optional[str] = None,
         overwrite: bool = False) -> dict[str, Any]:
    source = (source or "").strip()
    cap = _max_bytes()
    stem_given = _clean_stem(filename) if filename else None
    is_blob = source.lower().startswith("blob:")
    url = None if is_blob else _check_url(source)  # validate before touching the disk
    dest = _dest_dir(subdir)

    if is_blob:
        data = blobcache.load_media(source)
        if len(data) > cap:
            raise ValueError(f"file is larger than the {cap // 1048576} MB limit")
        ext = detect_ext(data[:16])
        if ext is None:
            raise ValueError("blob is not a supported image/video/audio file")
        stem = stem_given or f"rfab-{hashlib.sha256(data).hexdigest()[:10]}"
        final = _unique(dest, stem, ext, overwrite)
        tmp = final.with_name(f".{final.name}.{os.getpid()}.tmp")
        try:
            tmp.write_bytes(data)
            os.replace(tmp, final)
        finally:
            tmp.unlink(missing_ok=True)
        return {"success": True, "path": str(final), "bytes": len(data), "type": ext, "source": source}

    tmp: Optional[Path] = None
    try:
        with _make_client() as c, c.stream("GET", url, headers={"User-Agent": "rfab-mcp"}) as r:
            if r.status_code != 200:
                raise ValueError(f"download failed: HTTP {r.status_code}"
                                 + (" (redirects are not followed)" if 300 <= r.status_code < 400 else ""))
            cl = r.headers.get("content-length")
            if cl and cl.isdigit() and int(cl) > cap:
                raise ValueError(f"file is {int(cl) // 1048576} MB; the limit is {cap // 1048576} MB")
            it = r.iter_bytes(65536)
            head = b""
            for chunk in it:
                head += chunk
                if len(head) >= 16:
                    break
            ext = detect_ext(head[:16])
            if ext is None:
                raise ValueError("URL did not return a supported image/video/audio file")
            h = hashlib.sha256(url.encode()).hexdigest()
            stem = stem_given or _default_stem(url, h)
            final = _unique(dest, stem, ext, overwrite)
            tmp = final.with_name(f".{final.name}.{os.getpid()}.tmp")
            total = 0
            with open(tmp, "wb") as f:
                for chunk in [head, *it]:
                    total += len(chunk)
                    if total > cap:
                        raise ValueError(f"file exceeds the {cap // 1048576} MB limit")
                    f.write(chunk)
            os.replace(tmp, final)
            tmp = None
        return {"success": True, "path": str(final), "bytes": total, "type": ext, "source": url}
    except httpx.HTTPError as e:
        raise ValueError(f"download failed: {e}")
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
