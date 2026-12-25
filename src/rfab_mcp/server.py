"""
MCP server for Reality Fabricator (rfab.ai) Developer API.

Exposes the main creative-media and communication endpoints as MCP tools
suitable for llama.cpp --mcp-servers-config and other MCP hosts.

Auth: set RFAB_API_KEY in the environment (or in the mcpServers env block).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

from mcp.server import MCPServer

from .blobcache import read_text as _read_blob_text
from .blobcache import render as _render
from .savemedia import save as _save_media
from .client import RfabClient, RfabError, resolve_api_key

# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------

mcp = MCPServer(
    "rfab",
    instructions=(
        "Reality Fabricator (rfab.ai) creative media & agent-tools API. One key unlocks "
        "images (100+ models), img2img/inpaint/upscale, video (image-to-video, reference clips + sounds), "
        "lip-sync, game assets, VTuber avatars, character-lab (one character drawn the same way every time), "
        "3D, music, computer vision, sound effects, video watching, clip downloader, transcript-based video editor, "
        "web search / page reading, phone calls and any-model chat. "
        "WHEN TO USE IT: when a job needs something to look good (art, a page header, buttons, a loading animation), "
        "make the real thing here rather than a placeholder; a picture costs a few cents. "
        "ART: generate_image with model_id='openai:gpt-image-2', width/height, async_job=true (default), then poll "
        "image_job_status until completed. Image URLs are permanent. Leave 'quality' out: the default tier looks the same "
        "at normal size - change the model or prompt instead. Ranked models: update_image_models then get_image_models. "
        "VIDEO: draw a still, then generate_video(image_url, prompt, video_model_id='atlascloud:seedance-2.5-i2v', duration). "
        "Video is always a job; poll image_job_status for result.videoUrl. Clips/sounds as references (no picture needed): "
        "video_urls / audio_urls (upload with film_upload, cite as @Video1 @Audio1 @Image1 in the prompt). "
        "Describe only what moves, and write 'camera locked' when the camera should stay still. "
        "GAME ASSETS: style='pixel-art' or 'game-assets' for sprites, alpha_region for HUD frames with a see-through window, "
        "isolate_figure for a transparent cut-out. Write ONE character paragraph and start every prompt in a set with it. "
        "PAGE HEADERS: draw larger than the banner (e.g. 1536x1024) and crop; never stretch/pad/blur. Keep words out of the "
        "picture and put the real heading in HTML (image models misspell). "
        "BUTTONS: draw the art, put the real label on top in HTML/CSS, give it a hover state. "
        "LOADING ANIMATIONS: character on solid green, animate it, key out the green with ffmpeg, loop as transparent .webm "
        "(see 'Transparent Looping Animation' in llms-full.txt); use one for any wait over two seconds. "
        "ONE LOOK PER PROJECT: write a short style paragraph once (characters, palette, art style) and start every prompt with it. "
        "SOUND: sound_effect(text, seconds, loop) returns an mp3 URL (200 tokens/second). "
        "WATCH A VIDEO: watch_video(video_url, question). "
        "ONE CHARACTER, SAME EVERY TIME (VTuber model, mascot, OC): character_lab_guide, then character_lab_create with reference pictures, "
        "character_lab_run (quick test of models measured to work, ~ $1); lab.recipe.text is the model+prompt to reuse; show the user "
        "https://rfab.ai/character-lab/<id>. "
        "VIDEO FROM A LINK / EDITING: download_clip (YouTube, X, TikTok, most sites; free) then poll download_job_status for files[0].downloadUrl. "
        "To edit by words: video_editor_guide, video_editor_transcribe(compact=true), video_editor_cut(transcript_id, keep|cut, render=true), "
        "poll video_editor_assemble_status. "
        "Async jobs return an id - poll the matching status tool until done (image jobs expire after 2 hours). "
        "For model catalogs: get_image_models, get_img2img_models and list_i2v_models read a local cache that refreshes itself "
        "when missing or older than a week (update_*_models forces it); filter with query/tag/style/provider/limit - "
        "never request the full unfiltered catalog. "
        "BIG RESULTS (normal, not an error): results are size-limited so they cannot flood your context. "
        "(1) Huge base64 (segmentation masks, cut-outs, layers) is cached on disk and replaced with a pointer "
        "{blob: 'blob:<id>', type, bytes, localPath}: to reuse the asset, pass that exact 'blob:<id>' string as the "
        "image/mask argument of the next tool (inpaint mask_url/mask_base64, img2img, upscale_image, ...). Never "
        "print or retype it. Only blob refs are expanded - local file paths are never read. "
        "(2) Long text is cut with a '[truncated ... read_blob(...)]' marker: call read_blob(blob, offset) to page "
        "through the rest. (3) A result over the size budget comes back as {truncated, outline, blob}: page it with "
        "read_blob, or repeat the call with narrower filters / a smaller limit. "
        "SAVING FILES: generation tools return URLs only. To get a local file call save_media(url or blob ref, filename?, subdir?); it writes inside the configured output folder and returns the path."
    ),
)


def _client() -> RfabClient:
    return RfabClient()


def _ok(data: Any) -> str:
    """Serialize tool results as readable JSON, bounded in size.

    Huge base64 becomes a pointer, long text is excerpted, and any result over
    RFAB_MAX_RESULT_CHARS is cached on disk and replaced by an outline, so one
    call can never fill the LLM context (see blobcache.py).
    """
    return _render(data)


def _err(e: Exception) -> str:
    if isinstance(e, RfabError):
        return _render({"success": False, "error": str(e), "status": e.status, "body": e.body})
    return _render({"success": False, "error": str(e)})


# ---------------------------------------------------------------------------
# Input hardening: ids that go into URL paths, and local files that get uploaded
# ---------------------------------------------------------------------------

_SEG_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.:\-]{0,127}$")


def _seg(value: Any) -> str:
    """Validate an id before it is placed in a URL path.

    httpx collapses ``..`` and honors ``?``/``#``/``/`` in a path, so a model-supplied
    id such as ``../../account`` would otherwise call a different endpoint with the
    user's API key (including DELETE). Real rfab ids are plain tokens/UUIDs.
    """
    v = str(value).strip()
    if not _SEG_RE.match(v) or v in (".", ".."):
        raise ValueError(
            f"invalid id {str(value)[:60]!r}: ids may only contain letters, digits, '_', '-', '.' and ':'"
        )
    return v


def _tier_reason(value: Optional[str]) -> Optional[str]:
    """Validate the justification rfab requires for above-default quality/resolution tiers."""
    if value is None:
        return None
    v = " ".join(str(value).split())
    if len(v) < 15:
        raise ValueError("tier_reason must be at least 15 characters explaining why the higher tier is needed")
    return v[:500]


# Local files film_upload may send. Common containers only (webm/mkv can hold VP8/VP9/AV1
# video; webp/png/jpg for pictures). Obscure formats (avi, wmv, ...) are intentionally absent.
# Extend with RFAB_UPLOAD_EXTRA_EXT=".avi,.flac" and optionally confine uploads to folders
# with RFAB_UPLOAD_DIRS (os.pathsep-separated).
_UPLOAD_MAX_BYTES = 40 * 1024 * 1024
_UPLOAD_EXT = {
    # video
    ".mp4", ".m4v", ".mov", ".webm", ".mkv",
    # audio
    ".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac",
    # pictures
    ".png", ".jpg", ".jpeg", ".webp", ".gif",
}
_UPLOAD_EXT |= {
    e.strip().lower() if e.strip().startswith(".") else "." + e.strip().lower()
    for e in os.environ.get("RFAB_UPLOAD_EXTRA_EXT", "").split(",")
    if e.strip()
}


def _looks_like(ext: str, h: bytes) -> Optional[bool]:
    """True/False if the first bytes match/contradict the extension, None if unknown ext."""
    if ext in (".mp4", ".m4v", ".mov", ".m4a"):
        return h[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip")
    if ext in (".webm", ".mkv"):
        return h[:4] == b"\x1a\x45\xdf\xa3"
    if ext == ".mp3":
        return h[:3] == b"ID3" or (len(h) > 1 and h[0] == 0xFF and (h[1] & 0xE0) == 0xE0)
    if ext == ".wav":
        return h[:4] == b"RIFF" and h[8:12] == b"WAVE"
    if ext == ".ogg":
        return h[:4] == b"OggS"
    if ext == ".flac":
        return h[:4] == b"fLaC"
    if ext == ".aac":
        return len(h) > 1 and h[0] == 0xFF and (h[1] & 0xF0) == 0xF0
    if ext == ".png":
        return h[:8] == b"\x89PNG\r\n\x1a\n"
    if ext in (".jpg", ".jpeg"):
        return h[:3] == b"\xff\xd8\xff"
    if ext == ".webp":
        return h[:4] == b"RIFF" and h[8:12] == b"WEBP"
    if ext == ".gif":
        return h[:6] in (b"GIF87a", b"GIF89a")
    return None  # extra extensions from RFAB_UPLOAD_EXTRA_EXT: no signature check


def _check_upload(file_path: str) -> Path:
    """Return the real path of a file that is safe to upload, or raise ValueError."""
    p = Path(str(file_path).strip().strip('"')).expanduser()
    try:
        real = p.resolve(strict=True)  # follows symlinks: what we check is what we read
    except (OSError, RuntimeError):
        raise ValueError(f"file not found: {p}")
    if not real.is_file():
        raise ValueError(f"not a regular file: {p}")
    for ext in {p.suffix.lower(), real.suffix.lower()}:  # a symlink must not launder a name
        if ext not in _UPLOAD_EXT:
            raise ValueError(
                f"refusing to upload {real.name!r}: extension {ext or '(none)'!r} is not allowed. "
                f"Allowed: {', '.join(sorted(_UPLOAD_EXT))}"
            )
    dirs = [d for d in os.environ.get("RFAB_UPLOAD_DIRS", "").split(os.pathsep) if d.strip()]
    if dirs:
        roots = [Path(d).expanduser().resolve() for d in dirs]
        if not any(real == r or r in real.parents for r in roots):
            raise ValueError(f"refusing to upload {real.name!r}: outside RFAB_UPLOAD_DIRS")
    size = real.stat().st_size
    if size > _UPLOAD_MAX_BYTES:
        raise ValueError(f"file is {size / 1048576:.1f} MB; the limit is 40 MB")
    if size == 0:
        raise ValueError("file is empty")
    with real.open("rb") as f:
        head = f.read(16)
    if _looks_like(real.suffix.lower(), head) is False:
        raise ValueError(
            f"{real.name!r} does not look like a real {real.suffix.lower()} file (content does not match its extension)"
        )
    return real


@mcp.tool()
def save_media(source: str, filename: Optional[str] = None, subdir: Optional[str] = None,
               overwrite: bool = False) -> str:
    """Save a generated image/video/audio to disk. Tools only return URLs; call this to get a local file.

    source:    an https result URL (rfab's media host) or a 'blob:<id>' ref from a tool result.
    filename:  optional plain name WITHOUT folders or extension (the extension is set from the real file type:
               png/jpg/webp/gif, mp4/mov/webm, mp3/wav). Default: derived from the URL.
    subdir:    optional sub-folder (letters/digits/-/_/., up to 4 levels deep) inside the configured output folder.
    overwrite: replace an existing file of that name; default false (a '-1', '-2' suffix is added instead).
    Files can only be written inside RFAB_OUTPUT_DIR (the user configures it); the reply gives the final path."""
    try:
        return _ok(_save_media(source, filename, subdir, overwrite))
    except Exception as e:
        return _err(e)


@mcp.tool()
def read_blob(blob: str, offset: int = 0, limit: int = 6000) -> str:
    """Read part of a cached TEXT result that a tool truncated (marker 'read_blob(...)' or {truncated, blob}).

    blob: the 'blob:<id>' string (or bare id) from the earlier result.
    offset/limit: character window (limit max 8000). The reply gives next_offset until the end.
    Media (base64) blobs are not readable here - pass their 'blob:<id>' to the tool that needs the image/mask."""
    try:
        return _ok(_read_blob_text(blob, offset, limit))
    except Exception as e:
        return _err(e)


# ---------------------------------------------------------------------------
# Local model catalog cache (avoids dumping ~125k tokens into the KV cache)
# ---------------------------------------------------------------------------

_CACHE_DIR = Path(
    os.environ.get(
        "RFAB_CACHE_DIR",
        str(Path(__file__).resolve().parent.parent.parent / "cache"),
    )
)
_IMAGE_MODELS_CACHE = _CACHE_DIR / "image_models.json"
_IMG2IMG_MODELS_CACHE = _CACHE_DIR / "img2img_models.json"
_I2V_MODELS_CACHE = _CACHE_DIR / "i2v_models.json"

_IMAGE_MODELS_ENDPOINT = "/api/image-generation/models"
_IMG2IMG_MODELS_ENDPOINT = "/api/image-generation/img2img-models"
_I2V_MODELS_ENDPOINT = "/api/image-generation/i2v-models"

# Cached catalogs older than this are re-fetched automatically by the get_* /
# list_* tools. Override with RFAB_CACHE_MAX_AGE_DAYS (default 7).
try:
    _CACHE_MAX_AGE_SECONDS = float(os.environ.get("RFAB_CACHE_MAX_AGE_DAYS", "7")) * 86400
except ValueError:
    _CACHE_MAX_AGE_SECONDS = 7 * 86400


def _ensure_cache_dir() -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _load_json_cache(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(
            f"Cache missing: {path}. Call the matching update_*_models tool first."
        )
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_json_cache(path: Path, data: Any) -> dict[str, Any]:
    _ensure_cache_dir()
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    # Count models if possible
    n = 0
    if isinstance(data, list):
        n = len(data)
    elif isinstance(data, dict):
        for key in ("models", "data", "items"):
            if isinstance(data.get(key), list):
                n = len(data[key])
                break
        else:
            n = len(data)
    return {
        "cached": True,
        "path": str(path),
        "bytes": path.stat().st_size,
        "approx_entries": n,
    }


def _cache_age_seconds(path: Path) -> Optional[float]:
    """Seconds since the cache file was last written, or None if it does not exist."""
    try:
        return max(0.0, time.time() - path.stat().st_mtime)
    except OSError:
        return None


def _refresh_cache(path: Path, endpoint: str) -> dict[str, Any]:
    with _client() as c:
        data = c.get(endpoint)
    return _save_json_cache(path, data)


def _load_cache_fresh(
    path: Path, endpoint: str, *, force: bool = False
) -> tuple[Any, dict[str, Any]]:
    """Load a cached catalog, re-fetching it first when missing, older than
    the max age (default one week) or when ``force`` is set.

    If a refresh fails but an older cache file exists, the old data is used and
    the returned info says so (``stale_fallback`` + ``refresh_error``).
    """
    age = _cache_age_seconds(path)
    info: dict[str, Any] = {}
    if force or age is None or age > _CACHE_MAX_AGE_SECONDS:
        try:
            _refresh_cache(path, endpoint)
            info["auto_refreshed"] = True
            if age is not None:
                info["previous_cache_age_days"] = round(age / 86400, 1)
        except Exception as e:  # noqa: BLE001 - fall back to the old cache if we have one
            if age is None:
                raise
            info["stale_fallback"] = True
            info["refresh_error"] = str(e)
    age = _cache_age_seconds(path)
    if age is not None:
        info["cache_age_days"] = round(age / 86400, 2)
    return _load_json_cache(path), info


def _extract_model_list(data: Any) -> list[dict[str, Any]]:
    """Normalize various RFAB response shapes into a list of model dicts."""
    if isinstance(data, list):
        return [m for m in data if isinstance(m, dict)]
    if isinstance(data, dict):
        for key in ("models", "data", "items", "results"):
            if isinstance(data.get(key), list):
                return [m for m in data[key] if isinstance(m, dict)]
        # single-level dict of id -> meta
        vals = list(data.values())
        if vals and all(isinstance(v, dict) for v in vals):
            return vals  # type: ignore[return-value]
    return []


def _model_matches(
    m: dict[str, Any],
    *,
    query: Optional[str],
    tag: Optional[str],
    style: Optional[str],
    provider: Optional[str],
    nsfw: Optional[bool],
) -> bool:
    blob_parts: list[str] = []
    for k in ("id", "name", "provider", "description", "best_for", "family", "dialect"):
        v = m.get(k)
        if v is not None:
            blob_parts.append(str(v))
    tags = m.get("tags") or m.get("tag") or []
    if isinstance(tags, str):
        tags = [tags]
    styles = m.get("availableStyles") or m.get("available_styles") or m.get("styles") or []
    if isinstance(styles, str):
        styles = [styles]
    blob_parts.extend(str(t) for t in tags)
    blob_parts.extend(str(s) for s in styles)
    blob = " ".join(blob_parts).lower()

    if query and query.lower() not in blob:
        return False
    if tag:
        tag_l = tag.lower()
        if not any(tag_l == str(t).lower() or tag_l in str(t).lower() for t in tags):
            if tag_l not in blob:
                return False
    if style:
        style_l = style.lower()
        if not any(style_l == str(s).lower() or style_l in str(s).lower() for s in styles):
            if style_l not in blob:
                return False
    if provider:
        prov = str(m.get("provider") or "").lower()
        if provider.lower() not in prov and provider.lower() not in blob:
            return False
    if nsfw is not None:
        m_nsfw = m.get("nsfw")
        if m_nsfw is not None and bool(m_nsfw) != nsfw:
            return False
    return True


_I2V_SLIM_EXTRA = (
    "durations",
    "duration",
    "resolutions",
    "resolution",
    "supportedAspectRatios",
    "referenceMedia",
    "maxReferenceImages",
)


def _slim_model(m: dict[str, Any], extra: tuple[str, ...] = ()) -> dict[str, Any]:
    """Keep only fields useful for model selection (keeps context small)."""
    keep = (
        "category",
        "id",
        "name",
        "provider",
        "tags",
        "best_for",
        "availableStyles",
        "available_styles",
        "styles",
        "description",
        "nsfw",
        "family",
        "tokenCost",
        "token_cost",
        "price",
        "recommended",
        "rank",
    ) + tuple(extra)
    out = {k: m[k] for k in keep if k in m}
    if "id" not in out and "modelId" in m:
        out["id"] = m["modelId"]
    if "id" not in out and "model_id" in m:
        out["id"] = m["model_id"]
    return out or m


# ===========================================================================
# Image generation
# ===========================================================================

@mcp.tool()
def update_image_models() -> str:
    """Fetch the full text-to-image model catalog from RFAB and save it to a local JSON cache.
    Does NOT return the catalog (it is huge ~125k tokens). Use get_image_models afterward
    with filters to retrieve a small subset.
    """
    try:
        meta = _refresh_cache(_IMAGE_MODELS_CACHE, _IMAGE_MODELS_ENDPOINT)
        return _ok({"success": True, "action": "update_image_models", **meta})
    except Exception as e:
        return _err(e)


@mcp.tool()
def get_image_models(
    query: Optional[str] = None,
    tag: Optional[str] = None,
    style: Optional[str] = None,
    provider: Optional[str] = None,
    nsfw: Optional[bool] = None,
    limit: int = 25,
    slim: bool = True,
    refresh: bool = False,
) -> str:
    """Return a FILTERED subset of cached image models (local file).

    The cache is refreshed automatically when it is missing or older than a week
    (RFAB_CACHE_MAX_AGE_DAYS); pass refresh=true to force a re-fetch. The catalog
    also contains text-to-video models (category "Video").
    Filters (all optional, AND logic):
      query    — free-text match against id/name/provider/tags/description
      tag      — match a tag (e.g. game-assets, anime)
      style    — match an available style shortcut
      provider — e.g. replicate, runware, modelslab, atlascloud, grok
      nsfw     — true/false if the catalog marks models
      limit    — max models to return (default 25, hard cap 100)
      slim     — if true (default), only return selection-relevant fields
      refresh  — force a re-fetch of the catalog before filtering
    """
    try:
        data, cache_info = _load_cache_fresh(
            _IMAGE_MODELS_CACHE, _IMAGE_MODELS_ENDPOINT, force=refresh
        )
        models = _extract_model_list(data)
        matched = [
            m
            for m in models
            if _model_matches(
                m, query=query, tag=tag, style=style, provider=provider, nsfw=nsfw
            )
        ]
        limit = max(1, min(int(limit or 25), 100))
        matched = matched[:limit]
        if slim:
            matched = [_slim_model(m) for m in matched]
        return _ok(
            {
                "count": len(matched),
                "cache": str(_IMAGE_MODELS_CACHE),
                **cache_info,
                "filters": {
                    "query": query,
                    "tag": tag,
                    "style": style,
                    "provider": provider,
                    "nsfw": nsfw,
                    "limit": limit,
                    "slim": slim,
                },
                "models": matched,
            }
        )
    except Exception as e:
        return _err(e)


@mcp.tool()
def update_img2img_models() -> str:
    """Fetch img2img model catalog from RFAB and cache locally. Does not return the full list."""
    try:
        meta = _refresh_cache(_IMG2IMG_MODELS_CACHE, _IMG2IMG_MODELS_ENDPOINT)
        return _ok({"success": True, "action": "update_img2img_models", **meta})
    except Exception as e:
        return _err(e)


@mcp.tool()
def get_img2img_models(
    query: Optional[str] = None,
    provider: Optional[str] = None,
    limit: int = 25,
    slim: bool = True,
    refresh: bool = False,
) -> str:
    """Filtered subset of cached img2img models. The cache auto-refreshes when missing or
    older than a week; pass refresh=true to force a re-fetch."""
    try:
        data, cache_info = _load_cache_fresh(
            _IMG2IMG_MODELS_CACHE, _IMG2IMG_MODELS_ENDPOINT, force=refresh
        )
        models = _extract_model_list(data)
        matched = [
            m
            for m in models
            if _model_matches(
                m, query=query, tag=None, style=None, provider=provider, nsfw=None
            )
        ]
        limit = max(1, min(int(limit or 25), 100))
        matched = matched[:limit]
        if slim:
            matched = [_slim_model(m) for m in matched]
        return _ok(
            {
                "count": len(matched),
                "cache": str(_IMG2IMG_MODELS_CACHE),
                **cache_info,
                "models": matched,
            }
        )
    except Exception as e:
        return _err(e)


@mcp.tool()
def generate_image(
    prompt: str,
    model_id: Optional[str] = "openai:gpt-image-2",
    style: Optional[str] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    image_count: int = 1,
    negative_prompt: Optional[str] = None,
    seed: Optional[int] = None,
    alpha_region: bool = False,
    async_job: bool = True,
    steps: Optional[int] = None,
    guidance_scale: Optional[float] = None,
    recipe_id: Optional[str] = None,
    resolution: Optional[str] = None,
    callback_url: Optional[str] = None,
    quality: Optional[str] = None,
    tier_reason: Optional[str] = None,
) -> str:
    """Text-to-image. Default model is openai:gpt-image-2 (pass model_id=None + style to auto-pick instead).

    async_job=true (default) returns {jobId, status, estimatedSeconds, etaAt}: poll image_job_status until
    completed; image URLs are permanent. async_job=false returns images/imageUrl directly.
    Leave `quality` out: the default tier looks the same at normal size; change model or prompt for a better picture.
    If you do ask for a higher tier (quality above default, or resolution 2k/4k) the API refuses with
    TIER_NEEDS_REASON unless tier_reason (15+ chars, say why that tier is needed) is also given.
    Style shortcuts: pixel-art, game-assets, retro, 8bit, 16bit, anime, anime-nsfw, photorealistic, realistic,
    artistic, fantasy, cartoon, instruction-following, precise, text-rendering, premium, fast, budget, furry,
    character-consistency. Use pixel-art / game-assets for sprites; alpha_region=true for HUD frames with a
    see-through window. For page headers draw bigger than the banner (e.g. 1536x1024) and crop; keep words out of
    the picture. Start every prompt in a set with the same character/style paragraph.
    """
    body: dict[str, Any] = {"prompt": prompt, "imageCount": image_count, "async": async_job}
    if style:
        body["style"] = style
    if model_id:
        body["modelId"] = model_id
    if width:
        body["width"] = width
    if height:
        body["height"] = height
    if negative_prompt:
        body["negativePrompt"] = negative_prompt
    if seed is not None:
        body["seed"] = seed
    if alpha_region:
        body["alphaRegion"] = True
    if steps is not None:
        body["steps"] = steps
    if guidance_scale is not None:
        body["guidanceScale"] = guidance_scale
    if recipe_id:
        body["recipeId"] = recipe_id
    if resolution:
        body["resolution"] = resolution
    if callback_url:
        body["callbackUrl"] = callback_url
    if quality:
        body["quality"] = quality
    try:
        reason = _tier_reason(tier_reason)
        if reason:
            body["tierReason"] = reason
        with _client() as c:
            return _ok(c.post_json("/api/image-generation/generate", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def image_job_status(job_id: str) -> str:
    """Poll an image / video / upscale / music job: GET /api/image-generation/job/:jobId.
    status is processing | completed | failed. On completion read result.imageUrl / result.videoUrl.
    Jobs expire 2 hours after creation, so save the URL promptly.
    """
    try:
        with _client() as c:
            return _ok(c.get(f"/api/image-generation/job/{_seg(job_id)}"))
    except Exception as e:
        return _err(e)


@mcp.tool()
def img2img(
    prompt: str,
    image_url: Optional[str] = None,
    image_base64: Optional[str] = None,
    strength: Optional[float] = None,
    model_id: Optional[str] = None,
    style: Optional[str] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    steps: Optional[int] = None,
    guidance_scale: Optional[float] = None,
    negative_prompt: Optional[str] = None,
    character_reference_url: Optional[str] = None,
    recipe_id: Optional[str] = None,
) -> str:
    """Image-to-image transformation. Provide either image_url or image_base64. strength is 0-1.

    image_url / image_base64 / character_reference_url also accept a blob ref 'blob:<id>' taken from an
    earlier result (e.g. a segmentation mask or cut-out)."""
    body: dict[str, Any] = {"prompt": prompt}
    for k, v in (("width", width), ("height", height), ("steps", steps),
                 ("guidanceScale", guidance_scale), ("negativePrompt", negative_prompt),
                 ("characterReferenceUrl", character_reference_url), ("recipeId", recipe_id)):
        if v is not None:
            body[k] = v
    if image_url:
        body["imageUrl"] = image_url
    if image_base64:
        body["imageBase64"] = image_base64
    if strength is not None:
        body["strength"] = strength
    if model_id:
        body["modelId"] = model_id
    if style:
        body["style"] = style
    try:
        with _client() as c:
            return _ok(c.post_json("/api/image-generation/img2img", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def inpaint(
    prompt: str,
    image_url: Optional[str] = None,
    image_base64: Optional[str] = None,
    mask_url: Optional[str] = None,
    mask_base64: Optional[str] = None,
    model_id: Optional[str] = None,
    strength: Optional[float] = None,
    steps: Optional[int] = None,
    guidance_scale: Optional[float] = None,
    seed: Optional[int] = None,
) -> str:
    """Inpaint masked regions of an image. Provide image + mask (URL or base64); white = regenerate.

    mask_url / mask_base64 / image_url / image_base64 also accept a blob ref 'blob:<id>' from an earlier
    result - e.g. pass the blob ref a segment_* tool returned straight back here.
    Typical flow: rfab_segment_box(...) -> rfab_inpaint(mask_url='blob:<id>', ...) without ever seeing the base64."""
    body: dict[str, Any] = {"prompt": prompt}
    for k, v in (("strength", strength), ("steps", steps),
                 ("guidanceScale", guidance_scale), ("seed", seed)):
        if v is not None:
            body[k] = v
    if image_url:
        body["imageUrl"] = image_url
    if image_base64:
        body["imageBase64"] = image_base64
    if mask_url:
        body["maskUrl"] = mask_url
    if mask_base64:
        body["maskBase64"] = mask_base64
    if model_id:
        body["modelId"] = model_id
    try:
        with _client() as c:
            return _ok(c.post_json("/api/image-generation/inpaint", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def enhance_prompt(
    prompt: str,
    style: Optional[str] = None,
    model_id: Optional[str] = None,
    nsfw: Optional[bool] = None,
) -> str:
    """AI prompt enhancement. style can be characterSheet, characterProse, or a visual style."""
    body: dict[str, Any] = {"prompt": prompt}
    if style:
        body["style"] = style
    if model_id:
        body["modelId"] = model_id
    if nsfw is not None:
        body["nsfw"] = nsfw
    try:
        with _client() as c:
            return _ok(c.post_json("/api/image-generation/enhance-prompt", body))
    except Exception as e:
        return _err(e)


# ===========================================================================
# Video / lip-sync
# ===========================================================================

@mcp.tool()
def update_i2v_models() -> str:
    """Fetch the image-to-video model catalog from RFAB and save it to a local JSON cache.
    Does NOT return the catalog. list_i2v_models also does this automatically when the
    cache is missing or older than a week."""
    try:
        meta = _refresh_cache(_I2V_MODELS_CACHE, _I2V_MODELS_ENDPOINT)
        return _ok({"success": True, "action": "update_i2v_models", **meta})
    except Exception as e:
        return _err(e)


@mcp.tool()
def list_i2v_models(
    query: Optional[str] = None,
    provider: Optional[str] = None,
    limit: int = 25,
    slim: bool = True,
    refresh: bool = False,
) -> str:
    """List image-to-video models from the local cache (filtered, so it stays small).

    The cache is refreshed automatically when missing or older than a week; pass
    refresh=true to force a re-fetch.
      query    — free-text match against id/name/provider/tags/description
      provider — e.g. atlascloud, seegen, venice
      limit    — max models (default 25, hard cap 100)
      slim     — true (default): selection fields plus durations/resolutions/aspect ratios/
                 reference-media limits; false: full per-model entries (use with a small limit)
    """
    try:
        data, cache_info = _load_cache_fresh(
            _I2V_MODELS_CACHE, _I2V_MODELS_ENDPOINT, force=refresh
        )
        models = _extract_model_list(data)
        if not models:
            # Unknown response shape: hand it back unfiltered rather than hiding it.
            return _ok({"cache": str(_I2V_MODELS_CACHE), **cache_info, "raw": data})
        matched = [
            m
            for m in models
            if _model_matches(
                m, query=query, tag=None, style=None, provider=provider, nsfw=None
            )
        ]
        total_matched = len(matched)
        limit = max(1, min(int(limit or 25), 100))
        matched = matched[:limit]
        if slim:
            matched = [_slim_model(m, _I2V_SLIM_EXTRA) for m in matched]
        return _ok(
            {
                "count": len(matched),
                "total_matched": total_matched,
                "cache": str(_I2V_MODELS_CACHE),
                **cache_info,
                "models": matched,
            }
        )
    except Exception as e:
        return _err(e)


@mcp.tool()
def generate_video(
    prompt: str,
    image_url: Optional[str] = None,
    video_model_id: Optional[str] = "atlascloud:seedance-2.5-i2v",
    duration: Optional[int] = None,
    resolution: Optional[str] = None,
    aspect_ratio: Optional[str] = None,
    last_frame_url: Optional[str] = None,
    reference_urls: Optional[list[str]] = None,
    video_urls: Optional[list[str]] = None,
    audio_urls: Optional[list[str]] = None,
    audio: Optional[bool] = None,
    nsfw: Optional[bool] = None,
    tier_reason: Optional[str] = None,
) -> str:
    """Image-to-video, or video from reference clips and sounds. ALWAYS an async job: returns
    {jobId, status, estimatedSeconds, etaAt}; poll image_job_status until result.videoUrl appears.

    Draw a still first (generate_image), then pass it as image_url. For reference-clip models give
    video_urls / audio_urls (upload local files with film_upload first; 2 s minimum per reference) and cite them
    in the prompt as @Video1, @Audio1, @Image1 - no picture needed. resolution defaults to 480p.
    Describe ONLY what moves, and write "camera locked" when the camera should stay still.
    See list_i2v_models for per-model durations, resolutions, supportedAspectRatios, referenceMedia, maxReferenceImages.
    Some choices (Seedance 2.5 on a clip of 15 s or less, a resolution above the model's lowest) are refused with
    TIER_NEEDS_REASON unless tier_reason (15+ chars, say why) is given.
    """
    body: dict[str, Any] = {"prompt": prompt}
    for k, v in (("imageUrl", image_url), ("videoModelId", video_model_id), ("duration", duration),
                 ("resolution", resolution), ("aspect_ratio", aspect_ratio), ("lastFrameUrl", last_frame_url),
                 ("referenceUrls", reference_urls), ("videoUrls", video_urls), ("audioUrls", audio_urls),
                 ("audio", audio), ("nsfw", nsfw)):
        if v is not None:
            body[k] = v
    try:
        reason = _tier_reason(tier_reason)
        if reason:
            body["tierReason"] = reason
        with _client() as c:
            return _ok(c.post_json("/api/image-generation/generate-video", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def upscale_image(
    image_url: Optional[str] = None,
    image_base64: Optional[str] = None,
    scale: int = 2,
    enhance: Optional[bool] = None,
    enhance_creativity: Optional[float] = None,
    enhance_prompt: Optional[str] = None,
) -> str:
    """Upscale an image (scale 1-4, default 2). Returns imageUrl, scale, modelUsed, tokensUsed.

    image_url / image_base64 also accept a blob ref 'blob:<id>' from an earlier result."""
    body: dict[str, Any] = {"scale": scale}
    for k, v in (("imageUrl", image_url), ("imageBase64", image_base64), ("enhance", enhance),
                 ("enhanceCreativity", enhance_creativity), ("enhancePrompt", enhance_prompt)):
        if v is not None:
            body[k] = v
    try:
        with _client() as c:
            return _ok(c.post_json("/api/image-generation/upscale", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def upscale_video(video_url: str, target_resolution: str = "1080p", async_job: bool = True) -> str:
    """Upscale a video. target_resolution: 720p | 1080p | 2k | 4k. Poll image_job_status for videoUrl."""
    try:
        with _client() as c:
            return _ok(c.post_json(
                "/api/image-generation/upscale-video",
                {"videoUrl": video_url, "targetResolution": target_resolution, "async": async_job},
            ))
    except Exception as e:
        return _err(e)


@mcp.tool()
def style_recipes() -> str:
    """List style recipes usable as recipe_id in generate_image / img2img."""
    try:
        with _client() as c:
            return _ok(c.get("/api/image-generation/style-recipes"))
    except Exception as e:
        return _err(e)


@mcp.tool()
def image_guide() -> str:
    """Public image-generation guide (GET /api/image-generation/guide)."""
    try:
        with _client() as c:
            return _ok(c.get("/api/image-generation/guide"))
    except Exception as e:
        return _err(e)


@mcp.tool()
def list_lip_sync_models() -> str:
    """List lip-sync / talking-head models."""
    try:
        with _client() as c:
            return _ok(c.get("/api/image-generation/lip-sync-models"))
    except Exception as e:
        return _err(e)


@mcp.tool()
def generate_lip_sync(
    image_url: str,
    audio_url: str,
    model_id: Optional[str] = None,
    prompt: Optional[str] = None,
    async_job: bool = True,
) -> str:
    """Portrait + audio → talking-head video (e.g. Kling Avatar). Async: poll image_job_status for videoUrl."""
    body: dict[str, Any] = {"imageUrl": image_url, "audioUrl": audio_url, "async": async_job}
    if model_id:
        body["lipSyncModelId"] = model_id
    if prompt:
        body["prompt"] = prompt
    try:
        with _client() as c:
            return _ok(c.post_json("/api/image-generation/generate-lip-sync", body))
    except Exception as e:
        return _err(e)


# ===========================================================================
# Character from photo
# ===========================================================================

@mcp.tool()
def character_from_photo_styles() -> str:
    """List styles and public pricing estimate for character-from-photo."""
    try:
        with _client() as c:
            styles = c.get("/api/character-from-photo/styles")
            try:
                estimate = c.get("/api/character-from-photo/estimate")
            except Exception:
                estimate = None
            return _ok({"styles": styles, "estimate": estimate})
    except Exception as e:
        return _err(e)


@mcp.tool()
def character_from_photo_detect(
    image_url: Optional[str] = None,
    image_base64: Optional[str] = None,
) -> str:
    """Detect faces in a photo or page URL. Returns sourceId + faces (children never selectable)."""
    body: dict[str, Any] = {}
    if image_url:
        body["url"] = image_url
    if image_base64:
        body["imageBase64"] = image_base64
    try:
        with _client() as c:
            return _ok(c.post_json("/api/character-from-photo/detect", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def character_from_photo_generate(
    source_id: str,
    face_id: str,
    style: str = "anime",
    scene: Optional[str] = None,
    scene_preset: Optional[str] = None,
    model_id: Optional[str] = None,
    aspect: Optional[str] = None,
) -> str:
    """Generate a stylised portrait from a detected face. Requires consent=true (sent automatically).
    Styles: anime, comic, 3d-animated, watercolor, cyberpunk, oil, pixel.
    Returns 202 job — poll character_from_photo_job_status.
    """
    body: dict[str, Any] = {
        "sourceId": source_id,
        "faceId": face_id,
        "style": style,
        "consent": True,
    }
    if scene:
        body["scene"] = scene
    if scene_preset:
        body["scenePreset"] = scene_preset
    if model_id:
        body["modelId"] = model_id
    if aspect:
        body["aspect"] = aspect
    try:
        with _client() as c:
            return _ok(c.post_json("/api/character-from-photo/generate", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def character_from_photo_job_status(job_id: str) -> str:
    """Poll a character-from-photo job until status is done (resultUrl) or failed."""
    try:
        with _client() as c:
            return _ok(c.get(f"/api/character-from-photo/jobs/{_seg(job_id)}"))
    except Exception as e:
        return _err(e)


# ===========================================================================
# VTuber avatars
# ===========================================================================

@mcp.tool()
def vtuber_generate(
    prompt: str,
    style: Optional[str] = None,
    model_id: Optional[str] = None,
) -> str:
    """Generate a VTuber avatar with expression variants."""
    body: dict[str, Any] = {"prompt": prompt}
    if style:
        body["style"] = style
    if model_id:
        body["modelId"] = model_id
    try:
        with _client() as c:
            return _ok(c.post_json("/api/vtuber-avatar/generate", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def vtuber_list() -> str:
    """List the account's VTuber avatars."""
    try:
        with _client() as c:
            return _ok(c.get("/api/vtuber-avatar/"))
    except Exception as e:
        return _err(e)


@mcp.tool()
def vtuber_get(avatar_id: str) -> str:
    """Get a specific VTuber avatar by id."""
    try:
        with _client() as c:
            return _ok(c.get(f"/api/vtuber-avatar/{_seg(avatar_id)}"))
    except Exception as e:
        return _err(e)


@mcp.tool()
def vtuber_regenerate_expression(avatar_id: str, expression: Optional[str] = None) -> str:
    """Regenerate an expression for a VTuber avatar."""
    body: dict[str, Any] = {}
    if expression:
        body["expression"] = expression
    try:
        with _client() as c:
            return _ok(c.post_json(f"/api/vtuber-avatar/{_seg(avatar_id)}/regenerate-expression", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def vtuber_start_expressions(avatar_id: str) -> str:
    """Start expression generation for a VTuber avatar."""
    try:
        with _client() as c:
            return _ok(c.post_json(f"/api/vtuber-avatar/{_seg(avatar_id)}/start-expressions", {}))
    except Exception as e:
        return _err(e)


# ===========================================================================
# 3D Model Studio
# ===========================================================================

@mcp.tool()
def model3d_capabilities() -> str:
    """Machine-readable 3D pipeline catalog: stages, formats, animations, live token costs. Start here."""
    try:
        with _client() as c:
            return _ok(c.get("/api/model-generation/capabilities"))
    except Exception as e:
        return _err(e)


@mcp.tool()
def model3d_generate(
    prompt: Optional[str] = None,
    image_url: Optional[str] = None,
    texture: bool = False,
) -> str:
    """Text-to-3D or image-to-3D draft mesh. texture=true bundles texturing."""
    body: dict[str, Any] = {"texture": texture}
    if prompt:
        body["prompt"] = prompt
    if image_url:
        body["imageUrl"] = image_url
    try:
        with _client() as c:
            return _ok(c.post_json("/api/model-generation/generate", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def model3d_status(model_id: str) -> str:
    """Status + pipeline state + availableActions (next valid steps with costs)."""
    try:
        with _client() as c:
            return _ok(c.get(f"/api/model-generation/{_seg(model_id)}"))
    except Exception as e:
        return _err(e)


@mcp.tool()
def model3d_texture(model_id: str) -> str:
    """AI PBR texturing step."""
    try:
        with _client() as c:
            return _ok(c.post_json(f"/api/model-generation/{_seg(model_id)}/texture", {}))
    except Exception as e:
        return _err(e)


@mcp.tool()
def model3d_rig(model_id: str) -> str:
    """Auto-rig (skeleton; humanoid/creature shapes)."""
    try:
        with _client() as c:
            return _ok(c.post_json(f"/api/model-generation/{_seg(model_id)}/rig", {}))
    except Exception as e:
        return _err(e)


@mcp.tool()
def model3d_animate(model_id: str, motion: str = "idle") -> str:
    """Retarget preset motions (idle, walk, run, jump, slash, …) onto the rigged model."""
    try:
        with _client() as c:
            return _ok(c.post_json(f"/api/model-generation/{_seg(model_id)}/animate", {"motion": motion}))
    except Exception as e:
        return _err(e)


@mcp.tool()
def model3d_stylize(model_id: str, style: str = "voxel") -> str:
    """Restyle mesh: lego, voxel, voronoi, minecraft, etc."""
    try:
        with _client() as c:
            return _ok(c.post_json(f"/api/model-generation/{_seg(model_id)}/stylize", {"style": style}))
    except Exception as e:
        return _err(e)


@mcp.tool()
def model3d_convert(model_id: str, format: str = "gltf") -> str:
    """Convert to GLTF / USDZ / FBX / OBJ / STL / 3MF."""
    try:
        with _client() as c:
            return _ok(c.post_json(f"/api/model-generation/{_seg(model_id)}/convert", {"format": format}))
    except Exception as e:
        return _err(e)


@mcp.tool()
def model3d_list() -> str:
    """List your 3D models."""
    try:
        with _client() as c:
            return _ok(c.get("/api/model-generation/"))
    except Exception as e:
        return _err(e)


@mcp.tool()
def model3d_share(model_id: str) -> str:
    """Publish a public share page for a 3D model."""
    try:
        with _client() as c:
            return _ok(c.post_json(f"/api/model-generation/{_seg(model_id)}/share", {}))
    except Exception as e:
        return _err(e)


# ===========================================================================
# Music Studio
# ===========================================================================

@mcp.tool()
def music_models() -> str:
    """Music model catalog (Mureka, Lyria, MiniMax, Eleven Music) with costs and capabilities."""
    try:
        with _client() as c:
            return _ok(c.get("/api/music/models"))
    except Exception as e:
        return _err(e)


@mcp.tool()
def music_lyrics(
    prompt: str,
    mode: str = "write",
    form: Optional[str] = None,
) -> str:
    """Lyric writer. mode: write | rewrite-section | tighten | more-hooky | translate | annotate | sectionize.
    Song forms: verse-chorus, verse-prechorus-chorus, hook-first, aaba, strophic, blues-12, rap, ballad, duet, anthem, through-composed, instrumental.
    """
    body: dict[str, Any] = {"prompt": prompt, "mode": mode}
    if form:
        body["form"] = form
    try:
        with _client() as c:
            return _ok(c.post_json("/api/music/lyrics", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def music_generate(
    spec: dict[str, Any],
    models: Optional[list[str]] = None,
    variations: int = 1,
) -> str:
    """Generate song(s) from a music spec. Returns job(s) — poll generation_job_status.
    Use music_models first to see available model ids and costs.
    """
    body: dict[str, Any] = {"spec": spec, "variations": variations}
    if models:
        body["models"] = models
    try:
        with _client() as c:
            return _ok(c.post_json("/api/music/generate", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def music_list_songs() -> str:
    """List your songs."""
    try:
        with _client() as c:
            return _ok(c.get("/api/music/songs"))
    except Exception as e:
        return _err(e)


@mcp.tool()
def music_get_song(song_id: str) -> str:
    """Get a song by id."""
    try:
        with _client() as c:
            return _ok(c.get(f"/api/music/songs/{_seg(song_id)}"))
    except Exception as e:
        return _err(e)


@mcp.tool()
def music_align_lyrics(song_id: str) -> str:
    """Word-timed lyric alignment for a song."""
    try:
        with _client() as c:
            return _ok(c.post_json(f"/api/music/songs/{_seg(song_id)}/align", {}))
    except Exception as e:
        return _err(e)


# ===========================================================================
# Computer vision / segmentation
# ===========================================================================

@mcp.tool()
def segment_auto(image_url: str) -> str:
    """SAM2 auto-segmentation of an image.

    The mask comes back as a compact blob pointer {blob, localPath, ...} (huge base64 is cached to
    disk, not returned). Reuse it by passing 'blob:<id>' to e.g. rfab_inpaint mask_url."""
    try:
        with _client() as c:
            return _ok(c.post_json("/api/image-generation/segment", {"imageUrl": image_url}))
    except Exception as e:
        return _err(e)


@mcp.tool()
def segment_subject(image_url: str) -> str:
    """BiRefNet main subject isolation. Mask is returned as a blob pointer (see segment_box)."""
    try:
        with _client() as c:
            return _ok(c.post_json("/api/image-generation/segment-subject", {"imageUrl": image_url}))
    except Exception as e:
        return _err(e)


@mcp.tool()
def segment_text(image_url: str, text: str, negative_prompt: Optional[str] = None) -> str:
    """Text-prompted segmentation (e.g. text='the red helmet'). Sent as `prompt`.

    Mask is returned as a blob pointer {blob, localPath, ...} - pass 'blob:<id>' to rfab_inpaint etc."""
    body: dict[str, Any] = {"imageUrl": image_url, "prompt": text}
    if negative_prompt:
        body["negativePrompt"] = negative_prompt
    try:
        with _client() as c:
            return _ok(c.post_json("/api/image-generation/segment-text", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def segment_box(
    image_url: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> str:
    """SAM2 bounding-box segmentation. Coordinates are pixel or normalized depending on API norms.

    The mask is returned as a compact blob pointer {blob, type, bytes, localPath} - the huge
    base64 is cached to disk and never enters context. Reuse it by passing the 'blob:<id>' ref
    to rfab_inpaint mask_url / mask_base64, rfab_img2img, etc., in the very next call."""
    try:
        with _client() as c:
            return _ok(
                c.post_json(
                    "/api/image-generation/segment-box",
                    {"imageUrl": image_url, "box": [x1, y1, x2, y2]},
                )
            )
    except Exception as e:
        return _err(e)


@mcp.tool()
def segment_points(
    image_url: str,
    foreground_points: list[list[float]],
    background_points: Optional[list[list[float]]] = None,
) -> str:
    """SAM2 point-prompted segmentation. Points are [x, y] pairs. Mask is a blob pointer (see segment_box)."""
    body: dict[str, Any] = {"imageUrl": image_url, "foregroundPoints": foreground_points}
    if background_points:
        body["backgroundPoints"] = background_points
    try:
        with _client() as c:
            return _ok(c.post_json("/api/image-generation/segment-points", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def vision_select_masks(masks: list[Any], prompt: str) -> str:
    """Pick which of several masks matches a prompt."""
    try:
        with _client() as c:
            return _ok(c.post_json("/api/image-generation/vision-select-masks", {"masks": masks, "prompt": prompt}))
    except Exception as e:
        return _err(e)


@mcp.tool()
def grounded_sam(image_url: str, text: str) -> str:
    """Grounding DINO + SAM segmentation. `text` is the prompt, dot-separated for several objects ('cat . dog')."""
    try:
        with _client() as c:
            return _ok(
                c.post_json(
                    "/api/image-generation/grounded-sam",
                    {"imageUrl": image_url, "prompt": text},
                )
            )
    except Exception as e:
        return _err(e)


@mcp.tool()
def parse_face(image_url: str) -> str:
    """BiSeNet face parsing — 19 labeled facial regions."""
    try:
        with _client() as c:
            return _ok(c.post_json("/api/image-generation/parse-face", {"imageUrl": image_url}))
    except Exception as e:
        return _err(e)


@mcp.tool()
def isolate_figure(image_url: str) -> str:
    """Background removal → transparent PNG cut-out (imageUrl) plus maskUrl. Use for game sprites / characters.

    If maskUrl arrives as a huge base64 it is returned as a blob pointer; pass 'blob:<id>' where a mask is needed."""
    try:
        with _client() as c:
            return _ok(c.post_json("/api/image-generation/isolate-figure", {"imageUrl": image_url}))
    except Exception as e:
        return _err(e)


@mcp.tool()
def seethrough_decompose(image_url: str) -> str:
    """Anime layer decomposition (see-through / multi-layer breakdown). Large layers come back as blob pointers."""
    try:
        with _client() as c:
            return _ok(
                c.post_json("/api/image-generation/seethrough-decompose", {"imageUrl": image_url})
            )
    except Exception as e:
        return _err(e)


# ===========================================================================
# AI Phone calls
# ===========================================================================

@mcp.tool()
def phone_call(
    phone_number: str,
    context: str,
    previous_call_id: Optional[str] = None,
) -> str:
    """Place an outbound AI phone call. context is the brief for the voice agent.
    First call to a number is a verification call. Poll phone_call_status for transcript,
    summary, actionItems, outcome.
    """
    body: dict[str, Any] = {"phoneNumber": phone_number, "context": context}
    if previous_call_id:
        body["previousCallId"] = previous_call_id
    try:
        with _client() as c:
            return _ok(c.post_json("/api/phone-calls", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def phone_call_status(call_id: str) -> str:
    """Poll call status; after completion returns transcript, summary, actionItems, tokens billed."""
    try:
        with _client() as c:
            return _ok(c.get(f"/api/phone-calls/{_seg(call_id)}"))
    except Exception as e:
        return _err(e)


@mcp.tool()
def phone_calls_list() -> str:
    """List recent phone calls for this account."""
    try:
        with _client() as c:
            return _ok(c.get("/api/phone-calls"))
    except Exception as e:
        return _err(e)


@mcp.tool()
def phone_verified_numbers() -> str:
    """List phone numbers verified for this account."""
    try:
        with _client() as c:
            return _ok(c.get("/api/phone-calls/verified-numbers"))
    except Exception as e:
        return _err(e)


# ===========================================================================
# Chat / any-model completions
# ===========================================================================

@mcp.tool()
def chat_models() -> str:
    """Catalog of chat models available under the RFAB key (with billing multipliers)."""
    try:
        with _client() as c:
            return _ok(c.get("/api/chat/completions/models"))
    except Exception as e:
        return _err(e)


@mcp.tool()
def chat_completions(
    messages: list[dict[str, str]],
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    system_prompt: Optional[str] = None,
) -> str:
    """Any-model chat completions (OpenAI-compatible shape). 100+ models under one key.
    messages: list of {role, content} objects.
    """
    body: dict[str, Any] = {"messages": messages}
    if model:
        body["model"] = model
    if temperature is not None:
        body["temperature"] = temperature
    if max_tokens is not None:
        body["maxTokens"] = max_tokens
    if system_prompt:
        body["systemPrompt"] = system_prompt
    try:
        with _client() as c:
            return _ok(c.post_json("/api/chat/completions", body))
    except Exception as e:
        return _err(e)


# ===========================================================================
# Generic job poller (music / some video / generation jobs)
# ===========================================================================

@mcp.tool()
def generation_job_status(job_id: str) -> str:
    """Poll a generic generation job by id. For image / video / upscale / music jobs prefer image_job_status."""
    try:
        with _client() as c:
            return _ok(c.get(f"/api/generation-jobs/{_seg(job_id)}"))
    except Exception as e:
        return _err(e)


# ===========================================================================
# Consistency / comic pipeline (thin entry points — full surface is large)
# ===========================================================================

@mcp.tool()
def consistency_models(nsfw: bool = True) -> str:
    """List consistency / comic engines. nsfw=false lists all-ages engines only.
    Prefer engines tagged recommendedFor.one vs recommendedFor.multiple based on cast size.
    """
    try:
        with _client() as c:
            return _ok(c.get("/api/consistency/models", params={"nsfw": str(nsfw).lower()}))
    except Exception as e:
        return _err(e)


@mcp.tool()
def consistency_job(
    kind: str,
    body: dict[str, Any],
    client_key: Optional[str] = None,
) -> str:
    """Start a consistency job. kind: captions | edit | continuity | sequence | story |
    review | continue | import | auto | read | spot | approved | bundle | script (see comic_job).
    Prefer the comic_* tools; this is the raw entry.
    Pass a unique client_key per attempt for idempotency. Poll consistency_job_status.
    See https://rfab.ai/llms-full.txt section on consistency for body shapes.
    """
    payload: dict[str, Any] = {"kind": kind, "body": body}
    if client_key:
        payload["clientKey"] = client_key
    try:
        with _client() as c:
            return _ok(c.post_json("/api/consistency/jobs", payload))
    except Exception as e:
        return _err(e)


@mcp.tool()
def consistency_job_status(job_id: str) -> str:
    """Poll a consistency job until status is completed (result) or failed."""
    try:
        with _client() as c:
            return _ok(c.get(f"/api/consistency/jobs/{_seg(job_id)}"))
    except Exception as e:
        return _err(e)


# ===========================================================================
# Film pipeline entry
# ===========================================================================

@mcp.tool()
def film_guide() -> str:
    """Public film-pipeline craft guide, options, JSON schema, and worked example. Start here before /api/film jobs."""
    try:
        with _client() as c:
            return _ok(c.get("/api/film/guide"))
    except Exception as e:
        return _err(e)


# ===========================================================================
# Agent tools: sound effects, watch video, web search, read page
# ===========================================================================

@mcp.tool()
def sound_effect(text: str, seconds: Optional[float] = None, loop: bool = False,
                 prompt_influence: Optional[float] = None) -> str:
    """Sound effect for a game or video. Returns an mp3 `url` (200 tokens per second). loop=true makes it loopable."""
    body: dict[str, Any] = {"text": text, "loop": loop}
    if seconds is not None:
        body["seconds"] = seconds
    if prompt_influence is not None:
        body["promptInfluence"] = prompt_influence
    try:
        with _client() as c:
            return _ok(c.post_json("/api/tools/sound-effect", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def token_balance() -> str:
    """Show the RFab token balance the API key spends from (GET /api/tokens/balance; 50,000 tokens = $1)."""
    try:
        with _client() as c:
            return _ok(c.get("/api/tokens/balance"))
    except Exception as e:
        return _err(e)


@mcp.tool()
def describe_image(image_url: str, question: Optional[str] = None) -> str:
    """Describe a picture, or answer a question about it (POST /api/tools/describe-image; billed at the vision
    model's usage). image_url must be a public http(s) link to a JPG, PNG, WebP or GIF (max 20 MB): use a result URL, or
    upload a local picture with film_upload first. Omit `question` for a full description."""
    try:
        u = (image_url or "").strip()
        if not u.lower().startswith(("http://", "https://")):
            raise ValueError(
                "image_url must be a public http(s) link; for a local picture call film_upload first and pass its url"
            )
        body: dict[str, Any] = {"imageUrl": u}
        if question:
            body["question"] = question
        with _client() as c:
            return _ok(c.post_json("/api/tools/describe-image", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def watch_video(video_url: str, question: str, start: Optional[float] = None,
                end: Optional[float] = None, low_resolution: Optional[bool] = None) -> str:
    """Watch a video (YouTube link or video file URL) and answer a question about it."""
    body: dict[str, Any] = {"videoUrl": video_url, "question": question}
    for k, v in (("start", start), ("end", end), ("lowResolution", low_resolution)):
        if v is not None:
            body[k] = v
    try:
        with _client() as c:
            return _ok(c.post_json("/api/tools/watch-video", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def web_search(query: str, count: Optional[int] = None) -> str:
    """Web search. Returns results (title, url, snippet, date) and tokensCharged."""
    body: dict[str, Any] = {"query": query}
    if count:
        body["count"] = count
    try:
        with _client() as c:
            return _ok(c.post_json("/api/tools/web-search", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def read_page(url: str, max_chars: Optional[int] = None) -> str:
    """Fetch a web page as text (title, description, content, truncated, finalUrl)."""
    body: dict[str, Any] = {"url": url}
    if max_chars:
        body["maxChars"] = max_chars
    try:
        with _client() as c:
            return _ok(c.post_json("/api/tools/read-page", body))
    except Exception as e:
        return _err(e)


# ===========================================================================
# Reference clips / uploads (video from clips and sounds)
# ===========================================================================

@mcp.tool()
def film_upload(file_path: str) -> str:
    """Upload a local clip, sound or picture (max 40 MB): mp4/m4v/mov/webm/mkv video, mp3/wav/m4a/ogg/flac/aac audio,
    png/jpg/webp/gif pictures. Other file types are refused. Returns `url` for generate_video video_urls / audio_urls."""
    try:
        p = _check_upload(file_path)
        with _client() as c, p.open("rb") as f:
            return _ok(c.post_multipart("/api/film/upload", files={"file": (p.name, f)}))
    except Exception as e:
        return _err(e)


@mcp.tool()
def film_reference_clip(url: str, fit: Optional[str] = None) -> str:
    """Prepare an uploaded clip as a reference. Returns width, height, fps, fit."""
    body: dict[str, Any] = {"url": url}
    if fit:
        body["fit"] = fit
    try:
        with _client() as c:
            return _ok(c.post_json("/api/film/reference-clip", body))
    except Exception as e:
        return _err(e)


# ===========================================================================
# Character Lab: one character drawn the same way every time
# ===========================================================================

@mcp.tool()
def character_lab_guide() -> str:
    """Public guide for Character Lab. Read it before creating a lab."""
    try:
        with _client() as c:
            return _ok(c.get("/api/character-lab/guide"))
    except Exception as e:
        return _err(e)


@mcp.tool()
def character_lab_models(nsfw: Optional[bool] = None) -> str:
    """Models Character Lab can test."""
    try:
        with _client() as c:
            return _ok(c.get("/api/character-lab/models", params={"nsfw": str(nsfw).lower()} if nsfw is not None else None))
    except Exception as e:
        return _err(e)


@mcp.tool()
def character_lab_create(
    name: str,
    image_urls: Optional[list[str]] = None,
    images_base64: Optional[list[str]] = None,
    description: Optional[str] = None,
    problems: Optional[str] = None,
    aspect: Optional[str] = None,
    nsfw: Optional[bool] = None,
) -> str:
    """Create a lab from reference pictures of a VTuber model, mascot or OC. Returns lab (character, variants, scenes).
    Give the user https://rfab.ai/character-lab/<id> to look at the pictures.
    """
    body: dict[str, Any] = {"name": name}
    for k, v in (("imageUrls", image_urls), ("imagesBase64", images_base64), ("description", description),
                 ("problems", problems), ("aspect", aspect), ("nsfw", nsfw)):
        if v is not None:
            body[k] = v
    try:
        with _client() as c:
            return _ok(c.post_json("/api/character-lab/labs", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def character_lab_update(lab_id: str, character: Optional[dict[str, Any]] = None,
                         variants: Optional[list[Any]] = None, scenes: Optional[list[Any]] = None) -> str:
    """Edit a lab's character, variants or scenes."""
    body: dict[str, Any] = {}
    for k, v in (("character", character), ("variants", variants), ("scenes", scenes)):
        if v is not None:
            body[k] = v
    try:
        with _client() as c:
            return _ok(c.patch_json(f"/api/character-lab/labs/{_seg(lab_id)}", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def character_lab_estimate(lab_id: str, options: Optional[dict[str, Any]] = None) -> str:
    """Estimate pictures / tokens / usd for a run (same optional picks as character_lab_run)."""
    try:
        with _client() as c:
            return _ok(c.post_json(f"/api/character-lab/labs/{_seg(lab_id)}/estimate", options or {}))
    except Exception as e:
        return _err(e)


@mcp.tool()
def character_lab_run(lab_id: str, options: Optional[dict[str, Any]] = None) -> str:
    """Run the lab. Empty options = quick test of the models already measured to work (about a dollar).
    Options: wide, leaders, picks, variantIds, sceneIds, repeats. Then poll character_lab_view.
    """
    try:
        with _client() as c:
            return _ok(c.post_json(f"/api/character-lab/labs/{_seg(lab_id)}/run", options or {}))
    except Exception as e:
        return _err(e)


@mcp.tool()
def character_lab_view(lab_id: str) -> str:
    """Lab progress, cells, ranking, best and recipe. lab.recipe.text is the model + prompt to reuse."""
    try:
        with _client() as c:
            return _ok(c.get(f"/api/character-lab/view/{_seg(lab_id)}"))
    except Exception as e:
        return _err(e)


@mcp.tool()
def character_lab_vote(lab_id: str, cell_id: str, value: int) -> str:
    """Vote on a result cell: 1 good, -1 bad, 0 clear."""
    try:
        with _client() as c:
            return _ok(c.post_json(f"/api/character-lab/labs/{_seg(lab_id)}/vote", {"cellId": cell_id, "value": value}))
    except Exception as e:
        return _err(e)


# ===========================================================================
# Clip downloader
# ===========================================================================

@mcp.tool()
def download_probe(url: str) -> str:
    """Probe a video link: title, site, uploader, duration, thumbnail, heights."""
    try:
        with _client() as c:
            return _ok(c.post_json("/api/downloader/probe", {"url": url}))
    except Exception as e:
        return _err(e)


@mcp.tool()
def download_clip(url: str, mode: str = "video", quality: Optional[str] = None,
                  audio_format: Optional[str] = None, compatible: Optional[bool] = None,
                  start: Optional[float] = None, end: Optional[float] = None) -> str:
    """Save a video (mode='video') or its sound (mode='audio') from YouTube, X, TikTok and most sites. Free.
    start/end trim the clip. Returns a job; poll download_job_status for files[0].downloadUrl.
    """
    body: dict[str, Any] = {"url": url, "mode": mode}
    for k, v in (("quality", quality), ("audioFormat", audio_format), ("compatible", compatible),
                 ("start", start), ("end", end)):
        if v is not None:
            body[k] = v
    try:
        with _client() as c:
            return _ok(c.post_json("/api/downloader/jobs", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def download_job_status(job_id: str) -> str:
    """Poll a download job: status, percent, title, error, files (name, bytes, downloadUrl)."""
    try:
        with _client() as c:
            return _ok(c.get(f"/api/downloader/jobs/{_seg(job_id)}"))
    except Exception as e:
        return _err(e)


@mcp.tool()
def download_jobs_list(limit: Optional[int] = None) -> str:
    """List download jobs from the last 14 days."""
    try:
        with _client() as c:
            return _ok(c.get("/api/downloader/jobs", params={"limit": limit} if limit else None))
    except Exception as e:
        return _err(e)


@mcp.tool()
def download_job_delete(job_id: str) -> str:
    """Cancel a download job and delete its files."""
    try:
        with _client() as c:
            return _ok(c.delete(f"/api/downloader/jobs/{_seg(job_id)}"))
    except Exception as e:
        return _err(e)


# ===========================================================================
# Video editor (edit a video by its words)
# ===========================================================================

@mcp.tool()
def video_editor_guide() -> str:
    """Public guide: order of work, request bodies, prices. Read first."""
    try:
        with _client() as c:
            return _ok(c.get("/api/video-editor/guide"))
    except Exception as e:
        return _err(e)


@mcp.tool()
def video_editor_transcribe(video_url: str, compact: bool = True) -> str:
    """Transcribe a video. Returns transcriptId, transcript, duration, speakerCount, fillerCount, hesitationCount.
    Transcripts are kept 30 days.
    """
    try:
        with _client() as c:
            return _ok(c.post_json("/api/video-editor/transcribe", {"videoUrl": video_url, "compact": compact}))
    except Exception as e:
        return _err(e)


@mcp.tool()
def video_editor_transcript(transcript_id: str, from_: Optional[float] = None,
                            to: Optional[float] = None, words: Optional[bool] = None) -> str:
    """Re-read a stored transcript (free), optionally a time range or with word timings."""
    params = {k: v for k, v in (("from", from_), ("to", to), ("words", words)) if v is not None}
    try:
        with _client() as c:
            return _ok(c.get(f"/api/video-editor/transcripts/{_seg(transcript_id)}", params=params or None))
    except Exception as e:
        return _err(e)


@mcp.tool()
def video_editor_cut(
    transcript_id: str,
    keep: Optional[list[Any]] = None,
    cut: Optional[list[Any]] = None,
    remove_fillers: Optional[bool] = None,
    remove_hesitations: Optional[bool] = None,
    max_pause_sec: Optional[float] = None,
    captions: Optional[Any] = None,
    output: Optional[Any] = None,
    render: bool = False,
    extra: Optional[dict[str, Any]] = None,
) -> str:
    """Cut a video by its words: keep or cut passages, drop filler words and long pauses, add captions, make vertical shorts.
    Without render=true returns a preview (rendered:false, cut summary). With render=true returns jobId; poll
    video_editor_assemble_status. `extra` merges other body fields (order, padSec, transitions, transitionSec,
    overlays, censor, label, notify).
    """
    body: dict[str, Any] = {"transcriptId": transcript_id, "render": render}
    for k, v in (("keep", keep), ("cut", cut), ("removeFillers", remove_fillers),
                 ("removeHesitations", remove_hesitations), ("maxPauseSec", max_pause_sec),
                 ("captions", captions), ("output", output)):
        if v is not None:
            body[k] = v
    if extra:
        body.update(extra)
    try:
        with _client() as c:
            return _ok(c.post_json("/api/video-editor/cut", body))
    except Exception as e:
        return _err(e)


@mcp.tool()
def video_editor_assemble_status(job_id: str) -> str:
    """Poll a rendered edit: stage, percent, finalUrl, duration, etaSeconds, error."""
    try:
        with _client() as c:
            return _ok(c.get(f"/api/video-editor/assemble-status/{_seg(job_id)}"))
    except Exception as e:
        return _err(e)


# ===========================================================================
# Comics / manga: shot list -> pictures -> lettering -> pages -> export
# (/api/consistency/*). Flow: comic_models -> comic_sheet_tags -> comic_sequence
# -> comic_draw_shot (per scene) -> comic_captions_auto / comic_letter
# -> comic_pages -> comic_export.  Adult (18+) work: nsfw must be sent explicitly.
# ===========================================================================

def _put(body: dict[str, Any], **kv: Any) -> dict[str, Any]:
    """Add only the non-None values to a request body."""
    for k, v in kv.items():
        if v is not None:
            body[k] = v
    return body


def _post(path: str, body: dict[str, Any]) -> str:
    try:
        with _client() as c:
            return _ok(c.post_json(path, body))
    except Exception as e:
        return _err(e)


def _get(path: str, params: Optional[dict[str, Any]] = None) -> str:
    try:
        with _client() as c:
            return _ok(c.get(path, params=params))
    except Exception as e:
        return _err(e)


@mcp.tool()
def comic_sheet_tags(prompt: str, model_id: str, nsfw: bool) -> str:
    """Step 1. Turn a character idea into a character sheet (`enhancedPrompt`) to use as `sheet_tags` everywhere
    else. Pick model_id from consistency_models (recommendedFor.one for one character, .multiple for 2+).
    """
    return _post("/api/image-generation/enhance-prompt",
                 {"prompt": prompt, "style": "characterSheet", "modelId": model_id, "nsfw": nsfw})


@mcp.tool()
def comic_cast(story: str, nsfw: bool, story_text: Optional[str] = None, intent: Optional[str] = None,
               world: Optional[str] = None, canon: Optional[str] = None,
               second_character: Optional[str] = None, lead: Optional[str] = None) -> str:
    """Read a story and return the cast: characters (role, seen full|partly|never, description) and a roster."""
    return _post("/api/consistency/cast", _put(
        {"story": story, "nsfw": nsfw}, storyText=story_text, intent=intent, world=world, canon=canon,
        secondCharacter=second_character, lead=lead))


@mcp.tool()
def comic_sequence(
    story: str,
    nsfw: bool,
    sheet_tags: Optional[str] = None,
    count: int = 24,
    model_id: Optional[str] = None,
    second_character: Optional[str] = None,
    tone: Optional[str] = None,
    intent: Optional[str] = None,
    world: Optional[str] = None,
    character: Optional[str] = None,
    story_text: Optional[str] = None,
    comic_id: Optional[str] = None,
    client_key: Optional[str] = None,
) -> str:
    """Step 3. Break a story into a shot list (4-60 scenes). Runs as a job: poll comic_job_status; result.scenes[] each have
    label, passage, beat, scene, state, wardrobe, tags, camera - feed these to comic_draw_shot.
    `nsfw` is required (true or false). client_key makes a retry reuse the running job.
    """
    body = _put({"story": story, "nsfw": nsfw, "count": count}, sheetTags=sheet_tags, modelId=model_id,
                secondCharacter=second_character, tone=tone, intent=intent, world=world, character=character,
                storyText=story_text, comicId=comic_id)
    payload = _put({"kind": "sequence", "body": body}, clientKey=client_key)
    return _post("/api/consistency/jobs", payload)


@mcp.tool()
def comic_draw_shot(
    shot: dict[str, Any],
    prompt_prefix: str,
    model_id: str,
    nsfw: bool,
    sheet_tags: Optional[str] = None,
    negative_prompt: Optional[str] = None,
    seed: Optional[int] = None,
    references: Optional[list[dict[str, Any]]] = None,
    candidates: Optional[int] = None,
    max_rounds: Optional[int] = None,
    width: int = 832,
    height: int = 1216,
    steps: Optional[int] = None,
    guidance_scale: Optional[float] = None,
    contact_model_id: Optional[str] = None,
    note: Optional[str] = None,
    first_fix: Optional[Any] = None,
    variant_of: Optional[Any] = None,
    comic_id: Optional[str] = None,
    page_id: Optional[str] = None,
    save_to_gallery: Optional[bool] = None,
) -> str:
    """Step 4. Draw, check and fix ONE panel (POST /deliver). `shot` = {label, beat, scene, state, wardrobe, tags, camera}
    taken from a comic_sequence scene. Use the same prompt_prefix, seed and references
    ([{imageUrl, role:'character', label}], up to 4) on every panel so the character stays the same.
    candidates 1-4 (default 3), max_rounds 0-4 (default 3). For physical contact that is not sex (bites, lifts,
    chokes) pass contact_model_id to route to the contact engine. Adult pictures that read as a minor are discarded.
    Returns delivered, imageUrl, note, attempts, tokensCharged; on a miss failKind and suggestedModelId.
    Rate limit 150/min. Use comic_redo to turn a note into a fix plan, then pass note + first_fix back here.
    """
    body = _put({"shot": shot, "promptPrefix": prompt_prefix, "modelId": model_id, "nsfw": nsfw,
                 "width": width, "height": height},
                sheetTags=sheet_tags, negativePrompt=negative_prompt, seed=seed, references=references,
                candidates=candidates, maxRounds=max_rounds, steps=steps, guidanceScale=guidance_scale,
                note=note, firstFix=first_fix, variantOf=variant_of, comicId=comic_id, pageId=page_id,
                saveToGallery=save_to_gallery)
    if contact_model_id:
        body["contact"] = {"modelId": contact_model_id}
    return _post("/api/consistency/deliver", body)


@mcp.tool()
def comic_draw(shot: dict[str, Any], cast: Optional[list[Any]] = None, sheet_tags: Optional[str] = None,
               prompt_prefix: Optional[str] = None, model_id: Optional[str] = None, seed: Optional[int] = None,
               width: Optional[int] = None, height: Optional[int] = None,
               variant_of_image_url: Optional[str] = None) -> str:
    """Single plain picture from a shot ({tags, of, with[{name, parts}]}) with no checking or fixing (POST /draw).
    Use comic_draw_shot for finished panels.
    """
    body = _put({"shot": shot}, cast=cast, sheetTags=sheet_tags, promptPrefix=prompt_prefix, modelId=model_id,
                seed=seed, width=width, height=height)
    if variant_of_image_url:
        body["variantOf"] = {"imageUrl": variant_of_image_url}
    return _post("/api/consistency/draw", body)


@mcp.tool()
def comic_redo(note: str, image_url: str, shot: dict[str, Any], nsfw: bool,
               previous_image_url: Optional[str] = None, sheet_tags: Optional[str] = None) -> str:
    """Turn a plain-words note on a picture ('hand wrong', 'wrong outfit') into a fix plan. Pass the returned
    note and plan to comic_draw_shot (note, first_fix). Rate limit 90/min.
    """
    return _post("/api/consistency/redo", _put(
        {"note": note, "imageUrl": image_url, "shot": shot, "nsfw": nsfw},
        previousImageUrl=previous_image_url, sheetTags=sheet_tags))


@mcp.tool()
def comic_modify(image_url: str, instruction: str, nsfw: bool, edit_model_id: Optional[str] = None,
                 model_id: Optional[str] = None, comic_id: Optional[str] = None,
                 page_id: Optional[str] = None, width: Optional[int] = None,
                 height: Optional[int] = None) -> str:
    """Edit an existing panel from an instruction (change clothes, fix an expression, remove an object)."""
    return _post("/api/consistency/modify", _put(
        {"imageUrl": image_url, "instruction": instruction, "nsfw": nsfw},
        editModelId=edit_model_id, modelId=model_id, comicId=comic_id, pageId=page_id, width=width, height=height))


@mcp.tool()
def comic_reference_draw(prompt: str, nsfw: bool, references: Optional[list[dict[str, Any]]] = None,
                         model_id: Optional[str] = None, label: Optional[str] = None,
                         width: Optional[int] = None, height: Optional[int] = None,
                         save_to_gallery: Optional[bool] = None) -> str:
    """Draw from a prompt plus reference pictures (the character). Refused on tag engines (wai/noobai/pony)."""
    return _post("/api/consistency/reference-draw", _put(
        {"prompt": prompt, "nsfw": nsfw}, references=references, modelId=model_id, label=label,
        width=width, height=height, saveToGallery=save_to_gallery))


@mcp.tool()
def comic_polish(image_url: str, option: str, nsfw: bool, holding: Optional[str] = None,
                 label: Optional[str] = None, width: Optional[int] = None, height: Optional[int] = None,
                 save_to_gallery: Optional[bool] = None) -> str:
    """Targeted polish pass. option: 'skin' | 'hand' (holding names what the hand holds)."""
    return _post("/api/consistency/polish", _put(
        {"imageUrl": image_url, "option": option, "nsfw": nsfw}, holding=holding, label=label,
        width=width, height=height, saveToGallery=save_to_gallery))


@mcp.tool()
def comic_sets(
    model_id: str,
    sheet: dict[str, Any],
    mode: str = "outfits",
    variations: Optional[list[dict[str, Any]]] = None,
    seed: Optional[int] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    steps: Optional[int] = None,
    guidance_scale: Optional[float] = None,
    save_to_gallery: Optional[bool] = None,
) -> str:
    """Character reference set on a tag engine: the same character in many outfits / angles / expressions.
    model_id: wai | wai14 | wai13 | noobai | pony | a runware id. sheet = {tags (<=4000 chars), style:
    clean|bold|shadow|muscle|warm|own, negative, framing}. mode: outfits | angles | expressions | custom.
    variations: 1-24 of {label, tags}. Returns items[{label, prompt, jobId, pollUrl}] - poll each with image_job_status.
    Use a fixed seed so the character stays the same across the set.
    """
    return _post("/api/consistency/sets", _put(
        {"modelId": model_id, "sheet": sheet, "mode": mode}, variations=variations, seed=seed, width=width,
        height=height, steps=steps, guidanceScale=guidance_scale, saveToGallery=save_to_gallery))


@mcp.tool()
def comic_captions_auto(
    story: str,
    panels: list[dict[str, Any]],
    nsfw: bool,
    story_text: Optional[str] = None,
    mode: str = "eyes",
    voice: str = "comic",
    language: str = "en",
    render: bool = True,
    avoid_faces: bool = True,
    font_family: Optional[str] = None,
    intent: Optional[str] = None,
    world: Optional[str] = None,
    want: Optional[str] = None,
    voice_card: Optional[dict[str, Any]] = None,
    comic_id: Optional[str] = None,
    as_job: bool = True,
    client_key: Optional[str] = None,
) -> str:
    """Write the words and letter the panels: balloons (narration | speech | shout | thought | monologue) placed away from faces.
    panels: 1-60 of {label, tags, passage, beat, state, scene, imageUrl (required), ...}. mode: eyes (default; reads the pictures)
    | story | direct. voice: comic | narration | dialogue. as_job=true runs it as a captions job (poll comic_job_status);
    false calls /captions/auto directly (20/min). Returns panels[{imageUrl (lettered), sourceUrl, boxes, faces}].
    """
    body = _put({"story": story, "panels": panels, "nsfw": nsfw, "mode": mode, "voice": voice,
                 "language": language, "render": render, "avoidFaces": avoid_faces},
                storyText=story_text, fontFamily=font_family, intent=intent, world=world, want=want,
                voiceCard=voice_card, comicId=comic_id)
    if as_job:
        return _post("/api/consistency/jobs", _put({"kind": "captions", "body": body}, clientKey=client_key))
    return _post("/api/consistency/captions/auto", body)


@mcp.tool()
def comic_letter(image_url: str, boxes: list[dict[str, Any]], nsfw: Optional[bool] = None,
                 save_to_gallery: Optional[bool] = None) -> str:
    """Free, exact lettering: put your own text boxes on a picture (POST /caption, 180/min).
    Each box: {text (required), x, y, w (0-1 fractions), fontFamily: bangers|comic|marker|anton|sans, fontSize,
    color, fill, fillOpacity, align: left|center|right, radius, padding, tail: none|left|right|top|bottom,
    tailTo:{x,y}, border, borderColor}. 1-40 boxes. Returns the lettered imageUrl.
    """
    return _post("/api/consistency/caption", _put(
        {"imageUrl": image_url, "boxes": boxes}, nsfw=nsfw, saveToGallery=save_to_gallery))


@mcp.tool()
def comic_translate(languages: list[str], panels: list[dict[str, Any]], nsfw: bool,
                    source_language: Optional[str] = None, title: Optional[str] = None,
                    story: Optional[str] = None, voice_card: Optional[dict[str, Any]] = None) -> str:
    """Translate balloon text into up to 12 of: en es pt fr de pl it nl sv cs tr id vi ru uk el ja zh ko.
    panels: 1-120 of {index, label, boxes[{kind, speaker, text}]}. Re-letter with comic_letter or comic_pages.
    """
    return _post("/api/consistency/translate", _put(
        {"languages": languages, "panels": panels, "nsfw": nsfw}, sourceLanguage=source_language,
        title=title, story=story, voiceCard=voice_card))


@mcp.tool()
def comic_pages(
    panels: list[dict[str, Any]],
    house_style: str = "ruled",
    look: str = "auto",
    per_page: int = 6,
    title: Optional[str] = None,
    also_text_free: Optional[bool] = None,
    text_free: Optional[bool] = None,
    intro: Optional[dict[str, Any]] = None,
    plan_only: Optional[bool] = None,
    propose_roles: Optional[bool] = None,
    page_width: Optional[int] = None,
    seed: Optional[int] = None,
    save_to_gallery: Optional[bool] = None,
    nsfw: Optional[bool] = None,
) -> str:
    """Lay lettered panels out into whole comic pages (POST /pages, free, 12/min).
    panels: 1-120 of {imageUrl (required), letter:{boxes, faces}, label, camera, scene, beat, tags, cleanUrl}.
    house_style: ruled | cinematic | scrapbook. look: auto | house | action | collage | cutoff | album | clean.
    per_page 2-12 (default 6). Panel roles are normal | big | inset | bleed | kilter. also_text_free=true also returns
    a no-balloons copy of each page (textFreeImageUrl). intro={lines, heading} adds a title card.
    There is no right-to-left field in /pages: for manga reading order, order the panels yourself.
    Returns pages[{index, imageUrl, textFreeImageUrl, panels, roles, rows}].
    """
    return _post("/api/consistency/pages", _put(
        {"panels": panels, "houseStyle": house_style, "look": look, "perPage": per_page}, title=title,
        alsoTextFree=also_text_free, textFree=text_free, intro=intro, planOnly=plan_only,
        proposeRoles=propose_roles, pageWidth=page_width, seed=seed, saveToGallery=save_to_gallery, nsfw=nsfw))


@mcp.tool()
def comic_page(
    panels: list[dict[str, Any]],
    rows: Optional[list[int]] = None,
    roles: Optional[list[str]] = None,
    page: Optional[dict[str, Any]] = None,
    effects: Optional[dict[str, Any]] = None,
    title: Optional[str] = None,
    text_free: Optional[bool] = None,
    save_to_gallery: Optional[bool] = None,
    nsfw: Optional[bool] = None,
) -> str:
    """ONE page you lay out yourself (POST /page, 30/min): 1-12 panels of {imageUrl, videoUrl, boxes, cleanUrl}.
    rows = panels per row (1-4 per row, <=6 rows), e.g. [1, 2, 3]. roles: normal|big|inset|bleed|kilter per panel.
    page = {width 600-4000 (1800), margin, gutter, background}. effects = {tilt<=10, overlap<=20, slant<=30,
    shadow, radius, border, borderColor, seed}. Use this for manga-style custom page layouts.
    """
    return _post("/api/consistency/page", _put(
        {"panels": panels}, rows=rows, roles=roles, page=page, effects=effects, title=title,
        textFree=text_free, saveToGallery=save_to_gallery, nsfw=nsfw))


@mcp.tool()
def comic_strip(panels: list[dict[str, Any]], layout: Optional[dict[str, Any]] = None,
                title: Optional[str] = None) -> str:
    """Simple contact-sheet / strip of 1-24 panels. layout={columns 1-4, gutter, padding, background, panelWidth, border,
    borderColor}. Good for a character-consistency overview.
    """
    return _post("/api/consistency/strip", _put({"panels": panels}, layout=layout, title=title))


@mcp.tool()
def comic_intro_card(lines: list[str], heading: Optional[str] = None, width: Optional[int] = None,
                     height: Optional[int] = None, background: Optional[str] = None,
                     color: Optional[str] = None, text_free: Optional[bool] = None) -> str:
    """Title / intro card (1-5 lines) to put at the front of a comic."""
    return _post("/api/consistency/intro-card", _put(
        {"lines": lines}, heading=heading, width=width, height=height, background=background,
        color=color, textFree=text_free))


@mcp.tool()
def comic_continuity(panels: list[dict[str, Any]], nsfw: bool, story: Optional[str] = None,
                     sheet_tags: Optional[str] = None, second_character: Optional[str] = None,
                     with_images: bool = True) -> str:
    """Check 2-60 drawn panels for breaks (wardrobe, persons, place, arrangement, identity, order). Returns breaks[{kind, fix}]."""
    return _post("/api/consistency/continuity", _put(
        {"panels": panels, "nsfw": nsfw, "withImages": with_images}, story=story, sheetTags=sheet_tags,
        secondCharacter=second_character))


@mcp.tool()
def comic_review(story: str, panels: list[dict[str, Any]], nsfw: bool, intent: Optional[str] = None,
                 want: Optional[str] = None, sheet_tags: Optional[str] = None,
                 look_at_pictures: bool = True) -> str:
    """Review 1-40 drawn panels against the story. Runs the review route directly (20/min)."""
    return _post("/api/consistency/review", _put(
        {"story": story, "panels": panels, "nsfw": nsfw, "lookAtPictures": look_at_pictures},
        intent=intent, want=want, sheetTags=sheet_tags))


@mcp.tool()
def comic_export(files: list[dict[str, Any]], title: Optional[str] = None, kind: Optional[str] = None) -> str:
    """Zip pages for download. files: 1-400 of {url, name, convert?:'gif'}. Returns zipUrl valid 24 hours."""
    return _post("/api/consistency/export", _put({"files": files}, title=title, kind=kind))


@mcp.tool()
def comic_auto(story: str, model_id: str, prompt_prefix: str, nsfw: bool, count: Optional[int] = None,
               width: int = 832, height: int = 1216, seed: Optional[int] = None,
               negative_prompt: Optional[str] = None, concurrency: Optional[int] = None,
               extra: Optional[dict[str, Any]] = None, client_key: Optional[str] = None) -> str:
    """One-shot whole comic from a story (job kind `auto`): shot list, pictures, words and pages in the background.
    Check cost first with comic_run_estimate. `extra` merges other auto fields (storyDecides, comicId, runKey, lead,
    words, characters, ownCharacterMethod, sexClips, whoPicks, pageTakes, have, directions). Poll comic_job_status
    and comic_board. The comic may stop at step 'directions' (comic_directions) or wait on take choices (comic_choices).
    """
    draw = _put({"modelId": model_id, "promptPrefix": prompt_prefix, "width": width, "height": height},
                seed=seed, negativePrompt=negative_prompt, concurrency=concurrency)
    body = _put({"story": story, "nsfw": nsfw, "draw": draw}, count=count)
    if extra:
        body.update(extra)
    return _post("/api/consistency/jobs", _put({"kind": "auto", "body": body}, clientKey=client_key))


@mcp.tool()
def comic_run_estimate(auto_body: dict[str, Any]) -> str:
    """Token estimate for a comic_auto body (totals, plus clips cost when sexClips is true)."""
    return _post("/api/consistency/run-estimate", auto_body)


@mcp.tool()
def comic_job(kind: str, body: dict[str, Any], client_key: Optional[str] = None) -> str:
    """Start any consistency job. Kinds: sequence | story | captions | continue | import | continuity | edit | review |
    auto | read ({comicId, depth quick|full}) | spot ({comicId, changes[<=40 of redraw|rewrite|words|drop|reorder|use|reword|retake]})
    | approved ({comicId}) | bundle ({comicId, part: everything|cards|cards-worded|pages|pages-clean}) | script.
    Max 12 running per account; a repeated client_key returns the running job.
    """
    return _post("/api/consistency/jobs", _put({"kind": kind, "body": body}, clientKey=client_key))


@mcp.tool()
def comic_job_status(job_id: str) -> str:
    """Poll a consistency job: status processing | completed | failed, progress, result, error. Jobs live 2 hours."""
    return _get(f"/api/consistency/jobs/{_seg(job_id)}")


@mcp.tool()
def comic_job_stop(job_id: str) -> str:
    """Stop a consistency job after its current step."""
    return _post(f"/api/consistency/jobs/{_seg(job_id)}/stop", {})


@mcp.tool()
def comic_board() -> str:
    """List your comics with status, step, percent, pictures, jobId and chooseUrl."""
    return _get("/api/consistency/comics")


@mcp.tool()
def comic_directions(comic_id: str, pick: Optional[int] = None, feedback: Optional[str] = None,
                     own: Optional[str] = None, skip: bool = False) -> str:
    """When a comic is at step 'directions'. With no pick/own/skip it lists options[{title, pitch, beats, ending}].
    Otherwise choose: pick (0-2, optional feedback), own (your direction text), or skip=true.
    """
    path = f"/api/consistency/comics/{_seg(comic_id)}/directions"
    if pick is None and own is None and not skip:
        return _get(path)
    body: dict[str, Any] = {"skip": True} if skip else ({"own": own} if own else _put({"pick": pick}, feedback=feedback))
    return _post(path, body)


@mcp.tool()
def comic_choices(comic_id: str, page_id: Optional[str] = None, image_url: Optional[str] = None,
                  again: bool = False, count: Optional[int] = None) -> str:
    """Take choices. With only comic_id lists choices[{pageId, label, imageUrl, takes[]}]. With page_id + image_url picks that take;
    with page_id + again=true draws more takes (count).
    """
    base = f"/api/consistency/comics/{_seg(comic_id)}/choices"
    if not page_id:
        return _get(base)
    if again:
        return _post(f"{base}/{page_id}/again", _put({}, count=count))
    return _post(f"{base}/{page_id}", {"imageUrl": image_url})


@mcp.tool()
def comic_resume(comic_id: str) -> str:
    """Resume a stopped or waiting comic."""
    return _post(f"/api/consistency/comics/{_seg(comic_id)}/resume", {})


@mcp.tool()
def comic_queue(comics: list[dict[str, Any]], settings: Optional[dict[str, Any]] = None) -> str:
    """Queue 1-24 comics ([{story, name?}]) with shared auto settings (an auto body without story). Max 6 run at once."""
    return _post("/api/consistency/comics/queue", _put({"comics": comics}, settings=settings))


# ===========================================================================
# Entry point
# ===========================================================================

def main() -> None:
    # Log to stderr only — stdout is the MCP transport
    print("rfab-mcp starting (stdio)…", file=sys.stderr)
    if not resolve_api_key():
        print(
            "WARNING: RFAB_API_KEY is not set. Tools will fail until it is provided.",
            file=sys.stderr,
        )
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
