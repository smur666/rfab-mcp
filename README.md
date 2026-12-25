# rfab-mcp

An MCP (Model Context Protocol) server that exposes the **Reality Fabricator (rfab.ai)** Developer API as tools for AI agents: Claude Desktop, Claude Code, Cursor, **llama.cpp** `llama-server`, and any other MCP host that can launch a stdio server.

One API key unlocks images, video, music, 3D, vision, comics, chat and more.

## rfab documentation

This project wraps the public rfab API. The upstream docs are the source of truth for endpoints, parameters and pricing:

- **Short index (LLM-friendly):** https://rfab.ai/llms.txt
- **Full API reference (LLM-friendly):** https://rfab.ai/llms-full.txt
- **Site / API keys:** https://rfab.ai (Settings → API Keys)

If a tool here disagrees with the docs, the docs win. Open an issue or update the matching `@mcp.tool()` in `src/rfab_mcp/server.py`.

## Tools

| Area | Tools |
|------|--------|
| **Images** | `update_image_models`, `get_image_models`, `generate_image` (default `openai:gpt-image-2`, async), `image_job_status`, `update_img2img_models`, `get_img2img_models`, `img2img`, `inpaint`, `upscale_image`, `enhance_prompt`, `style_recipes`, `image_guide` |
| **Vision** | `describe_image(image_url, question?)` describes a picture or answers a question about it (public link; `film_upload` a local file first) |
| **Account** | `token_balance` shows the token balance the API key spends from |
| **Saving files** | `save_media(source, filename?, subdir?, overwrite?)`: saves an https result URL or a `blob:<id>` ref into `RFAB_OUTPUT_DIR`; the extension is set from the real file type |
| **Video / lip-sync** | `update_i2v_models`, `list_i2v_models`, `generate_video` (always a job; image or reference clips/sounds), `upscale_video`, `film_upload`, `film_reference_clip`, `list_lip_sync_models`, `generate_lip_sync` |
| **Character Lab** | `character_lab_guide`, `character_lab_create`, `character_lab_run`, `character_lab_view`, … |
| **Clip downloader** | `download_probe`, `download_clip`, `download_job_status`, … |
| **Video editor** | `video_editor_guide`, `video_editor_transcribe`, `video_editor_cut`, `video_editor_assemble_status` |
| **Agent tools** | `sound_effect`, `watch_video`, `web_search`, `read_page` |
| **Character from photo** | `character_from_photo_*` |
| **VTuber** | `vtuber_generate`, `vtuber_list`, `vtuber_get`, … |
| **3D Studio** | `model3d_capabilities`, `model3d_generate`, `model3d_texture`, `model3d_rig`, … |
| **Music Studio** | `music_models`, `music_lyrics`, `music_generate`, … |
| **Vision** | `segment_*`, `grounded_sam`, `parse_face`, `isolate_figure`, … |
| **Phone calls** | `phone_call`, `phone_call_status`, `phone_calls_list`, … |
| **Chat** | `chat_models`, `chat_completions` |
| **Comics / manga** | `comic_*` (30 tools: `comic_sheet_tags`, `comic_sequence`, `comic_draw_shot`, `comic_pages`, `comic_export`, `comic_auto`, …); raw entries `consistency_models` / `consistency_job` remain |
| **Film** | `film_guide` (entry point) |
| **Jobs** | `generation_job_status` |

Auth header on every call: `X-API-Key`. Base URL: `https://api.rfab.ai`.

---

## Setup

Requires **Python 3.10+** and an rfab API key (https://rfab.ai → Settings → API Keys).

### 1. Clone and create the virtual environment

Windows (PowerShell):

```powershell
git clone <this-repo-url> rfab-mcp
cd rfab-mcp
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

Linux / macOS:

```bash
git clone <this-repo-url> rfab-mcp
cd rfab-mcp
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

(`pip install -r requirements.txt` also works if you only want the dependencies. `run_server.py` can then launch the server without installing the package.)

The `.venv` folder is git-ignored, so each machine builds its own.

### 2. Set your API key

For a quick local test, set it in your shell:

```powershell
# Windows PowerShell
$env:RFAB_API_KEY = "rfab_your_key_here"
```

```bash
# Linux / macOS
export RFAB_API_KEY=rfab_your_key_here
```

On Windows you can save it once for your account instead, and leave `RFAB_API_KEY` out of every MCP config:

```powershell
[Environment]::SetEnvironmentVariable("RFAB_API_KEY", "rfab_your_key_here", "User")
```

The server reads that saved variable itself, so it also works in hosts that don't pass your environment on (Claude Desktop). A real key in the config's `env` block still wins.

Otherwise, for agents, the key goes in the agent's MCP config (see below). **Never commit a real key.** `mcp.json`, `.env`, and `*.local.json` are git-ignored; `.env.example`, `mcp.example.json` and `claude_desktop_config.rfab.snippet.json` are tracked templates that must only ever contain the placeholder.

### 3. Smoke test

```bash
# Optional: the MCP inspector UI
pip install "mcp[cli]"
mcp dev src/rfab_mcp/server.py

# Or run it directly over stdio (it will wait for an MCP client)
python -m rfab_mcp.server
```

---

## Add the server to your agent

Every host needs the same three things: the **venv's Python** as the command, the **module or launcher** as the argument, and `RFAB_API_KEY` in the environment. Use absolute paths and substitute your own checkout location below.

| | Windows | Linux / macOS |
|--|---------|---------------|
| Python | `C:\path\to\rfab-mcp\.venv\Scripts\python.exe` | `/path/to/rfab-mcp/.venv/bin/python` |
| Launcher | `C:\path\to\rfab-mcp\run_server.py` | `/path/to/rfab-mcp/run_server.py` |

### Claude Desktop

1. Open **Settings → Developer → Edit Config** (this opens `claude_desktop_config.json`).
2. Add the server under `mcpServers` (see `claude_desktop_config.rfab.snippet.json`):

   ```json
   {
     "mcpServers": {
       "rfab": {
         "command": "C:\\path\\to\\rfab-mcp\\.venv\\Scripts\\python.exe",
         "args": ["C:\\path\\to\\rfab-mcp\\run_server.py"],
         "env": {
           "RFAB_API_KEY": "rfab_your_key_here",
           "PYTHONPATH": "C:\\path\\to\\rfab-mcp\\src"
         }
       }
     }
   }
   ```

3. Fully quit and reopen Claude Desktop. The rfab tools appear once the server shows as running.

### Claude Code

```bash
claude mcp add rfab \
  --env RFAB_API_KEY=rfab_your_key_here \
  -- /path/to/rfab-mcp/.venv/bin/python /path/to/rfab-mcp/run_server.py
```

Use `claude mcp list` to confirm. Add `--scope user` to make it available in every project, or `--scope project` to write a shared `.mcp.json` (do not put a real key in a shared file; use an environment variable reference instead).

### Cursor and other `mcpServers`-style hosts

Cursor (`~/.cursor/mcp.json` or the project's `.cursor/mcp.json`), VS Code and most other hosts take the same JSON shape as Claude Desktop above. `mcp.example.json` is a starting point: copy it to `mcp.json` (git-ignored) and fill in your paths and key.

### llama.cpp (`llama-server`)

```bash
llama-server -m your-model.gguf --jinja --mcp-servers-config mcp.json
```

Check `llama-server --help` for your build; recent builds use `--mcp-servers-config` / `--mcp-servers-json`. Tools show up as `rfab_<toolname>` (or similar, depending on the host).

---

## Design notes

- **stdio transport** — works out of the box with Claude Desktop, Claude Code, Cursor and llama.cpp.
- **Fail-soft** — API errors are returned as JSON strings so the model can read them instead of crashing the tool loop.
- **Async jobs** — image, video, upscale and music jobs are polled with `image_job_status` (`GET /api/image-generation/job/:jobId`, jobs expire after 2 hours); other families have their own `*_status` tool.
- **Server instructions** carry rfab's agent guidance (when to make real art instead of placeholders, headers/buttons/loading animations, one style paragraph per project, `quality` left out).
- **Model catalog caches** — the catalogs are far too big to put in a model's context, so they are cached under `cache/` and filtered locally: `image_models.json` (also holds text-to-video entries, category `Video`), `img2img_models.json` and `i2v_models.json`. `get_image_models`, `get_img2img_models` and `list_i2v_models` filter the local file and refresh it automatically when it is missing or older than a week (falling back to the old file if the refresh fails; `refresh=true` forces it). The `update_*_models` tools refresh on demand. Cache contents are git-ignored and rebuilt on first use.
- **Big results never reach the model's context** — a single base64 mask or long page can be 50-150k tokens, enough to fill a local model's KV cache in one call. Every result goes through `blobcache.render`: huge base64 becomes a pointer like `{"blob": "blob:3fa2b1c0d9e8f7a6", "type": "image/png", "localPath": ...}`; long text keeps its first few thousand characters plus a marker (read the rest with the `read_blob` tool); and anything still over `RFAB_MAX_RESULT_CHARS` is cached and replaced by an outline. To reuse a cached image/mask, pass its `blob:<id>` string as the next tool's image/mask argument and the server swaps the real data in before the request. Only `blob:<id>` refs are expanded; local file paths in arguments are never read (prevents prompt-injected file exfiltration). Blobs live in `cache/blobs` (git-ignored) and are pruned after a week.
- **Input hardening** — ids that go into API URL paths (`job_id`, `lab_id`, ...) are validated (`[A-Za-z0-9_.:-]`, max 128, no `.`/`..`), because HTTP clients collapse `..` and a prompt-injected id like `../../account` would otherwise call another endpoint with your key. `film_upload` only sends common media: mp4/m4v/mov/webm/mkv video, mp3/wav/m4a/ogg/flac/aac audio and png/jpg/webp/gif pictures, up to 40 MB, with the file's first bytes checked against its extension and symlinks resolved first; `.env`, keys, scripts and unusual containers (avi, wmv) are refused.
- **Saving results** — generation tools return URLs only; `save_media` is the one tool that writes to disk. It is confined to `RFAB_OUTPUT_DIR` (the model picks only a plain `filename` and optional `subdir`), takes the extension from the file's actual bytes (png/jpg/webp/gif, mp4/mov/webm, mp3/wav; HTML or other content is refused), downloads only over https from allowed hosts with no redirects, refuses hosts that resolve to private/loopback/metadata addresses, never sends your API key, caps the size, and never overwrites unless `overwrite=true`.
- **Known rfab API limits** (per the API docs, not MCP bugs): `img2img` is synchronous and documents no `width`/`height`/`async` options, so output size follows the source/model. Requests for a higher tier (a `quality` above default, `resolution` 2k/4k, Seedance 2.5 clips of 15 s or less) need a `tier_reason` of 15+ characters (sent as `tierReason`); without it the API answers `TIER_NEEDS_REASON`.
- **Style shortcuts** — prefer `style: "pixel-art" | "photorealistic" | "anime" | "fast" | "premium"` over memorizing model IDs.
- **Comics** — the `/api/consistency` flow is wrapped: engine -> character sheet -> shot list -> draw each panel -> lettering -> pages -> zip. 18+ work needs `nsfw` sent explicitly. `/pages` has no right-to-left field, so order panels yourself for manga. Film and comic-to-video remain thin entry points.

---

## Environment variables

| Variable | Default | Meaning |
|----------|---------|---------|
| `RFAB_API_KEY` | *(required)* | API key; on Windows, falls back to the saved user / system variable |
| `RFAB_BASE_URL` | `https://api.rfab.ai` | Override base URL |
| `RFAB_TIMEOUT` | `120` | HTTP timeout seconds |
| `RFAB_CACHE_DIR` | `<project>/cache` | Where the model catalog caches live |
| `RFAB_CACHE_MAX_AGE_DAYS` | `7` | Cached catalogs older than this are re-fetched automatically |
| `RFAB_MAX_RESULT_CHARS` | `24000` | Hard cap on any tool result (about 6-8k tokens); bigger results are cached and replaced by an outline |
| `RFAB_BLOB_MAX_INLINE` | `1500` | `data:` URLs longer than this are moved to disk and replaced by a `blob:<id>` pointer |
| `RFAB_BLOB_MAX_RAW_B64` | `4000` | Same, for raw base64 strings without a `data:` prefix |
| `RFAB_BLOB_MAX_TEXT` / `RFAB_BLOB_TEXT_HEAD` | `8000` / `3000` | Longer text is cut to this many leading characters; the rest is read with `read_blob` |
| `RFAB_BLOB_DIR` | `<project>/cache/blobs` | Where cached blobs live |
| `RFAB_BLOB_TTL_DAYS` / `RFAB_BLOB_MAX_TOTAL_MB` | `7` / `1024` | Old blobs are pruned by age, then oldest-first past the size cap |
| `RFAB_OUTPUT_DIR` | `<project>/output` | The only folder `save_media` may write into (set this to your asset folder) |
| `RFAB_SAVE_ALLOWED_HOSTS` | *(empty)* | Extra hosts `save_media` may download from, e.g. `media.example.org,.cdn.example.com` (default: `rfab-media.s3.amazonaws.com` and `*.rfab.ai`) |
| `RFAB_SAVE_MAX_MB` | `200` | Largest file `save_media` will download |
| `RFAB_UPLOAD_EXTRA_EXT` | *(empty)* | Extra file extensions `film_upload` may send, e.g. `.avi,.wmv` (no content check) |
| `RFAB_UPLOAD_DIRS` | *(unset)* | If set (`;` on Windows, `:` elsewhere), `film_upload` only reads files inside these folders |

---

## Project layout

```
src/rfab_mcp/server.py   MCP tools (one @mcp.tool() per rfab endpoint) and the catalog cache
src/rfab_mcp/client.py   thin httpx client (X-API-Key auth, error handling, blob-ref expansion)
src/rfab_mcp/blobcache.py  size budget, blob cache and read_blob paging
tests/                   `python -m unittest discover -s tests -v`
run_server.py            launcher that works without `pip install -e .`
cache/                   local model catalogs (contents git-ignored)
mcp.example.json         template config for mcpServers-style hosts
claude_desktop_config.rfab.snippet.json   template for Claude Desktop
.env.example             template for local environment variables
```

## Extending

Add a tool:

```python
@mcp.tool()
def my_new_endpoint(arg: str) -> str:
    """Docstring becomes the tool description for the model."""
    try:
        with _client() as c:
            return _ok(c.post_json("/api/...", {"arg": arg}))
    except Exception as e:
        return _err(e)
```

Then restart the MCP process (your agent respawns it on demand, or restart the host app). Check the endpoint's request shape in https://rfab.ai/llms-full.txt first.

---

## License

Use at your own risk. You are responsible for rfab's terms of service and content policies (including 18+ consistency routes).
