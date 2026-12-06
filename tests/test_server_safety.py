"""Run with:  python -m unittest discover -s tests -v   (from the project root)."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("RFAB_API_KEY", "test")
os.environ.setdefault("RFAB_BLOB_DIR", tempfile.mkdtemp(prefix="rfab-blobs-"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

try:
    import httpx
    from rfab_mcp import server
    from rfab_mcp.client import RfabClient
except ImportError as e:  # mcp / httpx not installed
    raise unittest.SkipTest(str(e))

MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64
WEBM = b"\x1a\x45\xdf\xa3" + b"\x00" * 64
WEBP = b"RIFF\x24\x00\x00\x00WEBPVP8 " + b"\x00" * 64
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
MP3 = b"ID3\x03\x00\x00" + b"\x00" * 64
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 64


class SegTests(unittest.TestCase):
    def test_good_ids_pass_unchanged(self):
        for v in ("abc123", "3fa2b1c0-d9e8-4f7a-b6c5-0123456789ab", "job_1.2:x", "A" * 128):
            self.assertEqual(server._seg(v), v)

    def test_bad_ids_rejected(self):
        for v in ("..", ".", "../../account", "a/b", "a\\b", "a?x=1", "a#b", "a b", "%2e%2e", "a%2fb",
                  "", " ", "\n", "a\x00b", "x" * 129, "-leading", ".hidden", "a;b", "🙂"):
            with self.assertRaises(ValueError, msg=repr(v)):
                server._seg(v)

    def test_tool_with_traversal_id_never_sends_a_request(self):
        sent = []

        def handler(req):
            sent.append(str(req.url))
            return httpx.Response(200, json={"ok": True})

        def mk():
            c = RfabClient(api_key="x")
            c._client = httpx.Client(base_url="https://api.rfab.ai", transport=httpx.MockTransport(handler))
            return c

        server._client = mk
        out = json.loads(server.download_job_delete("../../account"))
        self.assertFalse(out["success"])
        self.assertEqual(sent, [])
        out = json.loads(server.image_job_status("abc123"))
        self.assertEqual(sent, ["https://api.rfab.ai/api/image-generation/job/abc123"])

    def test_no_unvalidated_placeholders_left_in_source(self):
        import re
        src = Path(server.__file__).read_text(encoding="utf-8")
        bad = re.findall(r'f"/api/[^"\n]*\{(?!_seg\()[^"\n]*"', src)
        self.assertEqual(bad, [])


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        os.environ.pop("RFAB_UPLOAD_DIRS", None)

    def w(self, name, data):
        p = self.d / name
        p.write_bytes(data)
        return str(p)

    def test_common_formats_allowed(self):
        for name, data in (("a.mp4", MP4), ("a.MOV", MP4), ("a.webm", WEBM), ("a.mkv", WEBM),
                           ("a.webp", WEBP), ("a.png", PNG), ("a.mp3", MP3), ("a.wav", WAV)):
            self.assertEqual(server._check_upload(self.w(name, data)).name, name)

    def test_obscure_and_sensitive_types_refused(self):
        for name in ("clip.avi", "clip.wmv", "notes.txt", ".env", "id_rsa", "key.pem", "x.py", "x.exe", "noext"):
            with self.assertRaises(ValueError, msg=name):
                server._check_upload(self.w(name, MP4))

    def test_content_must_match_extension(self):
        with self.assertRaises(ValueError):
            server._check_upload(self.w("secrets.mp4", b"RFAB_API_KEY=hunter2\n" * 10))
        with self.assertRaises(ValueError):
            server._check_upload(self.w("fake.webm", MP4))
        with self.assertRaises(ValueError):
            server._check_upload(self.w("empty.mp4", b""))

    def test_missing_dir_and_size_cap(self):
        with self.assertRaises(ValueError):
            server._check_upload(str(self.d / "nope.mp4"))
        with self.assertRaises(ValueError):
            server._check_upload(str(self.d))
        old = server._UPLOAD_MAX_BYTES
        server._UPLOAD_MAX_BYTES = 10
        try:
            with self.assertRaises(ValueError):
                server._check_upload(self.w("big.mp4", MP4))
        finally:
            server._UPLOAD_MAX_BYTES = old

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_symlink_cannot_launder_a_name(self):
        secret = self.d / "secret.txt"
        secret.write_text("password")
        link = self.d / "innocent.mp4"
        link.symlink_to(secret)
        with self.assertRaises(ValueError):
            server._check_upload(str(link))

    def test_upload_dir_restriction(self):
        inside = self.w("ok.mp4", MP4)
        other = Path(tempfile.mkdtemp()) / "other.mp4"
        other.write_bytes(MP4)
        os.environ["RFAB_UPLOAD_DIRS"] = str(self.d)
        try:
            server._check_upload(inside)
            with self.assertRaises(ValueError):
                server._check_upload(str(other))
            with self.assertRaises(ValueError):
                server._check_upload(str(self.d / ".." / other.parent.name / "other.mp4"))
        finally:
            os.environ.pop("RFAB_UPLOAD_DIRS", None)

    def test_film_upload_tool_sends_only_checked_files(self):
        sent = []

        def handler(req):
            sent.append(req.content[:200])
            return httpx.Response(200, json={"url": "https://x/y.mp4"})

        def mk():
            c = RfabClient(api_key="x")
            c._client = httpx.Client(base_url="https://api.rfab.ai", transport=httpx.MockTransport(handler))
            return c

        server._client = mk
        bad = json.loads(server.film_upload(self.w(".env", b"RFAB_API_KEY=hunter2")))
        self.assertFalse(bad["success"])
        self.assertEqual(sent, [])
        good = json.loads(server.film_upload(self.w("clip.webm", WEBM)))
        self.assertEqual(good["url"], "https://x/y.mp4")
        self.assertEqual(len(sent), 1)


class WebpTests(unittest.TestCase):
    def test_webp_results_are_cached_with_webp_sidecar(self):
        import base64
        from rfab_mcp import blobcache as bc
        raw = WEBP + os.urandom(20000)
        for payload in ("data:image/webp;base64," + base64.b64encode(raw).decode(),
                        base64.b64encode(raw).decode()):
            ptr = bc.sanitize({"img": payload})["img"]
            self.assertEqual(ptr["type"], "image/webp")
            self.assertTrue(ptr["localPath"].endswith(".webp"))
            self.assertEqual(bc.expand_value(ptr["blob"]), payload)


if __name__ == "__main__":
    unittest.main()
