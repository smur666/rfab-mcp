"""Run with:  python -m unittest discover -s tests -v   (from the project root)."""

import base64
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("RFAB_API_KEY", "test")
os.environ["RFAB_BLOB_DIR"] = tempfile.mkdtemp(prefix="rfab-blobs-")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

try:
    import httpx
    from rfab_mcp import blobcache as bc
    from rfab_mcp import savemedia as sm
except ImportError as e:
    raise unittest.SkipTest(str(e))

PNG = b"\x89PNG\r\n\x1a\n" + b"\x01" * 200
JPG = b"\xff\xd8\xff\xe0" + b"\x02" * 200
WEBP = b"RIFF\x24\x00\x00\x00WEBPVP8 " + b"\x03" * 200
MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x04" * 200
GOOD = "https://rfab-media.s3.amazonaws.com/u/1/image.png"


class Base(unittest.TestCase):
    def setUp(self):
        self.out = Path(tempfile.mkdtemp(prefix="rfab-out-"))
        os.environ["RFAB_OUTPUT_DIR"] = str(self.out)
        os.environ.pop("RFAB_SAVE_ALLOWED_HOSTS", None)
        os.environ.pop("RFAB_SAVE_MAX_MB", None)
        self.requests = []
        self.body, self.status, self.headers = PNG, 200, {}
        self._res, self._mk = sm._resolve_ips, sm._make_client
        sm._resolve_ips = lambda host: ["52.216.0.1"]
        sm._make_client = self._client

    def tearDown(self):
        sm._resolve_ips, sm._make_client = self._res, self._mk

    def _client(self):
        def handler(req):
            self.requests.append(req)
            return httpx.Response(self.status, content=self.body, headers=self.headers)
        return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)

    def files(self):
        return sorted(str(p.relative_to(self.out)) for p in self.out.rglob("*") if p.is_file())


class DownloadTests(Base):
    def test_saves_and_names_from_content(self):
        r = sm.save(GOOD)
        self.assertEqual(Path(r["path"]).read_bytes(), PNG)
        self.assertTrue(Path(r["path"]).name.startswith("image-") and r["path"].endswith(".png"))
        self.assertEqual(r["type"], ".png")

    def test_extension_comes_from_bytes_not_from_the_model(self):
        self.body = JPG
        self.assertTrue(sm.save(GOOD, filename="pic.png")["path"].endswith("pic.jpg"))
        self.body = WEBP
        self.assertTrue(sm.save(GOOD, filename="pic2")["path"].endswith("pic2.webp"))
        self.body = MP4
        self.assertTrue(sm.save(GOOD, filename="clip")["path"].endswith("clip.mp4"))

    def test_no_overwrite_by_default(self):
        a = sm.save(GOOD, filename="x")["path"]
        self.body = PNG + b"more"
        b = sm.save(GOOD, filename="x")["path"]
        self.assertTrue(b.endswith("x-1.png"))
        self.assertEqual(Path(a).read_bytes(), PNG)
        c = sm.save(GOOD, filename="x", overwrite=True)["path"]
        self.assertEqual(c, a)
        self.assertEqual(Path(a).read_bytes(), PNG + b"more")

    def test_subdir_created_inside_output_only(self):
        r = sm.save(GOOD, filename="a", subdir="proj/chars")
        self.assertEqual(Path(r["path"]).parent, (self.out / "proj" / "chars").resolve())

    def test_api_key_is_never_sent(self):
        sm.save(GOOD)
        h = {k.lower() for k in self.requests[0].headers}
        self.assertFalse(h & {"x-api-key", "authorization", "cookie"})

    def test_junk_and_errors_leave_nothing_behind(self):
        self.body = b"<html>error</html>" * 10
        with self.assertRaises(ValueError):
            sm.save(GOOD)
        self.body, self.status = PNG, 404
        with self.assertRaises(ValueError):
            sm.save(GOOD)
        self.status, self.headers = 302, {"location": "https://evil.example/x.png"}
        with self.assertRaisesRegex(ValueError, "redirects"):
            sm.save(GOOD)
        self.assertEqual(self.files(), [])

    def test_size_cap_header_and_streaming(self):
        os.environ["RFAB_SAVE_MAX_MB"] = "0.0001"  # ~104 bytes
        self.body = PNG
        with self.assertRaises(ValueError):
            sm.save(GOOD)
        self.assertEqual(self.files(), [])


class UrlGuardTests(Base):
    def test_bad_urls_refused_without_any_request(self):
        for u in ("http://rfab-media.s3.amazonaws.com/a.png",
                  "https://evil.com/a.png",
                  "https://rfab-media.s3.amazonaws.com.evil.com/a.png",
                  "https://evilrfab.ai/a.png",
                  "https://rfab.ai@evil.com/a.png",
                  "https://user:pw@rfab.ai/a.png",
                  "https://rfab.ai:8443/a.png",
                  "https://127.0.0.1/a.png", "https://[::1]/a.png", "https://169.254.169.254/latest/meta-data",
                  "https://localhost/a.png", "file:///etc/passwd", "ftp://rfab.ai/a.png", "//rfab.ai/a.png", ""):
            with self.assertRaises(ValueError, msg=u):
                sm.save(u)
        self.assertEqual(self.requests, [])

    def test_subdomains_of_rfab_allowed(self):
        self.assertTrue(sm.save("https://cdn.rfab.ai/a.png")["success"])
        self.assertTrue(sm.save("https://rfab.ai/a.png")["success"])

    def test_private_resolution_refused(self):
        for ip in ("10.0.0.5", "127.0.0.1", "169.254.169.254", "192.168.1.1", "::1"):
            sm._resolve_ips = lambda host, ip=ip: [ip]
            with self.assertRaises(ValueError, msg=ip):
                sm.save(GOOD)
        sm._resolve_ips = lambda host: ["52.216.0.1", "10.0.0.5"]  # any private answer poisons it
        with self.assertRaises(ValueError):
            sm.save(GOOD)
        self.assertEqual(self.requests, [])

    def test_extra_hosts_via_env(self):
        with self.assertRaises(ValueError):
            sm.save("https://media.example.org/a.png")
        os.environ["RFAB_SAVE_ALLOWED_HOSTS"] = "media.example.org"
        self.assertTrue(sm.save("https://media.example.org/a.png")["success"])


class PathGuardTests(Base):
    def test_bad_filenames(self):
        for n in ("../x", "a/b", "a\\b", "C:\\x", "..", "a..b", "con", "NUL", "com1.txt", "", " ", "x" * 101,
                  "-x", "x\x00y", "x:y", "~/x"):
            if n == "":
                continue  # empty filename means "use the default"
            with self.assertRaises(ValueError, msg=repr(n)):
                sm.save(GOOD, filename=n)
        self.assertEqual(self.files(), [])

    def test_bad_subdirs(self):
        for d in ("..", "../x", "a/../../b", "/etc", "C:\\Windows", "a/b/c/d/e", ".hidden", "con", "a/ /b", "x\x00"):
            with self.assertRaises(ValueError, msg=repr(d)):
                sm.save(GOOD, subdir=d)
        self.assertEqual(self.files(), [])
        self.assertEqual(self.requests, [])

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_symlinked_subdir_cannot_escape(self):
        outside = Path(tempfile.mkdtemp())
        (self.out / "link").symlink_to(outside)
        with self.assertRaises(ValueError):
            sm.save(GOOD, subdir="link")
        self.assertEqual(list(outside.iterdir()), [])

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_symlinked_target_not_overwritten(self):
        victim = Path(tempfile.mkdtemp()) / "victim.png"
        victim.write_bytes(b"keep")
        (self.out / "x.png").symlink_to(victim)
        with self.assertRaises(ValueError):
            sm.save(GOOD, filename="x", overwrite=True)
        self.assertEqual(victim.read_bytes(), b"keep")


class BlobTests(Base):
    def test_blob_source_saves_decoded_file(self):
        durl = "data:image/webp;base64," + base64.b64encode(WEBP + os.urandom(30000)).decode()
        ptr = bc._media_pointer(durl)
        r = sm.save(ptr["blob"], filename="mask")
        self.assertTrue(r["path"].endswith("mask.webp"))
        self.assertEqual(self.requests, [])

    def test_text_and_unknown_blobs_refused(self):
        text = "ordinary words " * 1000
        bid = bc._truncate_text(text).split("read_blob('")[1].split("'")[0]
        with self.assertRaises(ValueError):
            sm.save("blob:" + bid)
        with self.assertRaises(ValueError):
            sm.save("blob:0123456789abcdef")
        with self.assertRaises(ValueError):
            sm.save("blob:../../etc/passwd")


class ServerToolTests(Base):
    def test_tool_returns_json_errors_not_exceptions(self):
        from rfab_mcp import server
        import json
        ok = json.loads(server.save_media(GOOD, filename="t"))
        self.assertTrue(ok["success"])
        bad = json.loads(server.save_media("https://evil.com/x.png"))
        self.assertFalse(bad["success"])
        self.assertIn("not allowed", bad["error"])


if __name__ == "__main__":
    unittest.main()
