"""Run with:  python -m unittest discover -s tests -v   (from the project root)."""

import base64
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

_TMP = tempfile.mkdtemp(prefix="rfab-blobs-")
os.environ["RFAB_BLOB_DIR"] = _TMP
os.environ.setdefault("RFAB_API_KEY", "test")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rfab_mcp import blobcache as bc  # noqa: E402


def _png_data_url(n=30000):
    raw = b"\x89PNG\r\n\x1a\n" + os.urandom(n)
    return raw, "data:image/png;base64," + base64.b64encode(raw).decode()


class SanitizeTests(unittest.TestCase):
    def test_data_url_becomes_small_pointer_and_round_trips(self):
        raw, durl = _png_data_url()
        out = bc.sanitize({"mask": durl, "small": "data:image/png;base64,AAAA", "n": 3})
        ptr = out["mask"]
        self.assertTrue(ptr["blob"].startswith("blob:"))
        self.assertEqual(ptr["type"], "image/png")
        self.assertEqual(ptr["bytes"], len(raw))
        self.assertLess(len(json.dumps(ptr)), 600)
        self.assertEqual(out["small"], "data:image/png;base64,AAAA")
        self.assertEqual(Path(ptr["localPath"]).read_bytes(), raw)
        self.assertEqual(bc.expand_body({"mask_url": ptr["blob"]})["mask_url"], durl)

    def test_raw_base64_is_caught_and_round_trips(self):
        raw = b"\xff\xd8\xff" + os.urandom(20000)
        b64 = base64.b64encode(raw).decode()
        ptr = bc.sanitize({"imageBase64": b64})["imageBase64"]
        self.assertEqual(ptr["type"], "image/jpeg")
        self.assertEqual(bc.expand_value(ptr["blob"]), b64)

    def test_long_text_stays_a_string_and_pages_back_exactly(self):
        text = "".join(f"line {i}\r\n" for i in range(5000))
        out = bc.sanitize({"page": text})["page"]
        self.assertIsInstance(out, str)
        self.assertLess(len(out), bc.TEXT_HEAD_CHARS + 300)
        bid = out.split("read_blob('")[1].split("'")[0]
        got, off = out[: bc.TEXT_HEAD_CHARS], bc.TEXT_HEAD_CHARS
        while off is not None:
            r = bc.read_text(bid, off, 8000)
            got += r["text"]
            off = r["next_offset"]
        self.assertEqual(got, text)  # byte-exact, CRLF included

    def test_normal_results_untouched(self):
        data = {"a": "hello", "b": [1, 2, {"c": "x" * 500}]}
        self.assertEqual(bc.sanitize(data), data)


class BudgetTests(unittest.TestCase):
    def test_any_shape_is_bounded_and_recoverable(self):
        data = {"models": [{"id": f"m{i}", "name": "x" * 40, "tags": ["a", "b"]} for i in range(4000)]}
        out = bc.render(data)
        self.assertLessEqual(len(out), 6000)
        stub = json.loads(out)
        self.assertTrue(stub["truncated"])
        self.assertIn("list[4000]", stub["outline"]["models"])
        full, off = "", 0
        while off is not None:
            r = bc.read_text(stub["blob"], off, 8000)
            full += r["text"]
            off = r["next_offset"]
        self.assertEqual(len(json.loads(full)["models"]), 4000)

    def test_small_result_is_pretty_json(self):
        self.assertEqual(bc.render({"ok": True}), json.dumps({"ok": True}, indent=2))

    def test_many_media_items_still_tiny(self):
        _, durl = _png_data_url(200000)
        out = bc.render({"layers": [durl] * 30})
        self.assertLess(len(out), bc.MAX_RESULT_CHARS)
        self.assertNotIn("iVBOR", out)


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.secret = Path(self.d) / ".env"
        self.secret.write_text("RFAB_API_KEY=hunter2")

    def test_arbitrary_local_paths_are_never_read(self):
        body = {"prompt": str(self.secret), "image_url": ".env", "x": "/etc/passwd",
                "y": "C:\\Users\\me\\.ssh\\id_rsa", "z": ["README.md", str(self.secret)]}
        self.assertEqual(bc.expand_body(body), body)

    def test_blob_dir_path_is_allowed_but_traversal_is_not(self):
        raw, durl = _png_data_url(2000)
        ptr = bc._media_pointer(durl)
        self.assertEqual(bc.expand_value(ptr["localPath"]), durl)
        evil = str(Path(_TMP) / ".." / Path(self.d).name / (ptr["blob"][5:] + ".png"))
        self.assertEqual(bc.expand_value(evil), evil)
        shutil_copy = Path(self.d) / Path(ptr["localPath"]).name
        shutil_copy.write_bytes(raw)
        self.assertEqual(bc.expand_value(str(shutil_copy)), str(shutil_copy))  # copy outside dir: untouched

    def test_bad_refs(self):
        with self.assertRaises(ValueError):
            bc.expand_value("blob:0123456789abcdef")  # well-formed but unknown
        for s in ("blob:../../etc/passwd", "blob:*", "blob:", "blob: hi there", "blob:" + "g" * 16):
            self.assertEqual(bc.expand_value(s), s)  # not our token: untouched
        for bad in ("../../etc/passwd", "*", "0123456789abcde", ""):
            with self.assertRaises(ValueError):
                bc.read_text(bad)

    def test_read_blob_refuses_media(self):
        _, durl = _png_data_url()
        with self.assertRaises(ValueError):
            bc.read_text(bc._media_pointer(durl)["blob"])

    def test_cache_failure_never_leaks_payload(self):
        _, durl = _png_data_url()
        old = bc._store
        bc._store = lambda s: (_ for _ in ()).throw(OSError("disk full"))
        try:
            out = bc.render({"m": durl})
        finally:
            bc._store = old
        self.assertNotIn("iVBOR", out)
        self.assertIn("could not cache", out)

    def test_ttl_cleanup_only_touches_blob_files(self):
        _, durl = _png_data_url(1000)
        ptr = bc._media_pointer(durl)
        old_file = Path(ptr["localPath"])
        keep = Path(_TMP) / "notes.txt"
        keep.write_text("mine")
        past = time.time() - 30 * 86400
        for p in (old_file, keep):
            os.utime(p, (past, past))
        bc._last_cleanup = 0.0
        bc._maybe_cleanup()
        self.assertFalse(old_file.exists())
        self.assertTrue(keep.exists())


class ServerIntegrationTests(unittest.TestCase):
    def test_ok_and_err_are_bounded_and_read_blob_tool_works(self):
        try:
            from rfab_mcp import server
        except ImportError as e:  # mcp not installed
            self.skipTest(str(e))
        _, durl = _png_data_url(100000)
        out = json.loads(server._ok({"success": True, "mask": durl}))
        self.assertNotIn("iVBOR", json.dumps(out))
        err = server._err(server.RfabError("boom", 500, {"html": "<p>" + "x" * 90000}))
        self.assertLess(len(err), 10000)
        page = server._ok({"text": "some ordinary words " * 1000})
        bid = json.loads(page)["text"].split("read_blob('")[1].split("'")[0]
        r = json.loads(server.read_blob(bid, 3000, 100000))
        self.assertEqual(r["returned"], 8000)  # capped


if __name__ == "__main__":
    unittest.main()
