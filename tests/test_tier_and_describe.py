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
except ImportError as e:
    raise unittest.SkipTest(str(e))


class Base(unittest.TestCase):
    def setUp(self):
        self.sent = []

        def handler(req):
            self.sent.append((req.method, req.url.path, json.loads(req.content or b"{}")))
            return httpx.Response(200, json={"success": True, "jobId": "j1"})

        def mk():
            c = RfabClient(api_key="x")
            c._client = httpx.Client(base_url="https://api.rfab.ai", transport=httpx.MockTransport(handler))
            return c

        server._client = mk


class TierReasonTests(Base):
    def test_generate_image_sends_tier_reason_only_when_given(self):
        server.generate_image("a cat")
        self.assertNotIn("tierReason", self.sent[-1][2])
        server.generate_image("a cat", resolution="4k", tier_reason="  poster print at A1 needs the 4k tier  ")
        method, path, body = self.sent[-1]
        self.assertEqual(path, "/api/image-generation/generate")
        self.assertEqual(body["tierReason"], "poster print at A1 needs the 4k tier")
        self.assertEqual(body["resolution"], "4k")

    def test_generate_video_sends_tier_reason(self):
        server.generate_video("slow pan, camera locked", image_url="https://x/y.png",
                              tier_reason="needs a 10 second hero shot")
        _, path, body = self.sent[-1]
        self.assertEqual(path, "/api/image-generation/generate-video")
        self.assertEqual(body["tierReason"], "needs a 10 second hero shot")

    def test_short_reason_rejected_before_any_request(self):
        for fn, kw in ((server.generate_image, {"prompt": "x"}), (server.generate_video, {"prompt": "x"})):
            out = json.loads(fn(tier_reason="too short", **kw))
            self.assertFalse(out["success"])
            self.assertIn("15 characters", out["error"])
        self.assertEqual(self.sent, [])


class DescribeImageTests(Base):
    def test_posts_expected_body(self):
        out = json.loads(server.describe_image("https://rfab-media.s3.amazonaws.com/a.png", "what colour is the hat?"))
        self.assertTrue(out["success"])
        method, path, body = self.sent[-1]
        self.assertEqual((method, path), ("POST", "/api/tools/describe-image"))
        self.assertEqual(body, {"imageUrl": "https://rfab-media.s3.amazonaws.com/a.png",
                                "question": "what colour is the hat?"})

    def test_question_optional(self):
        server.describe_image("https://x.example/a.webp")
        self.assertEqual(self.sent[-1][2], {"imageUrl": "https://x.example/a.webp"})

    def test_non_http_sources_refused_locally(self):
        for u in ("C:\\Users\\me\\pic.png", "/etc/passwd", "file:///x.png", "blob:0123456789abcdef", "", "data:image/png;base64,AAAA"):
            out = json.loads(server.describe_image(u))
            self.assertFalse(out["success"], u)
        self.assertEqual(self.sent, [])


class TokenBalanceTests(Base):
    def test_gets_balance_endpoint(self):
        out = json.loads(server.token_balance())
        self.assertTrue(out["success"])
        self.assertEqual(self.sent[-1][:2], ("GET", "/api/tokens/balance"))


if __name__ == "__main__":
    unittest.main()
