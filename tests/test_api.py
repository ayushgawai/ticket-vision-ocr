import importlib.util
import random
import unittest

HAVE = all(importlib.util.find_spec(m) for m in ("fastapi", "httpx", "prometheus_client", "cv2", "zxingcpp"))

if HAVE:
    import cv2
    from fastapi.testclient import TestClient

    from ticketocr.api import app
    from ticketocr.synth import random_ticket, render_ticket


@unittest.skipUnless(HAVE, "needs fastapi, httpx, prometheus-client, opencv, zxing-cpp")
class ApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health(self):
        self.assertEqual(self.client.get("/healthz").json()["status"], "ok")

    def test_extract_barcode_path_and_metrics(self):
        t = random_ticket(random.Random(9))
        body = cv2.imencode(".png", render_ticket(t)[0])[1].tobytes()
        r = self.client.post("/v1/extract", content=body, headers={"content-type": "image/png"})
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual((data["path"], data["fields"], data["needs_review"]), ("barcode", t, False))
        metrics = self.client.get("/metrics").text
        self.assertIn('ticket_requests_total{path="barcode"}', metrics)
        self.assertIn("ticket_latency_seconds_bucket", metrics)

    def test_rejects_non_image(self):
        r = self.client.post("/v1/extract", content=b"hello", headers={"content-type": "image/png"})
        self.assertEqual(r.status_code, 400)
        self.assertIn('ticket_errors_total{reason="bad_image"}', self.client.get("/metrics").text)


if __name__ == "__main__":
    unittest.main()
