import asyncio
import threading
import time
import unittest

from tests.test_fields import TICKET, as_ocr
from ticketocr.fields import FIELDS
from ticketocr.pipeline import TicketPipeline
from ticketocr.synth import ticket_lines
from ticketocr.vlm import MockVLM


def make(decode, **kw):
    return TicketPipeline(MockVLM(), decode=decode, preprocess=lambda im: dict(im, pre=True),
                          ocr=lambda im: im["lines"], **kw)


class PipelineTest(unittest.TestCase):
    def test_barcode_fast_path_skips_ocr(self):
        pipe = make(lambda im: TICKET, review_threshold=0.8)
        pipe.ocr = lambda im: self.fail("OCR must not run on the fast path")
        res = asyncio.run(pipe.extract({}))
        self.assertEqual((res.path, res.fields, res.needs_review), ("barcode", TICKET, False))
        self.assertEqual(set(res.confidence), set(FIELDS))

    def test_barcode_rescued_after_preprocessing(self):
        res = asyncio.run(make(lambda im: TICKET if im.get("pre") else None).extract({}))
        self.assertEqual(res.path, "barcode")

    def test_full_path_and_review_routing(self):
        good = {"lines": as_ocr(ticket_lines(TICKET), conf=95)}
        weak = {"lines": as_ocr(ticket_lines(TICKET), conf=60)}
        pipe = make(lambda im: None, review_threshold=0.8)

        async def both():
            return await asyncio.gather(pipe.extract(good), pipe.extract(weak))

        a, b = asyncio.run(both())
        self.assertEqual((a.path, a.fields, a.needs_review), ("full", TICKET, False))
        self.assertEqual((b.path, b.fields, b.needs_review), ("full", TICKET, True))
        self.assertGreater(a.latency_ms, 0)

    def test_concurrency_is_bounded(self):
        live, peak, lock = [0], [0], threading.Lock()

        def slow_decode(im):
            with lock:
                live[0] += 1
                peak[0] = max(peak[0], live[0])
            time.sleep(0.02)
            with lock:
                live[0] -= 1
            return TICKET

        async def go():
            pipe = make(slow_decode, max_concurrency=3)
            return await asyncio.gather(*(pipe.extract({}) for _ in range(12)))

        self.assertEqual(len(asyncio.run(go())), 12)
        self.assertLessEqual(peak[0], 3)
        self.assertGreater(peak[0], 1)


if __name__ == "__main__":
    unittest.main()
