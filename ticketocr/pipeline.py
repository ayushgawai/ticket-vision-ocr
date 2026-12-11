"""Async extraction pipeline: barcode fast path, then preprocessing + OCR + VLM.

CPU-bound stages run in worker threads (OpenCV, zxing and the Tesseract subprocess release the
GIL), and a semaphore bounds how many tickets are in flight so latency degrades by queueing
instead of thrashing.
"""
import asyncio
import time
from dataclasses import asdict, dataclass

from .fields import FIELDS

BARCODE_CONF = 0.99  # CRC-verified payload


@dataclass
class Extraction:
    fields: dict
    confidence: dict
    path: str  # "barcode" | "full"
    needs_review: bool
    latency_ms: float = 0.0

    def to_dict(self):
        return asdict(self)


class TicketPipeline:
    def __init__(self, vlm, *, decode=None, preprocess=None, ocr=None, review_threshold=0.8,
                 max_concurrency=4):
        if None in (decode, preprocess, ocr):
            from . import vision
            decode = decode or vision.decode_barcode
            preprocess = preprocess or vision.preprocess
            ocr = ocr or vision.ocr_lines
        self.vlm, self.decode, self.preprocess, self.ocr = vlm, decode, preprocess, ocr
        self.review_threshold = review_threshold
        self.sem = asyncio.Semaphore(max_concurrency)

    async def extract(self, image) -> Extraction:
        t0 = time.perf_counter()
        async with self.sem:
            res = await self._run(image)
        res.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return res

    async def _run(self, image):
        ticket = await asyncio.to_thread(self.decode, image)
        if ticket is None:
            image = await asyncio.to_thread(self.preprocess, image)
            ticket = await asyncio.to_thread(self.decode, image)  # flattened image can rescue a tilted QR
        if ticket is not None:
            return Extraction(ticket, {f: BARCODE_CONF for f in FIELDS}, "barcode", False)
        lines = await asyncio.to_thread(self.ocr, image)
        fields, conf = await asyncio.to_thread(self.vlm.extract, image, lines)
        return Extraction(fields, conf, "full", min(conf.values()) < self.review_threshold)
