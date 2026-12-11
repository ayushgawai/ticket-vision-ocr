"""Load test: p50/p95 latency for the barcode path and the full path.

  python -m ticketocr.loadtest --n 40 --concurrency 8                 # in-process ASGI app
  python -m ticketocr.loadtest --url http://localhost:8080 --n 200    # a running service
"""
import argparse
import asyncio
import random
import time

import cv2
import httpx

from .evaluate import pct
from .synth import make_photo, random_ticket


def make_bodies(n, seed):
    """Half readable barcodes, half with the barcode covered (forces OCR + VLM)."""
    rng = random.Random(seed)
    return [cv2.imencode(".jpg", make_photo(random_ticket(rng), rng, occlude=i % 2 == 1))[1].tobytes()
            for i in range(n)]


async def run(n, concurrency, url=None, seed=11):
    bodies = make_bodies(n, seed)
    if url:
        client = httpx.AsyncClient(base_url=url, timeout=60)
    else:
        from .api import app
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", timeout=60)
    sem = asyncio.Semaphore(concurrency)
    lat = {"barcode": [], "full": []}
    errors = 0

    async def one(body):
        nonlocal errors
        async with sem:
            t0 = time.perf_counter()
            r = await client.post("/v1/extract", content=body, headers={"content-type": "image/jpeg"})
            ms = (time.perf_counter() - t0) * 1000
        if r.status_code != 200:
            errors += 1
            return
        lat[r.json()["path"]].append(ms)

    async with client:
        t0 = time.perf_counter()
        await asyncio.gather(*(one(b) for b in bodies))
        wall = time.perf_counter() - t0
    print(f"requests={n} concurrency={concurrency} errors={errors} wall={wall:.2f}s throughput={n / wall:.1f} req/s")
    for path, xs in lat.items():
        if xs:
            print(f"  {path:8s} n={len(xs):4d}  p50={pct(xs, 0.5):8.1f} ms  p95={pct(xs, 0.95):8.1f} ms  max={max(xs):8.1f} ms")
    return lat


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--url")
    args = ap.parse_args()
    asyncio.run(run(args.n, args.concurrency, args.url))


if __name__ == "__main__":
    main()
