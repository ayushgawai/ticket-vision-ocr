"""FastAPI service. POST raw image bytes to /v1/extract; Prometheus metrics on /metrics.

  uvicorn ticketocr.api:app --port 8080
"""
import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from .fields import FIELDS
from .pipeline import TicketPipeline
from .vision import load_image
from .vlm import make_vlm

MAX_BYTES = 10 * 1024 * 1024
MODEL_VERSION = os.environ.get("MODEL_VERSION", "dev")

REQUESTS = Counter("ticket_requests_total", "Extraction requests by path", ["path"])
LATENCY = Histogram("ticket_latency_seconds", "End-to-end extraction latency", ["path"],
                    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10))
REVIEW = Counter("ticket_review_routed_total", "Tickets routed to human review")
FIELD_CONF = Histogram("ticket_field_confidence", "Per-field confidence (full path)", ["field"],
                       buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0))
ERRORS = Counter("ticket_errors_total", "Rejected or failed requests", ["reason"])

app = FastAPI(title="ticket-vision-ocr")
pipeline = TicketPipeline(make_vlm(), review_threshold=float(os.environ.get("REVIEW_THRESHOLD", "0.8")),
                          max_concurrency=int(os.environ.get("MAX_CONCURRENCY", "4")))


@app.post("/v1/extract")
async def extract(request: Request):
    body = await request.body()
    if len(body) > MAX_BYTES:
        ERRORS.labels("too_large").inc()
        raise HTTPException(413, "image larger than 10 MiB")
    image = load_image(body)
    if image is None:
        ERRORS.labels("bad_image").inc()
        raise HTTPException(400, "body is not a decodable image")
    try:
        res = await pipeline.extract(image)
    except Exception:
        ERRORS.labels("pipeline").inc()
        raise
    REQUESTS.labels(res.path).inc()
    LATENCY.labels(res.path).observe(res.latency_ms / 1000)
    if res.path == "full":
        for f in FIELDS:
            FIELD_CONF.labels(f).observe(res.confidence[f])
    if res.needs_review:
        REVIEW.inc()
    return dict(res.to_dict(), model_version=MODEL_VERSION)


@app.get("/healthz")
async def healthz():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
