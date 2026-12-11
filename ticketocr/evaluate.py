"""Evaluation: per-field exact match, calibration (ECE), review routing and a champion/challenger gate.

  python -m ticketocr.evaluate --n 60                       # real images: OpenCV + zxing + Tesseract
  python -m ticketocr.evaluate --simulate --n 400           # stdlib only: text-level OCR noise model
  python -m ticketocr.evaluate --simulate --no-repair --champion reports/champion_sim.json

Exits 1 when a --champion is given and the gate rejects the run.
"""
import argparse
import asyncio
import json
import math
import random
import sys
from dataclasses import dataclass

from .fields import FIELDS, decode_payload, encode_payload
from .pipeline import TicketPipeline
from .synth import noisy_ocr_lines, random_ticket
from .vlm import MockVLM

THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
OPERATING_THRESHOLD = 0.8


def pct(xs, q):
    """Nearest-rank percentile, q in (0, 1]."""
    xs = sorted(xs)
    return xs[max(0, math.ceil(q * len(xs)) - 1)] if xs else None


def ece(confs, correct, bins=10):
    """Expected calibration error over equal-width confidence bins."""
    n, total = len(confs), 0.0
    for b in range(bins):
        idx = [i for i, c in enumerate(confs) if b / bins <= c < (b + 1) / bins or (b == bins - 1 and c == 1.0)]
        if idx:
            acc = sum(correct[i] for i in idx) / len(idx)
            avg = sum(confs[i] for i in idx) / len(idx)
            total += len(idx) / n * abs(acc - avg)
    return round(total, 4) if n else None


def summarize(results, truths, **meta):
    n = len(results)
    hit = [{f: r.fields.get(f) == t[f] for f in FIELDS} for r, t in zip(results, truths)]
    full = [i for i, r in enumerate(results) if r.path == "full"]
    report = dict(meta, n=n)
    report["path_counts"] = {p: sum(r.path == p for r in results) for p in ("barcode", "full")}
    report["field_exact_match"] = {f: round(sum(h[f] for h in hit) / n, 4) for f in FIELDS}
    report["ticket_exact_match"] = round(sum(all(h.values()) for h in hit) / n, 4)
    if full:
        report["full_path_field_exact_match"] = {f: round(sum(hit[i][f] for i in full) / len(full), 4) for f in FIELDS}
        confs = [results[i].confidence[f] for i in full for f in FIELDS]
        correct = [hit[i][f] for i in full for f in FIELDS]
        report["ece_full_path"] = ece(confs, correct)
        report["mean_conf_full_path"] = round(sum(confs) / len(confs), 4)
    routing = []
    for thr in THRESHOLDS:
        auto = [i for i, r in enumerate(results) if r.path == "barcode" or min(r.confidence.values()) >= thr]
        routing.append({
            "threshold": thr,
            "review_rate": round(1 - len(auto) / n, 4),
            "auto_accept_accuracy": round(sum(all(hit[i].values()) for i in auto) / len(auto), 4) if auto else None,
        })
    report["routing"] = routing
    lat = {}
    for p in ("barcode", "full"):
        xs = [r.latency_ms for r in results if r.path == p]
        if xs:
            lat[p] = {"p50": pct(xs, 0.5), "p95": pct(xs, 0.95)}
    report["latency_ms"] = lat
    return report


def gate(champion, challenger, tol=0.01, ece_tol=0.02, review_tol=0.05):
    """Challenger may replace champion only if no field regresses by more than tol, ticket accuracy
    and auto-accept accuracy at the operating threshold hold, it does not buy that accuracy by
    sending more tickets to human review, and calibration does not degrade."""
    reasons = []
    for f in FIELDS:
        a, b = champion["field_exact_match"][f], challenger["field_exact_match"][f]
        if b < a - tol:
            reasons.append(f"{f} exact match {b:.3f} < champion {a:.3f} - {tol}")
    a, b = champion["ticket_exact_match"], challenger["ticket_exact_match"]
    if b < a - tol:
        reasons.append(f"ticket exact match {b:.3f} < champion {a:.3f} - {tol}")
    op = lambda r: next(x for x in r["routing"] if x["threshold"] == OPERATING_THRESHOLD)
    a, b = op(champion)["auto_accept_accuracy"] or 0, op(challenger)["auto_accept_accuracy"] or 0
    if b < a - tol:
        reasons.append(f"auto-accept accuracy @{OPERATING_THRESHOLD} {b:.3f} < champion {a:.3f} - {tol}")
    a, b = op(champion)["review_rate"], op(challenger)["review_rate"]
    if b > a + review_tol:
        reasons.append(f"review rate @{OPERATING_THRESHOLD} {b:.3f} > champion {a:.3f} + {review_tol}")
    a, b = champion.get("ece_full_path"), challenger.get("ece_full_path")
    if a is not None and b is not None and b > a + ece_tol:
        reasons.append(f"ECE {b:.3f} > champion {a:.3f} + {ece_tol}")
    return not reasons, reasons


@dataclass
class SimSample:
    payload: str  # None when the barcode is unreadable
    lines: list


def simulate_samples(n, seed, occlude=0.5):
    """Text-level stand-in for photos: barcode readable or not, plus noisy OCR lines."""
    rng = random.Random(seed)
    samples, truths = [], []
    for _ in range(n):
        t = random_ticket(rng)
        payload = encode_payload(t)
        r = rng.random()
        if r < occlude:
            payload = None                      # thumb over the QR
        elif r < occlude + 0.05:
            payload = None                      # too blurred to decode
        elif r < occlude + 0.08:
            payload = payload[:20] + "X" + payload[21:]  # misread module -> CRC rejects it
        samples.append(SimSample(payload, noisy_ocr_lines(t, rng, rng.betavariate(5, 1.5))))
        truths.append(t)
    return samples, truths


async def _run_all(pipe, items):
    return await asyncio.gather(*(pipe.extract(x) for x in items))


def run(args):
    vlm = MockVLM(repair=not args.no_repair)
    meta = {"mode": "simulate" if args.simulate else "image", "seed": args.seed,
            "variant": {"repair": not args.no_repair, "preprocess": not args.no_preprocess}}
    if args.simulate:
        samples, truths = simulate_samples(args.n, args.seed)
        pipe = TicketPipeline(vlm, decode=lambda s: decode_payload(s.payload) if s.payload else None,
                              preprocess=lambda s: s, ocr=lambda s: s.lines, max_concurrency=args.concurrency)
    else:
        from . import vision
        from .synth import make_photo
        rng = random.Random(args.seed)
        truths = [random_ticket(rng) for _ in range(args.n)]
        samples = [make_photo(t, rng, occlude=i % 2 == 1) for i, t in enumerate(truths)]
        pre = vision.preprocess if not args.no_preprocess else (lambda im: im)
        pipe = TicketPipeline(vlm, preprocess=pre, max_concurrency=args.concurrency)
    results = asyncio.run(_run_all(pipe, samples))
    return summarize(results, truths, **meta)


def print_report(r):
    print(f"mode={r['mode']} n={r['n']} seed={r['seed']} variant={r['variant']} paths={r['path_counts']}")
    print("field exact match: " + "  ".join(f"{f}={v:.3f}" for f, v in r["field_exact_match"].items()))
    if "full_path_field_exact_match" in r:
        print("  full path only:  " + "  ".join(f"{f}={v:.3f}" for f, v in r["full_path_field_exact_match"].items()))
        print(f"ticket exact match={r['ticket_exact_match']:.3f}  ECE(full path)={r['ece_full_path']:.3f}  "
              f"mean conf(full path)={r['mean_conf_full_path']:.3f}")
    else:
        print(f"ticket exact match={r['ticket_exact_match']:.3f}")
    print("routing: " + "  ".join(f"thr={x['threshold']}: review={x['review_rate']:.2f} auto_acc={x['auto_accept_accuracy']}"
                                  for x in r["routing"]))
    if r["mode"] == "image":
        print("latency ms: " + "  ".join(f"{p} p50={v['p50']} p95={v['p95']}" for p, v in r["latency_ms"].items()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--simulate", action="store_true", help="stdlib-only text noise model instead of images")
    ap.add_argument("--no-repair", action="store_true", help="ablation: disable OCR confusion repair")
    ap.add_argument("--no-preprocess", action="store_true", help="ablation: skip OpenCV preprocessing")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out", help="write the JSON report here")
    ap.add_argument("--champion", help="champion report JSON to gate against")
    args = ap.parse_args(argv)
    report = run(args)
    print_report(report)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=2)
    if args.champion:
        with open(args.champion) as fh:
            ok, reasons = gate(json.load(fh), report)
        print("GATE: PASS (challenger may be promoted)" if ok else "GATE: FAIL\n  - " + "\n  - ".join(reasons))
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
