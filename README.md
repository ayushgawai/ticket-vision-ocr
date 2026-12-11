# ticket-vision-ocr

Turns phone photos of printed lottery-style tickets into structured fields
(`ticket_id`, `game`, `draw_date`, `numbers`, `price`). The pipeline is asynchronous. When the QR
code is readable and its CRC checks out, every field comes from the barcode. Otherwise the image is
flattened with OpenCV, read with Tesseract, and the fields are extracted by a vision-language model
(Qwen2.5-VL, optionally LoRA-tuned). A rule-based mock replaces the VLM so everything runs on CPU.
Each field carries a confidence score, and tickets with a low score go to human review.

The tickets are synthetic: the generator draws random ground truth, prints it, and then makes the
print look like a hand-held phone photo.

## Design

```
                image bytes
                     │
        POST /v1/extract (FastAPI, asyncio)
                     │
             ┌───────▼────────┐  semaphore bounds tickets in flight;
             │  TicketPipeline │  CPU stages run in worker threads
             └───────┬────────┘
                     │
        ┌────────────▼────────────┐   CRC-valid payload
        │ QR decode (zxing-cpp)   ├──────────────────────────────┐
        └────────────┬────────────┘                              │
                     │ miss                                      │
        ┌────────────▼────────────┐                              │
        │ OpenCV preprocess       │                              │
        │  perspective → glare /  │                              │
        │  illumination → deskew  │                              │
        └────────────┬────────────┘                              │
        ┌────────────▼────────────┐   rescued (tilted QR)        │
        │ QR decode again         ├──────────────────────────────┤
        └────────────┬────────────┘                              │
                     │ miss                                      │
        ┌────────────▼────────────┐                              │
        │ Tesseract OCR (TSV,     │                              │
        │  per-word confidence)   │                              │
        └────────────┬────────────┘                              │
        ┌────────────▼────────────┐                              │
        │ VLM: Qwen2.5-VL (+LoRA) │                              │
        │  or MockVLM (parser +   │                              │
        │  OCR-confusion repair)  │                              │
        └────────────┬────────────┘                              │
        ┌────────────▼────────────┐                              │
        │ validators: Luhn, date, │                              │
        │ game rules, price table │                              │
        └────────────┬────────────┘                              │
                     │ path="full"                path="barcode" │
                     ▼                            conf=0.99      ▼
             min(conf) < 0.8 ? ──yes──► needs_review=true   (auto-accept)
                     │no
                     ▼
               auto-accept               /metrics → Prometheus (GKE PodMonitoring)

  offline:  synth tickets ─► evaluate (exact match, ECE, routing sweep) ─► champion/challenger gate
            synth tickets ─► train/lora_tune.py (PEFT LoRA + Optuna) ─► adapter ─► QwenVLM
  deploy:   Docker ─► GKE: stable Deployment + HPA, canary Deployment, Gateway HTTPRoute 90/10
```

| Component | Choice | Why |
|---|---|---|
| Concurrency | `asyncio` + `asyncio.to_thread`, semaphore per process | OpenCV, zxing and the Tesseract subprocess release the GIL. The semaphore turns overload into queueing instead of thrashing. |
| Fast path | QR code holding all fields + CRC32, decoded with zxing-cpp | One decode replaces OCR and the VLM. Because of the CRC, a misread module sends the ticket to the full path instead of returning wrong data. |
| Preprocessing | Largest bright quad → perspective warp; median background division + CLAHE; projection-profile deskew | Each step is deterministic and has no learned parameters. The deskew is a variance search, so OpenCV's `minAreaRect` angle conventions don't matter. |
| OCR | Tesseract 5 via subprocess, TSV output, character whitelist | Gives per-word confidences, which the field confidence is built from. No Python wrapper dependency. |
| Field extraction | `MockVLM` (default) = label fuzzy-match + look-alike repair (O↔0, I↔1, S↔5…) + validators. `QwenVLM` = Qwen2.5-VL-3B with an OCR hint, JSON output | The mock runs on CPU in CI. The real model is swapped in with `TICKET_VLM=qwen`. |
| Confidence | Mean OCR word confidence × 0.3 when the validator fails (Luhn check digit, real date, game's number count/range/uniqueness, price table) | Validators catch most single-character errors, so wrong values mostly end up below the review threshold. |
| Review routing | Ticket goes to review if any field's confidence < 0.8 (`REVIEW_THRESHOLD`) | The eval reports review rate against auto-accept accuracy for thresholds 0.5–0.9. |
| Evaluation | Per-field exact match, ticket exact match, ECE (10 bins, full path), routing sweep, p50/p95 latency per path | `ticketocr/evaluate.py` |
| Regression gate | Challenger fails if any field drops > 1 pt, ticket accuracy or auto-accept accuracy drops > 1 pt, review rate rises > 5 pts, or ECE rises > 0.02 | The review-rate check stops a challenger from looking accurate by sending everything to humans. |
| Fine-tuning | PEFT LoRA on attention projections; Optuna TPE over r, alpha, dropout, lr with median pruning | `train/lora_tune.py`; `--smoke` runs a tiny random Qwen2-architecture model on CPU. |
| Serving | FastAPI, raw image body, 10 MiB cap, 400 on undecodable bytes | No multipart dependency |
| Metrics | `ticket_requests_total{path}`, `ticket_latency_seconds{path}`, `ticket_field_confidence{field}`, `ticket_review_routed_total`, `ticket_errors_total{reason}` | Scraped per `track` label, so canary and stable can be compared |
| Deploy | Docker (python:3.12-slim + tesseract), GKE: HPA (CPU 65%, 2–12 pods), canary via Gateway API weights, HealthCheckPolicy, Managed Prometheus | `k8s/` |

## Layout

```
ticketocr/fields.py     schema, payload codec (CRC32), validators, OCR-line parser   (stdlib only)
ticketocr/synth.py      ground truth, printed text, render + phone-photo augmentation, OCR noise model
ticketocr/vision.py     image decode, QR fast path, perspective / glare / deskew, Tesseract
ticketocr/vlm.py        MockVLM, QwenVLM (+ LoRA adapter), make_vlm()
ticketocr/pipeline.py   async TicketPipeline, Extraction
ticketocr/evaluate.py   metrics, ECE, routing sweep, gate, CLI (image or --simulate)
ticketocr/api.py        FastAPI + Prometheus
ticketocr/loadtest.py   p50/p95 per path against in-process app or a URL
train/lora_tune.py      PEFT LoRA + Optuna (--smoke for CPU)
k8s/                    deployment (stable+canary), hpa, canary-route (Gateway), monitoring
reports/champion_sim.json  committed champion for the deterministic CI gate
```

## Run, test, bench

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"                     # + tesseract on PATH (brew/apt install tesseract)

pytest -q                                   # or: python -m unittest discover -s tests -t .

# evaluation
python -m ticketocr.evaluate --simulate --n 400                       # stdlib only, seconds
python -m ticketocr.evaluate --simulate --n 400 --no-repair \
       --champion reports/champion_sim.json                           # gate demo: FAILS (exit 1)
python -m ticketocr.evaluate --n 60 --out reports/image.json          # real photos + OCR
python -m ticketocr.evaluate --n 60 --no-preprocess --champion reports/image.json   # preprocessing ablation

# service + load test
uvicorn ticketocr.api:app --port 8080
curl --data-binary @ticket.jpg -H 'content-type: image/jpeg' localhost:8080/v1/extract
python -m ticketocr.loadtest --n 40 --concurrency 8                   # in-process ASGI
python -m ticketocr.loadtest --url http://localhost:8080 --n 400 --concurrency 32

# fine-tuning
pip install -e ".[train]"
python train/lora_tune.py --smoke                                     # CPU, tiny random model
python train/lora_tune.py --trials 8 --n 2000                         # GPU, Qwen2.5-VL-3B
TICKET_VLM=qwen LORA_ADAPTER=adapters/best uvicorn ticketocr.api:app

# deploy (replace PROJECT_ID; regional Gateway needs a proxy-only subnet)
docker build -t us-docker.pkg.dev/PROJECT_ID/ticket-vision/ticket-vision-ocr:1.0.0 .
kubectl apply -k k8s/
```

Canary procedure: build the challenger image and pass the offline gate first. Deploy it as
`ticket-vision-canary` and leave the HTTPRoute at 90/10. Compare `track="canary"` against
`track="stable"` on p95 `ticket_latency_seconds`, the review-routing rate and `ticket_errors_total`.
Then move the weights to 50/50 and then 0/100, retag stable, and scale the canary to zero.
Rollback means setting the canary weight back to 0.

## Sanity runs (copied verbatim)

The only interpreter available while building this was a stdlib-only Python 3.15. Package installs
were blocked, so NumPy, OpenCV, zxing-cpp, FastAPI, torch and PEFT were all missing. The runs below
are therefore the parts that need nothing beyond the standard library. The image-mode eval, load
test, LoRA smoke run and the OpenCV/API/manifest tests were **not executed**; see Limitations.

Unit tests (the 14 skips need OpenCV/zxing/tesseract, FastAPI or PyYAML):

```
$ python3 -m unittest discover -s tests -t .
----------------------------------------------------------------------
Ran 32 tests in 0.194s

OK (skipped=14)
```

Champion: simulation mode, 400 tickets, seed 7. Simulation mode runs the real `TicketPipeline`,
parser, validators, metrics and gate. The text-level OCR noise model in `synth.noisy_ocr_lines`
stands in for photos and Tesseract.

```
$ python3 -m ticketocr.evaluate --simulate --n 400 --out reports/champion_sim.json
mode=simulate n=400 seed=7 variant={'repair': True, 'preprocess': True} paths={'barcode': 158, 'full': 242}
field exact match: ticket_id=0.875  game=0.998  draw_date=0.925  numbers=0.900  price=0.950
  full path only:  ticket_id=0.793  game=0.996  draw_date=0.876  numbers=0.835  price=0.917
ticket exact match=0.728  ECE(full path)=0.106  mean conf(full path)=0.792
routing: thr=0.5: review=0.26 auto_acc=0.9493  thr=0.6: review=0.30 auto_acc=0.957  thr=0.7: review=0.34 auto_acc=0.962  thr=0.8: review=0.38 auto_acc=0.9719  thr=0.9: review=0.51 auto_acc=0.9949
```

Challenger with OCR-confusion repair disabled. The gate rejects it, including on the review-rate
check:

```
$ python3 -m ticketocr.evaluate --simulate --n 400 --no-repair --champion reports/champion_sim.json
mode=simulate n=400 seed=7 variant={'repair': False, 'preprocess': True} paths={'barcode': 158, 'full': 242}
field exact match: ticket_id=0.738  game=0.835  draw_date=0.802  numbers=0.715  price=0.825
  full path only:  ticket_id=0.566  game=0.727  draw_date=0.674  numbers=0.529  price=0.711
ticket exact match=0.512  ECE(full path)=0.077  mean conf(full path)=0.571
routing: thr=0.5: review=0.48 auto_acc=0.9856  thr=0.6: review=0.48 auto_acc=0.9856  thr=0.7: review=0.48 auto_acc=0.9856  thr=0.8: review=0.48 auto_acc=0.9903  thr=0.9: review=0.53 auto_acc=1.0
GATE: FAIL
  - ticket_id exact match 0.738 < champion 0.875 - 0.01
  - game exact match 0.835 < champion 0.998 - 0.01
  - draw_date exact match 0.802 < champion 0.925 - 0.01
  - numbers exact match 0.715 < champion 0.900 - 0.01
  - price exact match 0.825 < champion 0.950 - 0.01
  - ticket exact match 0.512 < champion 0.728 - 0.01
  - review rate @0.8 0.485 > champion 0.378 + 0.05
$ echo $?
1
```

Reading these honestly:
- 158 of 400 tickets took the barcode path, and all of those are exact. The rest are 50% covered
  by a thumb, 5% too blurred, and 3% with a corrupted payload that the CRC rejected.
- Repair raises full-path accuracy a lot, but the confidence stays lower on repaired words because
  the noise model lowers confidence on any corrupted word. The repairing champion is therefore
  *under*-confident, which is why its ECE (0.106) is worse than the challenger's (0.077). A
  temperature or isotonic fit on the full-path confidences would be the next step. It isn't done.
- At the 0.8 operating point, 38% of tickets go to review and 97.2% of auto-accepted tickets are
  exactly right. Those numbers belong to the noise model, not to a measured OCR engine.

## Limitations

- **Not executed here:** image-mode evaluation, the load test (so there is **no measured p95** for
  either path yet), the LoRA/Optuna smoke run, QwenVLM inference, the Docker build, `kubectl apply`,
  and the 14 skipped tests (OpenCV preprocessing, QR decode on photos, Tesseract full path, API,
  manifests). The code is written and syntax-checked, and CI is set up to run all of it on Ubuntu
  with Python 3.12 and Tesseract. The first CI run is where it actually gets checked, and thresholds
  in `tests/test_vision.py` (≥7/10 QR decodes, ≥10/15 OCR fields) may need adjusting after that.
- The simulation's accuracy, calibration and routing numbers come from a hand-written character
  noise model (`noisy_ocr_lines`). They exercise the pipeline, parser, validators, metrics and gate
  logic, not real OCR quality.
- Tickets are synthetic and use one template rendered in Hershey fonts. Real thermal-paper tickets,
  other layouts, fonts, folds and curl are not covered. The parser assumes `LABEL: value` lines.
- `QwenVLM` confidence is one sequence-level token probability shared by all fields, then adjusted
  by the validators. Per-field token spans would calibrate better.
- The LoRA smoke run uses a 2-layer random model with character-level tokens. It proves the PEFT,
  label-masking, Optuna-pruning and adapter-save plumbing, nothing about quality. Full mode reloads
  the 3B model for every trial and trains with batch size 1 and gradient accumulation.
- The gate compares runs on the same frozen eval set (same seed). A 1-point tolerance is smaller
  than the sampling noise between different 400-ticket sets (SE ≈ 1.7 pts), so a fresh random set
  would trip it.
- Glare correction flattens uneven illumination. It cannot recover text in fully saturated pixels.
- The image-mode champion is not committed. CI produces the image report but gates only the
  deterministic simulation until a baseline from a real run is checked in.
- Canary promotion is a manual weight edit. Automated analysis (Argo Rollouts or Flagger reading the
  same Prometheus metrics) is not wired up.
