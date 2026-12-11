"""Synthetic lottery-style tickets: ground truth, printed text, rendered images and phone-photo
augmentation, plus a text-level OCR noise model used by the CPU simulation and the LoRA smoke run.

Ground truth and the noise model are stdlib only; rendering imports OpenCV lazily.
"""
import datetime as dt
import random

from .fields import GAMES, encode_payload, luhn_digit

HEADER = "** LOTTERY **"


def random_ticket(rng: random.Random) -> dict:
    game = rng.choice(sorted(GAMES))
    count, lo, hi, unique, price = GAMES[game]
    nums = sorted(rng.sample(range(lo, hi + 1), count)) if unique else [rng.randint(lo, hi) for _ in range(count)]
    body = "".join(str(rng.randint(0, 9)) for _ in range(11))
    date = dt.date(2026, 1, 1) + dt.timedelta(days=rng.randrange(365))
    return {"ticket_id": body + luhn_digit(body), "game": game, "draw_date": date.isoformat(),
            "numbers": nums, "price": price}


def ticket_lines(t: dict) -> list:
    return [
        HEADER,
        f"GAME: {t['game']}",
        f"DRAW: {t['draw_date']}",
        "NUMBERS: " + " ".join(f"{n:02d}" for n in t["numbers"]),
        f"PRICE: ${t['price']}",
        f"TICKET: {t['ticket_id']}",
    ]


# --- text-level OCR noise model (simulation only; NOT a measurement of a real OCR engine) ---

CONFUSIONS = {"0": "O", "O": "0", "1": "I", "I": "1", "5": "S", "S": "5", "8": "B", "B": "8",
              "2": "Z", "Z": "2", "6": "G", "G": "6"}


def noisy_ocr_lines(t: dict, rng: random.Random, quality: float) -> list:
    """Corrupt the printed lines like a mediocre OCR pass would, with word confidences that drop
    on corrupted words. quality in [0, 1]; lower means more errors."""
    p = 0.15 * (1 - quality)
    out = []
    for line in ticket_lines(t):
        words = line.split()
        if len(words) > 2 and rng.random() < p:  # two words merged (missed space)
            i = rng.randrange(1, len(words) - 1)
            words[i:i + 2] = [words[i] + words[i + 1]]
        toks = []
        for w in words:
            chars, hit = [], False
            for ch in w:
                r = rng.random()
                if r >= p:
                    chars.append(ch)
                    continue
                hit = True
                kind = rng.random()
                if kind < 0.7 and ch in CONFUSIONS:
                    chars.append(CONFUSIONS[ch])       # repairable look-alike
                elif kind < 0.9:
                    chars.append(rng.choice("0123456789ABCDEFGHJKMNPRTUVWXY"))  # unrecoverable
                # else: dropped character
            conf = 60 + 38 * quality + rng.gauss(0, 4) - (rng.uniform(15, 45) if hit else 0)
            toks.append(("".join(chars), round(max(0.0, min(99.0, conf)), 1)))
        out.append(toks)
    return out


# --- image rendering (OpenCV) ---

def _qr_image(text: str):
    import numpy as np
    import zxingcpp
    if hasattr(zxingcpp, "create_barcode"):  # zxing-cpp >= 2.3
        img = zxingcpp.write_barcode_to_image(zxingcpp.create_barcode(text, zxingcpp.BarcodeFormat.QRCode), scale=7)
        return np.array(img)
    return zxingcpp.write_barcode(zxingcpp.BarcodeFormat.QRCode, text, width=231, height=231)


def render_ticket(t: dict):
    """Flat, perfectly printed ticket. Returns (BGR image, qr_box as x0, y0, x1, y1)."""
    import cv2
    import numpy as np
    w, h = 640, 940
    img = np.full((h, w, 3), (236, 242, 245), np.uint8)
    cv2.rectangle(img, (12, 12), (w - 13, h - 13), (40, 40, 40), 2)
    lines = ticket_lines(t)
    cv2.putText(img, lines[0], (150, 90), cv2.FONT_HERSHEY_DUPLEX, 1.3, (20, 20, 20), 2, cv2.LINE_AA)
    for i, line in enumerate(lines[1:]):
        cv2.putText(img, line, (40, 180 + 70 * i), cv2.FONT_HERSHEY_DUPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
    qr = _qr_image(encode_payload(t))
    if qr.ndim == 2:
        qr = cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR)
    qh, qw = qr.shape[:2]
    x0, y0 = (w - qw) // 2, 560
    img[y0:y0 + qh, x0:x0 + qw] = qr
    return img, (x0, y0, x0 + qw, y0 + qh)


def photograph(ticket, qr_box, rng: random.Random, occlude=False, glare=True):
    """Simulate a hand-held phone photo: thumb over the barcode (optional), perspective tilt,
    rotation, glare hotspot, uneven light, blur, sensor noise and JPEG compression."""
    import math

    import cv2
    import numpy as np
    ticket = ticket.copy()
    nrng = np.random.default_rng(rng.randrange(2**32))
    if occlude:
        x0, y0, x1, y1 = qr_box
        cx, cy, side = (x0 + x1) // 2, (y0 + y1) // 2, x1 - x0
        cv2.ellipse(ticket, (cx, cy), (int(side * 0.62), int(side * 0.5)), rng.uniform(-30, 30),
                    0, 360, (120, 150, 200), -1)
    h, w = ticket.shape[:2]
    H, W = int(h * 1.3), int(w * 1.45)
    bg = np.full((H, W, 3), [rng.randint(30, 90) for _ in range(3)], np.float32)
    bg += nrng.normal(0, 8, bg.shape)
    angle = math.radians(rng.uniform(-8, 8))
    jitter = 0.06 * w
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = []
    for x, y in src:
        x, y = x - w / 2, y - h / 2
        xr = x * math.cos(angle) - y * math.sin(angle) + W / 2 + rng.uniform(-jitter, jitter)
        yr = x * math.sin(angle) + y * math.cos(angle) + H / 2 + rng.uniform(-jitter, jitter)
        dst.append([xr, yr])
    M = cv2.getPerspectiveTransform(src, np.float32(dst))
    warped = cv2.warpPerspective(ticket, M, (W, H)).astype(np.float32)
    mask = cv2.warpPerspective(np.ones((h, w), np.float32), M, (W, H))[..., None]
    img = warped * mask + bg * (1 - mask)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img *= (0.78 + 0.27 * xx / W)[..., None]  # uneven lighting
    if glare:
        cx, cy = rng.uniform(0.3, 0.7) * W, rng.uniform(0.25, 0.6) * H
        sigma = rng.uniform(50, 110)
        img += (rng.uniform(0.35, 0.75) * 255 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2)))[..., None]
    img = np.clip(img + nrng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    k = rng.choice([1, 3, 3, 5])
    if k > 1:
        img = cv2.GaussianBlur(img, (k, k), 0)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(60, 90)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def make_photo(t: dict, rng: random.Random, occlude=False):
    ticket, box = render_ticket(t)
    return photograph(ticket, box, rng, occlude=occlude)
