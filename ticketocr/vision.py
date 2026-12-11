"""Image-side stages: decoding, barcode fast path, OpenCV preprocessing and Tesseract OCR."""
import csv
import io
import os
import shutil
import subprocess

import cv2
import numpy as np
import zxingcpp

from .fields import decode_payload

OCR_WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789:$.-*"


def load_image(data: bytes):
    """Decode image bytes to BGR, or None if they are not an image."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return img if img is not None and img.size else None


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def decode_barcode(img):
    """Fast path: a QR whose payload passes the CRC gives every field at once."""
    for b in zxingcpp.read_barcodes(_gray(img), formats=zxingcpp.BarcodeFormat.QRCode):
        ticket = decode_payload(b.text)
        if ticket:
            return ticket
    return None


def _order(pts):
    pts = pts.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]])


def correct_perspective(img):
    """Find the ticket (largest bright quadrilateral) and warp it to a flat rectangle."""
    gray = cv2.GaussianBlur(_gray(img), (5, 5), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.15 * gray.size:
        return img
    approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
    quad = approx if len(approx) == 4 else cv2.boxPoints(cv2.minAreaRect(c))
    tl, tr, br, bl = q = _order(quad)
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(img, M, (w, h))


def reduce_glare(img):
    """Flatten illumination (glare hotspots, uneven light) by dividing out a text-free background
    estimate, then boost local contrast with CLAHE. Fully saturated pixels are not recoverable."""
    gray = _gray(img)
    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), 31)
    flat = cv2.divide(gray, bg, scale=255)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(flat)


def _rotate(img, angle, border=255):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=border)


def estimate_skew(gray, max_angle=8.0, step=0.5):
    """Projection-profile search: text rows are sharpest (max row-sum variance) when level."""
    s = min(1.0, 500 / max(gray.shape))
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    angles = np.arange(-max_angle, max_angle + step / 2, step)
    return float(max(angles, key=lambda a: np.var(_rotate(bw, a, 0).sum(axis=1))))


def deskew(gray):
    angle = estimate_skew(gray)
    return gray if abs(angle) < 0.5 else _rotate(gray, angle)


def preprocess(img):
    return deskew(reduce_glare(correct_perspective(img)))


def ocr_lines(img):
    """Tesseract word boxes grouped into lines: [[(text, conf 0-100), ...], ...]."""
    ok, png = cv2.imencode(".png", img)
    out = subprocess.run(
        ["tesseract", "stdin", "stdout", "--psm", "6", "-c", f"tessedit_char_whitelist={OCR_WHITELIST}", "tsv"],
        input=png.tobytes(), capture_output=True, timeout=60, check=True,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},  # one thread per process; the pipeline already runs several in parallel
    ).stdout.decode()
    lines = {}
    for row in csv.DictReader(io.StringIO(out), delimiter="\t", quoting=csv.QUOTE_NONE):
        text, conf = (row.get("text") or "").strip(), float(row.get("conf") or -1)
        if text and conf >= 0:
            lines.setdefault((row["block_num"], row["par_num"], row["line_num"]), []).append((text, conf))
    return list(lines.values())


def has_tesseract() -> bool:
    return shutil.which("tesseract") is not None
