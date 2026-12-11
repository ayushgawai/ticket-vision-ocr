import asyncio
import importlib.util
import random
import shutil
import unittest

HAVE_CV = all(importlib.util.find_spec(m) for m in ("cv2", "numpy", "zxingcpp"))

if HAVE_CV:
    import cv2
    import numpy as np

    from ticketocr import vision
    from ticketocr.pipeline import TicketPipeline
    from ticketocr.synth import make_photo, random_ticket, render_ticket
    from ticketocr.vlm import MockVLM


@unittest.skipUnless(HAVE_CV, "needs opencv-python-headless, numpy, zxing-cpp")
class VisionTest(unittest.TestCase):
    def test_barcode_decodes_on_flat_render(self):
        t = random_ticket(random.Random(1))
        img, _ = render_ticket(t)
        self.assertEqual(vision.decode_barcode(img), t)

    def test_barcode_on_photo_and_occlusion(self):
        rng = random.Random(2)
        decoded = 0
        for _ in range(10):
            t = random_ticket(rng)
            photo = make_photo(t, rng)
            got = vision.decode_barcode(photo) or vision.decode_barcode(vision.preprocess(photo))
            decoded += got == t
            self.assertIn(got, (t, None))  # CRC means never a wrong ticket
            self.assertIsNone(vision.decode_barcode(make_photo(t, rng, occlude=True)))
        self.assertGreaterEqual(decoded, 7)

    def test_perspective_correction_recovers_ticket_shape(self):
        rng = random.Random(3)
        flat = vision.correct_perspective(make_photo(random_ticket(rng), rng))
        h, w = flat.shape[:2]
        self.assertAlmostEqual(h / w, 940 / 640, delta=0.15)

    def test_deskew_estimates_rotation(self):
        t = random_ticket(random.Random(4))
        gray = cv2.cvtColor(render_ticket(t)[0], cv2.COLOR_BGR2GRAY)
        for angle in (-5.0, 3.0):
            rotated = vision._rotate(gray, angle)
            self.assertAlmostEqual(vision.estimate_skew(rotated), -angle, delta=1.0)

    def test_glare_reduction_restores_contrast(self):
        t = random_ticket(random.Random(5))
        gray = cv2.cvtColor(render_ticket(t)[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
        yy, xx = np.mgrid[0:gray.shape[0], 0:gray.shape[1]]
        glare = 150 * np.exp(-((xx - 320) ** 2 + (yy - 250) ** 2) / (2 * 120**2))
        glared = np.clip(gray * 0.6 + glare, 0, 255).astype(np.uint8)
        region = (slice(200, 300), slice(200, 440))
        corr = lambda a: np.corrcoef(a[region].ravel().astype(np.float64), gray[region].ravel())[0, 1]
        self.assertGreater(corr(vision.reduce_glare(glared)), corr(glared))

    def test_load_image_rejects_garbage(self):
        self.assertIsNone(vision.load_image(b"definitely not a jpeg"))


@unittest.skipUnless(HAVE_CV and shutil.which("tesseract"), "needs opencv, zxing-cpp and tesseract")
class OcrTest(unittest.TestCase):
    def test_full_path_on_flat_render(self):
        rng = random.Random(6)
        correct = 0
        for _ in range(3):
            t = random_ticket(rng)
            img, (x0, y0, x1, y1) = render_ticket(t)
            img[y0:y1, x0:x1] = 255  # no barcode -> full path
            res = asyncio.run(TicketPipeline(MockVLM()).extract(img))
            self.assertEqual(res.path, "full")
            correct += sum(res.fields[f] == t[f] for f in t)
        self.assertGreaterEqual(correct, 10)  # of 15 fields


if __name__ == "__main__":
    unittest.main()
