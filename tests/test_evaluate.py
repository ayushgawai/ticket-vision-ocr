import copy
import unittest
from types import SimpleNamespace

from ticketocr.evaluate import ece, gate, main, pct, simulate_samples, summarize
from tests.test_fields import TICKET


def res(fields, conf, path="full"):
    return SimpleNamespace(fields=fields, confidence={f: conf for f in TICKET}, path=path, latency_ms=1.0)


class EvaluateTest(unittest.TestCase):
    def test_pct(self):
        xs = list(range(1, 101))
        self.assertEqual((pct(xs, 0.5), pct(xs, 0.95), pct(xs, 1.0)), (50, 95, 100))
        self.assertIsNone(pct([], 0.5))

    def test_ece(self):
        self.assertEqual(ece([0.75] * 4, [1, 1, 1, 0]), 0.0)
        self.assertEqual(ece([1.0, 1.0], [0, 0]), 1.0)
        self.assertAlmostEqual(ece([0.9] * 10, [1] * 5 + [0] * 5), 0.4)

    def test_summarize_routing(self):
        wrong = dict(TICKET, price="9.99")
        results = [res(TICKET, 0.99, "barcode"), res(TICKET, 0.95), res(wrong, 0.5)]
        r = summarize(results, [TICKET] * 3, mode="t", seed=0)
        self.assertEqual(r["path_counts"], {"barcode": 1, "full": 2})
        self.assertAlmostEqual(r["field_exact_match"]["price"], 0.6667)
        self.assertAlmostEqual(r["ticket_exact_match"], 0.6667)
        at08 = next(x for x in r["routing"] if x["threshold"] == 0.8)
        self.assertAlmostEqual(at08["review_rate"], 0.3333)
        self.assertEqual(at08["auto_accept_accuracy"], 1.0)

    def test_gate(self):
        champ = summarize([res(TICKET, 0.9)] * 50, [TICKET] * 50, mode="t", seed=0)
        self.assertEqual(gate(champ, copy.deepcopy(champ)), (True, []))
        worse = copy.deepcopy(champ)
        worse["field_exact_match"]["numbers"] -= 0.05
        ok, reasons = gate(champ, worse)
        self.assertFalse(ok)
        self.assertIn("numbers", reasons[0])
        lazy = copy.deepcopy(champ)  # accuracy kept by routing everything to humans
        next(x for x in lazy["routing"] if x["threshold"] == 0.8)["review_rate"] = 0.9
        self.assertFalse(gate(champ, lazy)[0])

    def test_simulated_samples_mix_paths(self):
        samples, truths = simulate_samples(200, 3)
        readable = sum(s.payload is not None for s in samples)
        self.assertEqual(len(truths), 200)
        self.assertTrue(40 < readable < 140)

    def test_simulation_end_to_end(self):
        import contextlib
        import io
        import json
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as out:
            champ = os.path.join(d, "c.json")
            self.assertEqual(main(["--simulate", "--n", "200", "--out", champ]), 0)
            self.assertEqual(main(["--simulate", "--n", "200", "--champion", champ]), 0)
            self.assertEqual(main(["--simulate", "--n", "200", "--no-repair", "--champion", champ]), 1)
            with open(champ) as fh:
                r = json.load(fh)
        self.assertIn("GATE: FAIL", out.getvalue())
        self.assertGreater(r["path_counts"]["full"], 0)
        self.assertGreater(r["ticket_exact_match"], 0.5)


if __name__ == "__main__":
    unittest.main()
