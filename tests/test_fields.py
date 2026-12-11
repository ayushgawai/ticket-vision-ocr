import random
import unittest

from ticketocr.fields import decode_payload, encode_payload, luhn_digit, parse_lines, validate
from ticketocr.synth import random_ticket, ticket_lines

TICKET = {"ticket_id": "48392017553" + luhn_digit("48392017553"), "game": "MEGA 6",
          "draw_date": "2026-11-03", "numbers": [4, 11, 19, 23, 37, 42], "price": "2.00"}


def as_ocr(lines, conf=95.0):
    return [[(w, conf) for w in line.split()] for line in lines]


class FieldsTest(unittest.TestCase):
    def test_luhn_known_value(self):
        self.assertEqual(luhn_digit("7992739871"), "3")

    def test_payload_roundtrip_and_crc(self):
        p = encode_payload(TICKET)
        self.assertEqual(decode_payload(p), TICKET)
        self.assertIsNone(decode_payload(p[:10] + "9" + p[11:]))
        self.assertIsNone(decode_payload("not a payload"))
        self.assertIsNone(decode_payload(None))

    def test_validate(self):
        self.assertTrue(all(validate(TICKET).values()))
        bad = dict(TICKET, ticket_id=TICKET["ticket_id"][:-1] + str((int(TICKET["ticket_id"][-1]) + 1) % 10),
                   numbers=[4, 4, 19, 23, 37, 42], price="1.00", draw_date="2026-02-30")
        v = validate(bad)
        self.assertEqual({k for k, ok in v.items() if not ok}, {"ticket_id", "numbers", "price", "draw_date"})

    def test_parse_clean_lines(self):
        rng = random.Random(0)
        for _ in range(50):
            t = random_ticket(rng)
            fields, conf = parse_lines(as_ocr(ticket_lines(t)))
            self.assertEqual(fields, t)
            self.assertTrue(all(c == 0.95 for c in conf.values()))

    def test_repair_fixes_ocr_confusions(self):
        lines = ["** LOTTERY **", "GAME: MEGA G", "DRAW: 2O26-11-O3", "NUMB3RS: O4 1I 19 2337 42",
                 "PRICE:$Z.00", f"TICKET: {TICKET['ticket_id'].replace('1', 'l')}"]
        fields, conf = parse_lines(as_ocr(lines))
        self.assertEqual(fields, TICKET)
        bare, bare_conf = parse_lines(as_ocr(lines), repair=False)
        self.assertNotEqual(bare, TICKET)
        self.assertLess(min(bare_conf.values()), 0.5)

    def test_invalid_value_gets_low_confidence(self):
        lines = ticket_lines(dict(TICKET, numbers=[4, 11, 19, 23, 37, 99]))
        fields, conf = parse_lines(as_ocr(lines))
        self.assertAlmostEqual(conf["numbers"], 0.95 * 0.3)
        self.assertEqual(conf["game"], 0.95)

    def test_missing_field(self):
        fields, conf = parse_lines(as_ocr(ticket_lines(TICKET)[:-1]))
        self.assertIsNone(fields["ticket_id"])
        self.assertEqual(conf["ticket_id"], 0.0)

    def test_header_label_without_value_is_ignored(self):
        lines = ["TICKET"] + ticket_lines(TICKET)[1:]
        self.assertEqual(parse_lines(as_ocr(lines))[0], TICKET)


if __name__ == "__main__":
    unittest.main()
