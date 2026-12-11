"""Ticket schema, barcode payload codec, validators and the OCR-text field parser.

Stdlib only, so the extraction logic is testable without OpenCV or a model.
"""
import datetime as dt
import difflib
import re
import zlib

FIELDS = ("ticket_id", "game", "draw_date", "numbers", "price")

# game -> (count, low, high, unique, price)
GAMES = {
    "PICK 3": (3, 0, 9, False, "1.00"),
    "LUCKY 5": (5, 1, 39, True, "1.00"),
    "MEGA 6": (6, 1, 49, True, "2.00"),
    "POWER 5": (5, 1, 69, True, "2.00"),
}
LABELS = {"GAME": "game", "DRAW": "draw_date", "NUMBERS": "numbers", "PRICE": "price", "TICKET": "ticket_id"}

# Common OCR confusions, applied only where the field's alphabet is known.
DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "Q": "0", "D": "0", "I": "1", "l": "1", "i": "1",
                           "|": "1", "!": "1", "S": "5", "s": "5", "B": "8", "Z": "2", "z": "2",
                           "G": "6", "g": "9"})
LETTER_FIX = str.maketrans({"0": "O", "1": "I", "3": "E", "4": "A", "5": "S", "6": "G", "8": "B", "2": "Z"})

INVALID_PENALTY = 0.3  # confidence multiplier when a value fails its validator


def luhn_digit(digits: str) -> str:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 0:  # these positions get doubled once the check digit is appended
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return str((10 - total % 10) % 10)


def validate(fields: dict) -> dict:
    """Per-field structural validity. Numbers and price are checked against the game's rules."""
    spec = GAMES.get(fields.get("game"))
    tid, date, nums, price = (fields.get(k) for k in ("ticket_id", "draw_date", "numbers", "price"))
    ok = {
        "ticket_id": bool(tid and re.fullmatch(r"\d{12}", tid) and luhn_digit(tid[:-1]) == tid[-1]),
        "game": spec is not None,
    }
    try:
        dt.date.fromisoformat(date)
        ok["draw_date"] = True
    except (TypeError, ValueError):
        ok["draw_date"] = False
    if spec and isinstance(nums, list):
        count, lo, hi, unique, _ = spec
        ok["numbers"] = (len(nums) == count and all(lo <= n <= hi for n in nums)
                         and (not unique or len(set(nums)) == count))
    else:
        ok["numbers"] = False
    ok["price"] = bool(spec and price == spec[4])
    return ok


def encode_payload(t: dict) -> str:
    body = "|".join(["TV1", t["ticket_id"], t["game"], t["draw_date"],
                     ",".join(f"{n:02d}" for n in t["numbers"]), t["price"]])
    return f"{body}|{zlib.crc32(body.encode()):08x}"


def decode_payload(text: str):
    """Return the ticket dict if the payload is well formed and its CRC matches, else None."""
    body, _, crc = (text or "").rpartition("|")
    if not body or f"{zlib.crc32(body.encode()):08x}" != crc:
        return None
    parts = body.split("|")
    if len(parts) != 6 or parts[0] != "TV1":
        return None
    try:
        nums = [int(n) for n in parts[4].split(",")]
    except ValueError:
        return None
    return {"ticket_id": parts[1], "game": parts[2], "draw_date": parts[3], "numbers": nums, "price": parts[5]}


def _split_label(tokens):
    """Split a line into (label word, value tokens). Handles 'PRICE:$2.00' glued into one token."""
    (text, conf), rest = tokens[0], list(tokens[1:])
    head, sep, tail = text.partition(":")
    if sep and tail:
        rest.insert(0, (tail, conf))
    rest = [(t, c) for t, c in rest if t.strip(":")]
    return re.sub(r"[^A-Za-z0-9]", "", head).upper(), rest


def _value(field, texts, repair):
    joined = "".join(texts)
    if field == "game":
        name = " ".join(texts).upper()
        if repair:
            hit = difflib.get_close_matches(name, GAMES, n=1, cutoff=0.6)
            return hit[0] if hit else None
        return name if name in GAMES else None
    if field == "draw_date":
        s = joined.translate(DIGIT_FIX) if repair else joined
        m = re.search(r"(\d{4})-?(\d{2})-?(\d{2})", s)
        return f"{m[1]}-{m[2]}-{m[3]}" if m else None
    if field == "numbers":
        nums = []
        for t in texts:
            t = re.sub(r"\D", "", t.translate(DIGIT_FIX)) if repair else t
            if not t.isdigit():
                continue
            # Numbers are printed zero-padded, so a merged '0411' is two numbers.
            chunks = [t[i:i + 2] for i in range(0, len(t), 2)] if repair and len(t) > 2 and len(t) % 2 == 0 else [t]
            nums += [int(c) for c in chunks]
        return nums or None
    if field == "price":
        s = joined.lstrip("$Ss").translate(DIGIT_FIX) if repair else joined.lstrip("$")
        m = re.search(r"(\d+)[.,](\d{2})", s)
        return f"{int(m[1])}.{m[2]}" if m else None
    if field == "ticket_id":
        s = re.sub(r"\D", "", joined.translate(DIGIT_FIX)) if repair else joined
        return s or None
    raise KeyError(field)


def parse_lines(lines, repair=True):
    """Turn OCR lines [[(text, conf 0-100), ...], ...] into (fields, confidence) dicts.

    Confidence = mean OCR word confidence of the value tokens, penalised when the value fails
    its validator; missing fields get confidence 0.
    """
    raw = {}
    for tokens in lines:
        if not tokens:
            continue
        head, rest = _split_label(tokens)
        if repair:
            head = head.translate(LETTER_FIX)
            hit = difflib.get_close_matches(head, LABELS, n=1, cutoff=0.75)
            head = hit[0] if hit else head
        field = LABELS.get(head)
        if field and rest and field not in raw:
            raw[field] = rest
    fields = {f: (_value(f, [t for t, _ in raw[f]], repair) if f in raw else None) for f in FIELDS}
    ok = validate(fields)
    conf = {}
    for f in FIELDS:
        if fields[f] is None:
            conf[f] = 0.0
            continue
        mean = sum(c for _, c in raw[f]) / len(raw[f]) / 100
        conf[f] = round(max(0.0, min(1.0, mean)) * (1.0 if ok[f] else INVALID_PENALTY), 4)
    return fields, conf
