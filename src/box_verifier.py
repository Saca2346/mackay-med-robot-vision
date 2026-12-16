"""
From the evidence read -> box identity (product, diameter, length) -> decision.

Decision per box (safety rule from the mentor: a wrong stent size can be fatal):
  MATCH     : enough independent evidence (see decide_multi) that product AND diameter AND length are
              EXACTLY the requested ones, and no evidence contradicts
  CANDIDATE : only one source agrees so far (e.g. only the size numbers) -> move closer / read the barcode
  EXPIRED   : the barcode shows the expiry date has passed -> never picked
  IGNORED   : confident evidence DIFFERENT from the request (certainly not the target)
  CONFIRM   : nothing contradicts, but the evidence is not enough / the sources conflict
              -> the system stops and asks for confirmation, it NEVER guesses
In video, a decision is only trusted when it is consistent over several reads in a row.
"""
from __future__ import annotations

import datetime as dt
import re
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from src.box_geometry import inside_fraction, poly_iom, poly_iou
from src.box_ocr import OcrToken

MATCH, IGNORED, CONFIRM, READING = "match", "ignored", "needs_confirmation", "reading"
STILL_JIT = 0.25         # motion relative to the shelf (mean, in box widths) below this = the box is still on the shelf
CANDIDATE, EXPIRED = "candidate", "expired"
EMPTY = ("empty",)        # key of a read holding nothing (not read / too far): does not break a run of agreeing
                          # reads, but 3 in a row -> CONFIRM


# ------------------------------------------------------------------ request
@dataclass
class Request:
    product: str
    diameter: float | None = None          # None for items without a size (e.g. "permanent sled bag")
    length: float | None = None
    expiry: dt.date | None = None          # one specific box among identical ones (e.g. 4 Sled Bags); None = FEFO

    def __str__(self) -> str:
        exp = f" exp {self.expiry.isoformat()}" if self.expiry else ""
        if self.diameter is None:
            return self.product + exp
        return f"{self.product} {self.diameter:g} x {self.length:g} mm{exp}"


# A request for one specific expiry date: MATCH (and so PICK) only when the printed date of the box was read and is that
# date (src/box_expiry.trusted_expiry, strict). Set by the caller for the current request; None = no date required.
REQUIRED_EXPIRY: dt.date | None = None
_REQ_DATE = re.compile(r"\b(20\d\d)[-/.](\d{1,2})[-/.](\d{1,2})\b")   # date in a REQUEST (not the OCR _DATE below)


PRODUCTS = ["angiolite", "xperience pro", "essential pro", "accuforce", "ultimaster nagomi", "ryurei",
            "conqueror nc pro", "nc emerge", "agent", "sapphire", "scoreflex", "permanent sled bag",
            "chroma", "sequent please neo"]       # 15-10: brands of the mentor's task photos (13-10)
BRANDS = {"ivascular": {"angiolite", "xperience pro", "essential pro"},
          "terumo": {"accuforce", "ultimaster nagomi", "ryurei"},
          "boston scientific": {"agent", "nc emerge", "permanent sled bag"},
          "orbusneich": {"sapphire", "scoreflex"},
          "apt medical": {"conqueror nc pro"},
          "biosensors": {"chroma"},
          "b braun": {"sequent please neo"}}
NO_SIZE = {"permanent sled bag"}                 # items without a diameter / length
# "please" is a filler word of requests, so "SeQuent Please NEO" arrives as "sequent neo"; "Braun, DCB, 2.75mm, 30mm"
# is how the mentor asks for it (DCB = drug coated balloon). A bare "dcb" is NOT an alias: Agent is a DCB as well.
ALIASES = {"nagomi": "ultimaster nagomi", "ultimaster": "ultimaster nagomi", "xperience": "xperience pro",
           "essential": "essential pro", "sled bag": "permanent sled bag", "sled": "permanent sled bag",
           "conqueror": "conqueror nc pro", "emerge": "nc emerge",
           "sequent neo": "sequent please neo", "sequent": "sequent please neo", "braun dcb": "sequent please neo",
           "b braun dcb": "sequent please neo"}
_FILLER = {"pilih", "ambil", "ambilkan", "cari", "carikan", "tolong", "minta", "saya", "yang", "dengan", "dan", "kotak",
           "box", "stent", "balon", "balloon", "kateter", "catheter", "ukuran", "size", "mm", "milimeter", "merek",
           "merk", "brand", "produk", "untuk", "the", "please", "pick", "select", "get", "a", "of",
           "exp", "expiry", "expired", "ed", "kedaluwarsa", "kadaluwarsa", "tanggal", "date"}
_D_WORDS = r"(?:(?<![a-z])(?:diameter|diam|dia|d)|ø|⌀)"
_L_WORDS = r"(?:panjang|pjg|length|len|l|p)"


def brand_of(product: str) -> str:
    return next((b for b, ps in BRANDS.items() if product in ps), "")


def parse_request(s: str, catalog: list[str] | None = None) -> Request:
    """A request in plain words -> Request. Understood examples:
      "angiolite,2.5,29"   "angiolite 2.5x29"   "pilih ivascular angiolite diameter 4 mm panjang 19"
      "terumo accuforce 2,75 x 20"   "nagomi 3/24"   "angiolite Ø4 L19"   "permanent sled bag" (no size)
    The brand may be written, but it must match the product. Numbers without a keyword: first diameter, second length.
    A date YYYY-MM-DD anywhere asks for that one box: "permanent sled bag 2029-03-24", "angiolite 2.5 x 29 exp 2028-07-31"."""
    req_expiry = None
    m = _REQ_DATE.search(s)
    if m:
        try:
            req_expiry = dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            raise ValueError(f"Not a valid date in {s!r}: {m.group(0)} (use YYYY-MM-DD, e.g. 2029-03-24)") from None
        s = (s[:m.start()] + " " + s[m.end():]).strip()
    req = _parse_request(s, catalog)
    req.expiry = req_expiry
    return req


def _parse_request(s: str, catalog: list[str] | None = None) -> Request:
    names = list(dict.fromkeys([_norm_words(c) for c in (catalog or [])] + PRODUCTS))
    parts = [p.strip() for p in s.split(",")]
    if len(parts) == 3 and all(re.fullmatch(r"\d+(?:\.\d+)?", p) for p in parts[1:]):   # old format
        text, dia, length = parts[0], float(parts[1]), float(parts[2])
    else:
        t = s.lower().replace("×", " x ").replace("⌀", " ø ")
        t = re.sub(r"(\d),(\d)", r"\1.\2", t)                                       # 2,75 -> 2.75
        dia = length = None
        m = re.search(_D_WORDS + r"\s*[:=]?\s*(\d+(?:\.\d+)?)", t)
        if m:
            dia, t = float(m.group(1)), t[:m.start()] + " " + t[m.end():]
        m = re.search(r"\b" + _L_WORDS + r"\s*[:=]?\s*(\d+(?:\.\d+)?)", t)
        if m:
            length, t = float(m.group(1)), t[:m.start()] + " " + t[m.end():]
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:mm)?\s*[x*/]\s*(\d+(?:\.\d+)?)", t)
        if m and dia is None and length is None:
            dia, length, t = float(m.group(1)), float(m.group(2)), t[:m.start()] + " " + t[m.end():]
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", t)]
        if dia is None and nums:
            dia = nums.pop(0)
        if length is None and nums:
            length = nums.pop(0)
        text = re.sub(r"\d+(?:\.\d+)?", " ", t)
    words = [w for w in _norm_words(text).split() if w not in _FILLER]
    brand = ""
    for b in sorted(BRANDS, key=len, reverse=True):                                 # brand names removed from the text
        joined = " ".join(words)
        if re.search(rf"\b{b}\b", joined):
            brand, words = b, re.sub(rf"\b{b}\b", " ", joined).split()
    phrase = " ".join(words)
    product, best = None, None
    for cand in names + list(ALIASES):
        target = cand.replace(" ", "")
        k = len(cand.split())
        for i in range(len(words)):
            for n in (k, k + 1):
                if i + n > len(words):
                    continue
                d = levenshtein("".join(words[i:i + n]), target)
                if d <= _tolerance(cand) and (best is None or (d, -len(target)) < best):
                    best, product = (d, -len(target)), ALIASES.get(cand, cand)
    if product is None:
        raise ValueError(f"Product not recognised in {s!r} (read: {phrase!r}). Known products: "
                         + ", ".join(names))
    if brand and brand_of(product) and brand_of(product) != brand:
        raise ValueError(f"{product} is not a {brand} product ({brand} products: {', '.join(sorted(BRANDS[brand]))})")
    if product in NO_SIZE:
        return Request(product)
    if dia is None or length is None:
        raise ValueError(f"Size of {product} incomplete in {s!r}: give diameter AND length, "
                         f"e.g. \"{product} 2.5 x 29\" or \"{product} diameter 2.5 length 29\"")
    if not (1.0 <= dia <= 10.0) or not (6.0 <= length <= 200.0):
        raise ValueError(f"Implausible size: diameter {dia:g} mm, length {length:g} mm "
                         "(diameter 1-10 mm, length 6-200 mm; swapped?)")
    return Request(product, dia, length)


def describe_request(req: Request) -> str:
    b = brand_of(req.product)
    name = f"{req.product}" + (f" ({b})" if b else "")
    exp = f", expiry {req.expiry.isoformat()} (this box only)" if getattr(req, "expiry", None) else ""
    return (name if req.diameter is None else f"{name}, diameter {req.diameter:g} mm, length {req.length:g} mm") + exp


# ------------------------------------------------------------------ text parsing
@dataclass
class Identity:
    product: str | None = None
    product_ok: bool = False          # read with enough confidence
    diameter: float | None = None
    diameter_ok: bool = False
    length: float | None = None
    length_ok: bool = False
    notes: list[str] = field(default_factory=list)
    text: str = ""
    # a whole-number diameter without "mm" next to it, directly followed by the length (iVascular label "4" "19"): NOT
    # diameter_ok. It may only AGREE with the requested diameter (decide_multi / support), never contradict: a "3,5"
    # piece read as "3" must not make a 3.5 box count as not the target.
    diameter_hint: float | None = None

    def key(self):
        return (self.product, self.diameter, self.length)


def _norm_words(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", s.lower()).split())


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _tolerance(name: str) -> int:
    n = len(name.replace(" ", ""))
    return 0 if n <= 4 else (1 if n <= 8 else 2)


# full dates (the SAME separator in both places, so "2.75-20" = the Terumo size "⌀2.75 - 20", not a date)
# and OCR date fragments ("026-06-15", "0-06-14", "028-09-3") that would otherwise become false numbers
_DATE = re.compile(r"\b\d{4}([-/.])\d{1,2}\1\d{1,2}\b|\b\d{1,2}([-/.])\d{1,2}\2\d{2,4}\b|\d*-\d{1,2}-\d*"
                   r"|\b(?:19|20)\d{2}-\d{1,2}\b")
_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_BAD_UNIT = re.compile(r"(atm|bar|kpa|psi|cm|fr|in|inch|\")", re.I)
_SLASH_FRAGMENT = re.compile(r"(?<![A-Za-z0-9])\d+(?:/[A-Za-z0-9]+)+(?![A-Za-z0-9])")


def _size_token_text(text: str) -> str:
    """Mask date/code fragments, retaining genuine numeric slash sizes and units.

    OCR can turn an upside-down LOT/date into '20/0L92'. Its leading 20 is
    neither a printed length nor a contradiction. Keep the original token in
    Identity.text and exports; only numeric extraction sees this mask.
    """
    def slash(match):
        value = match.group(0)
        if not re.fullmatch(r"\d+(?:/\d+)+(?:mm|rnm|rn|nm)?", value, re.I):
            return " "
        parts = re.sub(r"(?:mm|rnm|rn|nm)$", "", value, flags=re.I).split("/")
        # A long or zero-prefixed segment is a code/date fragment, not a size.
        # The same LOT fragment can be read '20/0L92' or '20/0192'. Do not keep
        # the leading 20 when the rest already fails numeric-size parsing.
        if any(len(p) >= 4 or (len(p) > 1 and p.startswith("0")) for p in parts):
            return " "
        return value
    return _SLASH_FRAGMENT.sub(slash, _DATE.sub(" ", text))


def _find_product(tokens: list[OcrToken], catalog: list[str], min_conf: float):
    words: list[tuple[str, float]] = []
    for t in tokens:
        for w in re.sub(r"[^a-z]+", " ", t.text.lower()).split():
            words.append((w, t.conf))
    hits: dict[str, tuple[int, float]] = {}
    firsts = [n.split()[0] for n in catalog]
    for name in catalog:
        target = name.replace(" ", "")
        k = len(name.split())
        first = name.split()[0]
        if k > 1 and len(first) >= 7 and firsts.count(first) == 1:
            # a multi-word name ("conqueror nc pro"): its first distinctive word (>= 7 letters, not used by another
            # product) is enough - on a narrow spine often only that word reads whole ("CONQUEROF")
            for w, c in words:
                d = levenshtein(w, first)
                if d <= _tolerance(first) and all(levenshtein(w, o.replace(" ", "")) > d for o in catalog if o != name):
                    if name not in hits or d < hits[name][0]:
                        hits[name] = (d, c)
        for size in (k, k + 1):
            for i in range(0, max(0, len(words) - size + 1)):
                win = words[i:i + size]
                joined = "".join(w for w, _ in win)
                d = levenshtein(joined, target)
                if d <= _tolerance(name):
                    conf = min(c for _, c in win)
                    if name not in hits or d < hits[name][0]:
                        hits[name] = (d, conf)
    if not hits:
        return None, False, "product not read"
    best = min(d for d, _ in hits.values())
    top = [n for n, (d, _) in hits.items() if d == best]
    if len(top) > 1:
        return None, False, "two products read: " + ", ".join(sorted(top))
    name = top[0]
    return name, hits[name][1] >= min_conf, None


_DIA_SYMBOL = re.compile(r"^[8]\s*(?=\d[.,]\d)")          # "8 3.0" / "83.0" <- "⌀ 3.0" (the symbol read as 8)


def _diameter_symbols(tokens: list[OcrToken]) -> list[OcrToken]:
    """The diameter symbol ⌀ is often read by OCR as "8" right before a decimal number ("8" "3.0" for "⌀ 3.0").
    A lone "8" directly followed by a decimal number (x.x / x.xx) is replaced by a "⌀" marker: the false number 8
    no longer makes the diameter ambiguous, and the number after it gets a diameter hint."""
    out = []
    for i, t in enumerate(tokens):
        s = t.text.strip()
        nxt = tokens[i + 1].text.strip() if i + 1 < len(tokens) else ""
        if s == "8" and re.fullmatch(r"\d[.,]\d{1,2}", nxt):
            out.append(OcrToken("⌀", t.conf))
            continue
        if _DIA_SYMBOL.match(s) and re.fullmatch(r"8\s*\d[.,]\d{1,2}", s):
            out.append(OcrToken("⌀ " + _DIA_SYMBOL.sub("", s), t.conf))
            continue
        out.append(t)
    return out


QUARTER_DECIMALS = {"00", "25", "50", "75"}       # stent / balloon diameters are multiples of 0.25 mm


def _merge_split_decimals(tokens: list[OcrToken], min_conf: float) -> list[OcrToken]:
    """OCR sometimes loses the decimal point: "2" "75" "mm" from "2.75 mm". The pattern one digit + two digits
    (+ "mm") is merged into ONE token "2.75" that is deliberately DOUBTFUL (conf below min_conf): it does not count
    as agreeing evidence, but no longer gives the wrong read "diameter 2 / length 75" either.
    Only a decimal part a diameter can have (.00 / .25 / .50 / .75) is merged: "4" "19" is 4 x 19, never 4.19
    (20-10, Angiolite 4 x 19 on the webcam: read "4 19" for 6 s and stayed a candidate)."""
    out, i = [], 0
    while i < len(tokens):
        t = tokens[i]
        one = re.fullmatch(r"(\d)\s+(\d{2})\s*(mm)?", t.text.strip())
        if one and one.group(2) in QUARTER_DECIMALS:
            out.append(OcrToken(f"{one.group(1)}.{one.group(2)}", min(t.conf, min_conf) * 0.5))
            i += 1
            continue
        if (i + 1 < len(tokens) and re.fullmatch(r"\d", t.text.strip()) and re.fullmatch(r"\d{2}", tokens[i + 1].text.strip())
                and tokens[i + 1].text.strip() in QUARTER_DECIMALS and (i + 2 >= len(tokens) or tokens[i + 2].text.strip().lower().startswith("mm"))):
            out.append(OcrToken(f"{t.text.strip()}.{tokens[i + 1].text.strip()}", min(t.conf, min_conf) * 0.5))
            i += 2
            continue
        out.append(t)
        i += 1
    return out


def parse_identity(tokens: list[OcrToken], catalog: list[str], min_conf: float = 0.80,
                   diameter_range=(1.0, 10.0), length_range=(6.0, 200.0)) -> Identity:
    """
    OCR text (all size_labels of one box joined) -> product, diameter, length.
    Number rules:
      - drop dates (2028-09-30), long codes (>= 5 digits: LOT, REF, barcode),
        and numbers with other units (atm, cm, Fr, inch)
      - diameter: 1-10 mm (a decimal number such as 2.75 = a strong candidate)
      - length  : 6-200 mm, a whole number
      - more than one different candidate -> ambiguous -> not used (becomes CONFIRM)
    """
    ident = Identity(text=" ".join(t.text for t in tokens))
    ident.product, ident.product_ok, note = _find_product(tokens, catalog, min_conf)
    if note:
        ident.notes.append(note)
    tokens = _merge_split_decimals(_diameter_symbols(tokens), min_conf)

    d_cand: dict[float, dict] = {}
    l_cand: dict[float, dict] = {}
    for i, t in enumerate(tokens):
        if len(re.split(r"\s*-\s*", t.text.strip())) >= 3:
            continue                                        # a damaged date / LOT fragment ("22-505-2022", "0-60-5702")
        raw = _size_token_text(t.text)                     # preserve sizes such as "2.75-20" and "3/24"
        neighbours = " ".join(x.text for x in tokens[max(0, i - 1):i + 2]).lower()
        for m in _NUM.finditer(raw):
            s = m.group(0)
            if len(re.sub(r"\D", "", s)) >= 5:
                continue                                    # LOT / REF / barcode
            after = raw[m.end():m.end() + 4]
            if _BAD_UNIT.match(after.strip()):
                continue                                    # 12 atm, 140 cm, 6 Fr
            if re.match(r"[A-Za-z]", after) and not re.match(r"(m|rn|nm|x)", after, re.I):
                # the start of a letter-digit code, not a size: REF "SCCDSR1415..." read as "5CCD5A1415..." -> false
                # diameter 5 (replay 30 Sep: 2 such reads cancelled the Angiolite 4x19 PICK). "4mm", "19rnm", "2.5x29" stay.
                continue
            prefix = re.search(r"[A-Za-zØø⌀]*$", raw[:m.start()]).group(0).lower()
            if len(prefix) >= 2:
                continue                                    # part of a code, e.g. "SCC123", "REF45"
            v = float(s.replace(",", "."))
            is_dec = ("." in s or "," in s)
            if is_dec and len(re.split(r"[.,]", s)[1]) > 2:
                continue                                    # "2.512" = "2.5" + "12" stuck together: sizes have max 2 decimals
            if len(s) > 1 and s[0] == "0" and s[1].isdigit():
                continue                                    # "09", "06": parts of a date; sizes have no leading zero
            if v == 1 and not is_dec:
                continue                                    # a lone "1" = the symbol ① (STENT/BALLOON), not a size
            if not is_dec and len(s) == 3 and v > length_range[1] and diameter_range[0] <= v / 100 <= diameter_range[1]:
                # "275" = "2.75" without the point: a deliberately DOUBTFUL diameter candidate -> other diameters ambiguous
                old = d_cand.get(v / 100)
                if old is None:
                    d_cand[v / 100] = {"conf": min(t.conf, min_conf) * 0.5, "dec": True, "hl": False, "hd": False}
                continue
            hint_l = prefix == "l" or "<l>" in neighbours or " l " in f" {neighbours} "
            hint_d = prefix in ("d", "ø", "⌀") or any(x in neighbours for x in ("ø", "⌀", "<d>")) \
                or " d " in f" {neighbours} "
            info = {"conf": t.conf, "dec": is_dec, "hl": hint_l, "hd": hint_d}
            # a whole-number diameter ("3", "4" iVascular) only with "mm" / a diameter sign next to it: a loose number
            # such as the remains of a cut "2,5" must not become diameter 2
            has_mm = re.search(r"(?<![a-z])mm\b", neighbours) is not None
            dia_ok = is_dec or hint_d or has_mm
            if diameter_range[0] <= v <= diameter_range[1] and dia_ok:
                old = d_cand.get(v)
                d_cand[v] = info if old is None or info["conf"] > old["conf"] else old
            if length_range[0] <= v <= length_range[1] and not is_dec:
                old = l_cand.get(v)
                l_cand[v] = info if old is None or info["conf"] > old["conf"] else old

    # numbers that can be a diameter as well as a length (6-10): decided from hints / the remaining candidates
    for v in sorted(set(d_cand) & set(l_cand)):
        info = d_cand[v]
        if info["hl"] and not info["hd"]:
            d_cand.pop(v)
        elif info["hd"] and not info["hl"]:
            l_cand.pop(v)
        elif len(set(l_cand) - {v}) >= 1 and len(set(d_cand) - {v}) == 0:
            l_cand.pop(v)
        elif len(set(d_cand) - {v}) >= 1 and len(set(l_cand) - {v}) == 0:
            d_cand.pop(v)
        elif len(set(d_cand) - {v}) == 0 and len(set(l_cand) - {v}) == 0:
            d_cand.pop(v)                                   # the only number: cannot be diameter AND length
            l_cand.pop(v)
            ident.notes.append(f"angka {v:g} bisa diameter atau panjang")

    if len(d_cand) == 1:
        (ident.diameter, info), = d_cand.items()
        ident.diameter_ok = info["conf"] >= min_conf
    elif len(d_cand) > 1:
        ident.notes.append("several diameters: " + ", ".join(f"{v:g}" for v in sorted(d_cand)))
    else:
        ident.notes.append("diameter not read")
        # iVascular label: "4" then "19" (the mm unit on another line). Audit of the tripod recording 30 Sep: "4"/"3"
        # read at 1.00 but were never used, so Angiolite 4x19 and Essential Pro 3x40 had only the REF (1 source).
        for a, b in zip(tokens, tokens[1:]):
            # that digit itself must NOT also be a length candidate (e.g. "6": diameter 2-6 and length from 6 mm
            # overlap) - two meanings at once = ambiguous, never guess one of them (audit 1 Oct)
            if re.fullmatch(r"[2-6]", a.text.strip()) and a.conf >= min_conf and float(a.text) not in l_cand \
                    and re.fullmatch(r"\d{1,2}", b.text.strip()) and float(b.text.strip()) in l_cand:
                ident.diameter_hint = float(a.text)
                ident.notes.append(f"diameter {a.text} tanpa mm: hanya pendukung")
                break

    if len(l_cand) == 1:
        (ident.length, info), = l_cand.items()
        ident.length_ok = info["conf"] >= min_conf
    elif len(l_cand) > 1:
        ident.notes.append("several lengths: " + ", ".join(f"{v:g}" for v in sorted(l_cand)))
    else:
        ident.notes.append("length not read")
    return ident


# ------------------------------------------------------------------ decision of one read
def _same(a, b) -> bool:
    return (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-6)


def decide(ident: Identity, req: Request) -> tuple[str, str]:
    """One OCR read of the text only -> (decision, short reason). See decide_multi for the full verification."""
    if ident.product and ident.product_ok and ident.product != req.product:
        return IGNORED, f"product {ident.product}"
    if req.diameter is not None:
        if ident.diameter is not None and ident.diameter_ok and not _same(ident.diameter, req.diameter):
            return IGNORED, f"diameter {ident.diameter:g}"
        if ident.length is not None and ident.length_ok and not _same(ident.length, req.length):
            return IGNORED, f"length {ident.length:g}"
    if ident.product_ok and (req.diameter is None or (ident.diameter_ok and ident.length_ok)):
        return MATCH, "product + diameter + length"
    missing = [n for n, ok in (("product", ident.product_ok), ("diameter", ident.diameter_ok),
                               ("length", ident.length_ok)) if not ok]
    return CONFIRM, "unsure: " + ", ".join(missing)


# ------------------------------------------------------------------ multi-source verification
W_BARCODE, W_GTIN_TEXT, W_TEXT, W_REF = 2, 1, 1, 1
# Owner decision 24-10 (Permanent Sled Bag, barcode OFF): for a request of a box WITHOUT a size AND with a date, the printed date
# that equals the requested date counts as a second source next to the product name. Nothing else changes: the date still has
# to pass the strict date gate (REQUIRED_EXPIRY / TrackState._date_gate) before MATCH, and a request without a date stays one source.
W_DATE = 1


def printed_date_agrees(ev, req) -> bool:
    """A printed date read on this box equals the date of the request of a box without a size (the Sled Bag exception)."""
    return req.product in NO_SIZE and req.expiry is not None and req.expiry in (getattr(ev, "dates", ()) or ())


@dataclass
class Evidence:
    """Everything read from ONE box in one read."""
    text: Identity | None = None                        # product name + size numbers (size_label crop)
    refs: list = field(default_factory=list)            # src.box_ref.RefHit
    ref_hints: list = field(default_factory=list)       # src.box_ref.parse_ref_hints: misread REF, supports only
    codes: list = field(default_factory=list)           # src.box_barcode.Gs1Code inside this box
    too_far: bool = False                               # the box is too small in the image to read
    support: tuple | None = None                        # (evidence atoms, contradiction?) from support(), set by read_evidence
    spine: str = ""                                     # OCR text of the whole spine (only for diagnosis / the read log)
    dates: tuple = ()                                   # expiry dates printed on the spine (src/box_expiry.py);
                                                        #   NOT MATCH evidence, only for FEFO between twin boxes


def _matches(product, diameter, length, req: Request) -> bool:
    if product != req.product:
        return False
    return req.diameter is None or (_same(diameter, req.diameter) and _same(length, req.length))


def decide_multi(ev: Evidence, req: Request, catalog=None, today: dt.date | None = None, min_score: int = 2,
                 trust_unverified: bool = False) -> tuple[str, str, tuple | None]:
    """
    One complete read -> (decision, reason, key). Sources and their weights:
      GS1 barcode -> GTIN in the verified catalogue              2   (check digit + built-in error correction)
      GTIN from the OCR text under the barcode (valid check digit) 1
      product name + diameter + length from the size text        1
      REF code holding the size (src/box_ref.py)                 1
    MATCH needs a score >= min_score (default 2: a barcode alone, or two independent text reads) and NO
    contradicting source. Expiry (from the barcode) always wins: EXPIRED.
    """
    today = today or dt.date.today()
    if ev.too_far:
        return CONFIRM, "too far - move the camera closer", EMPTY
    for c in ev.codes:
        if c.expiry is not None and c.expiry < today:
            return EXPIRED, f"expired {c.expiry.isoformat()} (GTIN {c.gtin})", ("expired", c.gtin)
    gtins = sorted({c.gtin for c in ev.codes})
    if len(gtins) > 1:
        return CONFIRM, "more than one GTIN on this box: " + ", ".join(gtins), None
    agree, contra, notes, partial = [], [], [], False
    for c in ev.codes:
        e = catalog.get(c.gtin) if catalog is not None else None
        if e is None:
            notes.append(f"GTIN {c.gtin} not in the catalog yet")
            continue
        if not e.verified and not trust_unverified:
            notes.append(f"GTIN {c.gtin} ({e}) not verified in the catalog")
            continue
        src, w = ("barcode", W_BARCODE) if c.source == "barcode" else ("GTIN text", W_GTIN_TEXT)
        (agree if _matches(e.product, e.diameter_mm, e.length_mm, req) else contra).append((src, w, str(e)))
    t = ev.text
    if t is not None:
        bad = []
        if t.product and t.product_ok and t.product != req.product:
            bad.append(f"product {t.product}")
        if req.diameter is not None:
            if t.diameter is not None and t.diameter_ok and not _same(t.diameter, req.diameter):
                bad.append(f"diameter {t.diameter:g}")
            if t.length is not None and t.length_ok and not _same(t.length, req.length):
                bad.append(f"length {t.length:g}")
        d_ok = t.diameter_ok or (req.diameter is not None and t.diameter_hint is not None
                                 and _same(t.diameter_hint, req.diameter))       # a hint only agrees
        if bad:
            contra.append(("text", W_TEXT, ", ".join(bad)))
        elif t.product_ok and (req.diameter is None or (d_ok and t.length_ok)):
            agree.append(("text", W_TEXT, t.text[:40]))
            if t.product_ok and printed_date_agrees(ev, req):
                agree.append(("printed date", W_DATE, req.expiry.isoformat()))
        elif t.product_ok or t.diameter_ok or t.length_ok:
            partial = True
    for r in ev.refs:
        detail = f"{r.text} = {r.product} {r.diameter:g} x {r.length:g}"
        (agree if _matches(r.product, r.diameter, r.length, req) else contra).append(("REF", W_REF, detail))
    if not ev.refs:
        for h in ev.ref_hints:                          # misread REF (DC-RM28.. = 25 or 20): agrees, never contradicts
            if any(_matches(h.product, d, h.length, req) for d in h.alts):
                agree.append(("REF", W_REF, f"{h.text} = {h.product} {'/'.join(f'{d:g}' for d in h.alts)} x {h.length:g}"))
                break

    if agree and contra:
        return CONFIRM, ("contradicting evidence: " + " | ".join(f"{s} {d}" for s, _, d in agree + contra)), None
    if contra:
        return IGNORED, "; ".join(f"{s}: {d}" for s, _, d in contra), None
    score = sum(w for _, w, _ in agree)
    key = (req.product, req.diameter, req.length, tuple(gtins))
    if score >= min_score:
        return MATCH, " + ".join(s for s, _, _ in agree), key
    if agree or partial:
        got = " + ".join(s for s, _, _ in agree) or "partial text"
        return CANDIDATE, f"only {got} matches - needs a second source (move closer / show the barcode)", key
    if notes:
        return CONFIRM, "; ".join(notes), None
    return CONFIRM, "not read yet", EMPTY


COMBINE_WINDOW = 4       # latest non-empty reads whose evidence may be combined (TrackState.combined_match)


def support(ev: Evidence, req: Request, catalog=None, today: dt.date | None = None,
            trust_unverified: bool = False) -> tuple[frozenset, bool]:
    """The evidence of ONE read split per source, to be combined across reads of the same box -> (atoms agreeing with
    the request, anything contradicting?). Atoms: ("bc", gtin) barcode, ("gt", gtin) GTIN text, "ref", and per part
    of the size text "tp" product / "td" diameter / "tl" length. Contradicting = the same rules as decide_multi
    (another product / size / REF / GTIN, >1 GTIN, expired)."""
    today = today or dt.date.today()
    if ev.too_far:
        return frozenset(), False
    atoms, contra = set(), False
    if len({c.gtin for c in ev.codes}) > 1 or any(c.expiry is not None and c.expiry < today for c in ev.codes):
        contra = True
    for c in ev.codes:
        e = catalog.get(c.gtin) if catalog is not None else None
        if e is None or (not e.verified and not trust_unverified):
            continue
        if _matches(e.product, e.diameter_mm, e.length_mm, req):
            atoms.add(("bc" if c.source == "barcode" else "gt", c.gtin))
        else:
            contra = True
    t = ev.text
    if t is not None:
        if t.product and t.product_ok:
            if t.product != req.product:
                contra = True
            else:
                atoms.add("tp")
                if req.diameter is None:                  # product without a size (e.g. Sled Bag): the name alone = complete text
                    atoms.update(("td", "tl"))
                    if printed_date_agrees(ev, req):
                        atoms.add("pd")                      # owner decision 24-10: the requested printed date = second source
        if req.diameter is not None:
            for val, ok, atom, want in ((t.diameter, t.diameter_ok, "td", req.diameter),
                                        (t.length, t.length_ok, "tl", req.length)):
                if val is not None and ok:
                    if _same(val, want):
                        atoms.add(atom)
                    else:
                        contra = True
            if not t.diameter_ok and t.diameter_hint is not None and _same(t.diameter_hint, req.diameter):
                atoms.add("td")                            # diameter hint: only agrees, never contradicts
    for r in ev.refs:
        if _matches(r.product, r.diameter, r.length, req):
            atoms.add("ref")
        else:
            contra = True
    if not ev.refs and any(_matches(h.product, d, h.length, req) for h in ev.ref_hints for d in h.alts):
        atoms.add("ref")
    return frozenset(atoms), contra


def combined_score(atoms) -> tuple[int, set]:
    """Combined evidence score (same weights as decide_multi) -> (score, GTINs involved)."""
    gtins = {a[1] for a in atoms if isinstance(a, tuple)}
    score = (W_BARCODE if any(isinstance(a, tuple) and a[0] == "bc" for a in atoms) else 0) \
        + (W_GTIN_TEXT if any(isinstance(a, tuple) and a[0] == "gt" for a in atoms) else 0) \
        + (W_REF if "ref" in atoms else 0) + (W_TEXT if {"tp", "td", "tl"} <= atoms else 0) \
        + (W_DATE if {"tp", "pd"} <= atoms else 0)
    return score, gtins


# ------------------------------------------------------------------ consistency across reads
@dataclass
class TrackState:
    history: deque = field(default_factory=lambda: deque(maxlen=5))   # (decision, key)
    support: deque = field(default_factory=lambda: deque(maxlen=5))   # (evidence atoms, contradiction?) parallel to history
    last_text: str = ""
    last_reason: str = ""
    next_ocr_frame: int = 0
    pending: bool = False              # a crop of this box is being read by the OCR on a background thread
    inflight: int = 0                  # crops of this box being read (locked target: up to the number of OCR readers)
    gtin: str = ""                     # from the latest barcode / GTIN text (for FEFO and the log)
    lot: str = ""
    expiry: dt.date | None = None
    logged: str = ""                   # the last stable state already written to the log
    stale: bool = False                # this box number was in doubt (re-entered the screen, weak / loose match):
                                       # old reads are not used until there is one new read (see SimpleTracker)
    epoch: int = 0                     # goes up on every stale; reads from crops taken BEFORE it do not
                                       # clear stale (OCR on a background thread can finish late)
    tid: int = -1                      # box number (for the log)
    hint: float = 0.0                  # look similarity to the box searched for in the inventory (0..1, reading order)
    hint_id: str = ""                  # the most similar inventory box
    hint_frame: int = -1000            # frame terakhir kemiripan dihitung
    reads: int = 0                     # number of reads ever added through add() (marks "reads after time X")
    evs: deque = field(default_factory=lambda: deque(maxlen=5))       # Evidence of every read, parallel to history
    dates: deque = field(default_factory=lambda: deque(maxlen=5))     # printed dates of every read (tuple, may be empty)
    expiry_src: str = ""               # origin of `expiry`: "barcode" or "text" (printed date, src/box_expiry.py)
    look_p: float = -1.0               # product look model (src/box_product_id.py): p of the requested product, -1 = off
    look_top: str = ""                 # ... its top class and p, for logs
    look_other: int = 0                # ... model reads in a row sure of another product
    look_veto: str = ""                # ... set after `veto_reads` of them: a MATCH is held as CONFIRM (never the reverse)

    def mark_stale(self) -> None:
        """Box number in doubt: ALL old reads are dropped (they may belong to another box) and reads from crops
        taken before now are not used (epoch goes up)."""
        self.look_other, self.look_veto = 0, ""          # the model's cross-check belonged to the doubted box too
        if self.history or self.pending:
            self.history.clear()
            self.support.clear()
            self.evs.clear()
            self.dates.clear()
            if self.expiry_src == "text":                # a date from text that may belong to another box
                self.expiry, self.expiry_src = None, ""
            self.stale = True
            self.epoch += 1

    def add(self, decision, key, sup=None, ev=None) -> None:
        """One new read: decision + key, and (when present) the per-source evidence from src.box_verifier.support and
        its Evidence (so it can be decided again for another request, see redecide)."""
        if self.evs.maxlen != self.history.maxlen or len(self.evs) != len(self.history):
            self.evs = deque([None] * len(self.history), maxlen=self.history.maxlen)
        self.history.append((decision, key))
        self.support.append(sup if sup is not None else (frozenset(), False))
        self.evs.append(ev)
        self.dates.append(tuple(getattr(ev, "dates", ()) or ()))
        self.reads += 1

    def redecide(self, decide) -> bool:
        """The request changed: every read of this box is decided again from its Evidence for the new request
        (`decide(ev)` -> (decision, reason, key, support)). A read whose Evidence was not kept -> all reads are
        dropped (read again). -> True when the reads are kept. Before, every new request dropped ALL reads of the
        shelf and started from zero (+-10-20 s more per request)."""
        evs = list(self.evs)
        self.logged, self.hint, self.hint_id, self.hint_frame = "", 0.0, "", -1000
        self.look_p, self.look_top, self.look_other, self.look_veto = -1.0, "", 0, ""
        if not evs or len(evs) != len(self.history) or any(e is None for e in evs):
            self.history.clear()
            self.support.clear()
            self.evs.clear()
            return False
        out = [decide(e) for e in evs]
        self.history = deque(((d, k) for d, _, k, _ in out), maxlen=self.history.maxlen)
        self.support = deque((s for _, _, _, s in out), maxlen=self.history.maxlen)
        self.last_reason = out[-1][1]
        return True

    def combined_match(self, need: int, window: int | None = None) -> bool:
        """Evidence from several reads of the SAME box (number not in doubt) combined: MATCH when within the latest
        `window` non-empty reads NONE contradicts / is not the target / is expired, at least `need` reads contribute
        agreeing evidence, a single GTIN, and the combined score is >= 2 (e.g. size text in one read + REF in
        another). A far box is often read partly per read; without combining, MATCH waits for two reads that are each
        complete (measured 2.5 minutes for one box)."""
        if self.stale or len(self.support) != len(self.history):
            return False
        rows = [(d, k, s) for (d, k), s in zip(self.history, self.support) if k != EMPTY][-(window or COMBINE_WINDOW):]
        if len(rows) < need:
            return False
        if any(c or d in (IGNORED, EXPIRED) for d, _, (_, c) in rows):
            return False
        contrib = [a for _, _, (a, _) in rows if a]
        if len(contrib) < need:
            return False
        score, gtins = combined_score(frozenset().union(*contrib))
        return score >= 2 and len(gtins) <= 1

    def combined_sources(self, window: int | None = None) -> str:
        """Evidence sources in the combined window, for the log / screen: e.g. "teks + REF"."""
        rows = [s for (d, k), s in zip(self.history, self.support) if k != EMPTY][-(window or COMBINE_WINDOW):]
        atoms = frozenset().union(*[a for a, _ in rows]) if rows else frozenset()
        names = [n for n, ok in (("barcode", any(isinstance(a, tuple) and a[0] == "bc" for a in atoms)),
                                 ("GTIN text", any(isinstance(a, tuple) and a[0] == "gt" for a in atoms)),
                                 ("text", {"tp", "td", "tl"} <= atoms), ("REF", "ref" in atoms),
                                 ("printed date", {"tp", "pd"} <= atoms)) if ok]
        return " + ".join(names)

    def stable(self, need: int) -> str:
        """MATCH/IGNORED/CANDIDATE when the latest `need` NON-EMPTY reads agree; EXPIRED as soon as it is read.
        Empty reads (EMPTY: not read / too far, e.g. a hand covering) are skipped, but 3 in a row -> CONFIRM.
        A different non-empty read (candidate, contradiction, not the target) still breaks the agreement."""
        if self.stale:
            return READING
        h = list(self.history)
        if any(d == EXPIRED for d, _ in h):
            return EXPIRED
        trailing = 0
        for _, k in reversed(h):
            if k != EMPTY:
                break
            trailing += 1
        info = [(d, k) for d, k in h if k != EMPTY]
        if trailing >= 3 or (not info and trailing >= need):
            return CONFIRM
        if len(info) < need:
            return READING
        last = info[-need:]
        decisions = {d for d, _ in last}
        if decisions == {MATCH} and len({k for _, k in last}) == 1:
            return self._date_gate()
        if decisions == {IGNORED}:
            return IGNORED
        if self.combined_match(need):
            return self._date_gate()
        if decisions <= {CANDIDATE, MATCH}:
            return CANDIDATE
        return CONFIRM

    def _date_gate(self) -> str:
        """Request for one specific date (REQUIRED_EXPIRY): the right product + size is not enough, the printed date
        of THIS box must have been read and be that date. Otherwise it stays a candidate (never a PICK)."""
        if REQUIRED_EXPIRY is not None and self.expiry != REQUIRED_EXPIRY:
            return CANDIDATE
        if self.look_veto:                 # product look model sure of another product (role A cross-check): hold
            return CONFIRM
        return MATCH


def pick_fefo(states: dict, need: int):
    """Among the stable MATCH boxes, take the one that expires first (FEFO); an unknown date is taken
    last. -> track id or None."""
    cands = [(tid, st) for tid, st in states.items() if st.stable(need) == MATCH]
    if not cands:
        return None
    return min(cands, key=lambda x: (x[1].expiry is None, x[1].expiry or dt.date.max, x[0]))[0]


SAME_COLUMN = 0.3       # max sideways shift (x box width) for "the same box" (SimpleTracker._same_column)
SAME_ALONG = 0.15       # max lengthwise shift (x box length)
SAME_NESTED = 0.85      # ... or the shorter detection lies >= 85 % inside the other's span (cut off)
CALM_FRAC = 0.1         # camera "calm": measured motion < 0.1 x box width ...
CALM_FRAMES = 5         # ... for this many frames in a row (tripod: 0.1-1.5 px, box width +-45 px)


def _spine_geom(poly):
    """-> (centre, direction of the long side (unit vector), length, width) of a 4-point polygon."""
    q = np.asarray(poly, dtype=np.float32).reshape(-1, 2)[:4]
    e1, e2 = q[1] - q[0], q[2] - q[1]
    n1, n2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
    L, W, ax = (n1, n2, e1) if n1 >= n2 else (n2, n1, e2)
    return q.mean(axis=0), ax / max(L, 1e-6), max(L, 1.0), max(W, 1.0)


def _shift(old, new) -> tuple[float, float]:
    """Shift of a new detection's centre from the old position: (sideways / width, lengthwise / length)."""
    c, ax, L, W = _spine_geom(old)
    v = _spine_geom(new)[0] - c
    return abs(float(v @ np.array([-ax[1], ax[0]]))) / W, abs(float(v @ ax)) / L


def _offsets(old, new) -> str:
    """For the log: how a new detection differs from a box's old position (sideways x width, lengthwise x length,
    angle, length ratio) - does the IoU drop because of the detection's angle / length, or did the box really move."""
    c, ax, L, W = _spine_geom(old)
    c2, ax2, L2, _ = _spine_geom(new)
    v = c2 - c
    lat, along = abs(float(v @ np.array([-ax[1], ax[0]]))) / W, abs(float(v @ ax)) / L
    ang = float(np.degrees(np.arccos(min(1.0, abs(float(ax @ ax2))))))
    return f"samping {lat:.2f}w memanjang {along:.2f}L sudut {ang:.1f} panjang x{L2 / L:.2f}"


class SimpleTracker:
    """Give the same ID to the same box across frames (matched by IoU).
    motion (2x3 affine from the previous frame to this one, see src/box_motion.py): old track positions are shifted
    with the camera motion first, so a hand-moved camera does not make every box count as new (the OCR reads
    already collected for that box are kept).
    frame_size (w, h): a box leaving the screen (< 60 % of its area inside the frame) is not counted "lost"; its
    position keeps being shifted with the camera up to `max_out` frames, so the shelf can be checked part by part
    close up. When it enters the screen again, the box is only matched when it fits (IoU >= reenter_iou) and is not
    ambiguous.
    A box number whose match is in doubt (re-entered the screen, IoU < sure_iou, or through the loose rule) -> stale:
    its old reads are not used until it is read again. In w300 recordings a box number did move to the neighbouring
    box; with this rule the old box's reads are never used for that neighbour.
    A box in the SAME COLUMN (same_column, see _same_column): its centre stays in place although the detection's angle
    / length changes -> certainly the same box, not in doubt. Only while the camera is almost still (tripod) and
    not ambiguous."""

    def __init__(self, iou_thr: float = 0.3, max_missed: int = 15, history: int = 5, iom_thr: float = 0.8,
                 max_out: int = 100, reenter_iou: float = 0.5, sure_iou: float = 0.5,
                 same_column: float = SAME_COLUMN):
        self.iou_thr, self.max_missed, self.history, self.iom_thr = iou_thr, max_missed, history, iom_thr
        self.max_out, self.reenter_iou, self.sure_iou = max_out, reenter_iou, sure_iou
        self.same_column = same_column
        self.calm = 0                                  # consecutive frames with a calm camera
        self.by_column: list[tuple[int, int, float]] = []   # (number, detection, IoU) decided by the same-column rule (log)
        self.residual: dict[int, np.ndarray] = {}
        self.doubted: list[tuple[int, str]] = []
        self.tracks: dict[int, dict] = {}
        self._next = 1

    def reset(self) -> None:
        """Forget every box (the camera position is no longer known). New numbers never repeat old ones."""
        self.tracks.clear()

    def _same_column(self, polys) -> set:
        """Pairs (number, detection) that are CERTAINLY the same box by the position of their centre: shifted sideways
        <= same_column x box width and lengthwise <= SAME_ALONG x its length, similar width (not two spines
        merged), and no other detection / number within 0.6 x width (not ambiguous).
        Box spines are narrow and tall: a detection angle changing by just 4-5 degrees (a box tilted on the shelf)
        makes the IoU < 0.5 although the box is still (tripod test 30 Sep: 25 numbers in doubt in 1 minute, camera
        shift 0.1-1.5 px, PICK only after 39.5 s). Measured on w300 recordings with a still camera: the same box shifts
        sideways <= 0.12 x width (p99), a neighbour >= 0.86 x width (p5).
        ONLY while the camera is calm (tripod): measured motion < CALM_FRAC x box width for CALM_FRAMES frames in a
        row. Replay of a hand-held recording: with the old condition (motion < 0.5 x that box's width) 3 box numbers
        moved to the neighbouring box without doubt - when the camera swings fast the measured motion can be much
        smaller than the real one. While the camera moves the ordinary IoU rule is used.
        A SPLIT box (an arm across the front of the shelf: uji_01 30 Sep, every box became a top and a bottom piece
        in the same column) = one box: its number follows the longest piece; when it joins again the whole detection
        takes the number with the most reads. -> (pairs that are CERTAINLY the same box, all pieces included; pairs
        for number matching, at most one per number and per detection)."""
        if not self.same_column or not polys or not self.tracks:
            return set(), set()
        # for all detections at once (numpy): +-500 pairs per frame on a shelf of 20 boxes
        corners = np.asarray([np.asarray(p, dtype=np.float32).reshape(-1, 2)[:4] for p in polys])   # (N, 4, 2)
        centers = corners.mean(axis=1)
        widths = np.asarray([_spine_geom(p)[3] for p in polys], dtype=np.float32)
        info, near_t, near_d = {}, {}, {}
        for tid, t in self.tracks.items():
            if t.get("was_out"):
                continue
            c, ax, L, W = _spine_geom(t["poly"])
            nrm = np.array([-ax[1], ax[0]], dtype=np.float32)
            v = centers - c
            lat, along = np.abs(v @ nrm) / W, np.abs(v @ ax) / L
            a = (np.asarray(t["poly"], dtype=np.float32).reshape(-1, 2)[:4] - c) @ ax        # span of the old box
            b = (corners - c) @ ax                                                              # (N, 4)
            over = np.minimum(a.max(), b.max(axis=1)) - np.maximum(a.min(), b.min(axis=1))
            nest = np.maximum(over, 0.0) / np.maximum(np.minimum(np.ptp(a), np.ptp(b, axis=1)), 1.0)
            for i in np.flatnonzero((lat <= 0.6) & (nest > 0)):   # same column and overlapping along the axis: rivals
                i = int(i)
                near_t.setdefault(tid, []).append(i)
                near_d.setdefault(i, []).append(tid)
                # pieces / parts of the same box: one column and entirely inside the other's span
                piece = bool(lat[i] <= self.same_column and nest[i] >= SAME_NESTED)
                # centre in place, or only cut / lengthened along its axis (an arm covering the top part:
                # test 30 Sep 5-11 boxes at once, length x0.4 then x2.0, sideways 0.00-0.08 x width)
                same = bool(lat[i] <= self.same_column and (along[i] <= SAME_ALONG or nest[i] >= SAME_NESTED)
                            and 0.6 <= widths[i] / W <= 1.6)
                # the only number and detection in this column: an overlap >= 50 % along the axis is enough (uji_01:
                # the arm shifted the detection 0.28 x length, sideways only 0.03 x width)
                alone = bool(lat[i] <= self.same_column and nest[i] >= 0.5 and 0.6 <= widths[i] / W <= 1.6)
                info[(tid, i)] = (same, piece, float(over[i]), alone)

        def rank(t):                                  # the "oldest" number: most reads, then the smallest number
            st = self.tracks[t]["state"]
            return (len(st.history), st.reads, -t)

        ok, assign = set(), set()
        for tid, dets in near_t.items():
            if len(dets) == 1 and len(near_d[dets[0]]) == 1 and info[(tid, dets[0])][3]:
                ok.add((tid, dets[0]))                          # the only one in this column
                assign.add((tid, dets[0]))
                continue
            if len(dets) == 1:
                i = dets[0]
            elif all(info[(tid, j)][1] for j in dets):              # split: every detection is a piece of this box
                ok.update((tid, j) for j in dets if info[(tid, j)][0])
                i = max(dets, key=lambda j: info[(tid, j)][2])        # the number follows the longest piece
            else:
                continue                                              # ambiguous (a neighbour is in this column too)
            if not info[(tid, i)][0]:
                continue
            trks = near_d[i]
            if len(trks) == 1 or (all(info[(t2, i)][1] for t2 in trks) and tid == max(trks, key=rank)):
                ok.add((tid, i))
                assign.add((tid, i))
        return ok, assign

    def update(self, polys: list, motion=None, frame_size=None) -> list[int]:
        self.residual = {}                            # detection position - estimated position (px), per box number
        self.doubted = []                             # (number, reason) box numbers in doubt in this frame (log)
        moved = {}                                    # how many px the camera motion shifted each old box
        if motion is not None:
            A = np.asarray(motion, dtype=np.float32)
            for tid, t in self.tracks.items():
                p = np.asarray(t["poly"], dtype=np.float32).reshape(-1, 2)
                t["poly"] = p @ A[:, :2].T + A[:, 2]
                moved[tid] = float(np.linalg.norm(t["poly"].mean(axis=0) - p.mean(axis=0)))
        ids = [-1] * len(polys)
        weak = set()
        iou = {(tid, i): poly_iou(t["poly"], p) for tid, t in self.tracks.items() for i, p in enumerate(polys)}
        iom = {k: poly_iom(self.tracks[k[0]]["poly"], polys[k[1]]) for k, v in iou.items() if v > 0}
        # boxes just back on the screen: only pairs that fit and are not ambiguous may be used
        for tid, t in self.tracks.items():
            if not t.get("was_out"):
                continue
            near = [(v, i) for (t2, i), v in iou.items() if t2 == tid and v >= 0.2]
            for v, i in near:
                ok = len(near) == 1 and v >= self.reenter_iou
                if not ok:
                    iou[(tid, i)] = 0.0
                    iom.pop((tid, i), None)
        # one detection covering >= 2 DIFFERENT old boxes (not overlapping each other: two spines detected as one)
        # -> a new box, it does not inherit reads. Two tracks in the same place (an active track + an old track not
        # deleted yet) are not a merge.
        merged = set()
        for i in range(len(polys)):
            inside = [tid for (tid, j), v in iom.items() if j == i and v >= self.iom_thr]
            # two boxes SIDE BY SIDE; the top and bottom pieces of one box (split by an arm) are not a merge
            if any(poly_iou(self.tracks[a]["poly"], self.tracks[b]["poly"]) < self.iou_thr
                   and _shift(self.tracks[a]["poly"], self.tracks[b]["poly"])[0] > self.same_column
                   for k, a in enumerate(inside) for b in inside[k + 1:]):
                merged.add(i)
        widths = [_spine_geom(t["poly"])[3] for t in self.tracks.values()]
        calm = bool(widths) and (np.median(list(moved.values())) if moved else 0.0) < CALM_FRAC * np.median(widths)
        self.calm = self.calm + 1 if calm else 0
        ok, assign = self._same_column(polys) if self.calm >= CALM_FRAMES else (set(), set())
        # position estimates that miss together (camera motion measured wrong): even the certain pairs shift sideways
        # -> the same-column rule is not used in this frame
        sure = [_shift(self.tracks[t]["poly"], polys[i])[0] for (t, i), v in iou.items() if v >= self.sure_iou]
        if ok and len(sure) >= 3 and float(np.median(sure)) > CALM_FRAC:
            ok, assign = set(), set()
        used_t, used_i = set(), set(merged)
        why = {}
        self.by_column = []
        # the same box by its column is matched first: detection angle / length changed, cut off, split
        for tid, i in sorted(assign):
            if tid in used_t or i in used_i:
                continue
            ids[i] = tid
            used_t.add(tid)
            used_i.add(i)
            if iou.get((tid, i), 0.0) < self.sure_iou:
                self.by_column.append((tid, i, iou.get((tid, i), 0.0)))
        pairs = [(v, tid, i) for (tid, i), v in iou.items() if v >= self.iou_thr and i not in merged]
        for v, tid, i in sorted(pairs, reverse=True):
            if tid in used_t or i in used_i:
                continue
            ids[i] = tid
            used_t.add(tid)
            used_i.add(i)
            if v < self.sure_iou:
                if (tid, i) in ok:
                    self.by_column.append((tid, i, v))
                else:
                    weak.add(tid)                    # a weak pair: may be the neighbouring box
                    why[tid] = f"weak pair IoU {v:.2f} ({_offsets(self.tracks[tid]['poly'], polys[i])})"
        # fallback: the same box detected cut off / longer (IoU drops, but one lies almost inside the
        # other). Only when the pair is NOT ambiguous, so reads never move to the neighbouring box.
        loose = [(tid, i) for (tid, i), v in iom.items()
                 if v >= self.iom_thr and tid not in used_t and i not in used_i]
        for tid, i in loose:
            if sum(1 for t2, _ in loose if t2 == tid) == 1 and sum(1 for _, i2 in loose if i2 == i) == 1:
                ids[i] = tid
                used_t.add(tid)
                used_i.add(i)
                weak.add(tid)
                why[tid] = f"loose match IoM {iom[(tid, i)]:.2f} ({_offsets(self.tracks[tid]['poly'], polys[i])})"
        for i, p in enumerate(polys):
            if ids[i] == -1:
                ids[i] = self._next
                self.tracks[self._next] = {"poly": p, "missed": 0, "out": 0, "still": 0, "jit": 1.0,
                                           "state": TrackState(history=deque(maxlen=self.history), tid=self._next)}
                self._next += 1
                continue
            t = self.tracks[ids[i]]
            q = np.asarray(p, dtype=np.float32).reshape(-1, 2)
            self.residual[ids[i]] = q.mean(axis=0) - np.asarray(t["poly"], dtype=np.float32).reshape(-1, 2).mean(axis=0)
            t["poly"], t["missed"] = p, 0
            if t.pop("was_out", False) or ids[i] in weak:
                t["out"] = 0
                if t["state"].history or t["state"].pending:
                    self.doubted.append((ids[i], why.get(ids[i], "back on screen")))
                t["state"].mark_stale()              # box number in doubt: old reads are not used any more
        self._update_still()
        for tid in list(self.tracks):
            if tid in ids:
                continue
            t = self.tracks[tid]
            if frame_size is not None and inside_fraction(t["poly"], frame_size) < 0.6:
                t["was_out"] = True                  # off screen: not "lost", its position keeps being followed
                t["out"] = t.get("out", 0) + 1
                if t["out"] > self.max_out:
                    del self.tracks[tid]
            else:
                t["missed"] += 1
                if t["missed"] > self.max_missed:
                    del self.tracks[tid]
        return ids

    def _update_still(self) -> None:
        """A box ON THE SHELF is still relative to the other boxes; a box held in a hand / being pulled is not. The
        position difference (detection - estimate) minus the median of all boxes (= the shared camera-motion error),
        averaged (EMA) and compared with the box width. `still` = how many frames in a row the box was still."""
        if len(self.residual) < 3:
            return
        shared = np.median(np.asarray(list(self.residual.values())), axis=0)
        for tid, r in self.residual.items():
            t = self.tracks[tid]
            q = np.asarray(t["poly"], dtype=np.float32).reshape(-1, 2)
            short = max(min(float(np.linalg.norm(q[1] - q[0])), float(np.linalg.norm(q[2] - q[1]))), 1.0)
            t["jit"] = 0.6 * t.get("jit", 1.0) + 0.4 * float(np.hypot(*(r - shared))) / short
            t["still"] = t.get("still", 0) + 1 if t["jit"] < STILL_JIT else 0

    def visible(self, frame_size) -> list[int]:
        """Tracks whose (shifted) position is inside the screen."""
        return [tid for tid, t in self.tracks.items() if inside_fraction(t["poly"], frame_size) >= 0.6]

    def state(self, tid: int) -> TrackState:
        return self.tracks[tid]["state"]
