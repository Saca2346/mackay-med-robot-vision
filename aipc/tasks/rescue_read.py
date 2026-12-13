"""Rescue read (13 Dec 2026, AI PC reader only, opt-in `--rescue 1`): one more read of a box the normal read left with ONE
source or nothing ("candidate" / "needs_confirmation"), made for the Task 3 misses of 10 Dec.

Why: on the Task 3 shelf photo (webcam 1920 x 1080) the sizes of K09 / K12 / K13 / K19 are printed large but white on a
black block, across a long narrow spine; one OCR call on the whole spine (or its 5:1 tiles at 1.5x) returns nothing there.
Two extra views of the SAME crop read them (laptop check 13 Dec, PP-OCRv6 small, 2 photos x 20 boxes):
  * across bands: the spine cut into pieces 1.6 x its width, turned upright, 3x, read as is and inverted;
  * along tiles: the spine at 1.5x and 2.5x in 4:1 tiles, as is and inverted (product name, REF, printed date: K18's
    "DE-RS3024A5M" and "2028-01-31" are read this way, not by the normal read).

Nothing about the decision changes: the evidence is built from these reads alone (request-independent), and the same
decide_multi / redecide two-source rule decides (text + REF, text + GTIN text, ...). A size counts only when exactly ONE
diameter (one length) is read clearly over all bands - two different values = ambiguous = not read. One product name
only; two different names = no product. The printed date of a dated request must be among the dates read (AGENTS.md
rule 2), else no MATCH. Pixels only: nothing is filled in from the request or the inventory.
"""
import re
from dataclasses import replace

import cv2
import numpy as np

from src.box_barcode import find_gtins_in_text
from src.box_evidence import redecide
from src.box_expiry import find_dates
from src.box_ref import parse_ref_hints, parse_refs
from src.box_verifier import MATCH, Evidence, Identity, _find_product, parse_identity

BAND_LEN, BAND_STEP, BAND_UP = 1.6, 0.6, 3.0
ALONG_UPS, ALONG_RATIO = (1.5, 2.5), 4.0
# 13 Dec, v2 (`--rescue 2`): (a) a size the bands read NOTHING for is taken from the along variants (each variant's
# tiles parsed together): K08's "5.50" / "12" run ALONG the spine, so a band cuts them into single digits, while every
# along variant reads "5.5" + "12" + "2028-01-03". Exactly one value over the along variants, else not read. A size the
# bands did read stays as in v1 (first try took the union: K18's bands read 3.0 / 24, a 2.5x along tile read the large
# "3.0" as "30" -> length ambiguous -> K18 lost on the AI PC run v2_t3). (b) a letter word glued to a diameter ("Pro4.00", K12) is split before parsing: the parser
# skips a number with a 2+ letter prefix as part of a code; only x.00 / x.25 / x.50 / x.75 standing at the token's end
# is split, so REF / LOT codes (no dot) are untouched.
V2 = False
_GLUED = re.compile(r"^(.*?[A-Za-z]{2,})(\d[.,](?:00|25|50|75))$")


def _split_glued(toks):
    if not V2:
        return toks
    out = []
    for t in toks:
        parts = t.text.split(" ")
        new = []
        for w in parts:
            m = _GLUED.match(w)
            new += [m.group(1), m.group(2)] if m else [w]
        out.append(replace(t, text=" ".join(new)) if len(new) != len(parts) else t)
    return out


def _tiles(img, ratio, overlap=0.25):
    h, w = img.shape[:2]
    L = int(ratio * h)
    if w <= L:
        return [img]
    step = max(1, int(L * (1 - overlap)))
    return [img[:, x:x + L] for x in list(range(0, w - L, step)) + [w - L]]


def band_inputs(box):
    """box: straightened spine, long axis horizontal (prepare_crops) -> across-band images (as is, inverted)."""
    if box is None or box.size == 0:
        return []
    h, w = box.shape[:2]
    L = max(8, int(BAND_LEN * h))
    step = max(1, int(BAND_STEP * L))
    xs = list(range(0, max(1, w - L), step)) + ([w - L] if w > L else [])
    out = []
    for x in xs:
        b = cv2.resize(cv2.rotate(box[:, x:x + L], cv2.ROTATE_90_COUNTERCLOCKWISE), None, fx=BAND_UP, fy=BAND_UP,
                       interpolation=cv2.INTER_CUBIC)
        out += [b, 255 - b]
    return out


def along_inputs(box):
    """-> one list of tiles per along variant (scale x as is / inverted)."""
    if box is None or box.size == 0:
        return []
    out = []
    for up in ALONG_UPS:
        f = min(up, 400.0 / min(box.shape[:2]))
        spine = cv2.resize(box, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        out += [_tiles(spine, ALONG_RATIO), _tiles(255 - spine, ALONG_RATIO)]
    return out


def all_inputs(box):
    return band_inputs(box) + [t for v in along_inputs(box) for t in v]


def evidence(box, reader, cfg):
    """Request-independent evidence of the rescue read -> (Evidence, number of OCR calls)."""
    mc = cfg["ocr"]["min_confidence"]
    parse = lambda toks: parse_identity(toks, cfg["catalog"], mc, tuple(cfg["matching"]["diameter_range_mm"]),
                                        tuple(cfg["matching"]["length_range_mm"]))
    bands = [_split_glued(reader.read_once(b).tokens) for b in band_inputs(box)]
    alongs = [_split_glued([t for tile in v for t in reader.read_once(tile).tokens]) for v in along_inputs(box)]
    ids = [parse(t) for t in bands]
    prods = {i.product for i in ids if i.product_ok and i.product}
    for toks in alongs:
        p, ok, _ = _find_product(toks, cfg["catalog"], mc)
        if ok and p:
            prods.add(p)
    D = {i.diameter for i in ids if i.diameter_ok and i.diameter is not None}
    L = {i.length for i in ids if i.length_ok and i.length is not None}
    if V2:      # along sizes only for a field the bands read nothing for (K18: bands 3.0 / 24, along "3.0" read as "30")
        ida = [parse(t) for t in alongs]
        if not D:
            D = {i.diameter for i in ida if i.diameter_ok and i.diameter is not None}
        if not L:
            L = {i.length for i in ida if i.length_ok and i.length is not None}
    toks = [t for b in bands for t in b] + [t for a in alongs for t in a]
    text = " ".join(t.text for t in toks)
    ident = Identity(text=text[:400], notes=["rescue read (bands + along tiles)"])
    if len(prods) == 1:
        ident.product, ident.product_ok = next(iter(prods)), True
    elif len(prods) > 1:
        ident.notes.append("two products read: " + ", ".join(sorted(prods)))
    if len(D) == 1:
        ident.diameter, ident.diameter_ok = next(iter(D)), True
    if len(L) == 1:
        ident.length, ident.length_ok = next(iter(L)), True
    sure = " ".join(t.text for t in toks if t.conf >= mc)
    ev = Evidence(text=ident if toks else None, refs=parse_refs(text), ref_hints=parse_ref_hints(text),
                  codes=find_gtins_in_text(text), dates=tuple(sorted(set(find_dates(sure)))), spine=text[:400])
    return ev, len(bands) + sum(len(v) for v in along_inputs(box))


def merge(a, b):
    """One box, one frame: the normal read `a` and the rescue read `b` combined the way gather / gather_full_box combine
    a box's size-label and spine reads (one text identity). A field read clearly in only one of them is taken from it;
    read clearly in both with DIFFERENT values = ambiguous = not read (never a guess). REFs, GTIN texts, dates: union."""
    if a is None:
        return b
    ta, tb = a.text, b.text
    if ta is None or tb is None:
        t = ta or tb
    else:
        t = Identity(text=(ta.text + " | " + tb.text)[:500], notes=list(ta.notes) + list(tb.notes))
        for f in ("product", "diameter", "length"):
            va, oka, vb, okb = getattr(ta, f), getattr(ta, f + "_ok"), getattr(tb, f), getattr(tb, f + "_ok")
            if oka and okb and va != vb:
                setattr(t, f, None)
                t.notes.append(f"{f}: normal read {va}, rescue read {vb} - ambiguous")
            elif oka or okb:
                setattr(t, f, va if oka else vb)
                setattr(t, f + "_ok", True)
            else:
                setattr(t, f, va if va is not None else vb)
        t.diameter_hint = ta.diameter_hint if not t.diameter_ok else None
    refs = list(a.refs) + [r for r in b.refs if (r.product, r.diameter, r.length) not in
                           {(x.product, x.diameter, x.length) for x in a.refs}]
    codes = list(a.codes) + [c for c in b.codes if c.gtin not in {x.gtin for x in a.codes}]
    return Evidence(text=t, refs=refs, ref_hints=list(a.ref_hints) + list(b.ref_hints), codes=codes,
                    dates=tuple(sorted(set(a.dates or ()) | set(b.dates or ()))),
                    spine=((a.spine or "") + " | " + (b.spine or ""))[:800])


def date_gate(d, reason, ev, req):
    """AGENTS.md rule 2: a dated request (sized box) may only PICK after that printed date was read."""
    if str(d) == MATCH and req.expiry is not None and req.expiry not in (getattr(ev, "dates", ()) or ()):
        return "needs_confirmation", f"{reason} - but printed date {req.expiry.isoformat()} not read (rule 2)"
    return d, reason


def decide(ev, req, cfg, catalog):
    """The normal two-source rule on the (merged) evidence, plus the printed-date gate of a dated request."""
    d, reason, key, _ = redecide(ev, req, cfg, catalog)
    return date_gate(d, reason, ev, req)


def skim_words(ev):
    """Order only (the look): what the rescue read saw, as words the skim matchers (hits_of, name_hit, ref_hits) see."""
    t = ev.text
    out = []
    if t is not None:
        out += [t.product or "" if t.product_ok else ""]
        out += [f"{t.diameter:g}" if t.diameter_ok else "", f"{t.length:g}" if t.length_ok else ""]
    out += [r.text for r in ev.refs]
    return " ".join(w for w in out if w)
