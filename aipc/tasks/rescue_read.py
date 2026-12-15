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
import os  # noqa: E402
V3 = os.environ.get("RESCUE_V3", "1") == "1"   # 14 Dec evening fixes on (default); RESCUE_V3=0 = as f9deee5 (A/B timing)
ALONG_UPS_V2 = (1.5, 2.0, 2.5) if V3 else (1.5, 2.5)   # 14 Dec: one more scale, so a size printed along can reach 2 agreeing variants (K19)
PREFETCH = None                    # aipc_tasks: queues OCR inputs on the OCR processes at once (second pass, 14 Dec)
# 13 Dec, v2 (`--rescue 2`): (a) a size the bands read NOTHING for is taken from the along variants (each variant's
# tiles parsed together): K08's "5.50" / "12" run ALONG the spine, so a band cuts them into single digits, while every
# along variant reads "5.5" + "12" + "2028-01-03". Exactly one value over the along variants, read by at least two
# of them (_agreed), else not read. A size the
# bands did read stays as in v1 (first try took the union: K18's bands read 3.0 / 24, a 2.5x along tile read the large
# "3.0" as "30" -> length ambiguous -> K18 lost on the AI PC run v2_t3). (b) a letter word glued to a diameter ("Pro4.00", K12) is split before parsing: the parser
# skips a number with a 2+ letter prefix as part of a code; only x.00 / x.25 / x.50 / x.75 standing at the token's end
# is split, so REF / LOT codes (no dot) are untouched.
V2 = False
_GLUED = re.compile(r"^(.*?[A-Za-z]{2,})(\d[.,](?:00|25|50|75))$")


ACROSS_MIN_W, ACROSS_RATIO, ACROSS_END, ACROSS_WIDE = 0.55, 0.75, 0.02, 0.85


def _across(toks, shape, weak=False):
    """v2: the band tokens a SIZE may come from. A band is the spine cut across and turned upright, so a number printed
    across the spine is a wide token (its glyphs span half the spine height or more: K09 / K13 / K18 0.48-0.82 of the
    band width). Text printed ALONG the spine shows up as single glyphs (K08 webcam: the date's "2028" -> "8", length 8;
    "5.50 mm" -> "5" "mm" -> diameter 5; 0.21-0.39 of the band width) or as a tall token cut at the band's ends (K11
    close set: "50" from "15...", width 0.47 of its height). Kept: tokens at least 0.75 as wide as tall, >= ACROSS_MIN_W of the band width, not touching
    the band's top / bottom (a cut number); or any token spanning >= ACROSS_WIDE of the band width (Task 2 Drive photo:
    Chroma's stacked "2.5" / "19" read as one token "2.519", 0.96 of the width, taller than wide and touching both
    ends; text along the spine never reached 0.7). One glyph never counts (a rotated glyph of text
    along the spine is wider than tall: webcam box20, K15's "29" gave a lone "9"). Text along the spine is read by the
    along tiles.
    14 Dec (check of 1,040 box reads vs the true identity): ACROSS_MIN_W 0.44 -> 0.55 (box20 K06: "55" from a turned "15",
    0.50; the narrowest right one: K18 "24", 0.56). A token spanning the whole band ("wide", taller than wide, cut at
    both ends) is usually text along the spine read sideways (close set: "5mm" of "15mm", "20" of "2028", "3.01"): it is
    WEAK - returned only with weak=True, only when it holds a decimal number (Chroma "2.519" = 2.5 / 19 stacked), and the
    caller uses it only when neither a strong band token nor the along tiles read that size."""
    H, W = shape[:2]
    out = []
    for t in toks:
        if len(re.sub(r"[^0-9A-Za-z]", "", t.text)) < 2:
            continue                    # one glyph: a rotated glyph of text along the spine (box20 K15: "9" of "29")
        q = np.asarray(t.poly, np.float32) if t.poly is not None else None
        if q is None or q.size < 8:
            continue
        q = q.reshape(-1, 2)
        w = float(np.linalg.norm(q[1] - q[0]))
        h = float(np.linalg.norm(q[3] - q[0]))
        y0, y1 = float(q[:, 1].min()), float(q[:, 1].max())
        strong = w >= ACROSS_RATIO * h and w >= ACROSS_MIN_W * W and y0 > ACROSS_END * H and y1 < (1 - ACROSS_END) * H
        if weak:
            if not strong and w >= ACROSS_WIDE * W and re.search(r"\d[.,]\d", t.text):
                out.append(t)
        elif strong:
            out.append(t)
    return out


ALONG_AGREE = 2


def _agreed(vals):
    """v2: a size from the along variants counts only when at least ALONG_AGREE of them read it and none reads another
    value (webcam box20, K09: one variant read the across-printed "2.0" as length "20"; K08 / K12: 4 / 3 of 4 agree)."""
    if len(set(vals)) > 1:
        return set(vals)                # two values: the caller's one-value rule leaves the size unread
    return set(vals) if len(vals) >= ALONG_AGREE else set()


def _pick(band, along, weak):
    """v2: one size field. The strong band tokens and the agreeing along variants both count; when both read a value
    and they differ, the size is not read (both returned: the one-value rule fails). Weak band tokens only when
    neither read anything."""
    if band and along and band != along:
        return band | along
    return band or along or weak


def _sizes(Db, Da, Dw, Lb, La, Lw):
    """v2: diameter and length from the strong band (b), agreeing along (a) and weak band (w) value sets (_pick). "3.0"
    read without its dot is "30": a length set that is exactly {10 x the diameter read} is dropped (close set, Sapphire
    3 x 15: an inverted band read "30"; K18: along tiles). A set with two values stays two (= not read): webcam box20,
    K09, along {20, 9} must not become {9}. A diameter that is not a multiple of 0.25 mm is a misread and is dropped
    (every catalogue diameter is one: 2.0 ... 5.5; the 180-degree pass read Chroma's stacked "3.5" / "36" as 3.53)."""
    D = _pick(*({v for v in x if abs(v * 4 - round(v * 4)) < 1e-6} for x in (Db, Da, Dw)))   # 14 Dec: see below
    if len(D) == 1:
        x = next(iter(D)) * 10
        if abs(x - round(x)) < 1e-6:
            Lb, La, Lw = (set() if v == {round(x)} else v for v in (Lb, La, Lw))
    return D, _pick(Lb, La, Lw)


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


def along_inputs(box, extra=True):
    """-> one list of tiles per along variant (scale x as is / inverted). extra=False: without the 14 Dec 2.0x scale."""
    if box is None or box.size == 0:
        return []
    out = []
    for up in (ALONG_UPS_V2 if V2 and extra else ALONG_UPS):
        f = min(up, 400.0 / min(box.shape[:2]))
        spine = cv2.resize(box, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        out += [_tiles(spine, ALONG_RATIO), _tiles(255 - spine, ALONG_RATIO)]
    return out


def all_inputs(box, extra=True):
    return band_inputs(box) + [t for v in along_inputs(box, extra) for t in v]


def _collect(bands, shapes, alongs, parse, cfg, mc):
    """The products and sizes read over the bands and along variants (see evidence) -> (prods, D, L)."""
    ids = [parse(t) for t in bands]
    prods = {i.product for i in ids if i.product_ok and i.product}
    if V2:      # sizes of the bands only from wide ACROSS tokens away from the band's ends (_across)
        ids = [parse(_across(t, sh)) for t, sh in zip(bands, shapes)]
        idw = [parse(_across(t, sh, weak=True)) for t, sh in zip(bands, shapes)]
    for toks in alongs:
        p, ok, _ = _find_product(toks, cfg["catalog"], mc)
        if ok and p:
            prods.add(p)
    D = {i.diameter for i in ids if i.diameter_ok and i.diameter is not None}
    L = {i.length for i in ids if i.length_ok and i.length is not None}
    if V2:      # strong band tokens, else 2+ agreeing along variants, else weak band tokens (_across weak=True)
        ida = [parse(t) for t in alongs]
        Da = _agreed([i.diameter for i in ida if i.diameter_ok and i.diameter is not None])
        La = _agreed([i.length for i in ida if i.length_ok and i.length is not None])
        Dw = {i.diameter for i in idw if i.diameter_ok and i.diameter is not None}
        Lw = {i.length for i in idw if i.length_ok and i.length is not None}
        D, L = _sizes(D, Da, Dw, L, La, Lw)
    return prods, D, L


def evidence(box, reader, cfg, extra=True):
    """Request-independent evidence of the rescue read -> (Evidence, number of OCR calls).
    14 Dec, v2: a second pass on the box turned 180 degrees when the first pass left something unread - its bands when a
    size is unread (Chroma 3.5 x 36 on the Task 2 Drive photo: the large size printed across, upside down), its along
    tiles when neither a product name nor a REF was read (Ultimaster K13: REF small and upside down). Same rules over the
    union of both passes (more reads can only add conflicts, which leave a size unread).
    extra=False (14 Dec, owner: keep the speed): no 2.0x scale and no second pass - the reader asks for them only for a
    box whose skim matches the request (aipc_tasks late_round); the rest is read as before the 14 Dec evening fixes."""
    mc = cfg["ocr"]["min_confidence"]
    parse = lambda toks: parse_identity(toks, cfg["catalog"], mc, tuple(cfg["matching"]["diameter_range_mm"]),
                                        tuple(cfg["matching"]["length_range_mm"]))
    b_in = band_inputs(box)
    bands = [_split_glued(reader.read_once(b).tokens) for b in b_in]
    a_in = along_inputs(box, extra)
    alongs = [_split_glued([t for tile in v for t in reader.read_once(tile).tokens]) for v in a_in]
    shapes = [b.shape for b in b_in]
    prods, D, L = _collect(bands, shapes, alongs, parse, cfg, mc)
    n = len(b_in) + sum(len(v) for v in a_in)
    if V2 and V3 and extra and box is not None and box.size:
        first = " ".join(t.text for b in bands + alongs for t in b)
        need_size, need_name = len(D) != 1 or len(L) != 1, not prods and not parse_refs(first)
        if need_size or need_name:
            flip = cv2.rotate(box, cv2.ROTATE_180)
            b2 = band_inputs(flip) if need_size else []
            a2 = along_inputs(flip, extra) if need_name else []
            if PREFETCH is not None:
                PREFETCH(b2 + [t for v in a2 for t in v])
            bands += [_split_glued(reader.read_once(b).tokens) for b in b2]
            shapes += [b.shape for b in b2]
            alongs += [_split_glued([t for tile in v for t in reader.read_once(tile).tokens]) for v in a2]
            prods, D, L = _collect(bands, shapes, alongs, parse, cfg, mc)
            n += len(b2) + sum(len(v) for v in a2)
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
    return ev, n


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
    out += [d.isoformat() for d in (ev.dates or ())]       # 14 Dec: the dated Sled Bag first (aipc_tasks.date_hit)
    return " ".join(w for w in out if w)
