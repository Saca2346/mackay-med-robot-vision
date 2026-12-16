"""
Collect the identity evidence of ONE box (used by the webcam, photo evaluation and enrolment):
  1. GS1 barcode in the crop of the box spine (src/box_barcode.py)
  2. OCR of the size_label crop -> product name + diameter + length, REF code, GTIN text
  3. when the evidence is not enough yet and the box is large enough in the image: OCR of the whole spine (cut into
     pieces lengthwise) for the REF code and GTIN text outside the size_label (e.g. the Terumo REF near the barcode)
Crops are cut on the main thread (the next frame overwrites the image); the reading can run on a background
thread (OcrWorker in scripts/test_webcam_box.py).
"""
from __future__ import annotations

import re
import time

import cv2
import numpy as np

from src.box_barcode import decode_gs1, find_gtins_in_text
from src.box_expiry import find_dates
from src.box_geometry import to_poly, warp_upright
from src.box_ref import parse_ref_hints, parse_refs
from src.box_verifier import (CANDIDATE, CONFIRM, Evidence, Identity, _find_product, decide_multi, parse_identity,
                              support)

OCR_MAX_SIDE = 160     # the short side of a crop for OCR is at most this (12 MP photo -> much faster)
# Whole-spine OCR of a narrow spine: enlarged first (FULL_BOX_UPSCALE, short side at most OCR_MAX_SIDE). The REF line
# is the smallest print on the box. Chosen 15-10 on the 32 NON-target boxes of the two task photos (the targets are
# the test): correct REF 9/32 at 1x; 13/32 at 1.5x, 2x, 2.5x, 3x; wrong REF 0, 1, 2 and 0 for 1.5x / 2x / 2.5x / 3x.
FULL_BOX_UPSCALE_BELOW = 140
FULL_BOX_UPSCALE = 1.5


def box_width_px(poly) -> float:
    """Short side of the box in the image (pixels) = the width of the package spine."""
    (_, _), (w, h), _ = cv2.minAreaRect(to_poly(poly))
    return float(min(w, h))


def _cap(img: np.ndarray, short: int = OCR_MAX_SIDE) -> np.ndarray:
    s = short / min(img.shape[:2])
    return img if s >= 1 else cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def prepare_crops(frame: np.ndarray, group, cfg: dict):
    """-> (size_label crop, spine crop, too_far). The spine crop is made horizontal lengthwise.
    The barcode is decoded from the full-resolution spine crop (thin bars), the OCR from a downscaled version."""
    v = cfg.get("verify", {})
    if box_width_px(group.box.poly) < v.get("min_box_width_px", 24):
        return [], None, True
    sl = [_cap(warp_upright(frame, lab.poly, min_side=cfg["ocr"]["min_crop_height"])) for lab in group.labels]
    box = warp_upright(frame, group.box.poly, min_side=16, pad=0.02)
    if box.shape[0] > box.shape[1]:
        box = cv2.rotate(box, cv2.ROTATE_90_CLOCKWISE)
    return sl, box, False


def _tiles(img: np.ndarray, ratio: float = 5.0, overlap: float = 0.25):
    """Cut a very long spine crop into several pieces (OCR shrinks long images)."""
    h, w = img.shape[:2]
    L = int(ratio * h)
    if w <= L:
        return [img]
    step = max(1, int(L * (1 - overlap)))
    return [img[:, x:x + L] for x in list(range(0, w - L, step)) + [w - L]]


def _merge_codes(ev: Evidence, found) -> None:
    have = {c.gtin for c in ev.codes}
    ev.codes += [c for c in found if c.gtin not in have]


_ALONG, _ACROSS = "along", "across"


def _rot(crop, which):
    """Reading direction: 'along' = text running along the spine made horizontal, 'across' = the other way."""
    tall = crop.shape[0] > crop.shape[1]
    if which == _ALONG:
        return cv2.ROTATE_90_COUNTERCLOCKWISE if tall else None
    return None if tall else cv2.ROTATE_90_COUNTERCLOCKWISE


# the same directions plus 180 degrees (box placed upside down on the shelf)
_FLIP = {None: cv2.ROTATE_180, cv2.ROTATE_180: None,
         cv2.ROTATE_90_COUNTERCLOCKWISE: cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_CLOCKWISE: cv2.ROTATE_90_COUNTERCLOCKWISE}


def _num_score(tokens) -> float:
    """How whole the numbers read in one direction are: '2.75', '33', '20' (>= 2 characters) + an 'mm' token.
    The wrong direction splits numbers into '2', '75', '3', so its score is low."""
    return sum(t.conf * len(t.text) for t in tokens if re.fullmatch(r"\d+(?:[.,]\d+)?", t.text) and len(t.text) >= 2) \
        + sum(0.5 for t in tokens if t.text.lower().startswith("mm"))


def _complete(i) -> bool:
    return i.product_ok and i.diameter_ok and i.length_ok


def _combine(a, b, ta, tb, min_conf: float = 0.0):
    """Product from the direction that recognises a product, numbers from the direction whose numbers are most whole
    (never mixed). CROSS-DIRECTION diameter hint: iVascular's whole-number diameter ("4") and its length ("19") are
    sometimes read by RapidOCR in DIFFERENT directions of the same crop (replay 1 Oct, carton: "4" always along the
    spine, "19" only across) -> the ordinary one-direction hint (parse_identity) never fires because the two are never
    next to each other in one read, and the evidence score stays stuck at the REF alone. Here a lone, confident digit
    [2-6] (conf >= min_conf) in EITHER direction is paired with a length ALREADY read confidently (length_ok) in any
    direction, ONLY when such a digit is the only candidate in both directions (two different digits, e.g. "4" and
    "6" together, = ambiguous, not used, as with the one-direction hint). It only AGREES, never contradicts (as the
    ordinary Identity.diameter_hint)."""
    out = Identity(text=(a.text + " | " + b.text).strip(" |"), notes=a.notes + b.notes)
    if a.product_ok and b.product_ok and a.product != b.product:
        out.notes.append(f"dua produk terbaca: {a.product}, {b.product}")
    elif a.product_ok or b.product_ok:
        src = a if a.product_ok else b
        out.product, out.product_ok = src.product, True
    else:
        out.product = a.product or b.product
    num = a if _num_score(ta) >= _num_score(tb) else b
    out.diameter, out.diameter_ok, out.length, out.length_ok = num.diameter, num.diameter_ok, num.length, num.length_ok
    out.diameter_hint = num.diameter_hint
    if out.diameter is None and out.diameter_hint is None and out.length_ok:
        lone = {t.text.strip() for t in ta + tb if re.fullmatch(r"[2-6]", t.text.strip()) and t.conf >= min_conf}
        if len(lone) == 1:
            out.diameter_hint = float(lone.pop())
            out.notes.append(f"diameter {out.diameter_hint:g} lintas arah: hanya pendukung")
    return out


UPSIDE_RATIO = 1.2     # the upside-down direction reads text this many times more clearly -> the box is upside down


def _quality(tokens) -> float:
    """How clearly text reads in one direction (number of characters x confidence). The wrong direction reads an
    upside-down box as short, low-confidence fragments ("nglie", "62", "55")."""
    return sum(t.conf * len(t.text) for t in tokens)


def _worth_flip(ident, tokens, req) -> bool:
    """Try the upside-down direction? Without a request (shelf scan, no time pressure): always. With a request: only
    boxes whose product name or REF code already matches the requested product - tripod replay: trying every
    partly read box made the OCR go from 362 to 834 ms per box."""
    if req is None:
        return True
    if ident.product_ok and ident.product == req.product:
        return True
    refs = parse_refs(" ".join(t.text for t in tokens))
    if any(r.product == req.product for r in refs):
        return True
    # numbers only, no product / REF (+-5 % of reads): may be the requested box's numbers upside down ("2,5" -> "25"
    # taken as length 25 mm = a contradiction; tripod replay: plus one REF misread -> PICK CANCELLED)
    return not ident.product_ok and not refs and (ident.diameter_ok or ident.length_ok)


def bright_label_crops(crops, min_bright: float = 0.15, bright_level: int = 170):
    """Terumo boxes: the detector also returns the dark TERUMO logo block as a second size_label and every orientation of
    it is read for nothing (webcam 23-10: logo 180 x 55 px, 5-7% bright pixels; the real label 380 x 58 px, 35-40%).
    Drop crops that are mostly dark ONLY when another crop is clearly bright; never drop all of them (a dark exposure
    such as the D455's keeps every crop). Pixel selection only: nothing is read from, or filled by, the request."""
    if len(crops) < 2:
        return crops
    share = [float((cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) > bright_level).mean()) if c is not None and c.size else 0.0
             for c in crops]
    if max(share) < min_bright:
        return crops
    return [c for c, s in zip(crops, share) if s >= min_bright]


def gather(sl_crops, box_crop, reader, cfg: dict, req=None, *, visual=False) -> tuple[Evidence, int]:
    """Barcode in the spine crop + OCR of the size_label crop -> (Evidence, number of OCR reads).
    The text is read first along the spine (product name & size of most brands); when not complete, also across
    (Ultimaster Nagomi prints its numbers across). With `req`: ANOTHER product name already read confidently along
    the spine -> the across direction is skipped (that box is certainly not the target; saves ~0.1 s CPU per box)."""
    if (req is not None and req.product in TERUMO_LABEL_BAND
            and cfg.get("verify", {}).get("skip_dark_label_crops", False)):
        sl_crops = bright_label_crops(sl_crops)
    codes = (decode_gs1(box_crop, hard=True) if box_crop is not None and not visual
             and cfg.get("verify", {}).get("decode_barcodes", True) else [])
    min_conf = cfg["ocr"]["min_confidence"]
    parse = lambda toks: parse_identity(toks, cfg["catalog"], min_conf,
                                        tuple(cfg["matching"]["diameter_range_mm"]),
                                        tuple(cfg["matching"]["length_range_mm"]))
    ta = [t for c in sl_crops for t in reader.read_orient(c, _rot(c, _ALONG)).tokens]
    ident, tokens, n = parse(ta), list(ta), len(sl_crops)
    # Visual tracking can use a complete REF already in this label. Extra
    # orientations to obtain another source belong to the verified workflow.
    resolved = lambda: _complete(ident) or (visual and bool(parse_refs(" ".join(t.text for t in tokens))))
    other = req is not None and ident.product_ok and ident.product and ident.product != req.product
    tb = []
    if sl_crops and not resolved() and not other:
        tb = [t for c in sl_crops for t in reader.read_orient(c, _rot(c, _ACROSS)).tokens]
        n += len(sl_crops)
        if tb:
            ident = _combine(ident, parse(tb), ta, tb, min_conf) if ta else parse(tb)
            tokens += tb
    if sl_crops and tokens and not resolved() and not other and _worth_flip(ident, tokens, req):
        # a box placed UPSIDE DOWN (180 degrees): RapidOCR's direction classifier flips long lines (REF, date)
        # but not short numbers. Tripod test 30 Sep: "2,5" and "29" read "25 29" / "62 55"; rotated 180 degrees
        # they read "angiolite 2.5 29" (0.99-1.00). Only when the normal direction already read something but not
        # everything: a crop that read nothing at all is not tried again (saves OCR time).
        for which, normal in ((_ALONG, ta), (_ACROSS, tb)):
            tf = [t for c in sl_crops for t in reader.read_orient(c, _FLIP[_rot(c, which)]).tokens]
            n += len(sl_crops)
            if not tf:
                continue
            pf = parse(tf)
            # the upside-down direction reads the text much more clearly = the box really is upside down: the numbers
            # of the normal direction are upside-down numbers ("2,5" -> "25" taken as length 25 mm, contradicting 29)
            upside = which == _ALONG and _quality(tf) > UPSIDE_RATIO * _quality(normal)
            if _complete(pf) or upside:
                ident = _combine(pf, ident, tf, [], min_conf)  # numbers from the upside-down direction; product checked both ways
            elif pf.product_ok and not ident.product_ok:
                ident = _combine(ident, pf, tokens, tf, min_conf)
            else:
                continue
            tokens += tf
            if resolved():
                break
    text = " ".join(t.text for t in tokens)
    ev = Evidence(text=ident if tokens else None, refs=parse_refs(text), codes=list(codes),
                  ref_hints=parse_ref_hints(text))
    _merge_codes(ev, find_gtins_in_text(text))
    if visual:
        ev.dates = tuple(find_dates(text))
    return ev, n


TERUMO_LABEL_BAND = ("accuforce", "ryurei", "ultimaster nagomi")   # white label between two dark brand blocks


def label_band(strip: np.ndarray, pad: float = 0.05, min_fraction: float = 0.25):
    """The white label of a horizontal Terumo spine strip: the longest bright run of the column brightness (Otsu) between
    the two dark brand blocks, padded. Selects pixels only; every value still comes from OCR. None when no clear label.
    23-10, webcam, 69 real Accuforce crops: the correct REF is read in 53 of 69 with this band at 1.5x, 44 of 69 with the
    whole spine at 1.5x (0 wrong REF in both)."""
    if strip is None or strip.ndim != 3 or strip.shape[1] < 2 * strip.shape[0]:
        return None
    column = cv2.GaussianBlur(cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.float32).mean(axis=0).reshape(1, -1),
                              (0, 0), sigmaX=6).ravel()
    if float(np.ptp(column)) < 40:                  # no dark brand blocks next to a bright label
        return None
    threshold, _ = cv2.threshold(column.astype(np.uint8).reshape(1, -1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    best, start = (0, 0), None
    for i, bright in enumerate(list(column > threshold) + [False]):
        if bright and start is None:
            start = i
        elif not bright and start is not None:
            best = (start, i) if i - start > best[1] - best[0] else best
            start = None
    if best[1] - best[0] < min_fraction * strip.shape[1]:
        return None
    margin = int(pad * strip.shape[1])
    return strip[:, max(0, best[0] - margin):min(strip.shape[1], best[1] + margin)]


def _spine_tokens(img, reader, cfg):
    """OCR tokens of a spine strip: enlarged while narrow, cut into overlapping tiles when long. -> (tokens, reads)."""
    short = min(img.shape[:2])
    if short < FULL_BOX_UPSCALE_BELOW:
        up = (cfg or {}).get("verify", {}).get("full_box_upscale", FULL_BOX_UPSCALE)   # 1.0 = behaviour before 15-10
        f = min(up, OCR_MAX_SIDE / short)
        spine = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    else:
        spine = _cap(img)
    tokens, n = [], 0
    for tile in _tiles(spine):
        tokens += reader.read_once(tile).tokens
        n += 1
    return tokens, n


def gather_full_box(ev: Evidence, box_crop, reader, cfg: dict | None = None, product: str | None = None) -> tuple[int, str]:
    """Add the REF code / GTIN text from OCR of the whole spine, and the product name when the size_label crop does
    not hold it (the Accuforce / angiolite name is often outside the size_label). A name on the spine DIFFERENT from
    the name on the size_label makes the text product ambiguous (not used). -> (number of OCR crops, text).

    verify.full_box_label_band (default off) with a Terumo `product`: the white label band is read first; when that read
    gives no product name and the size label gave none either, the whole spine is read as before."""
    band = None
    if (cfg is not None and product in TERUMO_LABEL_BAND and cfg.get("verify", {}).get("full_box_label_band", False)
            and min(box_crop.shape[:2]) < FULL_BOX_UPSCALE_BELOW):
        band = label_band(box_crop)
    more, n = _spine_tokens(band if band is not None else box_crop, reader, cfg)
    if band is not None:
        prod, ok, _ = _find_product(more, cfg["catalog"], cfg["ocr"]["min_confidence"])
        if not ok and not (ev.text is not None and ev.text.product_ok):
            full, extra_reads = _spine_tokens(box_crop, reader, cfg)      # the name sits on a dark block outside the band
            more, n = more + full, n + extra_reads
    extra = " ".join(t.text for t in more)
    ev.spine = extra
    ev.dates = tuple(find_dates(extra))
    known ={(h.product, h.diameter, h.length) for h in ev.refs}
    ev.refs += [h for h in parse_refs(extra) if (h.product, h.diameter, h.length) not in known]
    ev.ref_hints += parse_ref_hints(extra)
    _merge_codes(ev, find_gtins_in_text(extra))
    if cfg is not None and more:
        prod, ok, _ = _find_product(more, cfg["catalog"], cfg["ocr"]["min_confidence"])
        if prod and ok:
            if ev.text is None:
                ev.text = Identity(product=prod, product_ok=True, text=extra, notes=["produk dari punggung"])
            elif not ev.text.product_ok:
                ev.text.product, ev.text.product_ok = prod, True
                ev.text.notes.append("produk dari punggung")
            elif ev.text.product != prod:
                ev.text.notes.append(f"dua produk terbaca: {ev.text.product}, {prod}")
                ev.text.product, ev.text.product_ok = None, False
    return n, extra


def read_any(sl_crops, box_crop, too_far, reader, cfg: dict) -> Evidence:
    """Read ALL the evidence of one box without a request (shelf inventory scan, src/box_inventory.py): barcode,
    size_label text in both directions, and the whole spine when the REF / size text is not complete yet. Slower than
    read_evidence, but the shelf scan is done before the operation (no time pressure)."""
    if too_far:
        return Evidence(too_far=True)
    ev, _ = gather(sl_crops, box_crop, reader, cfg)
    t = ev.text
    complete = t is not None and t.product_ok and t.diameter_ok and t.length_ok
    near = box_crop is not None and min(box_crop.shape[:2]) >= cfg.get("verify", {}).get("full_box_min_width_px", 40)
    if near and (not complete or not ev.refs) and not ev.codes:
        gather_full_box(ev, box_crop, reader, cfg)
    return ev


def redecide(ev, req, cfg: dict, catalog=None):
    """Evidence ALREADY read, decided for another request: -> (decision, reason, key, support). A read made for an
    old request can be incomplete for the new one (the across direction is skipped for other products), so at worst
    the result is not MATCH yet and the box is read again - never a MATCH its evidence does not support."""
    v = cfg.get("verify", {})
    trust = v.get("trust_unverified_catalog", False)
    d, r, k = decide_multi(ev, req, catalog=catalog, min_score=v.get("min_score", 2), trust_unverified=trust)
    return d, r, k, support(ev, req, catalog, trust_unverified=trust)


def read_evidence(sl_crops, box_crop, too_far, reader, cfg: dict, req, catalog=None):
    """-> (Evidence, decision, reason, key, ms, number_of_OCR_crops)."""
    v = cfg.get("verify", {})
    t0 = time.perf_counter()
    kw = dict(catalog=catalog, min_score=v.get("min_score", 2), trust_unverified=v.get("trust_unverified_catalog", False))
    if too_far:
        ev = Evidence(too_far=True)
        d, r, k = decide_multi(ev, req, **kw)
        ev.support = support(ev, req, catalog, trust_unverified=kw["trust_unverified"])
        return ev, d, r, k, 0.0, 0
    ev, n = gather(sl_crops, box_crop, reader, cfg, req)
    d, r, k = decide_multi(ev, req, **kw)
    near = box_crop is not None and min(box_crop.shape[:2]) >= v.get("full_box_min_width_px", 40)
    if d in (CANDIDATE, CONFIRM) and v.get("ocr_full_box", True) and near:
        n += gather_full_box(ev, box_crop, reader, cfg, product=req.product)[0]
        d, r, k = decide_multi(ev, req, **kw)
    ev.support = support(ev, req, catalog, trust_unverified=kw["trust_unverified"])   # for the combined evidence
    return ev, d, r, k, (time.perf_counter() - t0) * 1000.0, n
