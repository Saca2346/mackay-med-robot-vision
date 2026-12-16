"""
Scan ONE box close up - front, back or spine (key b in scripts/test_webcam_box.py).

Reads EVERY code in the image (Terumo 1D GS1-128 barcodes, Boston Scientific DataMatrix / QR, non-GS1 QR such as web
addresses) and ALL the text (full-resolution tiled OCR, upright and turned 90 degrees), then builds a data card:
  code      : type, GTIN (+ catalogue entry), expiry, LOT, serial number, or the raw text
  REF       : the maker's catalogue code -> product + size (iVascular, Terumo)
  text      : product name, diameter, length read
  decision  : compared with the request (decide_multi: MATCH only with >= 2 independent sources and no
              contradicting source) + the list of agreeing / contradicting sources
Conflicting sources (e.g. REF 2.5 x 24 but text 2.5 x 29) are always shown, never hidden.
"""
from __future__ import annotations

import datetime as dt

import cv2
import numpy as np

from src.box_barcode import _variants, parse_gs1
from src.box_ref import parse_refs
from src.box_verifier import Evidence, decide_multi, describe_request, parse_identity


def read_all_codes(img: np.ndarray) -> list[dict]:
    """Every code that can be decoded (also non-GS1 ones). -> [{format, text, gs1 (Gs1Code|None)}]."""
    try:
        import zxingcpp
    except ImportError:
        return []
    seen: dict = {}

    def add(results):
        for r in results:
            key = (str(r.format), r.text)
            if key not in seen:
                seen[key] = {"format": str(r.format).split(".")[-1], "text": r.text,
                             "gs1": parse_gs1(r.text, str(r.format).split(".")[-1])}

    add(zxingcpp.read_barcodes(img))
    for v, _ in _variants(img, 4000):                  # dipertajam, diperbesar 2x
        add(zxingcpp.read_barcodes(v))
        add(zxingcpp.read_barcodes(v, binarizer=zxingcpp.Binarizer.GlobalHistogram))
    # 12 MP phone photo: a large barcode often reads only after the image is downscaled (measured: Sapphire 3,
    # the Code 128 barcode read at scale 0.5 - 0.25 and not at full resolution)
    for sc in (0.5, 0.35, 0.25):
        if max(img.shape[:2]) * sc < 800:
            break
        small = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        add(zxingcpp.read_barcodes(small))
        for v, _ in _variants(small, 4000):           # measured: Sapphire 3 read only at scale 0.35, 2x sharpened
            add(zxingcpp.read_barcodes(v))
            add(zxingcpp.read_barcodes(v, binarizer=zxingcpp.Binarizer.GlobalHistogram))
    return list(seen.values())


def _starts(n: int, tile: int, step: int) -> list[int]:
    if n <= tile:
        return [0]
    out = list(range(0, n - tile, step))
    return out + [n - tile]                              # the last tile touches the edge: the whole image is covered


def _grid(img: np.ndarray, tile: int = 1280, overlap: float = 0.2):
    h, w = img.shape[:2]
    step = int(tile * (1 - overlap))
    for y in _starts(h, tile, step):
        for x in _starts(w, tile, step):
            yield img[y:y + tile, x:x + tile]


def read_all_text(img: np.ndarray, reader, cfg: dict):
    """OCR upright and turned 90 degrees. -> (all tokens, identity).
    The product name and the SIZE NUMBERS come only from the WHOLE image (original size and half): a tile can cut a
    large number ('2.5' becomes '5' - measured on an Accuforce close-up photo). When the whole-image pass gives
    DIFFERENT numbers, those numbers are marked doubtful (not used). Full-resolution tiles only for small text: REF,
    LOT, GTIN text."""
    rng = (tuple(cfg["matching"]["diameter_range_mm"]), tuple(cfg["matching"]["length_range_mm"]))
    tokens, idents = [], []
    for rot in (None, cv2.ROTATE_90_CLOCKWISE):
        im = img if rot is None else cv2.rotate(img, rot)
        wholes = [im] + ([cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)]
                         if min(im.shape[:2]) > 600 else [])
        for w in wholes:
            toks = reader.read_once(w).tokens
            tokens += toks
            if toks:
                idents.append(parse_identity(toks, cfg["catalog"], cfg["ocr"]["min_confidence"], *rng))
        for t in _grid(im):
            if t.shape[:2] != im.shape[:2]:
                tokens += reader.read_once(t).tokens
    ident = parse_identity([], cfg["catalog"], cfg["ocr"]["min_confidence"], *rng)
    for field in ("product", "diameter", "length"):
        vals = {getattr(i, field) for i in idents if getattr(i, f"{field}_ok")}
        if len(vals) == 1:
            setattr(ident, field, vals.pop())
            setattr(ident, f"{field}_ok", True)
        elif len(vals) > 1:
            ident.notes.append(f"{field} berbeda antar bacaan: {sorted(map(str, vals))}")
    ident.text = " ".join(t.text for t in tokens)[:200]
    return tokens, ident


def scan_box(img: np.ndarray, reader, cfg: dict, req=None, catalog=None, today: dt.date | None = None) -> dict:
    today = today or dt.date.today()
    codes = read_all_codes(img)
    tokens, ident = read_all_text(img, reader, cfg)
    text = " ".join(t.text for t in tokens)
    refs = parse_refs(text)
    gs1 = []
    for c in codes:
        if c["gs1"] is not None and all(g.gtin != c["gs1"].gtin for g in gs1):
            gs1.append(c["gs1"])
    card = {"waktu": dt.datetime.now().isoformat(timespec="seconds"), "kode": [], "ref": [], "teks": {},
            "permintaan": describe_request(req) if req is not None else "", "keputusan": "", "alasan": ""}
    for c in codes:
        g = c["gs1"]
        row = {"jenis": c["format"], "isi": c["text"][:120]}
        if g is not None:
            e = catalog.get(g.gtin) if catalog is not None else None
            row.update(gtin=g.gtin, kedaluwarsa=g.expiry.isoformat() if g.expiry else "", lot=g.lot or "",
                       seri=g.serial or "", sudah_kedaluwarsa=bool(g.expiry and g.expiry < today),
                       katalog=(str(e) + (" (terverifikasi)" if e.verified else " (DRAF, belum diverifikasi)"))
                       if e else "belum ada di katalog - daftarkan dengan scripts/enroll_gtin.py")
        card["kode"].append(row)
    card["ref"] = [f"{r.text} = {r.product} {r.diameter:g} x {r.length:g}" for r in refs]
    card["catatan"] = ident.notes
    card["teks"] = {"produk": ident.product if ident.product_ok else "",
                    "diameter": ident.diameter if ident.diameter_ok else None,
                    "panjang": ident.length if ident.length_ok else None, "cuplikan": text[:200]}
    if req is not None:
        v = cfg.get("verify", {})
        ev = Evidence(text=ident if tokens else None, refs=refs, codes=gs1)
        d, reason, _ = decide_multi(ev, req, catalog=catalog, today=today, min_score=v.get("min_score", 2),
                                    trust_unverified=v.get("trust_unverified_catalog", False))
        card["keputusan"], card["alasan"] = d, reason
    return card


def card_lines(card: dict) -> list[str]:
    out = [f"PINDAI {card['waktu']}" + (f" | permintaan: {card['permintaan']}" if card["permintaan"] else "")]
    if not card["kode"]:
        out.append("kode: tidak ada barcode / QR yang terbaca (dekatkan, luruskan, cahaya cukup)")
    for k in card["kode"]:
        if "gtin" in k:
            out.append(f"{k['jenis']}: GTIN {k['gtin']} | exp {k['kedaluwarsa'] or '-'}"
                       + (" (KEDALUWARSA)" if k["sudah_kedaluwarsa"] else "")
                       + f" | LOT {k['lot'] or '-'}" + (f" | SN {k['seri']}" if k["seri"] else ""))
            out.append(f"   katalog: {k['katalog']}")
        else:
            out.append(f"{k['jenis']}: {k['isi']}")
    out += [f"REF {r}" for r in card["ref"]] or ["REF: tidak terbaca"]
    t = card["teks"]
    out.append(f"teks: produk {t['produk'] or '?'} | diameter {t['diameter'] if t['diameter'] is not None else '?'}"
               f" | panjang {t['panjang'] if t['panjang'] is not None else '?'}")
    out += [f"   catatan: {n}" for n in card.get("catatan", []) if "berbeda" in n]
    if card["keputusan"]:
        out.append(f"KEPUTUSAN: {card['keputusan']} - {card['alasan']}")
    return out
