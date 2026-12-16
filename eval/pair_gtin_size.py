"""Pair each GS1 barcode on the Drive product photos with the size printed on the SAME box (16 Dec 2026).

For a desktop with the kit set up (kit\\1_SETUP.bat); usually started by eval\\PAIR_GTIN_SIZE.bat (RUN_DESKTOP.md).
By hand, with the kit's Python, from the repository folder:
    kit\\venv\\Scripts\\python.exe eval\\pair_gtin_size.py --photos DIR [DIR ...] --out OUTDIR
--repo defaults to the repository this file is in.

Steps per photo:
  1. every barcode decoded with zxing-cpp (full photo + overlapping tiles at 1x and 2x); GS1 (01) GTIN, (17) expiry, (10) lot;
  2. every box detected with the kit's detector (model B, 2 views), as the reader does;
  3. the box whose outline holds the barcode centre (else the nearest box within half a box width: "near");
  4. that box read with the reader's own full read (all outlines): printed diameter + length (only when every outline that
     read one agrees), product name if it is a catalogue product, REF codes, the raw spine text.
A GTIN that fails the GS1 check digit is a misread: it is not paired or drafted, only listed in rejected.csv.
Out (OUTDIR): pairs.csv (one row per barcode), gtin_draft.csv (catalogue format, one row per GTIN, verified=0),
crops\\*.jpg (the box with its barcode marked, for the owner's review), check_catalog.csv: for GTINs ALREADY in
data\\gtin_catalog.csv with verified=1, the read size vs the catalogue size = how often this pairing is right (method
check). Rows with verified=0 are drafts (some made by this script): they never count for the method check; their GTINs
are drafted again, marked as already in the catalogue as a draft.
Nothing here makes a row verified: the owner reviews every draft row (photo crop + printed size) before it is used.
Photos are hospital data: OUTDIR stays private (team Drive / this desktop), never in Git."""
import argparse
import csv
import os
import re
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
import zxingcpp  # in the kit's requirements

T = OUT = CATALOG = DRAFTS = read_target_evidence = None   # set in main()
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PREFIX = [("0764013", "Biotronik"), ("08714729", "Boston Scientific"), ("00763000", "Medtronic"),
          ("08888893", "Biosensors"), ("04987350", "Terumo"), ("04046963", "B. Braun")]
GS = "\x1d"


def gtin_ok(gtin):
    """GS1 mod-10 check digit of a 14-digit GTIN. zxing-cpp does not check the (01) element, so a misread bar or module
    can give a wrong GTIN that still parses (16 Dec desktop run: 05413206912411 on the Nagomi 3 x 24 box, 00763000722858)."""
    if not re.fullmatch(r"\d{14}", gtin or ""):
        return False
    d = [int(c) for c in gtin]
    s = sum(x * (3 if i % 2 == 0 else 1) for i, x in enumerate(reversed(d[:-1])))
    return (10 - s % 10) % 10 == d[-1]


def gs1(text):
    """GS1 element string -> {gtin, check_ok, d17 / d11, ai10 / ai21}; {} when there is no (01) GTIN."""
    t = re.sub(r"^\][A-Za-z]\d", "", text)
    m = re.match(r"^\(?01\)?(\d{14})", t)
    if not m:
        return {}
    out, rest = {"gtin": m.group(1), "check_ok": gtin_ok(m.group(1))}, t[m.end():]
    while rest:
        rest = rest.lstrip(GS)
        m17 = re.match(r"^\(?(17|11)\)?(\d{6})", rest)
        m10 = re.match(r"^\(?(10|21)\)?([^\x1d(]{1,20})", rest)
        if m17:
            out["d" + m17.group(1)], rest = m17.group(2), rest[m17.end():]
        elif m10:
            out["ai" + m10.group(1)], rest = m10.group(2), rest[m10.end():]
        else:
            break
    return out


def split_catalog(rows):
    """Catalogue rows -> ({gtin: row} owner-verified (verified=1), {gtin: row} drafts (verified=0)). Only the verified
    rows are ground truth for the method check: a draft may come from this script itself, so checking against it is
    circular (as box_verifier.py, which uses only verified rows for MATCH)."""
    ver, draft = {}, {}
    for r in rows:
        g = (r.get("gtin") or "").strip()
        if g:
            (ver if str(r.get("verified", "")).strip() in ("1", "true", "True", "ya") else draft)[g] = r
    return ver, draft


def split_checked(found):
    """[(text, cx, cy)] -> (GS1 codes whose GTIN passes the check digit, rejected ones); non-GS1 codes are dropped."""
    good, bad = [], []
    for t, cx, cy in found:
        g = gs1(t)
        if g:
            (good if g["check_ok"] else bad).append((g, cx, cy))
    return good, bad


def barcodes(img):
    """(accepted GS1 codes, codes rejected by the GTIN check digit), each [(gs1 dict, cx, cy)]."""
    H, W = img.shape[:2]
    views = [(0, 0, W, H)]
    for n in (2, 3):
        tw, th = W // n, H // n
        for i in range(n):
            for j in range(n):
                x0, y0 = max(0, i * tw - tw // 4), max(0, j * th - th // 4)
                views.append((x0, y0, min(W, x0 + tw + tw // 2), min(H, y0 + th + th // 2)))
    found = []
    for x0, y0, x1, y1 in views:
        crop = img[y0:y1, x0:x1]
        for s in (1, 2):
            c = crop if s == 1 else cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            for r in zxingcpp.read_barcodes(c):
                p = r.position
                cx = x0 + (p.top_left.x + p.bottom_right.x) / 2 / s
                cy = y0 + (p.top_left.y + p.bottom_right.y) / 2 / s
                if not any(r.text == k[0] and abs(cx - k[1]) < 60 and abs(cy - k[2]) < 60 for k in found):
                    found.append((r.text, cx, cy))
    return split_checked(found)


def box_of(groups, cx, cy):
    best, how = None, ""
    for i, g in enumerate(groups):
        if cv2.pointPolygonTest(g.box.poly.astype(np.float32), (float(cx), float(cy)), False) >= 0:
            return i, "inside"
    for i, g in enumerate(groups):
        poly = g.box.poly.astype(np.float32)
        d = -cv2.pointPolygonTest(poly, (float(cx), float(cy)), True)
        w = min(cv2.minAreaRect(poly)[1])
        if d <= 0.5 * w and (best is None or d < best[1]):
            best = (i, d)
    return (best[0], "near") if best else (None, "no box")


def read_box(frame, g):
    """The reader's own full read of one box on every outline (as aipc_tasks.discover_all): size only when agreed."""
    outl = T.variant_crops(frame, g) if len(T.VARIANTS) > 1 else [T.prepare_crops(frame, g, T.cfg)]
    req0 = T.parse_request("angiolite 3 x 20")   # any catalogue request: the size / REF / name reads do not depend on it
    evs = [read_target_evidence(*c, T.reader(), T.cfg, req0, T.catalog, attempt=3, identity_verified=True)[0] for c in outl]
    sizes, prods, refs = set(), set(), set()
    for ev in evs:
        t = ev.text
        if t is not None and t.diameter_ok and t.length_ok:
            sizes.add((t.diameter, t.length))
        if t is not None and t.product_ok:
            prods.add(t.product)
        for r in ev.refs:
            refs.add(r.text)
    spine = " | ".join(sorted({(ev.spine or "")[:200] for ev in evs if ev.spine}))[:400]
    return {"size": next(iter(sizes)) if len(sizes) == 1 else None, "size_disagree": len(sizes) > 1,
            "product": next(iter(prods)) if len(prods) == 1 else "", "refs": " ".join(sorted(refs)), "spine": spine}


def save_crop(frame, g, cx, cy, name):
    poly = g.box.poly if g is not None else np.array([[cx - 150, cy - 150], [cx + 150, cy + 150]])
    x0, y0 = np.maximum(poly.min(axis=0) - 40, 0).astype(int)
    x1, y1 = np.minimum(poly.max(axis=0) + 40, [frame.shape[1], frame.shape[0]]).astype(int)
    vis = frame.copy()
    if g is not None:
        cv2.polylines(vis, [np.rint(g.box.poly).astype(np.int32)], True, (0, 200, 0), 3, cv2.LINE_AA)
    cv2.circle(vis, (int(cx), int(cy)), 28, (0, 0, 255), 4)
    c = vis[y0:y1, x0:x1]
    s = 900 / max(c.shape[:2])
    if s < 1:
        c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(OUT, "crops", name), c, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    global T, OUT, CATALOG, DRAFTS, read_target_evidence
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--photos", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    PHOTOS = [os.path.abspath(p) for p in a.photos]
    OUT = os.path.abspath(a.out)
    os.makedirs(os.path.join(OUT, "crops"), exist_ok=True)

    sys.path.insert(0, os.path.join(a.repo, "kit"))
    from vision_api import Vision  # noqa: E402

    V = Vision(device=a.device, tag="gtin_pair")
    T = V.T
    from src.box_target_evidence import read_target_evidence  # noqa: E402,F811  (aipc_tasks put the repo on sys.path)

    CATALOG, DRAFTS = split_catalog(csv.DictReader(open(os.path.join(a.repo, "data", "gtin_catalog.csv"), encoding="utf-8")))
    rows, rejected = [], []
    t_all = time.perf_counter()
    for d in PHOTOS:
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            frame = cv2.imread(os.path.join(d, fn))
            if frame is None:
                continue
            t0 = time.perf_counter()
            codes, bad = barcodes(frame)
            for g1, cx, cy in bad:
                rejected.append({"photo": fn, "folder": os.path.basename(d), "gtin": g1["gtin"], "x": int(cx), "y": int(cy),
                                 "reason": "GTIN check digit wrong: misread barcode"})
            if not codes:
                print(f"{fn}: no GS1 barcode" + (f" ({len(bad)} rejected by the check digit)" if bad else ""), flush=True)
                continue
            T.WEBCAM_FRAME = False
            T._CACHE.clear()
            groups = T.boxes(frame)
            reads = {}
            for g1, cx, cy in codes:
                i, how = box_of(groups, cx, cy)
                if i is not None and i not in reads:
                    reads[i] = read_box(frame, groups[i])
                r = reads.get(i, {"size": None, "size_disagree": False, "product": "", "refs": "", "spine": ""})
                gt = g1["gtin"]
                crop = f"{gt}_{os.path.splitext(fn)[0][:40]}_{int(cx)}_{int(cy)}.jpg"
                save_crop(frame, groups[i] if i is not None else None, cx, cy, crop)
                cat = CATALOG.get(gt)
                rows.append({"photo": fn, "folder": os.path.basename(d), "gtin": gt, "expiry": g1.get("d17", ""),
                             "lot": g1.get("ai10", ""), "x": int(cx), "y": int(cy), "box": "" if i is None else i, "box_link": how,
                             "diameter_read": r["size"][0] if r["size"] else "", "length_read": r["size"][1] if r["size"] else "",
                             "size_disagree": int(r["size_disagree"]), "product_read": r["product"], "refs_read": r["refs"],
                             "spine_text": r["spine"], "in_catalog": int(cat is not None), "catalog_draft": int(gt in DRAFTS),
                             "catalog_size": f"{cat['diameter_mm']} x {cat['length_mm']}" if cat else "", "crop": crop})
            print(f"{fn}: {len(groups)} boxes, {len(codes)} barcodes" + (f", {len(bad)} rejected" if bad else "")
                  + f", {time.perf_counter() - t0:.1f} s", flush=True)

    cols = list(rows[0].keys()) if rows else ["photo"]
    with open(os.path.join(OUT, "pairs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT, "rejected.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["photo", "folder", "gtin", "x", "y", "reason"])
        w.writeheader()
        w.writerows(rejected)

    # method check on GTINs already in the catalogue with verified=1 (drafts never count: CATALOG holds verified rows only)
    chk = [r for r in rows if r["in_catalog"] and r["diameter_read"] != ""]
    right = [r for r in chk if abs(float(r["diameter_read"]) - float(CATALOG[r["gtin"]]["diameter_mm"] or 0)) < 1e-6
             and abs(float(r["length_read"]) - float(CATALOG[r["gtin"]]["length_mm"] or 0)) < 1e-6]
    with open(os.path.join(OUT, "check_catalog.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["gtin", "photo", "size_read", "catalog_size", "agrees", "crop"])
        for r in chk:
            w.writerow([r["gtin"], r["photo"], f"{r['diameter_read']} x {r['length_read']}", r["catalog_size"], int(r in right), r["crop"]])

    # one draft row per GTIN not in the catalogue with verified=1 (a catalogue draft is drafted again, marked):
    # size only when every read of that GTIN agrees
    by = defaultdict(list)
    n_in_drafts = n_draft_disagree = 0
    for r in rows:
        if not r["in_catalog"]:
            by[r["gtin"]].append(r)
    with open(os.path.join(OUT, "gtin_draft.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["gtin", "product", "diameter_mm", "length_mm", "brand", "ref", "verified", "verified_by", "verified_at", "note"])
        for gt, rs in sorted(by.items()):
            sz = {(r["diameter_read"], r["length_read"]) for r in rs if r["diameter_read"] != ""}
            prod = {r["product_read"] for r in rs if r["product_read"]}
            brand = next((b for p, b in PREFIX if gt.startswith(p)), "unknown")
            d, l = next(iter(sz)) if len(sz) == 1 else ("", "")
            status = ("size read on the same box" if len(sz) == 1 else "sizes disagree: " + "; ".join(f"{x} x {y}" for x, y in sorted(sz))
                      if sz else "size not read")
            if gt in DRAFTS:
                cd = DRAFTS[gt]
                same = (d != "" and cd["diameter_mm"] != "" and cd["length_mm"] != ""
                        and abs(float(d) - float(cd["diameter_mm"])) < 1e-6 and abs(float(l) - float(cd["length_mm"])) < 1e-6)
                n_in_drafts += 1
                n_draft_disagree += int(d != "" and not same)
                status += (f"; already in data/gtin_catalog.csv as verified=0 ({cd['diameter_mm']} x {cd['length_mm']}"
                           + ("" if d == "" else ", same size" if same else ", SIZE DIFFERS from this read") + ")")
            note = (f"DRAFT (pair_gtin_size.py, {time.strftime('%Y-%m-%d')}): GTIN from the GS1 barcode; {status}; "
                    f"{len(rs)} sighting(s): " + "; ".join(f"{r['photo']} box {r['box']} ({r['box_link']}) crop {r['crop']}" for r in rs)[:600]
                    + "; product name from the photo / spine text, NOT checked. Owner to review the crop before use.")
            w.writerow([gt, "/".join(sorted(prod)), d, l, brand, " ".join(sorted({r["refs_read"] for r in rs if r["refs_read"]})),
                        "0", "", "", note])

    n_size = sum(1 for rs in by.values() if len({(r["diameter_read"], r["length_read"]) for r in rs if r["diameter_read"] != ""}) == 1)
    print(f"\nbarcodes {len(rows)}, GTINs {len({r['gtin'] for r in rows})}, not in the verified catalogue {len(by)}, "
          f"of those with one agreed size {n_size}; already catalogue drafts (verified=0) {n_in_drafts}, "
          f"of those with a different read size {n_draft_disagree}")
    print(f"rejected by the GTIN check digit (misreads, not paired, not drafted): {len(rejected)} reads, "
          f"{len({r['gtin'] for r in rejected})} GTINs" + (": " + " ".join(sorted({r['gtin'] for r in rejected})) if rejected else ""))
    print(f"method check (GTINs in the catalogue with verified=1): {len(right)} of {len(chk)} read sizes equal the catalogue")
    print(f"total {time.perf_counter() - t_all:.0f} s; out: {OUT}")
    V.close()


if __name__ == "__main__":   # Windows: the OCR worker processes re-import this file; nothing may run then
    main()
