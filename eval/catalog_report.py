"""Results per catalogue product and per catalogue GTIN, from the outputs of eval\\RUN_ALL.bat (16 Dec 2026).

No model is run: this only reads result files, so it also runs on a laptop. Started at the end of RUN_ALL.bat, or:
    kit\\venv\\Scripts\\python.exe eval\\catalog_report.py
Reads (each optional; a missing one is listed as "not run"):
  aipc\\tasks\\out\\eval1216_score\\*_score.json   Tasks 1-2 photos, every box asked for every size (confusion cells)
  aipc\\tasks\\out\\eval1216_t3all\\task3.json      Task 3, every box counted
  aipc\\tasks\\out\\eval1216_live\\live_*.json      3 webcam sets, every box counted
  aipc\\tasks\\out\\eval1216_t3time\\task3.json     Task 3, normal defaults (time to PICK)
  aipc\\tasks\\out\\eval1216_time\\*_time.json      Tasks 1-2, normal defaults, 5 runs each (time to PICK)
  aipc\\tasks\\out\\eval1216_drive\\drive.json      Leo's Drive photos
  eval\\slot_out\\slot_mode.json                   location mode vs current reader
  eval\\gtin_pair_out\\pairs.csv                   GTIN barcodes read on the photos, size read on the same box
Writes eval\\catalog_report.md and eval\\catalog_report.csv (one row per product and per catalogue GTIN).
"Right" = the asked box green; "wrong" = a green box that is not the asked one (the unsafe case). Truth labels are
Claude's reading of the photos and the 29 Oct shelf positions (not owner review), as in every earlier report."""
import argparse
import csv
import glob
import json
import os
import statistics
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
EXPECTED_BOX = {"t1_orig": 4, "t1_drive": 1, "t2_drive": 17}    # the kit's example answers (kit/README.md)


def load(path):
    return json.load(open(path, encoding="utf-8")) if path and os.path.isfile(path) else None


def num(x):
    return None if x in (None, "", "x") else float(x)


def main():
    ap = argparse.ArgumentParser()
    out = os.path.join(REPO, "aipc", "tasks", "out")
    ap.add_argument("--score", default=os.path.join(out, "eval1216_score"))
    ap.add_argument("--t3all", default=os.path.join(out, "eval1216_t3all", "task3.json"))
    ap.add_argument("--live", default=os.path.join(out, "eval1216_live"))
    ap.add_argument("--t3time", default=os.path.join(out, "eval1216_t3time", "task3.json"))
    ap.add_argument("--time", default=os.path.join(out, "eval1216_time"))
    ap.add_argument("--drive", default=os.path.join(out, "eval1216_drive", "drive.json"))
    ap.add_argument("--slot", default=os.path.join(HERE, "slot_out", "slot_mode.json"))
    ap.add_argument("--pairs", default=os.path.join(HERE, "gtin_pair_out", "pairs.csv"))
    ap.add_argument("--report", default=os.path.join(HERE, "catalog_report"))
    a = ap.parse_args()
    sys.path.insert(0, REPO)
    from src.box_verifier import PRODUCTS, parse_request

    def key(text):
        r = parse_request(text)
        return r.product, r.diameter, r.length

    used = []
    # per (product, diameter, length): asked, right, wrong (every-box runs); times (default runs)
    S = defaultdict(lambda: {"asked": 0, "right": 0, "wrong": 0, "times": [], "slot_times": [], "slot_right": 0,
                             "slot_asked": 0, "fallback": 0, "leo_photos": 0, "leo_pick": 0, "barcodes": 0,
                             "bc_size_read": 0, "bc_size_agree": 0, "sets": set()})

    files = sorted(glob.glob(os.path.join(a.score, "*_score.json")))
    if files:
        used.append(f"Tasks 1-2 every box: {len(files)} photo(s)")
    for f in files:
        d = load(f)
        for p in d["pairs"]:
            k = key(p["asked"])
            s = S[k]
            s["sets"].add(d["summary"]["set"])
            if p["cell"] in ("TP", "FN"):
                s["asked"] += 1
                s["right"] += p["cell"] == "TP"
            elif p["cell"] == "FP":
                s["wrong"] += 1

    def every_box(rows, setname, bad_ids, unknown=()):
        for r in rows:
            k = key(r["request"])
            s = S[k]
            s["sets"].add(setname)
            greens = [b for b in r["green_boxes"] if b not in bad_ids]
            if r["target"]:
                s["asked"] += 1
                s["right"] += r["target"] in r["green_boxes"] or (r["target"] in unknown and "U" in r["green_boxes"])
            s["wrong"] += sum(1 for b in greens if b != r["target"])

    d = load(a.t3all)
    if d:
        used.append(f"Task 3 every box: {len(d['rows'])} requests")
        every_box(d["rows"], "task3", {"U"}, d["summary"].get("unknown_positions") or ())
    for f in sorted(glob.glob(os.path.join(a.live, "live_*.json"))):
        d = load(f)
        used.append(f"webcam {d['summary']['set']} every box: {len(d['rows'])} requests")
        every_box(d["rows"], d["summary"]["set"], {"?"})

    d = load(a.t3time)
    if d:
        used.append(f"Task 3 timing (defaults): {len(d['rows'])} requests")
        for r in d["rows"]:
            if r["target"] and r["pick_box"] == r["target"] and r["pick_s"] is not None:
                S[key(r["request"])]["times"].append(r["pick_s"])
    for f in sorted(glob.glob(os.path.join(a.time, "*_time.json"))):
        d = load(f)
        exp = EXPECTED_BOX.get(d["set"])
        used.append(f"{d['set']} timing (defaults): {d['runs']} runs")
        for r in d["raw"]:
            if r["pick"] and r["pick"][0] == exp:
                S[key(d["request"])]["times"].append(round(r["pick"][1], 3))

    d = load(a.drive)
    if d:
        used.append(f"Leo's Drive photos: {len(d['rows'])}")
        for r in d["rows"]:
            if not r["product_from_name"]:
                continue
            ch = r.get("chosen")
            if ch:
                s = S[key(ch["request"])]
                s["leo_photos"] += 1
                s["leo_pick"] += ch.get("pick_box") is not None
            else:
                S[(r["product_from_name"], None, None)]["leo_photos"] += 1

    d = load(a.slot)
    if d:
        n = sum(len(x["rows"]) for x in d["sets"])
        used.append(f"location mode: {n} requests")
        for x in d["sets"]:
            for r in x["rows"]:
                if not r["target"]:
                    continue
                s = S[key(r["request"])]
                s["slot_asked"] += 1
                s["slot_right"] += bool(r["slot"]["right"])
                s["fallback"] += bool(r["slot"]["fallback"])
                if r["slot"]["right"] and r["slot"]["pick_s"] is not None:
                    s["slot_times"].append(r["slot"]["pick_s"])

    catalog = list(csv.DictReader(open(os.path.join(REPO, "data", "gtin_catalog.csv"), encoding="utf-8")))
    bc = list(csv.DictReader(open(a.pairs, encoding="utf-8"))) if os.path.isfile(a.pairs) else []
    if bc:
        used.append(f"GTIN barcodes on Leo's photos: {len(bc)}")
    cat_by_gtin = {c["gtin"]: c for c in catalog}
    gt_stats = defaultdict(lambda: [0, 0, 0])                   # sightings, size read, size equal to the catalogue
    for r in bc:
        c = cat_by_gtin.get(r["gtin"])
        if not c:
            continue
        g = gt_stats[r["gtin"]]
        g[0] += 1
        if r["diameter_read"] != "":
            g[1] += 1
            g[2] += num(r["diameter_read"]) == num(c["diameter_mm"]) and num(r["length_read"]) == num(c["length_mm"])

    def med(xs):
        return f"{statistics.median(xs):.2f}" if xs else "-"

    def mx(xs):
        return f"{max(xs):.2f}" if xs else "-"

    # per product: sum over its sizes
    P = {p: {"asked": 0, "right": 0, "wrong": 0, "times": [], "slot_times": [], "slot_right": 0, "slot_asked": 0,
             "leo_photos": 0, "leo_pick": 0, "sizes": set()} for p in PRODUCTS}
    for (p, dmm, lmm), s in S.items():
        if p not in P:
            continue
        q = P[p]
        for f in ("asked", "right", "wrong", "slot_right", "slot_asked", "leo_photos", "leo_pick"):
            q[f] += s[f]
        q["times"] += s["times"]
        q["slot_times"] += s["slot_times"]
        if dmm is not None and (s["asked"] or s["times"] or s["slot_asked"]):
            q["sizes"].add(f"{dmm:g}x{lmm:g}")

    md = ["# Results per catalogue product and GTIN", "",
          "Sources: " + ("; ".join(used) if used else "none found (run eval\\RUN_ALL.bat first)") + ".", "",
          "Every-box runs: right = the asked box green, wrong = a green box that is not the asked one. Times = time to "
          "PICK with the normal defaults (right picks only). Truth labels: Claude's reading, not owner review.", "",
          "## Per product (14 names the reader knows)", "",
          "| Product | Sizes tested | Right / asked | Wrong box | Median PICK s | Max PICK s | Location mode right / asked | Location median s | Leo photos picked |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    rows_csv = []
    for p in PRODUCTS:
        q = P[p]
        tested = q["asked"] or q["times"] or q["slot_asked"] or q["leo_photos"]
        md.append(f"| {p} | {', '.join(sorted(q['sizes'])) or '-'} | "
                  + (f"{q['right']} / {q['asked']}" if q["asked"] else "not tested") + f" | {q['wrong']} | "
                  f"{med(q['times'])} | {mx(q['times'])} | "
                  + (f"{q['slot_right']} / {q['slot_asked']}" if q["slot_asked"] else "-") + f" | {med(q['slot_times'])} | "
                  + (f"{q['leo_pick']} / {q['leo_photos']}" if q["leo_photos"] else "-") + " |")
        rows_csv.append({"level": "product", "product": p, "gtin": "", "size": ";".join(sorted(q["sizes"])),
                         "asked": q["asked"], "right": q["right"], "wrong": q["wrong"], "pick_s_median": med(q["times"]),
                         "pick_s_max": mx(q["times"]), "slot_right": q["slot_right"], "slot_asked": q["slot_asked"],
                         "slot_s_median": med(q["slot_times"]), "leo_pick": q["leo_pick"], "leo_photos": q["leo_photos"],
                         "barcodes": "", "barcode_size_agree": "", "tested": int(bool(tested))})
    md += ["", "## Per catalogue GTIN (data/gtin_catalog.csv, 28 rows, owner-verified)", "",
           "| GTIN | Product | Size | Right / asked | Wrong box | Median PICK s | Location mode right / asked | Barcode seen on Leo's photos (size read = catalogue) |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c in catalog:
        k = (c["product"], num(c["diameter_mm"]), num(c["length_mm"]))
        s = S.get(k, {"asked": 0, "right": 0, "wrong": 0, "times": [], "slot_right": 0, "slot_asked": 0})
        size = f"{num(c['diameter_mm']):g} x {num(c['length_mm']):g}" if num(c["diameter_mm"]) is not None else "no size"
        g = gt_stats.get(c["gtin"], [0, 0, 0])
        md.append(f"| {c['gtin']} | {c['product']} | {size} | "
                  + (f"{s['right']} / {s['asked']}" if s["asked"] else "not tested") + f" | {s['wrong']} | {med(s['times'])} | "
                  + (f"{s['slot_right']} / {s['slot_asked']}" if s["slot_asked"] else "-") + " | "
                  + (f"{g[0]} ({g[2]} / {g[1]})" if g[0] else "-") + " |")
        rows_csv.append({"level": "gtin", "product": c["product"], "gtin": c["gtin"], "size": size, "asked": s["asked"],
                         "right": s["right"], "wrong": s["wrong"], "pick_s_median": med(s["times"]),
                         "pick_s_max": mx(s["times"]), "slot_right": s["slot_right"], "slot_asked": s["slot_asked"],
                         "slot_s_median": med(s.get("slot_times", [])), "leo_pick": "", "leo_photos": "",
                         "barcodes": g[0], "barcode_size_agree": f"{g[2]}/{g[1]}" if g[1] else "",
                         "tested": int(bool(s["asked"] or s["times"]))})
    extra = sorted(k for k in S if k[0] in PRODUCTS and k[1] is not None
                   and not any((c["product"], num(c["diameter_mm"]), num(c["length_mm"])) == k for c in catalog)
                   and S[k]["asked"])
    if extra:
        md += ["", "## Tested sizes with no GTIN row in the catalogue yet", ""]
        md += [f"* {p} {dmm:g} x {lmm:g}: right {S[(p, dmm, lmm)]['right']} / {S[(p, dmm, lmm)]['asked']}, "
               f"wrong {S[(p, dmm, lmm)]['wrong']}" for p, dmm, lmm in extra]
    with open(a.report + ".csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)
    open(a.report + ".md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwritten: {a.report}.md, {a.report}.csv")


if __name__ == "__main__":
    main()
