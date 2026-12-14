"""Rescue read v1 vs v2 (13 Dec): identity check against each box's TRUE identity, rescue evidence alone (no normal
read, no shelf uniqueness). A size / product / REF read clearly but different from the box's own is a misread that
could PICK this box for SOME request, whether or not such a request is in the test set. Also the 41 Task 3 requests.
Stills: first still of each Task 3 case + first still of each request of the 3 webcam sets; every box with a known id."""
import glob, hashlib, json, sys, time
import cv2, numpy as np
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, "."); sys.path.insert(0, sys.argv[3])
import logging; logging.disable(logging.WARNING)
from src import config
from src.box_catalog import Catalog
from src.box_geometry import warp_upright
from src.box_ocr import SizeTextReader
from src.box_verifier import parse_request, MATCH
import rescue_read
cfg = config.load_config(config.resolve("config/box_pipeline_config_webcam_eleven.yaml"))
cfg["verify"] = dict(cfg["verify"], decode_barcodes=False)
catalog = Catalog(str(config.resolve(cfg["verify"]["catalog_csv"])))
import os
base = SizeTextReader(retry_flip_below=0.8, threads=int(os.environ.get("EVAL_THREADS", "4")))
class Memo:
    def __init__(s): s.m = {}
    def read_once(s, img):
        k = hashlib.md5(np.ascontiguousarray(img).tobytes()).hexdigest() + str(img.shape)
        if k not in s.m:
            s.m[k] = base.read_once(img)
        return s.m[k]
T3 = json.load(open(sys.argv[1], encoding="utf-8"))
reqs = [(r["id"], r["target"], parse_request(r["request"])) for r in T3["rows"]]
truth = {r["id"]: parse_request(r["request"]) for r in T3["rows"] if r["target"]}
norm = lambda s: " ".join(str(s or "").lower().split())
jobs = []
for cid in sorted({r["id"] for r in T3["rows"] if r["target"]}):
    ps = sorted(glob.glob(f"results/tasks_v2_20261029/task3/live_20261029_155853/cases/{cid}/take_*/photos/*_camera.png"))
    row = [r for r in T3["rows"] if r["id"] == cid][0]
    if ps:
        jobs.append(("t3", cid, ps[0], row["polys"], row["ids"]))
for st in ("box20_multi", "box12_multi", "box10close_multi"):
    d = json.load(open(f"../tasks/out/v2_live/live_{st}.json"))
    for row in d["rows"]:
        ps = sorted(glob.glob(f"../livesets/{st}/{row['id']}_*.png"))
        if ps:
            jobs.append((st, row["id"], ps[0], row["polys"], row["ids"]))
SKIP = set(os.environ.get("EVAL_SKIP", "").split(","))
jobs = [j for j in jobs if f"{j[0]}:{j[1]}" not in SKIP]
part, nparts = int(sys.argv[4]), int(sys.argv[5])
jobs = jobs[part::nparts]
V = ("v1", "v2")
tot = {v: dict(boxes=0, complete_right=0, complete_wrong=0, d_wrong=0, l_wrong=0, prod_wrong=0, ref_wrong=0, req_TP=0, req_FP=0) for v in V}
bad = []
for st, cid, path, polys, ids in jobs:
    frame = cv2.imread(path)
    rd = Memo()
    t0 = time.time()
    for k, poly in enumerate(polys):
        bid = ids.get(str(k))
        if bid not in truth:
            continue
        tr = truth[bid]
        box = warp_upright(frame, np.float32(poly), min_side=16, pad=0.02)
        if box.shape[0] > box.shape[1]:
            box = cv2.rotate(box, cv2.ROTATE_90_CLOCKWISE)
        for v in V:
            rescue_read.V2 = v == "v2"
            ev, n = rescue_read.evidence(box, rd, cfg)
            t, c = ev.text, tot[v]
            c["boxes"] += 1
            if t is not None:
                pw = t.product_ok and norm(t.product) != norm(tr.product)
                dw = t.diameter_ok and tr.diameter is not None and t.diameter != tr.diameter
                lw = t.length_ok and tr.length is not None and t.length != tr.length
                c["prod_wrong"] += pw; c["d_wrong"] += dw; c["l_wrong"] += lw
                if t.diameter_ok and t.length_ok and (t.product_ok or ev.refs):
                    if pw or dw or lw:
                        c["complete_wrong"] += 1
                    else:
                        c["complete_right"] += 1
                if pw or dw or lw:
                    bad.append((v, st, cid, bid, "prod %s d %s l %s" % (t.product if t.product_ok else "-", t.diameter if t.diameter_ok else "-", t.length if t.length_ok else "-"), str(tr)))
                    print("  MISREAD", bad[-1], flush=True)
            rw = [r.text for r in ev.refs if tr.diameter is not None and (norm(r.product) != norm(tr.product) or r.diameter != tr.diameter or r.length != tr.length)]
            if rw:
                c["ref_wrong"] += 1
                print("  REF?", v, st, cid, bid, rw, str(tr), flush=True)
            for qid, tgt, q in reqs:
                dd, why = rescue_read.decide(ev, q, cfg, catalog)
                date_ok = q.expiry is None or q.expiry in (ev.dates or ())
                txt = (t is not None and q.diameter is not None and t.diameter_ok and t.length_ok and t.diameter == q.diameter
                       and t.length == q.length and date_ok and ((t.product_ok and norm(t.product) == norm(q.product)) or
                       (not t.product_ok and any(norm(r.product) == norm(q.product) and r.diameter == q.diameter and r.length == q.length for r in ev.refs))))
                if dd == MATCH or txt:
                    if tgt == bid:
                        c["req_TP"] += 1
                    else:
                        c["req_FP"] += 1
                        print("  FP!", v, st, cid, bid, qid, flush=True)
    print(f"{st} {cid}: {time.time() - t0:.0f}s v1 {tot['v1']} v2 {tot['v2']}", flush=True)
json.dump({"tot": tot, "bad": bad}, open(sys.argv[2], "w"))
print("DONE", json.dumps(tot))
