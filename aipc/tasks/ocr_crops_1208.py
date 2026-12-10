"""8 Dec 2026: PP-OCRv6 tiny / small / medium (official PaddlePaddle ONNX) against the production engine on the same
229 whole-spine crops as the 28 Oct OCR comparison (results/model_upgrade_20261028/ocr_crops: index.json, box_ref.py).

Same reading as ocr_compare_server.py (28 Oct): SizeTextReader.read's orientation logic, then parse_refs; proxy truth =
the REF of the verified result of the same box (unreviewed by the owner). Counts: REF exact (truth among the parsed
REFs), REF wrong (a parsed REF that differs from the truth). Engine on the AI PC GPU (CUDA), as in production.

  PYTHONPATH=../pylib ~/trse_venv/bin/python ocr_crops_1208.py CROPS_DIR ENGINE [ENGINE ...]   ENGINE: v6s p6t p6s p6m
"""
import json
import os
import sys
import time

import cv2
import numpy as np
import onnxruntime

onnxruntime.preload_dlls()
HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(os.path.dirname(HERE), "ocr_models")


def engine(name):
    from rapidocr import RapidOCR
    p = {"Det.limit_type": "max", "Det.limit_side_len": 1280, "EngineConfig.onnxruntime.use_cuda": True,
         "EngineConfig.onnxruntime.cuda_ep_cfg.arena_extend_strategy": "kSameAsRequested",
         "EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search": "HEURISTIC"}
    if name != "v6s":
        s = {"p6t": "tiny", "p6s": "small", "p6m": "medium"}[name]
        p.update({"Det.model_path": f"{M}/v6p_{s}_det_inference.onnx", "Rec.model_path": f"{M}/v6p_{s}_rec_inference.onnx",
                  "Rec.rec_keys_path": f"{M}/v6p_{s}_rec_keys.txt"})
    eng = RapidOCR(params=p)

    def run(img):
        o = eng(img)
        return [] if o.txts is None else [(str(t), float(s)) for t, s in zip(o.txts, o.scores)]
    return run


def main():
    crops, names = sys.argv[1], sys.argv[2:]
    sys.path.insert(0, crops)
    from box_ref import parse_refs
    rows = json.load(open(os.path.join(crops, "index.json")))
    out = {}
    for name in names:
        run = engine(name)

        def read(crop):
            tall = crop.shape[0] > 1.5 * crop.shape[1]
            order = ((cv2.ROTATE_90_COUNTERCLOCKWISE, None, cv2.ROTATE_90_CLOCKWISE) if tall
                     else (None, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE))
            best = None
            for rot in order:
                toks = run(crop if rot is None else cv2.rotate(crop, rot))
                score = sum(c * len(t) for t, c in toks)
                if best is None or score > best[0]:
                    best = (score, toks)
                if toks and np.mean([c for _, c in toks]) >= 0.8 and max(len(t) for t, _ in toks) >= 4:
                    break
            return " ".join(t for t, _ in best[1])

        for r in rows[:3]:
            read(cv2.imread(os.path.join(crops, r["file"])))
        res, ms = [], []
        for r in rows:
            img = cv2.imread(os.path.join(crops, r["file"]))
            t0 = time.perf_counter()
            text = read(img)
            ms.append((time.perf_counter() - t0) * 1000)
            refs = {h.text.replace("-", "") for h in parse_refs(text)}
            t = r["truth"].replace("-", "")
            res.append({"file": r["file"], "case": r["case"], "text": text[:200], "exact": t in refs,
                        "wrong": any(x != t for x in refs), "refs": sorted(refs)})
        out[name] = {"n": len(res), "exact": sum(r["exact"] for r in res), "wrong": sum(r["wrong"] for r in res),
                     "median_ms_gpu": round(float(np.median(ms)), 1), "rows": res}
        print("RESULT", name, json.dumps({k: v for k, v in out[name].items() if k != "rows"}), flush=True)
    json.dump(out, open(os.path.join(HERE, "out", "ocr_crops_1208.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
