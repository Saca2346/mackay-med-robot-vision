"""8 Dec 2026: process-only real-time video of the AI PC reader with --look 1 (documentation, not a result).

Same detector, reader and decision code as the timed runs (final flags of job 103 + --look 1). No narration: the screen
shows only the photo, the boxes, the request, the program's own clock and the PICK with its crops.
  look      every box of the shelf view skimmed ahead (cyan), as when the robot arrives; not in the PICK time
  request   the clock starts at the photo read: boxes (cyan) -> PICK (green) + product / brand / detail / barcode crops
Photo tasks look at the same photo; the Task 3 shelf requests share one look at a still of another take (N01).
Nothing is written outside out/live1208/.

  OCR_ALGO=HEURISTIC PYTHONPATH=../pylib ~/trse_venv/bin/python live_window_1208.py
"""
import os
import sys
import time

from final_1208 import FINAL_FLAGS  # noqa: E402  (8 Dec: final flags + --look 1 + 12 OCR processes)

FLAGS = (FINAL_FLAGS + " --tag live1208").split()

WIN, CW, CH = "AI PC reader", 1920, 1080
PW = 1380                                   # photo area width; crops on the right


def main():
    sys.argv = ["aipc_main.py", "live_window"] + FLAGS
    import cv2
    import numpy as np
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
    cv2.moveWindow(WIN, 0, 0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.imshow(WIN, np.full((CH, CW, 3), (34, 30, 29), np.uint8))
    cv2.waitKey(300)
    t_load = time.perf_counter()
    import aipc_tasks as T
    print(f"loaded in {time.perf_counter() - t_load:.1f} s", flush=True)

    t3 = {r["id"]: r for r in T.task3_requests()}
    jobs = [("Task 1 - Drive photo", T.SETS["t1_drive"][0], T.SETS["t1_drive"][1], False),
            ("Task 1 - mentor's photo", T.SETS["t1_orig"][0], T.SETS["t1_orig"][1], False),
            ("Task 2 - Drive photo", T.SETS["t2_drive"][0], T.SETS["t2_drive"][1], False)]
    jobs += [(f"Task 3 - shelf, {k}", t3[k]["photo"], t3[k]["request"], True)
             for k in ("K04", "K10", "K16", "K21", "K07", "N02")]
    shelf_look = t3["N01"]["photo"]

    def canvas(frame, title, line1, col=(255, 255, 255), polys=(), poly_col=(255, 210, 0), pick_poly=None, crops=()):
        c = np.full((CH, CW, 3), (34, 30, 29), np.uint8)
        cv2.putText(c, title, (24, 46), font, 1.0, (190, 196, 204), 2, cv2.LINE_AA)
        cv2.putText(c, line1, (24, 94), font, 1.05, col, 2, cv2.LINE_AA)
        top, bh = 120, CH - 140
        s = min((PW - 40) / frame.shape[1], bh / frame.shape[0])
        vis = frame.copy()
        t = max(2, frame.shape[1] // 600)
        for p in polys:
            cv2.polylines(vis, [np.rint(p).astype(np.int32)], True, poly_col, t, cv2.LINE_AA)
        if pick_poly is not None:
            cv2.polylines(vis, [np.rint(pick_poly).astype(np.int32)], True, (60, 220, 0), 3 * t, cv2.LINE_AA)
        th = cv2.resize(vis, (int(frame.shape[1] * s), int(frame.shape[0] * s)), interpolation=cv2.INTER_AREA)
        x0 = 20 + (PW - 40 - th.shape[1]) // 2
        c[top:top + th.shape[0], x0:x0 + th.shape[1]] = th
        for j, (label, im) in enumerate(crops[:4]):
            x, y, h, w = PW + 10, top + j * 230, 190, CW - PW - 30
            cv2.putText(c, label, (x, y + 24), font, 0.75, (124, 198, 126), 2, cv2.LINE_AA)
            sc = min(w / im.shape[1], (h - 34) / im.shape[0])
            r = cv2.resize(im, (max(1, int(im.shape[1] * sc)), max(1, int(im.shape[0] * sc))), interpolation=cv2.INTER_AREA)
            c[y + 34:y + 34 + r.shape[0], x:x + r.shape[1]] = r
        cv2.imshow(WIN, c)
        cv2.waitKey(1)

    def hold(sec):
        end = time.time() + sec
        while time.time() < end:
            cv2.waitKey(50)

    def do_look(path, title):
        f = cv2.imread(path)
        T._CACHE.clear()
        info = T.look(f)
        canvas(f, title, f"look: {info['boxes']} boxes skimmed ahead in {info['look_s']:.2f} s",
               (255, 210, 0), [e[0] for e in T.LOOK])
        hold(1.5)

    # warm-up, as every timed run does (the first call builds the GPU kernels); not shown as a result
    f0 = cv2.imread(jobs[0][1])
    T.WEBCAM_FRAME = False
    T._CACHE.clear()
    T.read_all(f0, T.boxes(f0), T.parse_request(jobs[0][2]), time.perf_counter())
    print("warm-up done", flush=True)

    looked_shelf = False
    for k, (title, photo, text, webcam) in enumerate(jobs):
        T.WEBCAM_FRAME = webcam
        if webcam and not looked_shelf:
            do_look(shelf_look, "Task 3 - shelf")
            looked_shelf = True
        elif not webcam:
            do_look(photo, title)
        T._CACHE.clear()
        T.SNAPPED.clear()
        req = T.parse_request(text)
        t0 = time.perf_counter()                      # the clock starts at the photo read, as in request_once
        frame = cv2.imread(photo)
        groups = T.boxes(frame)
        t_det = time.perf_counter() - t0
        polys = [g.box.poly for g in groups]
        canvas(frame, title, f'"{text}"  |  {len(groups)} boxes  {t_det:.2f} s', (255, 210, 0), polys)
        pick, done, _ = T.read_all(frame, groups, req, t0)
        t_all = time.perf_counter() - t0
        greens = sorted(i for i, d, *_ in done if d == T.MATCH)
        print(f"[{k + 1}/{len(jobs)}] {title} | \"{text}\" | {len(groups)} boxes, detect {t_det:.2f} s | "
              + (f"PICK box {pick[0]} at {pick[1]:.2f} s" if pick else "no box verified")
              + f" | green {greens} | all read {t_all:.2f} s | look {T.STAGE.get('look_hit')}/{len(groups)}", flush=True)
        crops = []
        if pick:
            info = T.save_parts(f"live{k + 1}", pick)          # after the clock, as in the timed runs
            d = os.path.join(T.OUT, info["crops"]["dir"]) if info else ""
            for name in ("product", "brand", "detail", "barcode"):
                p = os.path.join(d, name + ".png")
                if d and os.path.exists(p):
                    crops.append((name, cv2.imread(p)))
            canvas(frame, title, f'"{text}"  |  PICK  {pick[1]:.2f} s', (60, 220, 0), polys,
                   pick_poly=T.SNAPPED.get(pick[0], groups[pick[0]].box.poly), crops=crops)
        else:
            canvas(frame, title, f'"{text}"  |  no box verified  ({t_all:.2f} s)', (120, 160, 255), polys)
        hold(4.0)
    for pool in (T.PPOOL, T.SKIMPOOL, T.CROPPOOL):
        if pool:
            pool.shutdown()


if __name__ == "__main__":
    main()
