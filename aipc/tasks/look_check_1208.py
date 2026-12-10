"""8 Dec 2026: one request on one photo, with and without the look, alternated (the Drive 'demo samples' check).

  OCR_ALGO=HEURISTIC PYTHONPATH=../pylib ~/trse_venv/bin/python look_check_1208.py PHOTO "REQUEST" [RUNS]
"""
import os
import sys
import time

from final_1208 import FINAL_FLAGS  # noqa: E402  (8 Dec: final flags + --look 1 + 12 OCR processes)

FLAGS = (FINAL_FLAGS + " --tag lookcheck1208").split()


def main():
    photo, text = sys.argv[1], sys.argv[2]
    runs = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    sys.argv = ["aipc_main.py", "check"] + FLAGS
    import cv2
    import aipc_tasks as T
    req = T.parse_request(text)
    f0 = cv2.imread(photo)
    T.read_all(f0, T.boxes(f0), req, time.perf_counter())            # warm-up
    for k in range(runs):
        for with_look in (False, True):
            T.LOOK.clear()
            if with_look:
                T.look(cv2.imread(photo))
            T._CACHE.clear()
            T.SNAPPED.clear()
            t0 = time.perf_counter()
            frame = cv2.imread(photo)
            groups = T.boxes(frame)
            pick, done, _ = T.read_all(frame, groups, req, t0)
            greens = sorted(i for i, d, *_ in done if d == T.MATCH)
            print(f"run {k + 1} look {int(with_look)}: " + (f"PICK box {pick[0]} {pick[1]:.3f} s" if pick else "no PICK")
                  + f" | greens {greens} | boxes {len(groups)}", flush=True)
    for pool in (T.PPOOL, T.SKIMPOOL, T.CROPPOOL):
        if pool:
            pool.shutdown()


if __name__ == "__main__":
    main()
