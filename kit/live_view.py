"""Live view: the kit's reader on photos, the green PICK box made plain, then the steps replayed slowly, beside the
PC's resources (CPU, GPU, GPU memory, RAM).

Per photo:
  live     the read as it happens, briefly (thin outlines only)
  result   the photo dimmed except the PICK box, drawn thick and green
  replay   the same read again from its recorded times, slowly and step by step: 1 detect (boxes appear),
           2 skim (the boxes chosen to be read), 3 read (each box's decision as it came), 4 decide, 5 grasp axis;
           nothing is run again
  result   once more, then the next photo

Same reader, flags and models as run.py: this file only watches (it wraps aipc_tasks._collect to see which boxes are
being read and reads aipc_tasks.STAGE). The untimed warm-up runs once, on the first photo, not before every photo.

Photos:
    kit\\venv\\Scripts\\python.exe kit\\live_view.py                   Tasks 1-3: the rows of example_photos\\requests.csv
    kit\\venv\\Scripts\\python.exe kit\\live_view.py PHOTO "REQUEST" [--webcam]
    kit\\venv\\Scripts\\python.exe kit\\live_view.py --drive FOLDER   Leo's product photos (main__<type>_<brand>_<product>.jpg):
        no request comes with them, so first (untimed) the Drive protocol of aipc_tasks.drive(): every box read once,
        the leftmost box of the file name's product read with two sources gives the request ("<product> <d> x <l>");
        then that request is read and timed as any other
    options: --procs N, --hold 2.5 (s on each result), --no-replay, --limit N (first N photos)

Keys in the window: n = next photo, space = pause before the next photo, q or Esc = stop after this photo.
Output in kit\\output\\live_view_<time>\\: session.mp4 (the window, 1280 x 720), <n>_<photo>.png (each result),
summary.json, summary.png, samples.csv (resources every 0.25 s).
"""
import argparse
import csv
import glob
import json
import math
import os
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))

# BGR colours
CYAN, YELLOW, ORANGE, GREEN = (255, 210, 0), (0, 220, 255), (0, 140, 255), (60, 220, 0)
MAGENTA, GREY, RED, WHITE = (230, 60, 230), (150, 150, 150), (60, 60, 230), (235, 235, 235)
W, H, TOP, SPLIT, CAP = 1920, 1080, 64, 1290, 64          # window, top bar, photo | panel split, caption bar height
DEC_COL = {"match": GREEN, "needs_confirmation": MAGENTA, "candidate": MAGENTA, "ignored": GREY}
DEC_TAG = {"match": "match", "needs_confirmation": "1 source", "candidate": "1 source", "ignored": "other"}


def rows_of(csv_path):
    """The task rows of example_photos/requests.csv: photo, request, webcam, the reference result."""
    out = []
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ref = r.get("this_kit_Windows_laptop_CPU_20_Nov", "")
            exp = ("no box verified" if "no box verified" in ref else
                   ("PICK box " + ref.split("box ")[1].split(")")[0].split(";")[0]) if "box " in ref else "?")
            out.append((r["photo"], r["request"], r["webcam"] == "yes", exp))
    return out


class Monitor(threading.Thread):
    """CPU, kit CPU (this process + its OCR processes), kit RAM, GPU, GPU memory: one sample every 0.25 s."""

    def __init__(self):
        super().__init__(daemon=True)
        import psutil
        self.ps, self.me = psutil, psutil.Process()
        self.ncpu = psutil.cpu_count()
        self.ram_total = psutil.virtual_memory().total / 2**30
        self.gpu = {"util": 0.0, "mem": 0.0, "tot": 1.0, "pwr": 0.0, "temp": 0.0}
        self.name = ""
        self.hist = deque(maxlen=400)
        self.all = []
        self.t0 = time.time()
        self.procs = {}
        try:
            self.name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                                       text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
        if self.name:
            threading.Thread(target=self._smi, daemon=True).start()

    def _smi(self):
        p = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,"
                              "temperature.gpu", "--format=csv,noheader,nounits", "-lms", "250"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        for line in p.stdout:
            try:
                u, m, t, pw, tc = [float(x) for x in line.split(",")]
                self.gpu.update(util=u, mem=m, tot=t, pwr=pw, temp=tc)
            except ValueError:
                pass

    def run(self):
        ps = self.ps
        ps.cpu_percent(None)
        while True:
            time.sleep(0.25)
            kcpu = kram = 0.0
            try:
                members = [self.me] + self.me.children(recursive=True)
            except ps.Error:
                members = [self.me]
            for p in members:
                try:
                    if p.pid not in self.procs:
                        self.procs[p.pid] = p
                        p.cpu_percent(None)
                        continue
                    kcpu += self.procs[p.pid].cpu_percent(None)
                    kram += self.procs[p.pid].memory_info().rss
                except ps.Error:
                    pass
            vm = ps.virtual_memory()
            s = dict(t=round(time.time() - self.t0, 2), cpu=ps.cpu_percent(None), cpu_kit=round(kcpu / self.ncpu, 1),
                     ram_gb=round(vm.used / 2**30, 2), ram_kit_gb=round(kram / 2**30, 2), gpu=self.gpu["util"],
                     vram_gb=round(self.gpu["mem"] / 1024, 2), power_w=self.gpu["pwr"], temp_c=self.gpu["temp"],
                     procs=len(members))
            self.hist.append(s)
            self.all.append(s)


def replay_plan(P):
    """The replay's steps and their lengths in seconds (the worker waits this long, the window draws it)."""
    plan = [("detect", 2.6)]
    if P.get("skim_t") is not None:
        plan.append(("skim", 2.6))
    end = (P["pick"][1] if P.get("pick") else P.get("all_s")) or 0.5
    start = P.get("skim_t") or P.get("detect_t") or 0.0
    plan.append(("read", max(3.5, min(9.0, (end - start) / 0.12))))
    plan.append(("decide", 2.6))
    if P.get("pick") and P.get("grasp"):
        plan.append(("grasp", 2.6))
    return plan


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("photo", nargs="?")
    ap.add_argument("request", nargs="?")
    ap.add_argument("--webcam", action="store_true")
    ap.add_argument("--drive", help="a folder of Leo's product photos (request found from the file name)")
    ap.add_argument("--procs", type=int, default=0)
    ap.add_argument("--hold", type=float, default=2.5, help="seconds on each result")
    ap.add_argument("--no-replay", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    import cv2
    import numpy as np
    sys.path.insert(0, HERE)
    import run as R                                    # the kit's own constants and checks (no side effects)

    if a.drive:
        files = sorted(glob.glob(os.path.join(os.path.abspath(a.drive), "main__*.jpg"))) or \
            sorted(glob.glob(os.path.join(os.path.abspath(a.drive), "*.jpg")))
        if not files:
            sys.exit(f"no .jpg photos in {a.drive}")
        rows = [(p, None, False, "?") for p in files]
    elif a.photo:
        if not a.request:
            sys.exit("give the request too, e.g. live_view.py photo.jpg \"angiolite 4 x 19\"")
        rows = [(os.path.abspath(a.photo), a.request, a.webcam, "?")]
    else:
        ex = os.path.join(HERE, "example_photos")
        if not os.path.isfile(os.path.join(ex, "requests.csv")):
            sys.exit("example_photos\\requests.csv not found: unzip the example photos into the repo (kit\\README.md)")
        rows = [(os.path.join(ex, p), q, w, e) for p, q, w, e in rows_of(os.path.join(ex, "requests.csv"))]
    if a.limit:
        rows = rows[:a.limit]
    out = os.path.join(HERE, "output", f"live_view_{datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(out, exist_ok=True)

    mon = Monitor()
    mon.start()
    lock = threading.Lock()
    S = {"phase": "loading", "n": len(rows), "t_load0": time.perf_counter(), "load_s": None, "stop": False,
         "pause": False, "skip": False, "results": [], "warm_s": None, "drive": bool(a.drive)}

    def new_photo(k, row):
        photo, request, webcam, exp = row
        return {"k": k, "photo": photo, "name": os.path.basename(photo), "request": request, "webcam": webcam,
                "expect": exp, "img": cv2.imread(photo), "t0": None, "detect_t": None, "groups": None, "skim_t": None,
                "stage": {}, "batches": [], "done_ref": [], "done": None, "pick": None, "grasp": None, "outline": None,
                "all_s": None, "replay_t0": None, "saved": False, "disc": None, "disc_n": 0, "disc_groups": None,
                "product": None, "note": ""}

    def wait(sec):
        end = time.perf_counter() + sec
        while time.perf_counter() < end and not S["skip"] and not S["stop"]:
            time.sleep(0.03)

    # ---------------------------------------------------------------- the reader, in its own thread
    def worker():
        gpu = R.usable_gpu()
        dev = "cuda" if gpu else "cpu"
        procs = a.procs or (6 if gpu else max(2, min(8, (os.cpu_count() or 4) // 2)))
        S.update(device=gpu or "CPU", procs=procs)
        os.environ["KIT_DET_DEVICE"] = "0" if gpu else "cpu"
        if gpu:
            os.environ["OCR_ALGO"] = "HEURISTIC"
        sys.argv = ["aipc_main.py", "run"] + R.FINAL.split() + [
            "--det", R.MODEL, "--refine-device", dev, "--proc-device", dev, "--ocr", dev, "--procs", str(procs),
            "--tag", "live_view"]
        sys.path.insert(0, R.TASKS)
        import aipc_tasks as T
        from src.box_evidence import redecide
        from src.box_grasp import grasp_info
        S["load_s"] = time.perf_counter() - S["t_load0"]

        orig = T._collect

        def watched(futs, done, pick, frame, groups, req, t0):   # watch only: the same call, the same arguments
            P = S.get("cur")
            if P is not None and S.get("observe"):
                with lock:
                    P["done_ref"] = done
                    P["batches"].append((time.perf_counter() - t0, sorted(futs.values())))
            return orig(futs, done, pick, frame, groups, req, t0)
        T._collect = watched

        def discover(P):
            """aipc_tasks.drive()'s discovery (untimed): the request for a photo that came without one."""
            frame = P["img"]
            stem = os.path.splitext(P["name"])[0]
            expected = T.filename_product(stem)
            P["product"] = expected
            groups = T.boxes(frame)
            P["disc_groups"] = groups
            req0 = T.parse_request(f"{expected} 3 x 20") if expected and expected != "permanent sled bag" \
                else T.parse_request("angiolite 3 x 20")
            cnt = [0]

            def one(i):
                ev, *_ = T.read_target_evidence(*T.prepare_crops(frame, groups[i], T.cfg), T.reader(), T.cfg, req0,
                                                T.catalog, attempt=3, identity_verified=True)
                ids = set()
                if ev.text is not None and ev.text.product_ok:
                    ids.add((ev.text.product, ev.text.diameter if ev.text.diameter_ok else None,
                             ev.text.length if ev.text.length_ok else None))
                for r in ev.refs:
                    ids.add((r.product, r.diameter, r.length))
                two = [x for x in ids if x[1] is not None and x[2] is not None
                       and redecide(ev, T.Request(*x), T.cfg, T.catalog)[0] == T.MATCH]
                with lock:
                    cnt[0] += 1
                    P["disc_n"] = cnt[0]
                return i, two
            T._CACHE.clear()
            found = list(T.POOL.map(one, range(len(groups))))
            xs = {i: float(groups[i].box.poly[:, 0].mean()) for i in range(len(groups))}
            cands = sorted(((i, tuple(x)) for i, two in found for x in two), key=lambda c: xs[c[0]])
            own = [c for c in cands if c[1][0] == expected]
            chosen = (own or cands or [None])[0]
            P["disc"] = {"product_from_name": expected, "boxes": len(groups),
                         "two_source_boxes": len({i for i, two in found if two}), "chosen": chosen,
                         "other_product": bool(chosen and not own)}
            if chosen:
                i0, ident = chosen
                return f"{ident[0]} {ident[1]:g} x {ident[2]:g}"
            return None

        for k, row in enumerate(rows):
            while S["pause"] and not S["stop"]:
                time.sleep(0.1)
            if S["stop"]:
                break
            S["skip"] = False
            P = new_photo(k, row)
            if P["img"] is None:
                print(f"cannot read {P['photo']}", flush=True)
                continue
            if P["request"] is None:                                  # --drive: the request from the photo itself
                with lock:
                    S.update(phase="discover", cur=P, observe=False)
                P["request"] = discover(P)
                if P["request"] is None:
                    why = "product not in the catalogue" if P["product"] is None else "no box read with two sources"
                    P["note"] = why
                    S["results"].append(dict(photo=P["name"], request=None, product=P["product"], expected="?",
                                             got=f"no request ({why})", ok=None, boxes=P["disc"]["boxes"], read=None,
                                             pick_s=None, all_s=None, detect_s=None))
                    print(f"[{k + 1}/{len(rows)}] {P['name']}: no request ({why})", flush=True)
                    S["phase"] = "norequest"
                    wait(a.hold)
                    continue
            req = T.parse_request(P["request"])
            if S["warm_s"] is None:                                  # once: as run.py's untimed warm-up
                with lock:
                    S.update(phase="warm-up", cur=P, observe=False)
                t_w = time.perf_counter()
                T.WEBCAM_FRAME = P["webcam"]
                T._CACHE.clear()
                T.read_all(P["img"], T.boxes(P["img"]), req, time.perf_counter())
                S["warm_s"] = time.perf_counter() - t_w
            T.WEBCAM_FRAME = P["webcam"]
            T._CACHE.clear()
            T.SNAPPED.clear()
            T.STAGE.clear()                                           # read_all clears it too; not the last photo's
            P["stage"] = T.STAGE                                      # the reader's own dict
            with lock:
                S.update(phase="live", cur=P, observe=True)
            t0 = time.perf_counter()
            P["t0"] = t0
            frame = cv2.imread(P["photo"])
            groups = T.boxes(frame)
            P["groups"] = groups
            P["detect_t"] = time.perf_counter() - t0
            pick, done, t_skim = T.read_all(frame, groups, req, t0)
            P["all_s"] = time.perf_counter() - t0
            P["skim_t"] = t_skim
            P["done"] = list(done)
            if pick:
                i = pick[0]
                P["pick"] = (i, pick[1])
                P["outline"] = T.SNAPPED.get(i, groups[i].box.poly)
                P["grasp"] = grasp_info(groups[i].box.poly, None, None,
                                        neighbours=[g.box.poly for j, g in enumerate(groups) if j != i],
                                        no_grip=[lab.poly for lab in groups[i].labels])
            got = f"PICK box {pick[0]}" if pick else "no box verified"
            dec = {}
            for _, d, _, _ in done:
                dec[str(d)] = dec.get(str(d), 0) + 1
            S["results"].append(dict(photo=P["name"], request=P["request"], product=P["product"], expected=P["expect"],
                                     got=got, ok=None if P["expect"] == "?" else got == P["expect"],
                                     boxes=len(groups), read=len(done), decisions=dec,
                                     detect_s=round(P["detect_t"], 3), skim_s=round(t_skim, 3) if t_skim else None,
                                     pick_s=round(pick[1], 3) if pick else None, all_s=round(P["all_s"], 3),
                                     discovery=P["disc"]))
            print(f"[{k + 1}/{len(rows)}] {P['name']} \"{P['request']}\": {got}"
                  + (f" in {pick[1]:.2f} s" if pick else "") + f" | {len(groups)} boxes, {len(done)} read, "
                  f"detect {P['detect_t']:.2f} s, all {P['all_s']:.2f} s | expected {P['expect']}", flush=True)
            with lock:
                S["observe"] = False
                S["phase"] = "result"
            wait(a.hold)
            if not a.no_replay and not S["skip"]:
                P["replay_t0"] = time.perf_counter()
                S["phase"] = "replay"
                wait(sum(d for _, d in replay_plan(P)) + 0.3)
                S["phase"] = "result"
                wait(a.hold)
            S["phase"] = "next"
        S["phase"] = "done"
        for pool in (T.PPOOL, T.SKIMPOOL, T.CROPPOOL):
            if pool:
                pool.shutdown()

    def safe_worker():
        try:
            worker()
        except Exception:  # noqa: BLE001 - shown in the window and the console
            import traceback
            S["error"] = traceback.format_exc()
            print(S["error"], flush=True)
            S["phase"] = "done"

    th = threading.Thread(target=safe_worker, daemon=True)
    th.start()

    # ---------------------------------------------------------------- drawing (main thread)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cache = {}

    def text(img, s, x, y, col=WHITE, sc=0.6, th_=1):
        cv2.putText(img, s, (int(x), int(y)), font, sc, col, th_, cv2.LINE_AA)

    def tag(img, s, x, y, col, sc=0.6, th_=2):
        """Text on a dark box, for labels on the photo."""
        (tw, tht), _ = cv2.getTextSize(s, font, sc, th_)
        x, y = int(min(max(6, x), SPLIT - 14 - tw)), int(max(TOP + tht + 6, y))   # inside the photo panel
        cv2.rectangle(img, (x - 4, y - tht - 6), (x + tw + 4, y + 5), (15, 15, 15), -1)
        cv2.putText(img, s, (x, y), font, sc, col, th_, cv2.LINE_AA)

    def photo_base(P):
        key = (P["k"], P["photo"])
        if key not in cache:
            im = P["img"]
            pw, ph = SPLIT - 20, H - TOP - CAP - 20
            s = min(pw / im.shape[1], ph / im.shape[0])
            small = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)),
                               interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
            ox, oy = 10 + (pw - small.shape[1]) // 2, TOP + 10 + (ph - small.shape[0]) // 2
            cache.clear()
            cache[key] = (small, s, ox, oy)
        return cache[key]

    def pts(poly, s, ox, oy):
        return np.rint(np.asarray(poly, dtype=np.float32) * s + (ox, oy)).astype(np.int32)

    def state_at(P, t):
        """What the reader had done t seconds after the photo was read (from the recorded times)."""
        st = {"boxes": P["detect_t"] is not None and t >= P["detect_t"]}
        stage = P["stage"]
        sk = P["skim_t"] if P["skim_t"] is not None else stage.get("skim_s")
        st["skim"] = sk is not None and t >= sk
        order = stage.get("focus_list") or []
        st["focus"] = list(order) if st["skim"] else []
        hits, names = stage.get("hits") or [], stage.get("name_seen") or []
        st["pointed"] = {i for i in range(len(hits)) if hits[i] or (i < len(names) and names[i])} if st["skim"] else set()
        reading = set()
        for bt, ids in list(P["batches"]):
            if t >= bt:
                reading |= set(ids)
        done = P["done"] if P["done"] is not None else list(P["done_ref"])
        st["done"] = {}
        for i, d, dt, r in done:
            if dt <= t:
                st["done"][i] = (str(d), r, dt)
        st["log"] = sorted(((dt, i, d, r) for i, (d, r, dt) in st["done"].items()), reverse=True)
        st["pick"] = P["pick"] if P["pick"] and t >= P["pick"][1] else None
        # after the PICK the reads not started are dropped (--stop-at-pick): no longer shown as being read
        st["reading"] = set() if st["pick"] else reading - set(st["done"])
        return st

    def put_photo(cv, P, dim=1.0):
        small, s, ox, oy = photo_base(P)
        cv[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small if dim >= 1 else (small * dim).astype(np.uint8)
        return small, s, ox, oy

    def spotlight(cv, P, poly, dim=0.28):
        """The photo dark except inside poly (photo pixels)."""
        small, s, ox, oy = photo_base(P)
        mask = np.zeros(small.shape[:2], np.uint8)
        cv2.fillPoly(mask, [pts(poly, s, 0, 0)], 255)
        mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
        dark = (small * dim).astype(np.uint8)
        cv[oy:oy + small.shape[0], ox:ox + small.shape[1]] = np.where(mask[..., None] > 0, small, dark)

    def caption(cv, step, title, line, col):
        y0 = H - CAP
        cv2.rectangle(cv, (0, y0), (SPLIT, H), (30, 30, 30), -1)
        text(cv, step, 16, y0 + 42, col, 1.2, 3)
        text(cv, title, 64, y0 + 28, col, 0.75, 2)
        text(cv, line[:118], 64, y0 + 54, WHITE, 0.55, 1)

    def draw_grasp(cv, P, s, ox, oy, frac=1.0, th_=3):
        g = P["grasp"]
        if not g:
            return
        for qq in g.get("no_grip_px") or []:
            cv2.polylines(cv, [pts(qq, s, ox, oy)], True, RED, 2, cv2.LINE_AA)
        cx, cy = g["center_px"]
        ang = np.radians(g["angle_deg"])
        dx, dy = np.sin(ang) * g["spine_length_px"] / 2 * frac, np.cos(ang) * g["spine_length_px"] / 2 * frac
        cv2.line(cv, (int((cx - dx) * s + ox), int((cy - dy) * s + oy)), (int((cx + dx) * s + ox), int((cy + dy) * s + oy)),
                 YELLOW, th_, cv2.LINE_AA)
        cv2.circle(cv, (int(cx * s + ox), int(cy * s + oy)), 7, YELLOW, -1, cv2.LINE_AA)

    def draw_result(cv, P):
        """The PICK made plain: the photo dark, the PICK box bright with a thick green outline. Nothing else."""
        if P["pick"]:
            i, tp = P["pick"]
            outline = P["outline"] if P["outline"] is not None else P["groups"][i].box.poly
            spotlight(cv, P, outline)
            small, s, ox, oy = photo_base(P)
            q = pts(outline, s, ox, oy)
            cv2.polylines(cv, [q], True, (0, 0, 0), 11, cv2.LINE_AA)
            cv2.polylines(cv, [q], True, GREEN, 6, cv2.LINE_AA)
            top = q[np.argmin(q[:, 1])]
            tag(cv, f"PICK  box {i}", top[0] - 40, top[1] - 14, GREEN, 0.9, 2)
            caption(cv, "", f"PICK box {i} in {tp:.2f} s", f"\"{P['request']}\"  -  {P['name']}", GREEN)
        else:
            put_photo(cv, P, 0.55)
            small, s, ox, oy = photo_base(P)
            tag(cv, "no box verified", ox + 30, oy + 60, ORANGE, 1.2, 3)
            caption(cv, "", f"no box verified ({P['all_s']:.2f} s)",
                    f"\"{P['request']}\": no box had two sources that agree (as for a product not on the shelf)", ORANGE)

    def draw_live(cv, P, t):
        """Brief: thin outlines, the boxes being read, the decisions; no labels or numbers."""
        put_photo(cv, P)
        small, s, ox, oy = photo_base(P)
        if P["groups"] is None or t < (P["detect_t"] or 0):
            caption(cv, "", "reading the photo ...", f"\"{P['request']}\"", YELLOW)
            return None
        st = state_at(P, t)
        pulse = 1 + int((time.time() * 4) % 2)
        for i, g in enumerate(P["groups"]):
            d = st["done"].get(i)
            col, w = (DEC_COL.get(d[0], GREY), 2) if d else ((ORANGE, 1 + pulse) if i in st["reading"] else (CYAN, 1))
            cv2.polylines(cv, [pts(g.box.poly, s, ox, oy)], True, col, w, cv2.LINE_AA)
        caption(cv, "", "live", f"\"{P['request']}\"  -  {len(P['groups'])} boxes, {len(st['done'])} read"
                + (f", {len(st['reading'])} being read" if st["reading"] else ""), RED)
        return st

    def draw_replay(cv, P, rt):
        """The read again, step by step, from its recorded times."""
        plan = replay_plan(P)
        acc, seg, p = 0.0, plan[-1][0], 1.0
        for name, dur in plan:
            if rt < acc + dur:
                seg, p = name, (rt - acc) / dur
                break
            acc += dur
        small, s, ox, oy = photo_base(P)
        groups = P["groups"]
        n = len(groups)
        order_x = sorted(range(n), key=lambda i: float(groups[i].box.poly[:, 0].mean()))
        end = (P["pick"][1] if P["pick"] else P["all_s"]) or 0.5
        start = P["skim_t"] if P["skim_t"] is not None else P["detect_t"]
        if seg == "detect":
            t, st = P["detect_t"], None
        elif seg == "skim":
            t = P["skim_t"]
        elif seg == "read":
            t = start + (end - start) * p
        else:
            t = 1e9
        st = state_at(P, t if seg != "detect" else (P["detect_t"] or 0))
        dim = 0.35 if seg in ("decide", "grasp") else 1.0
        put_photo(cv, P, dim)
        if seg in ("decide", "grasp") and P["pick"]:
            outline = P["outline"] if P["outline"] is not None else groups[P["pick"][0]].box.poly
            spotlight(cv, P, outline, 0.35)
        shown = order_x[:max(1, math.ceil(p * n))] if seg == "detect" else list(range(n))
        focus_rank = {i: r for r, i in enumerate(st["focus"])}
        n_focus = math.ceil(p * len(st["focus"])) if seg == "skim" else len(st["focus"])
        for i in shown:
            g = groups[i]
            q = pts(g.box.poly, s, ox, oy)
            d = st["done"].get(i) if seg not in ("detect", "skim") else None
            if seg in ("decide", "grasp"):
                if P["pick"] and i == P["pick"][0]:
                    continue
                col, w = ((DEC_COL.get(d[0], GREY) if d else (90, 80, 40)), 1)
            elif d:
                col, w = DEC_COL.get(d[0], GREY), 3 if d[0] == "match" else 2
            elif seg == "read" and i in st["reading"]:
                col, w = ORANGE, 2 + int((time.time() * 5) % 2)
            elif i in focus_rank and focus_rank[i] < n_focus:
                col, w = YELLOW, 3
            else:
                col, w = CYAN, 2 if seg == "detect" else 1
            cv2.polylines(cv, [q], True, col, w, cv2.LINE_AA)
            if seg == "detect":
                for lab in g.labels:
                    cv2.polylines(cv, [pts(lab.poly, s, ox, oy)], True, WHITE, 1, cv2.LINE_AA)
            if seg in ("detect", "skim", "read"):
                top = q[np.argmin(q[:, 1])]
                text(cv, str(i), top[0] - 6, max(TOP + 14, top[1] - 5), col, 0.5, 1)
            if seg == "skim" and i in focus_rank and focus_rank[i] < n_focus:
                bot = q[np.argmax(q[:, 1])]
                tag(cv, f"#{focus_rank[i] + 1}", bot[0] - 14, min(H - CAP - 8, bot[1] + 22), YELLOW, 0.5, 1)
            if seg == "read" and d:
                bot = q[np.argmax(q[:, 1])]
                tag(cv, DEC_TAG.get(d[0], d[0]), bot[0] - 24, min(H - CAP - 8, bot[1] + 22), col, 0.5, 1)
        req = P["request"]
        if seg == "detect":
            caption(cv, "1", "DETECT  model B (YOLO26s-OBB) on two views",
                    f"{len(shown)}/{n} boxes, each with its size / expiry labels (white)  -  {P['detect_t']:.2f} s "
                    "after the photo was read", CYAN)
        elif seg == "skim":
            caption(cv, "2", "SKIM  one quick read of every box sets the order",
                    f"{len(st['pointed'])} boxes point at \"{req}\" -> {len(st['focus'])} to read (#1 first), the rest "
                    f"skipped  -  {P['skim_t']:.2f} s", YELLOW)
        elif seg == "read":
            caption(cv, "3", f"READ  4 outlines per box, text finder + reader  (slow motion, t = {t:.2f} s)",
                    f"{len(st['done'])} decided: green = both sources agree, magenta = one source, grey = another "
                    f"product / size; orange = being read", ORANGE)
        elif seg == "decide":
            if P["pick"]:
                i, tp = P["pick"]
                why = (st["done"].get(i, ("", "", 0))[1] or "")
                small, s, ox, oy = photo_base(P)
                outline = P["outline"] if P["outline"] is not None else groups[i].box.poly
                q = pts(outline, s, ox, oy)
                w = 4 + int(3 * abs(math.sin(time.time() * 4)))
                cv2.polylines(cv, [q], True, GREEN, w, cv2.LINE_AA)
                caption(cv, "4", f"DECIDE  PICK box {i} at {tp:.2f} s  (first box with two agreeing sources)",
                        f"why: {why}", GREEN)
            else:
                caption(cv, "4", f"DECIDE  no box verified ({P['all_s']:.2f} s)",
                        "no box had two independent sources agreeing on the request: no PICK", ORANGE)
        elif seg == "grasp":
            i = P["pick"][0]
            small, s, ox, oy = photo_base(P)
            outline = P["outline"] if P["outline"] is not None else groups[i].box.poly
            cv2.polylines(cv, [pts(outline, s, ox, oy)], True, GREEN, 4, cv2.LINE_AA)
            draw_grasp(cv, P, s, ox, oy, frac=min(1.0, p * 1.6))
            g = P["grasp"]
            caption(cv, "5", "GRASP  for the arm (pixels; with a depth image also xyz, normal, point cloud)",
                    f"centre {g['center_px']} px, angle {g['angle_deg']} deg, spine {g['spine_width_px']:.0f} x "
                    f"{g['spine_length_px']:.0f} px; red = labels / barcode, not to grip", YELLOW)
        return st, seg

    def graph(cv, x, y, w, h, key_cols, ymax, title, unit, hist, now):
        cv2.rectangle(cv, (x, y), (x + w, y + h), (70, 70, 70), 1)
        span = 90.0
        cv2.line(cv, (x, y + h // 2), (x + w, y + h // 2), (55, 55, 55), 1)
        cur = []
        for key, col in key_cols:
            p = [(int(x + w - (now - s_["t"]) / span * w), int(y + h - min(s_[key], ymax) / ymax * h))
                 for s_ in hist if now - s_["t"] <= span]
            if len(p) > 1:
                cv2.polylines(cv, [np.array(p, np.int32)], False, col, 2, cv2.LINE_AA)
            if hist:
                cur.append((hist[-1][key], col))
        text(cv, title, x + 6, y + 18, WHITE, 0.5)
        xx = x + w - 10
        for v, col in reversed(cur):
            s_ = f"{v:.1f}{unit}" if unit != "%" else f"{v:.0f}%"
            (tw, _), _ = cv2.getTextSize(s_, font, 0.55, 1)
            xx -= tw + 12
            text(cv, s_, xx, y + 18, col, 0.55)

    def right_panel(cv, P, st, phase):
        x0 = SPLIT + 14
        y = TOP + 32

        def step(n, name, status, col, detail=""):
            nonlocal y
            text(cv, f"{n}", x0, y, col, 0.6, 2)
            text(cv, name, x0 + 28, y, col, 0.6, 1 if col == GREY else 2)
            text(cv, status, x0 + 250, y, col, 0.55)
            if detail:
                y += 22
                text(cv, detail[:66], x0 + 28, y, (200, 200, 200), 0.47)
            y += 30

        load = S["load_s"]
        step(0, "load models", f"{load:.1f} s" if load else f"{time.perf_counter() - S['t_load0']:.1f} s ...",
             GREEN if load else YELLOW, f"model B + {S.get('procs', '?')} OCR processes on {S.get('device', '...')}")
        if P is None:
            return
        if P.get("disc") is not None or phase == "discover":
            dd = P.get("disc")
            if dd:
                ch = dd["chosen"]
                step("-", "request from file name", "", GREEN if ch else ORANGE,
                     (f"{dd['product_from_name'] or 'no catalogue product'}: {dd['two_source_boxes']} boxes read "
                      f"with two sources -> \"{P['request']}\"" if ch else P["note"] or "no request"))
            else:
                n = len(P["disc_groups"]) if P.get("disc_groups") is not None else 0
                step("-", "request from file name", f"{P['disc_n']}/{n} read", YELLOW,
                     f"untimed: every box read once ({P['product'] or '?'})")
        if P.get("t0") is None:
            if phase == "warm-up":
                step(1, "warm-up", "untimed, once", YELLOW)
            return
        det = P["detect_t"]
        done_det = det is not None
        step(1, "detect boxes", f"{det:.2f} s" if done_det else "...", GREEN if done_det else YELLOW,
             f"{len(P['groups'])} boxes" if done_det and P["groups"] is not None else "")
        fin = P["all_s"] is not None
        sk = P["skim_t"] if P["skim_t"] is not None else P["stage"].get("skim_s")
        step(2, "skim (order)", f"{sk:.2f} s" if sk is not None else "...", GREEN if sk is not None else YELLOW,
             f"{len(P['stage'].get('focus_list') or [])} boxes chosen to be read" if sk is not None else "")
        nd = len(P["done"]) if P["done"] is not None else len(P["done_ref"])
        step(3, "read (OCR)", f"{nd} read", GREEN if fin else YELLOW,
             "text finder + reader on the GPU" if S.get("device") != "CPU" else "text finder + reader on the CPU")
        if fin and P["pick"]:
            step(4, "decide", f"PICK box {P['pick'][0]}  {P['pick'][1]:.2f} s", GREEN)
        elif fin:
            step(4, "decide", f"no box verified  {P['all_s']:.2f} s", ORANGE)
        else:
            step(4, "decide", "...", YELLOW)
        if fin and P["grasp"]:
            g = P["grasp"]
            step(5, "grasp", "", GREEN, f"centre {g['center_px']} px, angle {g['angle_deg']} deg")
        if st is not None and phase == "replay" and st["log"]:
            y += 4
            text(cv, "decisions (time since the photo was read):", x0, y, WHITE, 0.5)
            y += 22
            for dt, i, d, r in st["log"][:6]:
                text(cv, f"{dt:5.2f} s  box {i:<3d} {DEC_TAG.get(d, d):<9s}", x0, y, DEC_COL.get(d, GREY), 0.47)
                text(cv, (r or "")[:40], x0 + 250, y, (190, 190, 190), 0.42)
                y += 20

    def summary_overlay(cv):
        res = S["results"]
        ov = cv.copy()
        cv2.rectangle(ov, (20, TOP + 10), (SPLIT - 10, H - 20), (18, 18, 18), -1)
        cv[:] = cv2.addWeighted(ov, 0.92, cv, 0.08, 0)
        npk = sum(1 for r in res if str(r["got"]).startswith("PICK"))
        text(cv, f"{len(res)} photos: PICK on {npk}   (q / Esc to close)", 40, TOP + 46, WHITE, 0.8, 2)
        per_col = 22
        for j, r in enumerate(res):
            col_x = 40 + (j // per_col) * 620
            yy = TOP + 86 + (j % per_col) * 38
            mark = "-" if r["ok"] is None else ("OK" if r["ok"] else "X")
            got = str(r["got"])
            col = GREEN if got.startswith("PICK") and r["ok"] is not False else (RED if r["ok"] is False else ORANGE)
            tm = f"{r['pick_s']:.2f} s" if r.get("pick_s") else (f"{r['all_s']:.2f} s" if r.get("all_s") else "")
            name = r["photo"].replace("main__", "")[:26]
            text(cv, f"{mark:2s} {name:26s} {got[:24]:24s} {tm}", col_x, yy, col, 0.5, 1)
            if r.get("request"):
                text(cv, f"   \"{r['request']}\"", col_x, yy + 16, (170, 170, 170), 0.42, 1)

    def frame_draw():
        cv = np.full((H, W, 3), 22, np.uint8)
        P = S.get("cur")
        phase = S["phase"]
        st, mode = None, ""
        if P is not None and P.get("img") is not None:
            if phase == "discover":
                put_photo(cv, P, 0.6)
                small, s, ox, oy = photo_base(P)
                if P.get("disc_groups") is not None:
                    for g in P["disc_groups"]:
                        cv2.polylines(cv, [pts(g.box.poly, s, ox, oy)], True, CYAN, 1, cv2.LINE_AA)
                n = len(P["disc_groups"]) if P.get("disc_groups") is not None else 0
                caption(cv, "", f"finding the request from the file name ({P['product'] or 'no catalogue product'})",
                        f"untimed, every box read once: {P['disc_n']}/{n}", YELLOW)
                mode = "SETUP"
            elif phase == "norequest":
                put_photo(cv, P, 0.5)
                small, s, ox, oy = photo_base(P)
                tag(cv, "no request for this photo", ox + 30, oy + 60, ORANGE, 1.1, 2)
                caption(cv, "", P["note"], f"{P['name']}: the timed read needs a request", ORANGE)
                mode = "SKIPPED"
            elif phase == "warm-up" or P.get("t0") is None:
                put_photo(cv, P, 0.5)
                caption(cv, "", "warm-up (untimed, once) ...", "", YELLOW)
            elif phase == "live":
                st = draw_live(cv, P, time.perf_counter() - P["t0"])
                mode = "LIVE"
            elif phase == "replay" and P.get("replay_t0"):
                st, seg = draw_replay(cv, P, time.perf_counter() - P["replay_t0"])
                mode = "REPLAY slow"
            else:
                draw_result(cv, P)
                mode = "RESULT"
        else:
            text(cv, "loading the models and starting the OCR processes ...", 60, 300, YELLOW, 1.1, 2)
        cv2.rectangle(cv, (0, 0), (W, TOP - 6), (45, 45, 45), -1)
        if P is not None:
            text(cv, f"photo {P['k'] + 1}/{S['n']}  {P['name']}", 14, 26, WHITE, 0.7, 2)
            text(cv, f"request \"{P['request'] or '...'}\"" + ("  (webcam still)" if P["webcam"] else ""), 14, 50,
                 YELLOW, 0.6, 1)
            if P["expect"] != "?":
                text(cv, f"expected: {P['expect']}", 820, 50, (200, 200, 200), 0.55)
        else:
            text(cv, "Mackay vision kit - live view", 14, 36, WHITE, 0.8, 2)
        if mode:
            col = {"LIVE": RED, "REPLAY slow": ORANGE, "RESULT": GREEN}.get(mode, YELLOW)
            cv2.rectangle(cv, (W - 330, 10), (W - 14, 50), col, 2)
            text(cv, mode, W - 318, 38, col, 0.8, 2)
        if S["pause"]:
            text(cv, "PAUSED (space)", W - 560, 38, ORANGE, 0.7, 2)
        right_panel(cv, P, st, phase)
        hist = list(mon.hist)
        now = time.time() - mon.t0
        gy, gh, gw, gx = 600, 100, W - SPLIT - 28, SPLIT + 14
        text(cv, f"resources, last 90 s  ({mon.name or 'no NVIDIA GPU'}, {mon.ncpu} CPU threads)", gx, gy - 12,
             WHITE, 0.5)
        graph(cv, gx, gy, gw, gh, [("cpu", (230, 150, 80)), ("cpu_kit", ORANGE)], 100, "CPU % (PC, kit)", "%", hist, now)
        graph(cv, gx, gy + gh + 8, gw, gh, [("gpu", GREEN)], 100, "GPU %", "%", hist, now)
        graph(cv, gx, gy + 2 * (gh + 8), gw, gh, [("vram_gb", MAGENTA)], max(1.0, mon.gpu["tot"] / 1024),
              "GPU memory GB", " GB", hist, now)
        graph(cv, gx, gy + 3 * (gh + 8), gw, gh, [("ram_gb", (230, 150, 80)), ("ram_kit_gb", ORANGE)],
              max(8.0, mon.ram_total), "RAM GB (PC, kit)", " GB", hist, now)
        if S.get("error"):
            cv2.rectangle(cv, (40, 140), (SPLIT - 30, 600), (20, 20, 60), -1)
            text(cv, "ERROR (also in the console):", 60, 180, RED, 0.8, 2)
            for j, line in enumerate(S["error"].strip().splitlines()[-14:]):
                text(cv, line[:110], 60, 215 + 26 * j, WHITE, 0.5)
        elif phase == "done" and S["results"]:
            summary_overlay(cv)
        return cv, P, phase

    cv2.namedWindow("Mackay live view", cv2.WINDOW_NORMAL)
    try:
        import ctypes
        sw, sh = ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
        sc = min((sw - 40) / W, (sh - 120) / H, 1.4)
        cv2.resizeWindow("Mackay live view", int(W * sc), int(H * sc))
        cv2.moveWindow("Mackay live view", 10, 10)
    except Exception:  # noqa: BLE001
        pass
    vid = cv2.VideoWriter(os.path.join(out, "session.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 720))
    last_v = 0.0
    last_phase = None
    while True:
        cv, P, phase = frame_draw()
        cv2.imshow("Mackay live view", cv)
        now = time.perf_counter()
        if vid is not None and now - last_v >= 0.1:
            vid.write(cv2.resize(cv, (1280, 720), interpolation=cv2.INTER_AREA))
            last_v = now
        if P is not None and phase == "result" and last_phase == "result" and not P["saved"]:
            cv2.imwrite(os.path.join(out, f"{P['k'] + 1}_{os.path.splitext(P['name'])[0]}.png"), cv)
            P["saved"] = True
        last_phase = phase
        key = cv2.waitKey(30) & 0xFF
        closed = cv2.getWindowProperty("Mackay live view", cv2.WND_PROP_VISIBLE) < 1
        if key in (ord("q"), 27) or closed:
            if phase == "done" or closed or S["stop"]:
                break
            S["stop"] = True               # after the photo being read
        elif key == ord(" "):
            S["pause"] = not S["pause"]
        elif key == ord("n"):
            S["skip"] = True
        if phase == "done" and not S.get("summary_written") and mon.all:
            json.dump(dict(device=S.get("device"), procs=S.get("procs"), load_s=S["load_s"], warm_up_s=S["warm_s"],
                           results=S["results"]), open(os.path.join(out, "summary.json"), "w", encoding="utf-8"),
                      indent=1, default=str)
            with open(os.path.join(out, "samples.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(mon.all[0]))
                w.writeheader()
                w.writerows(mon.all)
            cv2.imwrite(os.path.join(out, "summary.png"), cv)
            vid.release()                   # the video complete now, also if the window is then killed
            vid = None
            S["summary_written"] = True
            print(f"-> {out}", flush=True)
        if S["stop"] and phase == "done" and S.get("summary_written"):
            break
    if vid is not None:
        vid.release()
    cv2.destroyAllWindows()
    th.join(timeout=30)


if __name__ == "__main__":
    main()
