"""Live monitor: runs the Mackay kit on the example photos (or one photo) and shows, every 0.5 s, what the PC is
doing (CPU, RAM, GPU, VRAM, power, temperature) next to the kit's own output. At the end: one summary per photo
(detection -> reading -> decision -> grasp), a CSV of every sample and a chart, in kit\\output\\live_<time>\\.
Written 15 Dec 2026 on a Windows desktop (RTX 5060 Ti) to see where the time goes: it showed the OCR on the CPU.
After 1_SETUP.bat:

    kit\\5_MONITOR.bat                                        the 6 example photos, a check mark for each right result
    kit\\5_MONITOR.bat PHOTO "REQUEST" [--webcam] [--procs 4]  one photo; the options go to run.py
    (Linux: kit/venv/bin/python kit/monitor_run.py)
"""
import csv
import datetime
import json
import os
import re
import subprocess
import sys
import threading
import time

import psutil

os.system("")  # turn on ANSI colours in the Windows console
_here = os.path.dirname(os.path.abspath(__file__))
KIT = next((d for d in (_here, os.path.join(_here, "kit")) if os.path.isfile(os.path.join(d, "run.py"))),
           r"C:\mackay\kit")   # in kit\ (the repo), or next to it
PY = os.path.join(KIT, "venv", "Scripts", "python.exe") if os.name == "nt" else os.path.join(KIT, "venv", "bin", "python")
E = os.path.join(KIT, "example_photos")
EXAMPLES = [  # photo, request, extra args, expected result
    ("task1_drive_SeQuentPleaseNEO.jpg", "Braun, DCB, 2.75mm, 30mm", [], "PICK box 1"),
    ("task1_mentor_photo.jpg", "Braun, DCB, 2.75mm, 30mm", [], "PICK box 4"),
    ("task2_drive_Chroma.jpg", "Chroma, 2.75 , 33", [], "PICK box 17"),
    ("task3_shelf_K04.png", "essential pro 3 x 40", ["--webcam"], "PICK box 3"),
    ("task3_shelf_K10.png", "angiolite 4 x 19", ["--webcam"], "PICK box 6"),
    ("task3_shelf_K10.png", "angiolite 4 x 29", ["--webcam"], "no box verified"),
]
NOISE = re.compile(r"registered at|fallthrough|Failed to load cu|onnxruntime\.ai|path with|full path|"
                   r"does not support CUDA 12|compatible with onnxruntime-gpu|\[RapidOCR\]|^\s*$")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
C = {"g": "\x1b[92m", "y": "\x1b[93m", "c": "\x1b[96m", "r": "\x1b[91m", "d": "\x1b[90m", "b": "\x1b[1m", "0": "\x1b[0m"}

stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = os.path.join(KIT, "output", f"live_{stamp}")
os.makedirs(OUT, exist_ok=True)
logf = open(os.path.join(OUT, "monitor_log.txt"), "w", encoding="utf-8")
lock = threading.Lock()
T0 = time.time()


def say(s=""):
    with lock:
        print(s, flush=True)
        logf.write(ANSI.sub("", s) + "\n")
        logf.flush()


def bar(pct, n=12, col="c"):
    k = max(0, min(n, round(pct / 100 * n)))
    return f"{C[col]}{'█' * k}{C['d']}{'░' * (n - k)}{C['0']}"


# --- GPU: one nvidia-smi streaming every 250 ms -------------------------------------------------------------------
gpu = {"util": 0.0, "mem": 0.0, "memtot": 1.0, "pwr": 0.0, "temp": 0.0, "name": ""}
try:
    gpu["name"] = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                                 text=True, timeout=20).stdout.strip()
except (OSError, subprocess.SubprocessError):
    pass


def gpu_reader():
    try:
        p = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,"
                              "temperature.gpu", "--format=csv,noheader,nounits", "-lms", "250"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    except OSError:
        return
    for line in p.stdout:
        try:
            u, m, mt, pw, t = [float(x) for x in line.split(",")]
            gpu.update(util=u, mem=m, memtot=mt, pwr=pw, temp=t)
        except ValueError:
            pass


if gpu["name"]:
    threading.Thread(target=gpu_reader, daemon=True).start()

# --- samples --------------------------------------------------------------------------------------------------------
samples = []  # t, run, cpu_total, cpu_kit, ram_used_gb, ram_kit_gb, gpu_util, vram_gb, power_w, temp_c, n_procs
events = []   # t, run, label
NCPU = psutil.cpu_count()
RAMTOT = psutil.virtual_memory().total / 2**30
psutil.cpu_percent(None)


def sample(run_i, tree, procs):
    """One sample; tree = the kit process (or None), procs = dict pid -> Process already primed."""
    kit_cpu = kit_ram = 0.0
    if tree is not None:
        try:
            members = [tree] + tree.children(recursive=True)
        except psutil.Error:
            members = []
        for p in members:
            try:
                if p.pid not in procs:
                    procs[p.pid] = p
                    p.cpu_percent(None)
                    continue
                kit_cpu += procs[p.pid].cpu_percent(None)
                kit_ram += procs[p.pid].memory_info().rss
            except psutil.Error:
                pass
        n = len(members)
    else:
        n = 0
    vm = psutil.virtual_memory()
    s = dict(t=round(time.time() - T0, 2), run=run_i, cpu_total=psutil.cpu_percent(None),
             cpu_kit=round(kit_cpu / NCPU, 1), ram_used_gb=round(vm.used / 2**30, 2),
             ram_kit_gb=round(kit_ram / 2**30, 2), gpu_util=gpu["util"], vram_gb=round(gpu["mem"] / 1024, 2),
             power_w=gpu["pwr"], temp_c=gpu["temp"], n_procs=n)
    samples.append(s)
    with open(os.path.join(OUT, "samples.csv"), "a", newline="", encoding="utf-8") as f:  # kept even on a crash
        w = csv.DictWriter(f, fieldnames=list(s))
        if len(samples) == 1:
            w.writeheader()
        w.writerow(s)
    return s


def show(s, t_run):
    say(f"{C['d']}{t_run:6.1f}s{C['0']}  CPU {bar(s['cpu_total'])} {s['cpu_total']:3.0f}% "
        f"{C['d']}(kit {s['cpu_kit']:3.0f}%, {s['n_procs']:2d} proc){C['0']}  "
        f"RAM {s['ram_used_gb']:4.1f}/{RAMTOT:.0f} GB {C['d']}(kit {s['ram_kit_gb']:3.1f}){C['0']}  "
        f"GPU {bar(s['gpu_util'], col='g')} {s['gpu_util']:3.0f}%  "
        f"VRAM {s['vram_gb']:4.1f}/{gpu['memtot'] / 1024:.0f} GB  {s['power_w']:4.0f} W {s['temp_c']:2.0f}°C")


def run_one(i, n, photo, request, extra, expect):
    name = os.path.basename(photo)
    out = os.path.join(OUT, f"{i}_{os.path.splitext(name)[0]}")
    say()
    say(f"{C['b']}{C['y']}━━━ [{i}/{n}] {name}  |  request \"{request}\" {' '.join(extra)}{C['0']}")
    say(f"{C['d']}expected: {expect}{C['0']}")
    events.append((round(time.time() - T0, 2), i, f"start {i}"))
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    p = subprocess.Popen([PY, "run.py", photo, request, "--out", out] + extra, cwd=KIT, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                         errors="replace")
    t_start = time.time()
    got = {"line": ""}

    def reader():
        for line in p.stdout:
            # the OCR processes' onnxruntime warnings arrive as UTF-16 (NUL between letters): not the kit's output
            if "\x00" in line:
                continue
            line = line.rstrip()
            if NOISE.search(line) or "onnxruntime" in line or line.strip() in ("\x1b[m", "[m"):
                continue
            t = time.time() - t_start
            col = "g" if " PICK " in line else ("r" if "Error" in line or "Traceback" in line else "c")
            say(f"{C['d']}{t:6.1f}s{C['0']}  {C[col]}▶ {line}{C['0']}")
            if line.startswith("loaded in"):
                events.append((round(time.time() - T0, 2), i, "model loaded"))
            if line.startswith("request "):
                events.append((round(time.time() - T0, 2), i, "decision"))
                got["line"] = line

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    tree = psutil.Process(p.pid)
    procs = {}
    first = len(samples)
    while p.poll() is None:
        time.sleep(0.5)
        if p.poll() is None:
            show(sample(i, tree, procs), time.time() - t_start)
    th.join(timeout=5)
    wall = time.time() - t_start
    events.append((round(time.time() - T0, 2), i, f"end {i}"))
    run_s = samples[first:]
    return summarize(i, name, request, expect, out, p.returncode, wall, run_s, got["line"])


def summarize(i, name, request, expect, out, rc, wall, run_s, line):
    res = {}
    try:
        res = json.load(open(os.path.join(out, "result.json"), encoding="utf-8"))
    except (OSError, ValueError):
        pass
    decision = "no box verified"
    if res.get("decision") == "PICK" and res.get("pick"):
        decision = f"PICK box {res['pick']['box']}"
    elif rc != 0:
        decision = f"CRASH (exit {rc})"
    ok = decision == expect
    ts = {k: (v or 0) for k, v in (res.get("time_s") or {}).items()}  # pick is null when nothing is picked
    boxes = res.get("boxes", [])
    counts = {}
    for b in boxes:
        counts[b.get("decision") or "?"] = counts.get(b.get("decision") or "?", 0) + 1
    peak = lambda k: max((s[k] for s in run_s), default=0)  # noqa: E731
    say(f"{C['b']}── summary [{i}] {name}{C['0']}")
    say(f"   1 detect   {len(boxes)} boxes in {ts.get('detect', 0):.2f} s on {res.get('device', '?')}")
    say(f"   2-3 read   {', '.join(f'{v} {k}' for k, v in sorted(counts.items()))}"
        f"   ({res.get('ocr_processes', '?')} OCR processes, {ts.get('all_boxes_read', 0):.2f} s)")
    pk = res.get("pick") or {}
    if pk:
        cr = pk.get("crops", {})
        say(f"   4 decide   {C['g']}{decision}{C['0']}  reason: {pk.get('reason')}  score {pk.get('score')}")
        say(f"   5 crops    product '{cr.get('product_name')}', brand '{cr.get('brand_name')}', "
            f"detail '{cr.get('detail_text')}', barcode {cr.get('barcode')}")
        g = res.get("grasp") or {}
        say(f"   6 grasp    centre {g.get('center_px')} px, angle {g.get('angle_deg')}°, "
            f"spine {g.get('spine_width_px')} x {g.get('spine_length_px')} px")
    else:
        say(f"   4 decide   {C['y']}{decision}{C['0']}")
    say(f"   time       PICK {ts.get('pick', 0):.2f} s | model load {ts.get('model_load', 0):.1f} s | "
        f"warm-up {ts.get('warm_up', 0):.1f} s | whole process {wall:.1f} s")
    say(f"   peak       CPU {peak('cpu_total'):.0f}% (kit {peak('cpu_kit'):.0f}%) | kit RAM {peak('ram_kit_gb'):.1f} GB"
        f" | GPU {peak('gpu_util'):.0f}% | VRAM {peak('vram_gb'):.1f} GB | {peak('power_w'):.0f} W "
        f"| {peak('temp_c'):.0f}°C")
    verdict = (C['c'] + decision) if expect == "?" else (C['g'] + '✓ as expected' if ok else C['r'] + '✗ expected ' + expect)
    say(f"   result     {verdict}{C['0']}   -> {out}")
    return dict(i=i, name=name, request=request, expect=expect, got=decision, ok=ok,
                pick_s=ts.get("pick"), wall=round(wall, 1), peak_cpu=peak("cpu_total"),
                peak_gpu=peak("gpu_util"), peak_vram=peak("vram_gb"), peak_ram_kit=peak("ram_kit_gb"), out=out)


def chart(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = [s["t"] for s in samples]
    fig, ax = plt.subplots(4, 1, figsize=(15, 10), sharex=True)
    ax[0].plot(t, [s["cpu_total"] for s in samples], label="CPU whole PC", color="#4C78A8")
    ax[0].plot(t, [s["cpu_kit"] for s in samples], label="CPU kit processes", color="#F58518")
    ax[0].set_ylabel("CPU %"); ax[0].set_ylim(0, 105)
    ax[1].plot(t, [s["gpu_util"] for s in samples], color="#54A24B"); ax[1].set_ylabel("GPU %"); ax[1].set_ylim(0, 105)
    ax[2].plot(t, [s["vram_gb"] for s in samples], color="#B279A2")
    ax[2].axhline(gpu["memtot"] / 1024, color="#B279A2", ls=":", lw=1)
    ax[2].set_ylabel("VRAM GB")
    ax[3].plot(t, [s["ram_used_gb"] for s in samples], label="RAM whole PC", color="#4C78A8")
    ax[3].plot(t, [s["ram_kit_gb"] for s in samples], label="RAM kit processes", color="#F58518")
    ax[3].set_ylabel("RAM GB"); ax[3].set_xlabel("seconds since start")
    starts = {r: tt for tt, r, lab in events if lab.startswith("start")}
    ends = {r: tt for tt, r, lab in events if lab.startswith("end")}
    for r in results:
        a, b = starts.get(r["i"]), ends.get(r["i"])
        for k, axx in enumerate(ax):
            axx.axvspan(a, b, color="#EEEEEE" if r["i"] % 2 else "#F7F7F7", zorder=0)
        ax[0].text((a + b) / 2, 102, f"{r['i']}: {r['got']}", ha="center", va="bottom", fontsize=8)
    for tt, r, lab in events:
        if lab in ("model loaded", "decision"):
            for axx in ax:
                axx.axvline(tt, color="#888888" if lab == "model loaded" else "#2CA02C", lw=0.8, ls="--")
    ax[0].legend(loc="upper right", fontsize=8); ax[3].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"Mackay kit on {gpu['name'] or 'CPU'} — grey dashed: model loaded, green dashed: decision", y=0.995)
    fig.tight_layout()
    p = os.path.join(OUT, "resources.png")
    fig.savefig(p, dpi=110)
    return p


def main():
    if len(sys.argv) >= 3:
        runs = [(os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3:], "?")]   # run.py runs inside kit\
    else:
        runs = [(os.path.join(E, a), b, c, d) for a, b, c, d in EXAMPLES]
    say(f"{C['b']}Mackay kit — live run with resource monitor{C['0']}   {gpu['name'] or 'no NVIDIA GPU'}, "
        f"{NCPU} CPU threads, {RAMTOT:.0f} GB RAM   output: {OUT}")
    say(f"{C['d']}idle baseline (3 s){C['0']}")
    for _ in range(6):
        time.sleep(0.5)
        show(sample(0, None, {}), time.time() - T0)
    results = [run_one(k, len(runs), *r) for k, r in enumerate(runs, 1)]
    json.dump(dict(results=results, events=events, gpu=gpu["name"], cpu_threads=NCPU, ram_gb=round(RAMTOT, 1)),
              open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), indent=1)
    say()
    say(f"{C['b']}━━━ all runs{C['0']}")
    for r in results:
        say(f"  {'·' if r['expect'] == '?' else '✓' if r['ok'] else '✗'} [{r['i']}] {r['name']:34s} {r['request']:28s} {r['got']:18s} "
            f"PICK {r['pick_s'] or 0:5.2f} s  peak GPU {r['peak_gpu']:3.0f}%  VRAM {r['peak_vram']:4.1f} GB  "
            f"kit RAM {r['peak_ram_kit']:3.1f} GB")
    try:
        say(f"chart: {chart(results)}")
    except Exception as e:  # noqa: BLE001
        say(f"chart failed: {type(e).__name__}: {e}")
    say(f"samples: {os.path.join(OUT, 'samples.csv')}")
    open(os.path.join(OUT, "DONE"), "w").close()
    pause()


def pause():
    """Keep a double-clicked window open at the end; no wait when there is no keyboard (NUL counts as a tty)."""
    try:
        if sys.stdin and sys.stdin.isatty():
            input("\nPress Enter to close this window.")
    except EOFError:
        pass


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 - keep the window open so the error can be read
        import traceback
        say(traceback.format_exc())
        open(os.path.join(OUT, "DONE"), "w").close()
        pause()
