"""8 Dec 2026: resources of the AI PC reader (final flags of job 103 + --look 1) while it runs, every 0.5 s.

  PYTHONPATH=../pylib ~/trse_venv/bin/python measure_1208.py TAG -- <aipc_main.py arguments>

Samples the whole process tree of one aipc_main.py run (main process + OCR / crop processes): RAM (RSS and USS), CPU %
(of one core, and of all 32 threads), GPU memory per process (nvidia-smi compute apps) and the card's total memory and
utilisation. A 3 s baseline is taken before the run (the card is shared). Phases from the run's own output: load (until
the first result line), run. Writes out/<TAG>_res.json; prints a summary.
"""
import json
import os
import subprocess
import sys
import time

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))


def gpu():
    tot = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split(",")
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True).stdout.strip().splitlines()
    per = {}
    for line in apps:
        p, m = (x.strip() for x in line.split(","))
        per[int(p)] = int(m)
    return int(tot[0]), int(tot[1]), per


def tree(p):
    try:
        return [p] + p.children(recursive=True)
    except psutil.NoSuchProcess:
        return []


def main():
    tag = sys.argv[1]
    args = sys.argv[sys.argv.index("--") + 1:]
    base = []
    for _ in range(6):
        base.append(gpu()[:2])
        time.sleep(0.5)
    base_mem = min(b[0] for b in base)
    log = open(os.path.join(HERE, f"chain_last_{tag}.log"), "w")
    proc = subprocess.Popen([sys.executable, "aipc_main.py"] + args + ["--tag", tag], cwd=HERE, stdout=log,
                            stderr=subprocess.STDOUT)
    root = psutil.Process(proc.pid)
    cpu_prev, t_prev, samples, t0 = {}, time.perf_counter(), [], time.perf_counter()
    while proc.poll() is None:
        procs = tree(root)
        now = time.perf_counter()
        rss = uss = 0
        cpu = 0.0
        pids = set()
        for p in procs:
            try:
                with p.oneshot():
                    mi = p.memory_full_info()
                    ct = p.cpu_times()
                rss += mi.rss
                uss += mi.uss
                t = ct.user + ct.system
                if p.pid in cpu_prev:
                    cpu += (t - cpu_prev[p.pid]) / max(now - t_prev, 1e-6) * 100
                cpu_prev[p.pid] = t
                pids.add(p.pid)
            except psutil.NoSuchProcess:
                pass
        g_used, g_util, per = gpu()
        samples.append({"t": round(now - t0, 2), "procs": len(pids), "rss_mb": round(rss / 2**20),
                        "uss_mb": round(uss / 2**20), "cpu_pct": round(cpu), "gpu_mem_mb": g_used - base_mem,
                        "gpu_mem_own_mb": sum(m for p, m in per.items() if p in pids), "gpu_util": g_util})
        t_prev = now
        time.sleep(0.5)
    log.close()
    out = open(os.path.join(HERE, f"chain_last_{tag}.log"), errors="replace").read()
    first = [l for l in out.splitlines() if l.startswith("{")]
    # load phase = until the OCR processes and the detector are up: the first sample with all processes and GPU use
    n_max = max(s["procs"] for s in samples) if samples else 0
    t_ready = next((s["t"] for s in samples if s["procs"] == n_max and s["gpu_mem_own_mb"] > 0), None)
    run = [s for s in samples if t_ready is not None and s["t"] > t_ready + 5]
    pk = lambda k, xs: max((s[k] for s in xs), default=None)  # noqa: E731
    av = lambda k, xs: round(sum(s[k] for s in xs) / len(xs)) if xs else None  # noqa: E731
    res = {"tag": tag, "args": args, "baseline_gpu_mem_mb": base_mem, "baseline_gpu_util": max(b[1] for b in base),
           "duration_s": samples[-1]["t"] if samples else None, "processes": n_max, "ready_s": t_ready,
           "peak": {k: pk(k, samples) for k in ("rss_mb", "uss_mb", "cpu_pct", "gpu_mem_mb", "gpu_mem_own_mb", "gpu_util")},
           "run_avg": {k: av(k, run) for k in ("rss_mb", "uss_mb", "cpu_pct", "gpu_mem_own_mb", "gpu_util")},
           "results": len(first), "samples": samples}
    json.dump(res, open(os.path.join(HERE, "out", f"{tag}_res.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}))


if __name__ == "__main__":
    main()
