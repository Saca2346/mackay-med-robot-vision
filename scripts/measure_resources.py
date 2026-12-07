"""Measure CPU, RAM and GPU memory of the time-based detection service (docs/TIME_BASED_DETECTION.md section 4).

Starts the real service (scripts/time_detect.py serve) with the real detector and OCR, sends it shelf looks and
requests, and samples the service process (and its children) the whole time. Every sample is tagged with a phase:
load (models loading + warm-up), idle (loaded, waiting), look, one phase per request, idle_end.

  AI PC (Linux, NVIDIA), OCR on CUDA:
    python scripts/measure_resources.py --label aipc_cuda --photo shelf.jpg --look \
        --request "angiolite 2.5 x 29" --request "accuforce 2.75 x 20" --repeat 3 -- --device 0 --ocr-cuda
  Laptop (Windows, Intel iGPU through OpenVINO, OCR on CPU):
    venv\\Scripts\\python.exe scripts\\measure_resources.py --label laptop_igpu --jobs jobs.jsonl -- --device intel:gpu.0

Everything after "--" goes to time_detect.py unchanged. --jobs takes service lines ({"look": ...}, {"request": ...,
"photo": ...}) plus {"idle": seconds} for a pause that is measured on its own.

What is measured:
  * RAM: resident set (working set on Windows) of the service and its children; private bytes on Windows. The venv
    python.exe on Windows is a launcher with the real interpreter as a child, so children are always included.
  * CPU: the service's CPU time per wall second (100 % = one logical core) and as a share of all cores; system CPU.
  * NVIDIA: nvidia-smi memory used (whole card, minus the baseline taken before the service started: the card may be
    shared), the service's own memory where the driver reports it (Linux; Windows WDDM gives N/A), GPU utilisation.
  * Windows GPU counters (Intel iGPU and NVIDIA alike): "GPU Process Memory" dedicated / shared usage and "GPU Engine"
    utilisation of the service's processes, sampled by typeperf once a second. An Intel iGPU has no own memory: its
    model memory shows as shared usage, which is system RAM.
  * Linux Intel iGPU: not covered (run intel_gpu_top by hand).

Output: results/sesi_resources/<time>_<label>/ (never results/bukti_*): summary.md (tables to paste back),
summary.json, samples.csv, phases.json, env.json, gpu_counters.csv (Windows), service/events.jsonl, service_stderr.txt.
No host name, serial number or GPU UUID is written."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import pathlib
import platform
import queue
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
SERVICE = ROOT / "scripts" / "time_detect.py"
END_REQUEST = ("pick", "hold", "timeout", "error")
END_LOOK = ("look", "error")
MB = 1 << 20


def out_folder(arg: str | None, label: str) -> pathlib.Path:
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = pathlib.Path(arg) if arg else ROOT / "results" / "sesi_resources" / f"{stamp}_{label}"
    if any(part.startswith("bukti_") for part in folder.resolve().parts):
        raise SystemExit("--out must not be an evidence folder (results/bukti_*): AGENTS.md rule 5")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def build_jobs(args) -> list[dict]:
    jobs: list[dict] = []
    if args.jobs:
        for line in pathlib.Path(args.jobs).read_text(encoding="utf-8").splitlines():
            if line.strip():
                jobs.append(json.loads(line))
    if args.look:
        jobs.append({"look": args.photo or True})
    for text in args.request or []:
        jobs.append({"request": text, "photo": args.photo} if args.photo else {"request": text})
    if not jobs:
        raise SystemExit("nothing to measure: give --jobs, or --photo with --look / --request")
    return jobs * max(1, args.repeat)


def job_name(job: dict) -> str:
    if "idle" in job:
        return f"idle {job['idle']}s"
    if job.get("look"):
        return "look " + (pathlib.Path(job["look"]).name if isinstance(job["look"], str) else "camera")
    return "request " + str(job.get("request", ""))


# ---------------------------------------------------------------- NVIDIA (nvidia-smi)
def _run(cmd, timeout=5.0) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def _num(text: str) -> float | None:
    try:
        return float(text.strip())
    except ValueError:
        return None                                   # "[N/A]", "[Not Supported]"


def parse_nvidia_gpus(text: str) -> list[dict]:
    """--query-gpu=pci.bus_id,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits"""
    out = []
    for row in csv.reader(line for line in text.splitlines() if line.strip()):
        if len(row) >= 5:
            out.append({"bus": row[0].strip(), "name": row[1].strip(), "used_mb": _num(row[2]),
                        "total_mb": _num(row[3]), "util": _num(row[4])})
    return out


def parse_nvidia_apps(text: str) -> dict[int, float | None]:
    """--query-compute-apps=pid,used_memory --format=csv,noheader,nounits -> {pid: MB or None}"""
    out: dict[int, float | None] = {}
    for row in csv.reader(line for line in text.splitlines() if line.strip()):
        if len(row) >= 2 and row[0].strip().isdigit():
            pid = int(row[0])
            mb = _num(row[1])
            out[pid] = mb if out.get(pid) is None else out[pid] + (mb or 0)
    return out


class Nvidia:
    def __init__(self):
        self.ok = shutil.which("nvidia-smi") is not None and self.gpus() is not None

    def gpus(self):
        text = _run(["nvidia-smi", "--query-gpu=pci.bus_id,name,memory.used,memory.total,utilization.gpu",
                     "--format=csv,noheader,nounits"])
        return parse_nvidia_gpus(text) if text is not None else None

    def apps(self):
        text = _run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
        return parse_nvidia_apps(text) if text is not None else {}


# ---------------------------------------------------------------- Windows GPU counters (typeperf)
_PID = re.compile(r"\(pid_(\d+)_[^)]*\)")


def win_counter_paths(pids: set[int]) -> list[str]:
    """Every counter path of the GPU sets whose instance belongs to one of pids. Instance names (pid_*_luid_*_phys_*,
    *_engtype_*) are not translated on a localized Windows, so the filter does not depend on the language."""
    alt = "|".join(str(p) for p in sorted(pids))
    ps = ("Get-Counter -ListSet * -ErrorAction SilentlyContinue | ForEach-Object { $_.PathsWithInstances } | "
          f"Where-Object {{ $_ -match 'pid_({alt})_' }}")
    text = _run(["powershell", "-NoProfile", "-Command", ps], timeout=120) or ""
    return sorted({line.strip() for line in text.splitlines() if _PID.search(line)})


def parse_typeperf_csv(text: str) -> list[dict]:
    """typeperf -f CSV -> [{"ts": epoch or None, "row": i, "mem": {counter: MB summed over adapters},
    "engine": {engtype/counter: % summed over engines of that type}}]"""
    rows = list(csv.reader(line for line in text.splitlines() if line.strip()))
    if not rows:
        return []
    heads = rows[0]
    cols = []
    for i, h in enumerate(heads[1:], start=1):
        m = _PID.search(h)
        if not m:
            continue
        counter = h.rsplit("\\", 1)[-1]
        inst = m.group(0)
        if "_engtype_" in inst:
            eng = inst.split("_engtype_", 1)[1].rstrip(")") or "?"
            cols.append((i, "engine", f"{eng}/{counter}"))
        else:
            cols.append((i, "mem", counter))
    out = []
    for n, row in enumerate(rows[1:]):
        ts = None
        try:
            ts = dt.datetime.strptime(row[0], "%m/%d/%Y %H:%M:%S.%f").timestamp()
        except (ValueError, IndexError):
            pass
        rec = {"ts": ts, "row": n, "mem": {}, "engine": {}}
        for i, kind, key in cols:
            v = _num(row[i]) if i < len(row) else None
            if v is None:
                continue
            if kind == "mem":
                rec["mem"][key] = rec["mem"].get(key, 0.0) + v / MB
            else:
                rec["engine"][key] = rec["engine"].get(key, 0.0) + v
        out.append(rec)
    return out


# ---------------------------------------------------------------- sampler
class Sampler(threading.Thread):
    def __init__(self, pid: int, interval: float, nvidia: Nvidia):
        super().__init__(daemon=True)
        import psutil
        self.psutil = psutil
        self.root = psutil.Process(pid)
        self.interval = interval
        self.nv = nvidia
        self.procs: dict[int, object] = {}
        self.samples: list[dict] = []
        self.phase = "load"
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.cores = psutil.cpu_count(logical=True) or 1
        psutil.cpu_percent(None)

    def tree(self):
        try:
            found = [self.root] + self.root.children(recursive=True)
        except self.psutil.Error:
            return []
        alive = []
        for p in found:
            if p.pid not in self.procs:
                self.procs[p.pid] = p
                try:
                    p.cpu_percent(None)               # first call starts the clock
                except self.psutil.Error:
                    continue
            alive.append(self.procs[p.pid])
        return alive

    def pids(self) -> set[int]:
        return {p.pid for p in self.tree()}

    def set_phase(self, name: str):
        """Close the running CPU window inside the old phase, so the new phase does not inherit its load."""
        self.sample()
        self.phase = name

    def sample(self):
        with self.lock:
            self._sample()

    def _sample(self):
        ps = self.psutil
        rss = private = cpu = 0.0
        threads = 0
        procs = self.tree()
        for p in procs:
            try:
                mi = p.memory_info()
                rss += mi.rss / MB
                private += getattr(mi, "private", 0) / MB
                cpu += p.cpu_percent(None)
                threads += p.num_threads()
            except ps.Error:
                pass
        vm = ps.virtual_memory()
        s = {"t": time.time(), "phase": self.phase, "procs": len(procs), "rss_mb": round(rss, 1),
             "private_mb": round(private, 1) if private else None, "cpu_core_pct": round(cpu, 1),
             "cpu_all_pct": round(cpu / self.cores, 1), "threads": threads,
             "sys_ram_used_mb": round((vm.total - vm.available) / MB), "sys_cpu_pct": ps.cpu_percent(None)}
        if self.nv.ok:
            gpus = self.nv.gpus() or []
            s["nv_used_mb"] = sum(g["used_mb"] or 0 for g in gpus)
            s["nv_util_pct"] = max((g["util"] or 0 for g in gpus), default=None)
            apps = self.nv.apps()
            mine = [apps[p.pid] for p in procs if p.pid in apps]
            s["nv_proc_mb"] = (sum(v for v in mine if v is not None) if any(v is not None for v in mine)
                               else ("n/a" if mine else None))
        self.samples.append(s)

    def run(self):
        while not self.stop.is_set():
            t0 = time.monotonic()
            self.sample()
            self.stop.wait(max(0.0, self.interval - (time.monotonic() - t0)))


# ---------------------------------------------------------------- summary
def _stats(vals, pct=None):
    vals = [v for v in vals if isinstance(v, (int, float))]
    if not vals:
        return None
    out = {"mean": round(statistics.fmean(vals), 1), "max": round(max(vals), 1)}
    if pct:
        s = sorted(vals)
        out[f"p{pct}"] = round(s[min(len(s) - 1, int(round(pct / 100 * (len(s) - 1))))], 1)
    return out


def summarize(samples, phases, baseline, counters, env) -> dict:
    def pick(name):
        return [s for s in samples if s["phase"] == name] if name else samples

    names = [p["name"] for p in phases]
    rows = {}
    for name in names + ["ALL"]:
        ss = pick(None if name == "ALL" else name)
        if not ss:
            continue
        r = {"samples": len(ss), "rss_mb": _stats([s["rss_mb"] for s in ss]),
             "private_mb": _stats([s.get("private_mb") for s in ss]),
             "cpu_core_pct": _stats([s["cpu_core_pct"] for s in ss], 95),
             "cpu_all_pct": _stats([s["cpu_all_pct"] for s in ss], 95),
             "sys_cpu_pct": _stats([s["sys_cpu_pct"] for s in ss]),
             "sys_ram_delta_mb": _stats([s["sys_ram_used_mb"] - baseline["sys_ram_used_mb"] for s in ss]),
             "threads_max": max(s["threads"] for s in ss)}
        if "nv_used_mb" in ss[0]:
            r["nv_delta_mb"] = _stats([s["nv_used_mb"] - baseline.get("nv_used_mb", 0) for s in ss])
            r["nv_proc_mb"] = _stats([s.get("nv_proc_mb") for s in ss])
            r["nv_util_pct"] = _stats([s.get("nv_util_pct") for s in ss])
        if counters:
            if name == "ALL":
                cs = counters
            else:
                ph = next(p for p in phases if p["name"] == name)
                cs = [c for c in counters if c["ts"] is not None and ph["t0"] <= c["ts"] <= ph["t1"]]
            if cs:
                keys = sorted({k for c in cs for k in c["mem"]})
                r["win_gpu_mem_mb"] = {k: _stats([c["mem"].get(k) for c in cs]) for k in keys}
                keys = sorted({k for c in cs for k in c["engine"]})
                r["win_gpu_engine_pct"] = {k: _stats([c["engine"].get(k) for c in cs]) for k in keys}
        rows[name] = r
    return {"env": env, "baseline": baseline, "phases": phases, "stats": rows}


def _f(st, key="max"):
    return "-" if not st else f"{st.get(key, '-')}"


def summary_markdown(summary: dict) -> str:
    env, st = summary["env"], summary["stats"]
    lines = [f"# Resource measurement: {env.get('label', '')}", "",
             f"* {env.get('os')}, CPU {env.get('cpu')} ({env.get('logical_cores')} logical cores), "
             f"RAM {env.get('ram_total_gb')} GB", f"* GPU: {env.get('gpus') or 'none found by nvidia-smi'}",
             f"* onnxruntime {env.get('onnxruntime')} {env.get('ort_providers')}, openvino {env.get('openvino')}",
             f"* service args: `{' '.join(env.get('service_args', []))}`", "",
             "## Service process (all children included)", "",
             "| phase | s | RSS mean / max MB | private max MB | CPU mean / p95 / max (% of 1 core) | "
             "CPU mean (% all cores) | system RAM +MB max |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    dur = {p["name"]: round(p["t1"] - p["t0"], 1) for p in summary["phases"]}
    for name, r in st.items():
        c = r["cpu_core_pct"] or {}
        lines.append(f"| {name} | {dur.get(name, '')} | {_f(r['rss_mb'], 'mean')} / {_f(r['rss_mb'])} | "
                     f"{_f(r['private_mb'])} | {c.get('mean', '-')} / {c.get('p95', '-')} / {c.get('max', '-')} | "
                     f"{_f(r['cpu_all_pct'], 'mean')} | {_f(r['sys_ram_delta_mb'])} |")
    if any("nv_delta_mb" in r for r in st.values()):
        lines += ["", "## NVIDIA (nvidia-smi; card total minus the baseline before start)", "",
                  "| phase | card +MB max | service MB max | GPU util mean / max % |", "| --- | --- | --- | --- |"]
        for name, r in st.items():
            if "nv_delta_mb" in r:
                lines.append(f"| {name} | {_f(r['nv_delta_mb'])} | {_f(r['nv_proc_mb'])} | "
                             f"{_f(r['nv_util_pct'], 'mean')} / {_f(r['nv_util_pct'])} |")
    if any("win_gpu_mem_mb" in r for r in st.values()):
        lines += ["", "## Windows GPU counters of the service (Intel iGPU: shared usage = system RAM)", "",
                  "| phase | memory max MB | engine utilisation max % |", "| --- | --- | --- |"]
        for name, r in st.items():
            if "win_gpu_mem_mb" in r:
                mem = ", ".join(f"{k} {_f(v)}" for k, v in r["win_gpu_mem_mb"].items())
                eng = ", ".join(f"{k} {_f(v)}" for k, v in r["win_gpu_engine_pct"].items() if v and v["max"] > 0)
                lines.append(f"| {name} | {mem} | {eng or '0'} |")
    lines += ["", "## Requests", "", "| phase | result | t ms | stage_ms |", "| --- | --- | --- | --- |"]
    for p in summary["phases"]:
        e = p.get("result") or {}
        if e:
            lines.append(f"| {p['name']} | {e.get('event')} {e.get('reason', '')} | {e.get('t', '')} | "
                         f"{json.dumps(e.get('stage_ms', {}))} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- environment
def environment(args, service_args, nv: Nvidia) -> dict:
    import psutil
    cpu = platform.processor()
    if sys.platform.startswith("linux"):
        try:
            cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo", encoding="utf-8")
                       if line.startswith("model name"))
        except (OSError, StopIteration):
            pass
    env = {"label": args.label, "os": platform.platform(), "python": platform.python_version(), "cpu": cpu,
           "logical_cores": psutil.cpu_count(logical=True), "physical_cores": psutil.cpu_count(logical=False),
           "ram_total_gb": round(psutil.virtual_memory().total / (1 << 30), 1), "service_args": service_args,
           "interval_s": args.interval}
    if nv.ok:
        env["gpus"] = [f"{g['name']} {g['total_mb']:.0f} MB" for g in nv.gpus() or [] if g["total_mb"]]
        env["nvidia_driver"] = (_run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]) or
                                "").strip().splitlines()[:1]
    try:
        import onnxruntime as ort
        env["onnxruntime"], env["ort_providers"] = ort.__version__, ort.get_available_providers()
    except Exception:                                       # noqa: BLE001 - optional
        env["onnxruntime"] = None
    try:
        import openvino
        env["openvino"] = openvino.__version__ if hasattr(openvino, "__version__") else "installed"
    except Exception:                                       # noqa: BLE001 - optional
        env["openvino"] = None
    return env


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    service_args = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="run", help="name in the output folder, e.g. aipc_cuda / laptop_igpu")
    ap.add_argument("--jobs", help="service JSON lines, plus {\"idle\": s}")
    ap.add_argument("--photo", help="shelf photo for --look / --request")
    ap.add_argument("--look", action="store_true", help="send a look before the requests")
    ap.add_argument("--request", action="append", help="request text (repeatable)")
    ap.add_argument("--repeat", type=int, default=1, help="send the whole job list N times")
    ap.add_argument("--idle-s", type=float, default=10.0, help="seconds measured idle after loading")
    ap.add_argument("--baseline-s", type=float, default=3.0, help="seconds measured before the service starts")
    ap.add_argument("--interval", type=float, default=0.5, help="sampling period (s)")
    ap.add_argument("--job-timeout", type=float, default=120.0, help="seconds to wait for one job's answer")
    ap.add_argument("--load-timeout", type=float, default=600.0, help="seconds to wait for the service to be ready")
    ap.add_argument("--no-win-counters", action="store_true", help="skip typeperf on Windows")
    ap.add_argument("--service", default=str(SERVICE), help=argparse.SUPPRESS)       # tests: a fake service
    ap.add_argument("--out", help="output folder (default results/sesi_resources/<time>_<label>)")
    args = ap.parse_args(own)
    try:
        import psutil
    except ImportError:
        raise SystemExit("psutil is needed: pip install psutil")
    jobs = build_jobs(args)
    folder = out_folder(args.out, re.sub(r"[^A-Za-z0-9_.-]", "_", args.label))
    nv = Nvidia()
    env = environment(args, service_args, nv)
    (folder / "env.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    # baseline: the machine before the service starts (the GPU may be shared with other jobs)
    base = []
    t_end = time.time() + args.baseline_s
    psutil.cpu_percent(None)
    while True:
        vm = psutil.virtual_memory()
        b = {"sys_ram_used_mb": (vm.total - vm.available) / MB, "sys_cpu_pct": psutil.cpu_percent(None)}
        if nv.ok:
            b["nv_used_mb"] = sum(g["used_mb"] or 0 for g in nv.gpus() or [])
        base.append(b)
        if time.time() >= t_end:
            break
        time.sleep(min(0.5, args.interval))
    baseline = {k: round(statistics.fmean(b[k] for b in base), 1) for k in base[0]}

    cmd = [sys.executable, args.service, "serve", "--echo", "--out", str(folder / "service")] + service_args
    envv = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    err = (folder / "service_stderr.txt").open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True,
                            encoding="utf-8", errors="replace", cwd=str(ROOT), env=envv, bufsize=1)
    lines: queue.Queue = queue.Queue()

    def reader():
        for line in proc.stdout:
            line = line.strip()
            try:
                lines.put(json.loads(line))
            except ValueError:
                lines.put({"event": "_text", "text": line})
        lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    sampler = Sampler(proc.pid, args.interval, nv)
    sampler.start()
    phases = [{"name": "load", "t0": time.time()}]
    typeperf = None
    status = "ok"

    def wait_for(ends, timeout):
        limit = time.time() + timeout
        while time.time() < limit:
            try:
                e = lines.get(timeout=0.2)
            except queue.Empty:
                if proc.poll() is not None:
                    return None
                continue
            if e is None:
                return None
            if e.get("event") in ends:
                return e
        return {"event": "_timeout"}

    def close_phase(result=None):
        phases[-1]["t1"] = time.time()
        if result is not None:
            phases[-1]["result"] = {k: result.get(k) for k in ("event", "reason", "t", "stage_ms", "decision",
                                                                  "track", "boxes", "skimmed", "skim_cached",
                                                                  "load_s", "warmup_s") if k in result}

    def open_phase(name):
        sampler.set_phase(name)
        phases.append({"name": name, "t0": time.time()})

    try:
        ready = wait_for(("ready",), args.load_timeout)
        close_phase(ready)
        if not ready or ready.get("event") != "ready":
            status = "service did not become ready (see service_stderr.txt)"
        else:
            if sys.platform == "win32" and not args.no_win_counters:
                paths = win_counter_paths(sampler.pids())
                if paths:
                    (folder / "gpu_counter_paths.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
                    typeperf = subprocess.Popen(
                        ["typeperf", "-cf", str(folder / "gpu_counter_paths.txt"), "-si", "1", "-f", "CSV",
                         "-o", str(folder / "gpu_counters.csv"), "-y"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    env["win_counters"] = "no GPU counter instance for the service (GPU not used, or no counters)"
            open_phase("idle")
            time.sleep(args.idle_s)
            close_phase()
            seen: dict[str, int] = {}
            for job in jobs:
                name = job_name(job)
                seen[name] = seen.get(name, 0) + 1
                open_phase(name if seen[name] == 1 else f"{name} #{seen[name]}")
                if "idle" in job:
                    time.sleep(float(job["idle"]))
                    close_phase()
                    continue
                proc.stdin.write(json.dumps(job, ensure_ascii=False) + "\n")
                proc.stdin.flush()
                e = wait_for(END_LOOK if job.get("look") else END_REQUEST, args.job_timeout)
                close_phase(e or {"event": "_service_ended"})
                if e is None:
                    status = "service ended during a job (see service_stderr.txt)"
                    break
            else:
                open_phase("idle_end")
                time.sleep(min(args.idle_s, 5.0))
                close_phase()
    finally:
        sampler.set_phase("stop")
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        sampler.stop.set()
        sampler.join(timeout=5)
        if typeperf is not None:
            time.sleep(1.5)
            typeperf.terminate()
            try:
                typeperf.wait(timeout=5)
            except subprocess.TimeoutExpired:
                typeperf.kill()
        err.close()
        if "t1" not in phases[-1]:
            close_phase()

    counters = []
    cpath = folder / "gpu_counters.csv"
    if cpath.exists():
        counters = parse_typeperf_csv(cpath.read_text(encoding="utf-8", errors="replace"))
    samples = [s for s in sampler.samples if s["phase"] != "stop"]
    keys = sorted({k for s in samples for k in s})
    with (folder / "samples.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(samples)
    (folder / "phases.json").write_text(json.dumps(phases, indent=2), encoding="utf-8")
    env["status"] = status
    summary = summarize(samples, phases, baseline, counters, env)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (folder / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    print(summary_markdown(summary))
    print(f"status: {status}\nfolder: {folder}")
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
