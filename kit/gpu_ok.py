"""Can this PC use the GPU build of the kit? Exit 0 = yes (an NVIDIA GPU with compute capability 7.5+ and 6 GB+ memory,
what PyTorch CUDA 13 and 4 OCR processes need); 1 = no NVIDIA GPU; 3 = an NVIDIA GPU too old or too small: CPU build.
14 Dec 2026: a laptop with a GeForce MX350 (compute capability 6.1, 2 GB) got the 2.5 GB GPU build it cannot use."""
import subprocess
import sys

try:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
except (OSError, subprocess.SubprocessError):
    out = []
if not out:
    print("No NVIDIA GPU found: the CPU versions will be installed (same decisions, slower).")
    sys.exit(1)
name, cc, mem = [x.strip() for x in out[0].split(",")]
try:
    ok = float(cc) >= 7.5 and float(mem) >= 6000
except ValueError:
    ok = False
print(f"NVIDIA GPU: {name}, compute capability {cc}, {mem} MiB")
if not ok:
    print("This GPU is older than compute capability 7.5 or has less than 6 GB: the CPU versions will be installed "
          "(same decisions, slower; see README.md, minimum specification).")
sys.exit(0 if ok else 3)
