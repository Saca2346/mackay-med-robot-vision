"""The team's kit (kit/run.py) must run the AI PC reader with the owner's defaults (aipc/tasks/final_1208.py).

14 Dec 2026: the kit the team had (9 Dec) still used 12 OCR processes, every box read, no focus: about 20 GB of GPU.
Only the device options may differ (the kit picks the GPU or the CPU itself, and the number of OCR processes; --look is
its own command-line option)."""
import ast
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEVICE_ONLY = {"--refine-device", "--procs", "--look"}


def _pairs(s):
    a = s.split()
    assert len(a) % 2 == 0, s
    return {a[i]: a[i + 1] for i in range(0, len(a), 2)}


def _kit_final():
    tree = ast.parse(open(os.path.join(ROOT, "kit", "run.py"), encoding="utf-8").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "FINAL":
            return ast.literal_eval(node.value)
    raise AssertionError("FINAL not found in kit/run.py")


def test_kit_runs_the_owner_defaults():
    sys.path.insert(0, os.path.join(ROOT, "aipc", "tasks"))
    try:
        from final_1208 import FINAL_FLAGS
    finally:
        sys.path.pop(0)
    aipc, kit = _pairs(FINAL_FLAGS), _pairs(_kit_final())
    assert {k: v for k, v in aipc.items() if k not in DEVICE_ONLY} == kit


def test_defaults_keep_gpu_memory_low():
    sys.path.insert(0, os.path.join(ROOT, "aipc", "tasks"))
    try:
        from final_1208 import FINAL_FLAGS
    finally:
        sys.path.pop(0)
    f = _pairs(FINAL_FLAGS)
    assert int(f["--procs"]) <= 6                  # each OCR process holds about 0.6-0.9 GB of GPU memory
    assert f["--focus"] == "2" and f["--stop-at-pick"] == "1" and f["--shared-reader"] == "1"
    assert f["--rescue"] == "2" and f["--rescue-late"] == "1"
