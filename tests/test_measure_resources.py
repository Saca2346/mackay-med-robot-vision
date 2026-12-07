"""scripts/measure_resources.py with a fake service (no models): phases, samples, summary, parsers."""
import json
import pathlib
import sys
import textwrap

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import scripts.measure_resources as mr  # noqa: E402

FAKE = textwrap.dedent('''
    import json, sys, time
    out = sys.argv[sys.argv.index("--out") + 1]
    hold = []
    time.sleep(0.3)
    print(json.dumps({"event": "ready", "load_s": 0.3, "warmup_s": 0.0}), flush=True)
    for line in sys.stdin:
        job = json.loads(line)
        hold.append(bytearray(20 << 20))              # 20 MB per job, so RSS grows
        t0 = time.time()
        while time.time() - t0 < 0.4:
            pass                                       # busy: CPU time
        if job.get("look"):
            print(json.dumps({"event": "look", "boxes": 3, "skimmed": 3, "skim_cached": 0}), flush=True)
        else:
            print(json.dumps({"event": "start", "request": job["request"]}), flush=True)
            print(json.dumps({"event": "pick", "request": job["request"], "t": 400, "reason": "text + REF",
                              "stage_ms": {"detect": 1, "skim": 2, "read": 3}}), flush=True)
''')


def test_phases_samples_and_summary(tmp_path):
    fake = tmp_path / "fake_service.py"
    fake.write_text(FAKE, encoding="utf-8")
    out = tmp_path / "res"
    rc = mr.main(["--label", "t", "--photo", "shelf.jpg", "--look", "--request", "a 1 x 2", "--request", "b 3 x 4",
                  "--repeat", "2", "--idle-s", "0.4", "--baseline-s", "0.2", "--interval", "0.1",
                  "--no-win-counters", "--service", str(fake), "--out", str(out), "--", "--budget", "3"])
    assert rc == 0
    s = json.loads((out / "summary.json").read_text())
    names = [p["name"] for p in s["phases"]]
    assert names == ["load", "idle", "look shelf.jpg", "request a 1 x 2", "request b 3 x 4", "look shelf.jpg #2",
                     "request a 1 x 2 #2", "request b 3 x 4 #2", "idle_end"]
    assert s["phases"][3]["result"]["event"] == "pick" and s["phases"][2]["result"]["event"] == "look"
    st = s["stats"]
    assert st["ALL"]["rss_mb"]["max"] >= st["idle"]["rss_mb"]["max"] + 60       # 6 x 20 MB held
    assert st["request a 1 x 2"]["cpu_core_pct"]["max"] > 30                    # busy loop seen
    assert s["env"]["service_args"] == ["--budget", "3"]
    md = (out / "summary.md").read_text()
    assert "| request a 1 x 2 |" in md and "text + REF" in md
    assert (out / "samples.csv").exists() and (out / "env.json").exists()


def test_refuses_an_evidence_folder(tmp_path):
    with pytest.raises(SystemExit):
        mr.out_folder(str(tmp_path / "results" / "bukti_x" / "r"), "t")


def test_needs_a_job():
    args = mr.argparse.Namespace(jobs=None, look=False, request=None, photo=None, repeat=1)
    with pytest.raises(SystemExit):
        mr.build_jobs(args)


def test_nvidia_parsers():
    gpus = mr.parse_nvidia_gpus("00000000:01:00.0, NVIDIA RTX A5000, 2048, 24564, 37\n")
    assert gpus == [{"bus": "00000000:01:00.0", "name": "NVIDIA RTX A5000", "used_mb": 2048.0,
                     "total_mb": 24564.0, "util": 37.0}]
    apps = mr.parse_nvidia_apps("1234, 900\n1234, 100\n77, [N/A]\n")
    assert apps == {1234: 1000.0, 77: None}


def test_typeperf_parser_sums_adapters_and_engine_types():
    head = ['"(PDH-CSV 4.0) (Local)(-480)"',
            '"\\\\HOST\\GPU Process Memory(pid_42_luid_0x1_0x2_phys_0)\\Dedicated Usage"',
            '"\\\\HOST\\GPU Process Memory(pid_42_luid_0x3_0x4_phys_0)\\Shared Usage"',
            '"\\\\HOST\\GPU Engine(pid_42_luid_0x1_0x2_phys_0_eng_0_engtype_3D)\\Utilization Percentage"',
            '"\\\\HOST\\GPU Engine(pid_42_luid_0x1_0x2_phys_0_eng_1_engtype_3D)\\Utilization Percentage"']
    row = ['"12/07/2026 11:25:28.388"', f'"{300 * mr.MB}"', f'"{50 * mr.MB}"', '"10.5"', '"4.5"']
    recs = mr.parse_typeperf_csv(",".join(head) + "\n" + ",".join(row) + "\n")
    assert len(recs) == 1 and recs[0]["ts"] is not None
    assert recs[0]["mem"] == {"Dedicated Usage": 300.0, "Shared Usage": 50.0}
    assert recs[0]["engine"] == {"3D/Utilization Percentage": 15.0}
