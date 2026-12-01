"""The race's runs on Lightning AI: one Studio (lightning.studio) started on a GPU for one finish test and stopped
after it, paid from the account's free credits. The same worker, manifest and results as a Colab run
(engine/providers/colab/runner.run_inputs), and the same guards: a run never starts unless the credits cover its
whole time limit at the GPU's rate, the machine has a hard time limit (max_runtime), the job on the Studio stops
the Studio itself if nobody collects it, and this side always stops it after the run, whatever happened.

On the Studio everything lives in mochi/ under the Studio's home: the job, its inputs, the worker's outputs, and
the Hugging Face cache (kept, so a second run does not download the models again)."""
from __future__ import annotations

import json
import shutil
import tarfile
import time
from pathlib import Path

from ..colab.runner import _read_results
from .api import Refused

DIR = "mochi"
HOME = "cd /teamspace/studios/this_studio 2>/dev/null || cd ~"   # a Studio's home (its persistent disk)
DONE = "MOCHI-DONE"
GONE = "MOCHI-GONE"                                              # the job's process is gone, and no DONE

JOB = r'''
# mochizuki job on a Lightning AI Studio. Written by engine/providers/lightning/runner.py; runs on the Studio.
import json, os, subprocess, sys, tarfile, threading, time
here = os.path.dirname(os.path.abspath(__file__))
cfg = json.load(open(os.path.join(here, "job.json")))
deadline, batch, stop_after = float(cfg["deadline"]), cfg["batch"], float(cfg.get("stop_after", 900))

def stop_studio(why):
    print(f"[job] stopping this Studio: {why}", flush=True)
    try:
        from lightning_sdk import Studio
        Studio().stop()
    except Exception as e:
        print(f"[job] could not stop the Studio ({e})", flush=True)

# A last guard if the runner is gone: stop the Studio after the deadline, whatever happens.
threading.Timer(max(60.0, deadline + stop_after - time.time()), stop_studio, ["deadline"]).start()
inp, out = os.path.join(here, "in"), os.path.join(here, "out")
os.makedirs(inp, exist_ok=True)
with tarfile.open(os.path.join(here, "in.tar.gz")) as t:
    t.extractall(inp)
os.environ.setdefault("HF_HOME", os.path.join(here, "hf"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
pkgs = cfg.get("packages", [])
print(f"[job] installing {len(pkgs)} packages", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)
cmd = [sys.executable, os.path.join(inp, "worker.py"), "--manifest", os.path.join(inp, "manifest.json"),
       "--inputs", inp, "--out", out, "--engine-set", cfg.get("engine_set", "gpu"), "--expect-batch", batch]

def pack():
    # What the worker has made so far, ready to download at any moment. Written aside, then swapped in whole.
    part = os.path.join(here, "out.tar.part")
    with tarfile.open(part, "w") as t:            # outputs are PNG/MP4: compressing gains nothing
        if os.path.isdir(out):
            t.add(out, arcname="out")
    os.replace(part, os.path.join(here, "out.tar.gz"))

p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line.rstrip(), flush=True)
    if " ok in " in line or " failed: " in line:
        pack()
code = p.wait()
print(f"[job] worker exit code {code}", flush=True)
pack()
open(os.path.join(here, "DONE"), "w").write(str(code))
print("[job] MOCHI-DONE", flush=True)
# If the runner never collects and stops us, stop anyway: a running Studio spends credits.
threading.Timer(stop_after, stop_studio, ["results not collected"]).start()
'''


def wait_cap_seconds(cfg: dict, minutes: float) -> float:
    """How long a run capped at `minutes` may hold the Studio: starting it, setting up, the run, fetching."""
    return (float(minutes) + float(cfg.get("setup_minutes", 15))) * 60 + 900


def run_minutes(cfg: dict, gpu: str, minutes: float) -> float:
    """lightning.finish_minutes_by_gpu[gpu] (a slow GPU gets longer), else `minutes`."""
    return float((cfg.get("finish_minutes_by_gpu") or {}).get(gpu, minutes))


def stop_left_behind(api, cfg: dict) -> str:
    """Stop the race's Studio if a lost race job left it running (it spends credits). What happened, in a line."""
    name = cfg.get("studio", "mochizuki-finish")
    try:
        s = api.studio(name)
        if s.status in ("Running", "Pending"):
            s.stop()
            return f"stopped the Studio {name}, left running by an earlier race job"
        return ""
    except Exception as e:  # noqa: BLE001 - reported; the round goes on and each run stops it again
        return f"could not check the Studio {name}: {' '.join(str(e).split())[:200]}"


def run_inputs(api, cfg: dict, data: Path, batch_id: str, work: Path, packages: list[str], minutes: float, gpu: str,
               sleep=time.sleep, now=time.time) -> tuple[dict | None, str]:
    """The finish test in `data` (its worker and manifest) on one Lightning GPU. (None, why) if Lightning would
    not start the machine or the credits do not cover the run; else (the worker's results with gpu, vm_seconds
    and credits_used, ""), whatever happened on the Studio, which is stopped either way."""
    rate = (cfg.get("credits_per_hour") or {}).get(gpu)
    if rate is None:
        return None, f"{gpu}: no rate in lightning.credits_per_hour, so it is never started"
    bal = api.balance()
    if bal is None:
        return None, f"{gpu}: could not read the Lightning credits"
    setup = float(cfg.get("setup_minutes", 15))
    afford = (bal - float(cfg.get("reserve_credits", 0.25))) / float(rate) * 60 - setup
    run_min = min(float(minutes), afford)
    if run_min < float(cfg.get("min_minutes", 40)):
        return None, f"{gpu}: {bal:.2f} credits buy {max(afford, 0):.0f} min at {rate} credits/h, too short a run"
    d = work / batch_id
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(data, d / "in")
    m = d / "in" / "manifest.json"
    manifest = json.loads(m.read_text(encoding="utf-8"))
    manifest["deadline_seconds"] = run_min * 60 - 300               # the worker's own cap inside this run
    m.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    full = d / "full.tar.gz"
    with tarfile.open(full, "w:gz") as t:
        for f in sorted((d / "in").iterdir()):
            t.add(f, arcname=f.name)
    (d / "job.py").write_text(JOB)
    t0 = now()
    end = t0 + (run_min + setup) * 60                                # the job must be done by then
    (d / "job.json").write_text(json.dumps({"batch": batch_id, "deadline": end, "packages": packages,
                                            "engine_set": "gpu",
                                            "stop_after": float(cfg.get("stop_after_minutes", 15)) * 60}))
    out_tgz = d / "out.tar.gz"
    s = None
    r: dict = {"ok": False, "error": ""}
    try:
        try:
            s = api.studio(cfg.get("studio", "mochizuki-finish"))
            if s.status in ("Running", "Pending"):                   # left on: restart it on this GPU
                s.stop()
            s.start(gpu, max_runtime=int((run_min + setup) * 60 + 600), interruptible=bool(cfg.get("interruptible")))
        except Refused as e:
            return None, f"{gpu}: {e}"
        except Exception as e:  # noqa: BLE001 - keys, network, API: the round goes on without Lightning
            return None, f"{gpu}: {' '.join(str(e).split())[:200]}"
        started = now()
        print(f"Lightning: a {gpu} Studio is up after {(started - t0) / 60:.0f} min", flush=True)
        try:                                                        # nothing has run yet: a failure here is
            s.run(f"{HOME}; mkdir -p {DIR} && rm -rf {DIR}/in {DIR}/out {DIR}/out.tar.gz {DIR}/out.tar.part "
                  f"{DIR}/DONE {DIR}/job.log")                        # a refusal, and the race asks again later
            for name in ("job.py", "job.json"):
                s.upload(d / name, f"{DIR}/{name}")
            s.upload(full, f"{DIR}/in.tar.gz")
            out, code = s.run(f"{HOME}; setsid nohup python {DIR}/job.py > {DIR}/job.log 2>&1 < /dev/null "
                              "& echo started")
        except Exception as e:  # noqa: BLE001
            err = " ".join(str(e).split())[:200]
            return None, f"{gpu}: the Studio started, but the job could not be put on it: {err}"
        if code != 0:
            return None, f"{gpu}: the Studio started, but the job did not: {out[-300:]}"
        poll = float(cfg.get("poll_seconds", 60))
        tail, misses = "", 0
        while now() < end + 300:
            sleep(poll)
            try:
                out, _ = s.run(f"{HOME}; if [ -f {DIR}/DONE ]; then echo {DONE}; "
                               f"elif ! ps -eo args | grep -v grep | grep -q '{DIR}/job.py'; then echo {GONE}; fi; "
                               f"tail -c 1500 {DIR}/job.log 2>/dev/null")
                misses = 0
            except Exception as e:  # noqa: BLE001 - a missed look is not fatal; five in a row are
                misses += 1
                if misses >= 5:
                    r["error"] = f"lost touch with the Studio: {' '.join(str(e).split())[:200]}"
                    break
                continue
            tail = out or tail
            if out.lstrip().startswith(DONE):
                r["ok"] = True
                break
            if out.lstrip().startswith(GONE):                   # it died: no point paying for the rest of the cap
                r["error"] = f"the job stopped without finishing: {tail[-400:]}"
                break
            if s.status not in ("Running", "Pending"):
                r["error"] = f"the Studio stopped mid-run ({s.status}): {tail[-400:]}"
                break
        else:
            r["error"] = f"the job did not finish in {run_min + setup:.0f} min: {tail[-400:]}"
        for _ in range(2):                                          # finished or not: fetch what it made
            try:
                s.download(f"{DIR}/out.tar.gz", out_tgz)
                if out_tgz.exists():
                    break
            except Exception as e:  # noqa: BLE001
                r["error"] = (r["error"] + f"; download failed: {' '.join(str(e).split())[:200]}").lstrip("; ")
    finally:
        if s is not None:
            try:
                s.stop()
            except Exception as e:  # noqa: BLE001 - said loudly: a running Studio spends credits
                print(f"Lightning: COULD NOT STOP the Studio ({e}); it stops itself at its time limit", flush=True)
    secs = now() - t0
    after = api.balance()
    usage = {"vm_seconds": round(secs), "gpu": gpu,
             "credits_used": round(bal - after, 2) if after is not None else None}
    print(f"Lightning: {usage['credits_used']} credits used on {gpu}, {after} left", flush=True)
    rj, _ = _read_results(out_tgz, d / "res") if out_tgz.exists() else (None, None)
    if rj is None:
        rj = {"batch_id": batch_id, "jobs": {}, "error": f"lightning: {r['error'] or 'the worker wrote no results'}"}
    elif not r["ok"]:
        rj["runner_error"] = str(r["error"])[:1500]
        rj["error"] = rj.get("error") or "lightning: the run did not finish; the outputs it made were kept"
    rj.update(usage)
    if (d / "res").exists():
        rj["_out"] = str(next((x.parent for x in (d / "res").rglob("results.json")), d / "res"))
    return rj, ""


def smoke(api, cfg: dict, work: Path) -> dict:
    """Free check of the whole path on the Studio's CPU machine (no GPU, no credits): start it, put a file there,
    read it back with a command, fetch it, stop it."""
    work.mkdir(parents=True, exist_ok=True)
    f = work / "smoke.txt"
    f.write_text(f"mochizuki {time.time():.0f}\n")
    s = None
    res: dict = {"ok": False}
    try:
        s = api.studio(cfg.get("studio", "mochizuki-finish"))
        if s.status in ("Running", "Pending"):
            s.stop()
        s.start("CPU", max_runtime=1800)
        s.run(f"{HOME}; mkdir -p {DIR}")
        s.upload(f, f"{DIR}/smoke.txt")
        out, code = s.run(f"{HOME}; pwd; cat {DIR}/smoke.txt; python -c 'import torch; print(torch.__version__)'")
        res["remote"] = out[-400:]
        back = work / "smoke.back.txt"
        s.download(f"{DIR}/smoke.txt", back)
        res["ok"] = code == 0 and back.exists() and back.read_text() == f.read_text()
    except Exception as e:  # noqa: BLE001
        res["error"] = " ".join(str(e).split())[:400]
    finally:
        if s is not None:
            try:
                s.stop()
            except Exception as e:  # noqa: BLE001
                res["stop_error"] = str(e)[:200]
    return res
