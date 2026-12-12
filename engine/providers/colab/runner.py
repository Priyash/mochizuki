"""Runner side (GitHub Actions): `python -m engine colab-runner` takes the waiting Colab batch, opens a
VM (the first GPU granted, in config order), runs the worker there, fetches what it made, always
stops the VM, and uploads the results to the release."""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import tarfile
import threading
import time
from pathlib import Path

from ..base import WORKER
from ..release import Release
from ..release import names as _names
from .cli import ColabCLI, _redact
from .config import NAME, SESSION_PREFIX
from .config import log as _log

_ANSI = re.compile(r"\x1b\[[0-9;]*m")             # the colab CLI's colours, in its error lines

JOB = r'''
# mochizuki job on a Colab VM. Written by engine/providers/colab/runner.py; runs in the VM's kernel.
import json, os, subprocess, sys, tarfile, threading, time
batch, deadline = os.environ["MOCHI_BATCH"], float(os.environ["MOCHI_DEADLINE"])
release_after = float(os.environ.get("MOCHI_RELEASE_AFTER", "1200"))

def release_vm(why):
    print(f"[job] releasing this VM: {why}", flush=True)
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception as e:
        print(f"[job] could not release the VM ({e})", flush=True)

# A last guard if the runner is gone: release the VM after the deadline, whatever happens.
threading.Timer(max(60.0, deadline + release_after - time.time()), release_vm, ["deadline"]).start()
os.makedirs("/content/in", exist_ok=True)
with tarfile.open("/content/in.tar.gz") as t:
    t.extractall("/content/in")
os.environ.setdefault("HF_HOME", "/content/hf")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
pkgs = json.loads(os.environ.get("MOCHI_PACKAGES", "[]"))
print(f"[job] installing {len(pkgs)} packages", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)
cmd = [sys.executable, "/content/in/worker.py", "--manifest", "/content/in/manifest.json", "--inputs", "/content/in",
       "--out", "/content/out", "--engine-set", os.environ.get("MOCHI_ENGINE_SET", "gpu"), "--expect-batch", batch]

def pack():
    # What the worker has made so far, ready to download at any moment: if the runner loses this
    # job, it still fetches every finished output. Written aside, then swapped in whole.
    with tarfile.open("/content/out.tar.part", "w") as t:   # outputs are PNG/MP4: compressing gains nothing
        if os.path.isdir("/content/out"):
            t.add("/content/out", arcname="out")
    os.replace("/content/out.tar.part", "/content/out.tar.gz")

p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:                       # streaming keeps the CLI's exec alive and shows progress
    print(line.rstrip(), flush=True)
    if " ok in " in line or " failed: " in line or "MOCHI-PACK" in line:   # a job done, or a checkpoint saved
        pack()
code = p.wait()
print(f"[job] worker exit code {code}", flush=True)
pack()
print("[job] MOCHI-DONE", flush=True)
# If the runner never collects and stops us, give the VM back anyway.
threading.Timer(release_after, release_vm, ["results not collected"]).start()
'''


def stop_gpu_vms(cli, keep: set | None = None, why: str = "left behind") -> int | None:
    """Stop every GPU VM on the account except `keep`: a GPU VM nobody is using still bills units.
    The account's Colab GPUs belong to this pipeline (docs/colab.md). How many it stopped, or None
    if the account's VMs could not be listed (so nobody can say whether one is running)."""
    found = cli.assignments()
    if found is None:
        _log("could not list the account's Colab VMs", event="vms.list_failed", level="warn")
        return None
    n = 0
    for a in found:
        acc = str(a.get("accelerator", "")).upper()
        if a["endpoint"] in (keep or set()) or acc in ("", "NONE", "CPU"):
            continue
        ok = cli.unassign(a["endpoint"])
        _log(
            f"{'stopped' if ok else 'could not stop'} a {acc} VM {why}",
            event="vm.stopped" if ok else "vm.stop_failed",
            level="info" if ok else "error",
            gpu=acc,
        )
        n += ok
    return n


GPU_RETRY_SECONDS = 120          # between rounds of GPU requests, when the runner keeps asking
LATE_POLL_SECONDS = 30           # while it waits, how often it looks for a VM Colab assigned to a request that gave up
LATE_VM_WAIT_SECONDS = 120       # after its last round gave up: how long it still looks (colab.late_vm_wait_seconds)
CPU = "CPU"                      # in colab.gpus: a CPU VM (no --gpu), for a finish run session after session
ONE_SHAPE = frozenset({"L4"})    # GPUs Colab offers in one shape only: the CLI ignores --high-mem for them


def gpu_wait_seconds(cfg: dict, now: float | None = None) -> float:
    """How long to keep asking for a GPU: colab.gpu_wait_minutes, but never so long that the batch's run
    would outlast this GitHub job (COLAB_JOB_DEADLINE, epoch seconds, set by colab-run.yml): a job cut off
    mid-run could leave its VM billing. With no known end to the job, one round only."""
    end = os.environ.get("COLAB_JOB_DEADLINE")
    if not end:
        return 0.0
    want = float(cfg.get("gpu_wait_minutes") or 0) * 60
    return max(0.0, min(want, float(end) - (time.time() if now is None else now) - _wait_cap(cfg) - 300))


def _wait_cap(cfg: dict) -> float:
    return float(cfg["batch_hours"]) * 3600 + float(cfg["setup_minutes"]) * 60 + 1800


def _spec_of(a: dict) -> str:
    """A listed VM named as the config names a GPU: "A100", or "A100:hm" for the high-RAM shape."""
    acc = str(a.get("accelerator", "")).upper()
    return acc + (":hm" if a.get("shape") == "hm" and acc not in ONE_SHAPE else "")


def adoptable(cfg: dict) -> list[str]:
    """The GPUs a VM may be kept on when it comes up after its request gave up, best first: colab.adopt_gpus
    (a finish race names the ones it may use, each already checked against the balance), else the GPUs the run
    asks for (a batch is sized at the dearest of them). "NAME:hm" is the high-RAM shape."""
    given = cfg.get("adopt_gpus")
    if given is None:
        hm = set(cfg.get("high_mem_gpus", []))
        given = [g + (":hm" if g in hm else "") for g in cfg["gpus"]]
    out = []
    for g in given:
        base, _, shape = str(g).partition(":")
        base = base.upper()
        if base != CPU:
            out.append(base + (":hm" if shape == "hm" and base not in ONE_SHAPE else ""))
    return out


def _adopt_late(cli, session: str, before: set, allowed: list[str]) -> dict | None:
    """A GPU VM Colab assigned after a request gave up (one the account did not have when this run began), of a
    GPU the run may use, opened as `session` as if that request had returned it. It was asked for and bills until
    it is stopped, so it is used, not stopped (29 Nov and 12 Dec: a late A100 ran idle for 1.8 units, then was
    stopped, while the test went on asking for another). Its listing (endpoint, accelerator, shape), or None."""
    found = cli.assignments() if allowed else None
    late = sorted((a for a in found or [] if a["endpoint"] not in before and _spec_of(a) in allowed),
                  key=lambda a: allowed.index(_spec_of(a)))
    for a in late:
        if cli.adopt(session, a["endpoint"]):
            return a
    return None


def _wait_for_late(cli, session: str, before: set, allowed: list[str], seconds: float, sleep) -> dict | None:
    """Look for a late VM (_adopt_late) now and every LATE_POLL_SECONDS until `seconds` are up."""
    end = time.time() + seconds
    while True:
        kept = _adopt_late(cli, session, before, allowed)
        left = end - time.time()
        if kept or left <= 0:
            return kept
        sleep(min(LATE_POLL_SECONDS, left))


def _answer(cli, mark: int, last: str) -> str:
    """Why a GPU request failed: what Colab itself answered (the CLI's debug log, from `mark`), where the CLI
    printed only its stock line for a 502, 503 or 504 (a hint about accepting the Colab Terms, which only a
    first-time account needs: it hid the answer for two hours on 12 Dec); else the CLI's last line."""
    said = "; ".join(cli.answers_since(mark))
    if not said:
        return last
    if "Backend returned HTTP" in last:              # the stock line: Colab's own words are the news
        return said
    return f"{said[:150]} | {last}"                  # e.g. the plan refusal: both, Colab's words first


def run_remote(cli: ColabCLI, cfg: dict, session: str, inputs_tgz: Path, batch_id: str, out_tgz: Path,
               packages: list[str], engine_set: str = "gpu", beat=None, gpu_wait: float = 0.0,
               sleep=time.sleep, known: set | None = None) -> dict:
    """One VM: open it (first GPU that is granted), run the job, fetch the results, always stop it.
    With `gpu_wait` seconds, it keeps asking for the GPUs, round after round, until one is granted or the
    time is up: nothing bills until a VM comes up, and Colab's GPUs come and go by the hour.

    A request that gave up may still be filled: Colab assigns the VM minutes later, and it bills from then on.
    After each failed request, while it waits between rounds and for colab.late_vm_wait_seconds after the last,
    the account's VMs are looked at; a VM that is new since the run began (not in `known`, the VMs the account
    had then) and of a GPU in colab.adopt_gpus (else colab.gpus) is KEPT: opened as this run's session and used
    in place of another request ("adopted": the result says so). Any other new GPU VM is stopped.

    The result says what really happened, including GPU VMs that came up after their request had
    given up and were stopped ("late_vms": they ran and may have billed) and whether the
    account's VMs could be checked at all ("vms_unchecked"), and the rate Colab bills the VM at
    ("units_per_hour", read once it is up).

    A CPU VM ("CPU" in cfg["gpus"]) is asked for without --gpu. A run of CPU VMs alone never stops
    the account's GPU VMs: a CPU request leaves no late GPU VM, and the CPU run is not the Colab
    runner (it runs beside it; docs: finish-test --backend cpu)."""
    gpu = None
    tried: list[str] = []
    late, unchecked, rounds = 0, False, 0
    cpu_only = all(str(g).upper() == CPU for g in cfg["gpus"])
    before = set(known) if known is not None else (
        {a["endpoint"] for a in (cli.assignments() or [])} if not cpu_only else set())
    allowed = [] if cpu_only else adoptable(cfg)
    grace = 0.0 if cpu_only else float(cfg.get("late_vm_wait_seconds", LATE_VM_WAIT_SECONDS) or 0)
    kept: dict | None = None
    ask_until = time.time() + max(0.0, float(gpu_wait or 0))
    while gpu is None and kept is None:
        rounds, tried = rounds + 1, []
        for g in cfg["gpus"]:
            hm = ["--high-mem"] if g in cfg.get("high_mem_gpus", []) else []
            kind = [] if str(g).upper() == CPU else ["--gpu", g]
            mark = cli.log_mark()
            code, out = cli.run(["new", "-s", session, *kind, *hm], timeout=2400)
            if code == 0:
                gpu = g
                break
            last = _ANSI.sub("", out.strip().splitlines()[-1]) if out.strip() else str(code)
            tried.append(_redact(f"{g}: {_answer(cli, mark, last)}")[:300])  # colours off first: Colab's answer fits
            if cpu_only:
                continue
            kept = _adopt_late(cli, session, before, allowed)
            if kept:
                break
            n = stop_gpu_vms(cli, keep=before, why=f"that came up after the {g} request gave up")
            late, unchecked = late + (n or 0), unchecked or n is None
        if gpu is not None or kept is not None:
            break
        if time.time() + GPU_RETRY_SECONDS < ask_until:
            _log(f"no GPU in round {rounds} ({'; '.join(tried)}); asking again in "
                 f"{GPU_RETRY_SECONDS // 60} min, until {time.strftime('%H:%M', time.gmtime(ask_until))} UTC",
                 event="gpu.retry", level="warn", round=rounds)
            kept = _wait_for_late(cli, session, before, allowed, GPU_RETRY_SECONDS, sleep)
        else:
            kept = _wait_for_late(cli, session, before, allowed, grace, sleep)
            break
    if kept:
        gpu = str(kept["accelerator"]).upper()
        _log(f"kept the {_spec_of(kept)} VM that came up after its request gave up, in place of another request",
             event="vm.adopted", session=session, gpu=gpu, round=rounds)
        n = stop_gpu_vms(cli, keep=before | {kept["endpoint"]}, why="beside the late VM that was kept")
        late, unchecked = late + (n or 0), unchecked or n is None
    if gpu is None:
        error = (f"no GPU granted in time ({rounds} round(s) of requests): " if rounds > 1
                 else "no GPU granted in time: ") + "; ".join(tried)
        if late:
            error += f" ({late} GPU VM(s) came up late and were stopped)"
        return {"ok": False, "gpu": None, "late_vms": late, "vms_unchecked": unchecked, "error": error}
    t0 = time.time()
    rate = cli.rate()
    _log(f"session {session} on {gpu}" + (", billed " + f"{rate} units/h" if rate is not None else ""),
         event="vm.granted", session=session, gpu=gpu, units_per_hour=rate, adopted=bool(kept))
    spec = _spec_of(kept) if kept else gpu + (":hm" if gpu in cfg.get("high_mem_gpus", []) and gpu not in ONE_SHAPE
                                              else "")
    got = {"gpu": gpu, "spec": spec, "adopted": bool(kept), "late_vms": late, "units_per_hour": rate}
    try:
        mine = kept["endpoint"] if kept else (None if cpu_only else cli.endpoint(session))
        if mine:              # a second VM may have come up while this one was asked for: it would bill all run
            n = stop_gpu_vms(cli, keep=before | {mine}, why="that came up while this one was asked for")
            got["late_vms"] = late + (n or 0)
        for attempt in range(3 if kept else 1):       # a VM kept after the fact: its proxy may need a moment
            code, out = cli.run(["upload", "-s", session, str(inputs_tgz), "/content/in.tar.gz"], timeout=1800)
            if code == 0:
                break
            if attempt < 2 and kept:
                sleep(15)
        if code != 0:
            return {**got, "ok": False, "error": f"upload failed: {out[-300:]}"}
        job = inputs_tgz.parent / "colab_job.py"
        job.write_text(JOB)
        deadline = time.time() + _wait_cap(cfg)
        env = [f"MOCHI_BATCH={batch_id}", f"MOCHI_DEADLINE={deadline:.0f}", f"MOCHI_ENGINE_SET={engine_set}",
               f"MOCHI_PACKAGES={json.dumps(packages)}",
               f"MOCHI_RELEASE_AFTER={float(cfg['release_after_minutes']) * 60:.0f}"]
        args = ["exec", "-s", session, "-f", str(job), "--timeout", "0"]
        for e in env:
            args += ["--env", e]
        done = {"n": 0}

        def on_line(line):
            if " ok in " in line or " failed: " in line:
                done["n"] += 1
                if beat:
                    beat(done["n"])

        code, tail = cli.stream(args, deadline, on_line)
        if "MOCHI-DONE" not in tail:
            # The job re-packs its outputs after every finished job: fetch what it made so far.
            partial = salvage(cli, session, out_tgz)
            return {**got, "ok": False, "partial": partial,
                    "error": f"job did not finish (exit {code}): {tail[-600:]}", "seconds": time.time() - t0}
        if not _download(cli, session, out_tgz):
            return {**got, "ok": False, "error": "download failed twice", "seconds": time.time() - t0}
        return {**got, "ok": True, "seconds": time.time() - t0}
    finally:
        code, out = cli.run(["stop", "-s", session], timeout=300)
        _log(
            f"session {session} stopped" if code == 0 else f"session {session} stop said: {out.strip()[-200:]}",
            event="vm.stopped" if code == 0 else "vm.stop_failed",
            level="info" if code == 0 else "error",
            session=session,
        )
        # Anything still up now bills for nothing: a GPU granted late while this one ran, or this
        # one if `stop` failed. (Not after a CPU run: it asked for no GPU, and runs beside the runner.)
        if not cpu_only:
            stop_gpu_vms(cli, keep=before, why="still running after the batch")


def _download(cli, session: str, out_tgz: Path, tries: int = 2, timeout: int = 3600) -> bool:
    for _ in range(tries):
        code, _out = cli.run(["download", "-s", session, "/content/out.tar.gz", str(out_tgz)], timeout=timeout)
        if code == 0 and out_tgz.exists():
            return True
    return False


def salvage(cli, session: str, out_tgz: Path) -> bool:
    """After a run that did not finish, fetch the outputs the job packed so far, before the VM is
    stopped. False if there was nothing to fetch (the job made nothing, or the VM is gone)."""
    ok = _download(cli, session, out_tgz, tries=1, timeout=900)
    _log(f"session {session}: " + ("fetched what the worker had made" if ok else "nothing could be fetched"),
         event="salvage.done" if ok else "salvage.none", level="info" if ok else "warn")
    return ok


def take_one(rel: Release, work: Path, cli: ColabCLI, cfg: dict, packages: list[str]) -> str | None:
    """Claim the oldest waiting Colab batch and run it. The batch id, or None if nothing ran."""
    stop_gpu_vms(cli)            # first, whatever happens: a VM left behind by a run that died still bills
    a = rel.assets()
    waiting = sorted((x for x in a.values() if x["name"].startswith(f"{NAME}-") and x["name"].endswith(".tar.gz")
                      and not x["name"].endswith(".results.tar.gz")), key=lambda x: x.get("created_at", ""))
    waiting = [x for x in waiting if _names(x["name"][len(NAME) + 1:-7], NAME)["claim"] not in a]
    if not waiting:
        _log("no Colab batch is waiting", event="batch.none")
        return None
    bal = cli.balance()
    if bal is not None and bal < float(cfg["min_balance_units"]):
        _log(
            f"only {bal:.1f} compute units left (minimum {cfg['min_balance_units']}); not starting a VM",
            event="balance.low",
            level="warn",
            balance=bal,
            minimum=cfg["min_balance_units"],
        )
        return None
    asset = waiting[0]
    batch_id = asset["name"][len(NAME) + 1:-7]
    n = _names(batch_id, NAME)
    d = work / batch_id
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    claim = d / n["claim"]
    claim.write_text(json.dumps({"host": socket.gethostname(), "at": time.time(), "balance": bal}))
    rel.upload(claim)
    _log(
        f"claimed {batch_id} (balance {bal if bal is not None else '?'} units)",
        event="batch.claimed",
        batch=batch_id,
        balance=bal,
    )
    rel.download(asset, d / n["inputs"])
    with tarfile.open(d / n["inputs"]) as t:          # the worker travels with the inputs
        try:
            t.extractall(d / "in", filter="data")
        except TypeError:
            t.extractall(d / "in")
    manifest = json.loads((d / "in" / "manifest.json").read_text(encoding="utf-8"))
    total = len(manifest["jobs"])
    if bal is not None:                            # never let the balance run dry mid-batch: Colab would kill
        rate = max(float(cfg["units_per_hour"].get(g, 6.0)) for g in cfg["gpus"])   # the VM and lose its stills
        setup = float(cfg["setup_minutes"]) * 60
        afford = (bal - 1.0) / rate * 3600 - setup - 600
        if afford < 900:
            _log(
                f"{bal:.1f} units buy under 15 min of work at the {rate} units/h rate; not starting a VM",
                event="balance.low",
                level="warn",
                balance=bal,
                rate=rate,
            )
            rel.delete(n["claim"])
            return None
        if afford < float(manifest.get("deadline_seconds", 1e9)):
            _log(
                f"balance {bal:.1f} units: this batch gets {afford / 60:.0f} min; the rest waits for the next one",
                event="batch.shrunk",
                level="warn",
                batch=batch_id,
                minutes=round(afford / 60),
                balance=bal,
            )
            manifest["deadline_seconds"] = afford
            (d / "in" / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            cfg = {**cfg, "batch_hours": afford / 3600}
    # the VM never needs longer than the batch's own deadline: a test asks for less than batch_hours
    cfg = {**cfg, "batch_hours": min(float(cfg["batch_hours"]), float(manifest.get("deadline_seconds", 1e9)) / 3600)}
    gpu_wait = gpu_wait_seconds(cfg)
    shutil.copyfile(WORKER, d / "in" / "worker.py")
    full = d / "full.tar.gz"
    with tarfile.open(full, "w:gz") as t:
        for f in sorted((d / "in").iterdir()):
            t.add(f, arcname=f.name)

    def send(done):
        f = d / n["progress"]
        f.write_text(json.dumps({"done": done, "total": total, "at": time.time()}))
        try:
            rel.upload(f)
        except Exception as e:  # noqa: BLE001 - a missed heartbeat is not fatal
            _log(f"heartbeat failed: {e}", event="heartbeat.failed", level="warn")

    stop = threading.Event()
    done = {"n": 0}

    def beat_loop():
        while not stop.wait(float(cfg["heartbeat_minutes"]) * 60):
            send(done["n"])

    def beat(k):
        done["n"] = k
        send(k)

    send(0)
    threading.Thread(target=beat_loop, daemon=True).start()
    out_tgz = d / "out.tar.gz"
    try:
        r = run_remote(cli, cfg, f"{SESSION_PREFIX}{batch_id[-11:]}", full, batch_id, out_tgz, packages, beat=beat,
                       gpu_wait=gpu_wait)
    finally:
        stop.set()
    if r.get("gpu") is None:                       # no GPU in time: the batch waits for the next run
        if r.get("late_vms"):                      # ... but a VM did come up late: it ran, and may have billed
            after = cli.balance()
            used = round(bal - after, 2) if bal is not None and after is not None else None
            _log(f"{batch_id}: {r['error']}; left waiting. The late VM(s) ran until stopped: "
                 f"{used if used is not None else 'an unknown number of'} units used",
                 event="gpu.late", level="warn", batch=batch_id, vms=r["late_vms"], units=used, balance=after)
        elif r.get("vms_unchecked"):
            _log(f"{batch_id}: {r['error']}; left waiting. The account's VMs could not be listed, so a late VM "
                 "can't be ruled out: check the Colab console", event="gpu.unchecked", level="warn", batch=batch_id)
        else:
            _log(f"{batch_id}: {r['error']}; left waiting, no VM came up, nothing billed",
                 event="gpu.none", level="warn", batch=batch_id, billed=0)
        for k in ("claim", "progress"):
            rel.delete(n[k])
        return None
    after = cli.balance()
    usage = {"vm_seconds": round(r.get("seconds", 0) + 120), "gpu": r.get("gpu"),   # + opening the VM
             "units_used": round(bal - after, 2) if bal is not None and after is not None else None}
    _log(
        f"{batch_id}: {usage['units_used']} units used, balance now {after}",
        event="units.used",
        batch=batch_id,
        units=usage["units_used"],
        balance=after,
        gpu=usage["gpu"],
    )
    res_tgz = d / n["results"]
    (d / "out").mkdir(exist_ok=True)
    rj, base = _read_results(out_tgz, d / "res") if (r["ok"] or r.get("partial")) else (None, None)
    if not r["ok"]:                                # jobs it did not finish are freed; they do not count against shots
        _log(f"{batch_id}: {r['error']}" + (f"; kept the {len(rj['jobs'])} job(s) it finished" if rj else ""),
             event="batch.failed", level="error", batch=batch_id, gpu=r.get("gpu"))
        if rj:                                     # the run's log tail stays out of "error", where a word
            rj["runner_error"] = r["error"][:1500]  # like "stale" would make the producer drop every output
            rj["error"] = rj.get("error") or "colab: the run did not finish; the outputs it made were kept"
    if rj is None:                                 # a VM ran it, and the worker saved nothing: a machine failure
        why = r.get("error") or "the worker wrote no results"
        rj, base = {"batch_id": batch_id, "jobs": {}, "error": f"colab: {why}"[:1500], "finished": False}, d / "out"
    assert base is not None                       # set with the results, or just above
    rj.update(usage)
    (base / "results.json").write_text(json.dumps(rj))
    with tarfile.open(res_tgz, "w:gz") as t:
        t.add(base, arcname="out")
    _retry(lambda: rel.upload(res_tgz), what=f"upload of {res_tgz.name}")
    _log(
        f"{batch_id}: results uploaded ({'ok' if r['ok'] else 'failed'}, GPU {r.get('gpu')}, "
        f"{r.get('seconds', 0) / 60:.0f} min on the VM)",
        event="batch.done",
        batch=batch_id,
        ok=r["ok"],
        gpu=r.get("gpu"),
        vm_min=round(r.get("seconds", 0) / 60),
    )
    return batch_id


def _affordable(cfg: dict, bal: float, minutes: float, spec: str) -> bool:
    """A run of `minutes` on `spec` fits the balance (the guard of run_inputs, at that GPU's own rate)."""
    rates = cfg["units_per_hour"]
    rate = float(rates.get(spec, rates.get(spec.partition(":")[0], 6.0)))
    return bal >= float(cfg["min_balance_units"]) and \
        (bal - 1.0) / rate * 3600 - float(cfg["setup_minutes"]) * 60 - 600 >= minutes * 60


def run_inputs(cli: ColabCLI, cfg: dict, data: Path, batch_id: str, work: Path, packages: list[str],
               minutes: float, known: set | None = None) -> tuple[dict | None, str]:
    """One round of GPU requests (each of colab.gpus once) for a finish test's own inputs, outside the batches
    release: the test's worker and manifest in `data`, its run capped at `minutes`. (None, why) if no GPU was
    granted or the balance is too small for the run; else (the worker's results with gpu, vm_seconds and
    units_used, ""), whatever happened on the VM. The same guards as a batch: the minimum balance, enough
    units for the whole cap at the dearest GPU's rate, and the VM always stopped. A VM that comes up after its
    request gave up is kept (run_remote) only if it is of a GPU in colab.adopt_gpus (else colab.gpus) whose own
    rate the balance covers for the whole cap too; `known`: the endpoints the account's VMs had before the race."""
    bal = cli.balance()
    if bal is None:
        return None, "could not read the Colab balance"
    rate = max(float(cfg["units_per_hour"].get(g, 6.0)) for g in cfg["gpus"])
    setup = float(cfg["setup_minutes"]) * 60
    if bal < float(cfg["min_balance_units"]) or (bal - 1.0) / rate * 3600 - setup - 600 < minutes * 60:
        return None, f"balance {bal:.1f} units does not cover {minutes:.0f} min at {rate} units/h"
    d = work / batch_id
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(data, d / "in")
    m = d / "in" / "manifest.json"
    manifest = json.loads(m.read_text(encoding="utf-8"))
    manifest["deadline_seconds"] = minutes * 60 - 600                  # Colab's own cap, not Kaggle's
    m.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    full = d / "full.tar.gz"
    with tarfile.open(full, "w:gz") as t:
        for f in sorted((d / "in").iterdir()):
            t.add(f, arcname=f.name)
    run_cfg = {**cfg, "batch_hours": minutes / 60,
               "adopt_gpus": [g for g in adoptable(cfg) if _affordable(cfg, bal, minutes, g)]}
    out_tgz = d / "out.tar.gz"
    r = run_remote(cli, run_cfg, f"{SESSION_PREFIX}{batch_id[-11:]}", full, batch_id, out_tgz, packages, gpu_wait=0,
                   known=known)
    if r.get("gpu") is None:
        if r.get("late_vms"):
            return None, f"{r['error']}: a GPU came up late, ran until stopped and may have billed"
        return None, r["error"]
    after = cli.balance()
    usage = {"vm_seconds": round(r.get("seconds", 0) + 120), "gpu": r.get("gpu"), "spec": r.get("spec"),
             "adopted": r.get("adopted", False),
             "units_used": round(bal - after, 2) if after is not None else None,
             "units_per_hour": r.get("units_per_hour")}
    _log(f"{batch_id}: {usage['units_used']} units used on {usage['gpu']}, balance now {after}",
         event="units.used", batch=batch_id, units=usage["units_used"], balance=after, gpu=usage["gpu"])
    rj, _ = _read_results(out_tgz, d / "res") if (r["ok"] or r.get("partial")) else (None, None)
    if rj is None:
        rj = {"batch_id": batch_id, "jobs": {}, "error": f"colab: {r.get('error') or 'the worker wrote no results'}"}
    elif not r["ok"]:
        rj["runner_error"] = str(r.get("error"))[:1500]
        rj["error"] = rj.get("error") or "colab: the run did not finish; the outputs it made were kept"
    rj.update(usage)
    if (d / "res").exists():                     # the clips the finish test lays beside the render
        rj["_out"] = str(next((x.parent for x in (d / "res").rglob("results.json")), d / "res"))
    return rj, ""


def wait_cap_seconds(cfg: dict, minutes: float) -> float:
    """How long a run capped at `minutes` may hold its VM, opening and fetching included."""
    return _wait_cap({**cfg, "batch_hours": minutes / 60}) + 600


def _read_results(out_tgz: Path, dest: Path) -> tuple[dict | None, Path | None]:
    """The worker's results.json and its folder from a downloaded archive; (None, None) if the
    archive is missing, broken, or holds no readable results."""
    try:
        with tarfile.open(out_tgz) as t:
            try:
                t.extractall(dest, filter="data")
            except TypeError:
                t.extractall(dest)
        found = list(dest.rglob("results.json"))
        if not found:
            return None, None
        return json.loads(found[0].read_text(encoding="utf-8")), found[0].parent
    except (OSError, tarfile.TarError, ValueError) as e:
        _log(f"could not read the results in {out_tgz.name}: {e}", event="results.unreadable", level="warn")
        return None, None


def _retry(fn, what: str, tries: int = 3, wait: float = 10.0):
    """GitHub's API fails now and then; results that cost units are worth a second and third try."""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            _log(f"{what} failed ({e}); trying again", event="retry", level="warn")
            time.sleep(wait * (i + 1))
