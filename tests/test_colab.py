"""Colab backend: the producer queues a batch, the runner runs it on a (fake) Colab VM, the
producer collects it; money guards and failures free the jobs."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from test_mac import FakeRelease
from test_pipeline import copy_project

from engine import scheduler as sched
from engine import steps
from engine.providers import colab as cb
from engine.providers.base import WORKER
from engine.providers.kaggle import LocalKaggle
from engine.providers.release import Release


class FakeColab:
    """Plays the `colab` CLI: one VM is a folder; exec runs the job's worker with stub engines."""

    def __init__(self, root: Path, grant=("A100",), balance=50.0, leftover=(), rate=None):
        self.root, self.grant, self.bal = root, set(grant), balance
        self.vms: dict[str, Path] = {}
        self.left = list(leftover)
        self.calls: list[list[str]] = []
        self.gpu: dict[str, str] = {}
        self.orphans: list[dict] = []
        self.units_per_hour = rate                         # what `colab usage` says once a VM is up
        self.alias: dict[str, str] = {}                    # session -> endpoint of a VM opened under that name later
        self.said: list[str] = []                          # Colab's answers, as the CLI's log would show them

    def run(self, args, timeout=None):
        self.calls.append(args)
        cmd = args[0]
        if cmd == "usage":
            return 0, f"Current balance: {self.bal:.2f} compute units\nUsage rate: 0.00/hr\n"
        if cmd == "sessions":
            return 0, "\n".join(self.left)
        s = args[args.index("-s") + 1]
        if cmd == "new":                                   # no --gpu: a CPU VM ("CPU:hm" with --high-mem)
            gpu = args[args.index("--gpu") + 1] if "--gpu" in args else "CPU" + (":hm" if "--high-mem" in args else "")
            if gpu not in self.grant:
                return 1, "[colab] Backend rejected accelerator"
            self.vms[s] = self.root / s
            shutil.rmtree(self.vms[s], ignore_errors=True)     # a new VM is a clean machine, whatever its name
            self.vms[s].mkdir(parents=True)
            self.gpu[s] = gpu
            return 0, "connected"
        if cmd == "upload":
            shutil.copyfile(args[3], self.vms[s] / Path(args[4]).name)
            return 0, ""
        if cmd == "download":
            shutil.copyfile(self.vms[s] / Path(args[3]).name, args[4])
            return 0, ""
        if cmd == "stop":
            if s in self.left:
                self.left.remove(s)
            self.vms.pop(s, None)
            return 0, ""
        return 1, f"unknown {args}"

    def assignments(self):                                 # Colab names a CPU VM's accelerator NONE
        return [{"endpoint": self.alias.get(k, k), "accelerator": "NONE" if v.startswith("CPU") else v}
                for k, v in self.gpu.items() if k in self.vms] + self.orphans

    def unassign(self, endpoint):
        self.calls.append(["unassign", endpoint])
        self.orphans = [o for o in self.orphans if o["endpoint"] != endpoint]
        for s in [s for s in self.vms if self.alias.get(s, s) == endpoint]:
            self.vms.pop(s)
        return True

    def adopt(self, session, endpoint):                    # the CLI's state written for a VM that came up late
        self.calls.append(["adopt", session, endpoint])
        found = next((o for o in self.orphans if o["endpoint"] == endpoint), None)
        if found is None:
            return False
        self.orphans.remove(found)
        self.vms[session] = self.root / session
        shutil.rmtree(self.vms[session], ignore_errors=True)
        self.vms[session].mkdir(parents=True)
        self.gpu[session], self.alias[session] = found["accelerator"], endpoint
        return True

    def endpoint(self, session):
        return self.alias.get(session, session) if session in self.vms else None

    def log_mark(self):
        return len(self.said)

    def answers_since(self, mark, limit=3):
        return self.said[mark:][-limit:]

    def stream(self, args, deadline, on_line=None):
        self.calls.append(args)
        s = args[args.index("-s") + 1]
        vm = self.vms[s]
        env = dict(a.split("=", 1) for a in args[args.index("--env"):][1::2])
        with tarfile.open(vm / "in.tar.gz") as t:
            t.extractall(vm / "in", filter="data")
        r = subprocess.run(
            [
                sys.executable,
                str(vm / "in" / "worker.py"),
                "--manifest",
                str(vm / "in" / "manifest.json"),
                "--inputs",
                str(vm / "in"),
                "--out",
                str(vm / "out"),
                "--engine-set",
                "stub",
                "--expect-batch",
                env["MOCHI_BATCH"],
            ],
            capture_output=True,
            text=True,
        )
        lines = (r.stdout + r.stderr).splitlines() + ["[job] MOCHI-DONE"]
        for ln in lines:
            if on_line:
                on_line(ln)
        with tarfile.open(vm / "out.tar.gz", "w:gz") as t:
            t.add(vm / "out", arcname="out")
        return 0, "\n".join(lines[-60:])

    def balance(self):
        return self.bal

    def rate(self):
        return self.units_per_hour

    def sessions(self):
        return list(self.left)


def _setup(tmp_path, **cfg):
    d = tmp_path / "p"
    d.mkdir()
    proj = copy_project(d, cfg_edit=lambda c: c.update(colab={"enabled": True, **cfg},
                                                       kaggle={**c["kaggle"], "stages": ["video"]}))
    for f in (proj.root / "style_bible" / "refs").glob("*.png"):
        f.unlink()                                       # chapter 1 needs its reference stills
    fr = FakeRelease(tmp_path / "release")
    return proj, steps.open_ledger(proj), fr, cb.ColabProvider(proj, "o/r", gh=fr.gh)


def test_batch_runs_on_colab_and_comes_back(tmp_path):
    proj, led, fr, colab = _setup(tmp_path)
    r = sched.tick(proj, led, colab, 1, engine_set="stub")
    assert r["action"] == "built_and_submitted" and r["stage"] == "refs", r
    bid = led.active_batch("colab")["id"]
    assert fr.names() == [f"colab-{bid}.tar.gz"]
    fake = FakeColab(tmp_path / "vms", grant=("L4",))
    fake.orphans = [{"endpoint": "old-vm", "accelerator": "A100"}]
    assert cb.take_one(Release("o/r", gh=fr.gh), tmp_path / "w", fake, cb.settings(proj), []) == bid
    assert fake.vms == {} and fake.orphans == []        # its VM and a leftover one are both stopped
    assert ["new", "-s", f"mochi-{bid[-11:]}", "--gpu", "A100"] in fake.calls   # A100 asked first, L4 granted
    r = sched.tick(proj, led, colab, 1, engine_set="stub")
    assert r["action"] == "collected" and r["made"] > 0 and r["failed"] == 0, r
    assert fr.names() == []


def test_low_balance_or_no_gpu_never_bills_a_shot(tmp_path):
    proj, led, fr, colab = _setup(tmp_path)
    sched.tick(proj, led, colab, 1, engine_set="stub")
    bid = led.active_batch("colab")["id"]
    rel = Release("o/r", gh=fr.gh)
    poor = FakeColab(tmp_path / "vms", balance=1.0)
    assert cb.take_one(rel, tmp_path / "w", poor, cb.settings(proj), []) is None
    assert not any(c[0] == "new" for c in poor.calls)    # no VM below the minimum balance
    nogpu = FakeColab(tmp_path / "vms2", grant=())
    assert cb.take_one(rel, tmp_path / "w2", nogpu, cb.settings(proj), []) is None
    assert not any(n.endswith((".claim.json", ".results.tar.gz")) for n in fr.names())   # given back as it was
    assert colab.status(None, bid) == "queued"            # the next run tries again; nothing was billed
    ok = FakeColab(tmp_path / "vms3")
    assert cb.take_one(rel, tmp_path / "w3", ok, cb.settings(proj), []) == bid
    r = sched.tick(proj, led, colab, 1, engine_set="stub")
    assert r["action"] == "collected" and r["made"] > 0, r
    assert led.failures("ref-style", "ref") == 0


def test_a_batch_gone_from_an_empty_release_is_closed_not_waited_on_for_ever(tmp_path):
    """The batches release lists nothing: the batch's files are gone (taken down by hand, say). That is not
    GitHub being out of reach: the batch is closed and its jobs freed, instead of reading "unknown" for ever,
    holding its units against the cap and keeping every new Colab batch out."""
    proj, led, fr, colab = _setup(tmp_path)
    sched.tick(proj, led, colab, 1, engine_set="stub")
    bid = led.active_batch("colab")["id"]
    for f in fr.dir.iterdir():
        f.unlink()                                       # the release is empty now
    assert colab.status(None, bid) == "error"
    r = sched.tick(proj, led, colab, 1, engine_set="stub")
    assert r["action"] == "collected" and r["made"] == 0 and r["not_reached"] > 0, r
    assert led.active_batch("colab") is None and led.failures("ref-style", "ref") == 0
    unreachable = cb.ColabProvider(proj, "o/r", gh=lambda args: (1, "gh: HTTP 502: Bad Gateway"))
    assert unreachable.status(None, bid) == "unknown"     # GitHub out of reach: ask again next run
    no_release = cb.ColabProvider(proj, "o/r", gh=lambda args: (1, "gh: Not Found (HTTP 404)"))
    assert no_release.status(None, bid) == "error"        # no release at all: nothing waits there


def test_waiting_in_the_queue_costs_nothing_against_the_cap(tmp_path):
    proj, led, fr, colab = _setup(tmp_path, total_cap_units=20)
    led.create_batch("b-waited", "refs", 1, 3600, backend="colab")   # waited out 12 h, no VM ever opened
    led.set_batch("b-waited", status="failed", submitted_at=time.time() - 12.5 * 3600, finished_at=time.time())
    led.create_batch("b-ran", "refs", 1, 3600, backend="colab")      # waited 10 h, then 20 min on a VM
    led.set_batch("b-ran", status="done", submitted_at=time.time() - 10 * 3600, finished_at=time.time(),
                  gpu_seconds=1200)
    assert abs(colab.spent_units(led) - 1200 / 3600 * 5.4) < 0.01


def test_vm_time_and_units_come_back_with_the_results(tmp_path):
    proj, led, fr, colab = _setup(tmp_path)
    sched.tick(proj, led, colab, 1, engine_set="stub")
    bid = led.active_batch("colab")["id"]
    fc = FakeColab(tmp_path / "vms")
    assert cb.take_one(Release("o/r", gh=fr.gh), tmp_path / "w", fc, cb.settings(proj), []) == bid
    sched.tick(proj, led, colab, 1, engine_set="stub")
    row = led.db.execute("SELECT gpu_seconds FROM batches WHERE id=?", (bid,)).fetchone()
    assert row["gpu_seconds"] is not None and row["gpu_seconds"] < 3600


def test_the_agreed_cap_stops_new_batches(tmp_path):
    proj, led, fr, colab = _setup(tmp_path, total_cap_units=10)
    led.create_batch("b-old", "refs", 1, 3600, backend="colab")
    led.set_batch("b-old", status="done", submitted_at=time.time() - 2 * 3600, finished_at=time.time())
    r = sched.tick(proj, led, colab, 1, engine_set="stub")   # 2 h at the A100 rate is past 10 units
    assert r["action"] == "resting" and "Colab cap is used up" in r["reason"], r
    assert fr.names() == []


def test_colab_test_still_reports_units(tmp_path):
    proj, led, fr, colab = _setup(tmp_path)
    fake = FakeColab(tmp_path / "vms")
    r = cb.test_still(proj, fake, cb.settings(proj), [], tmp_path / "t")
    assert r["ok"] and r["gpu"] == "A100" and Path(r["still"]).exists() and r["units_used"] == 0


def test_a_stuck_kaggle_batch_moves_to_colab_only_when_colab_can_take_it(tmp_path):
    d = tmp_path / "p"
    d.mkdir()
    proj = copy_project(d, cfg_edit=lambda c: c.update(colab={"enabled": True, "total_cap_units": 10}))
    for f in (proj.root / "style_bible" / "refs").glob("*.png"):
        f.unlink()
    led = steps.open_ledger(proj)
    k = LocalKaggle(proj.media)
    k.status = lambda ref, handle=None: "queued"            # Kaggle never starts it
    fr = FakeRelease(tmp_path / "release")
    colab = cb.ColabProvider(proj, "o/r", gh=fr.gh)
    assert sched.tick(proj, led, k, 1, engine_set="stub")["action"] == "built_and_submitted"
    b = led.active_batch("kaggle")
    led.set_batch(b["id"], submitted_at=time.time() - 5 * 3600)
    led.create_batch("b-spent", "refs", 1, 3600, backend="colab")   # the Colab cap is used up
    led.set_batch("b-spent", status="done", submitted_at=time.time() - 2 * 3600, finished_at=time.time())
    out = sched.tick_all(proj, led, [k, colab], 1, engine_set="stub")
    assert out[0]["action"] == "waiting" and led.active_batch("kaggle")["id"] == b["id"], out
    led.set_batch("b-spent", submitted_at=time.time() - 60)      # now there is room again
    out = sched.tick_all(proj, led, [k, colab], 1, engine_set="stub")
    assert out[0]["action"] == "handed_over", out


def test_no_units_means_the_test_still_never_opens_a_vm(tmp_path):
    proj = _setup(tmp_path)[0]
    cli = FakeColab(tmp_path / "vms", balance=0.0)
    r = cb.test_still(proj, cli, cb.settings(proj), [], tmp_path / "t")
    assert not r["ok"] and "Buy units" in r["error"]
    assert not any(c[0] == "new" for c in cli.calls)


def test_logs_never_show_the_account_address():
    assert cb._redact("signed in as some.one+x@gmail.com ok") == "signed in as <account> ok"


def test_blank_stills_stop_the_batch_after_two(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("mochi_worker", WORKER)
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    calls = []

    def blank(self, job, inputs, out):
        calls.append(job["key"])
        raise RuntimeError("reference still came out blank or NaN at step 1 (in the transformer)")
    monkeypatch.setattr(w.StubImage, "run", blank)
    proj = _setup(tmp_path)[0]
    jobs = [{"key": f"r{i}", "shot_id": f"r{i}", "kind": "ref", "idx": 0, "prompt": "x", "est_seconds": 1}
            for i in range(6)]
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"batch_id": "b", "stage": "refs", "engines": proj.config["engines"], "jobs": jobs}))
    r = w.run(man, tmp_path, tmp_path / "out", "stub")
    assert calls == ["r0", "r1"]                         # no GPU time for the other 4
    assert r["groups"]["refs"]["stopped_broken"] == 4
    assert all(not v["ok"] for v in r["jobs"].values())
    from engine.ledger import not_a_failure
    assert not_a_failure(r["jobs"]["r0"]["error"])       # and they do not count against the shots


def test_a_small_balance_shrinks_the_batch_instead_of_running_dry(tmp_path):
    proj, led, fr, colab = _setup(tmp_path)
    sched.tick(proj, led, colab, 1, engine_set="stub")
    fc = FakeColab(tmp_path / "vms", balance=8.0)       # 7 spare units at 5.4/h is about 1.3 h
    cb.take_one(Release("o/r", gh=fr.gh), tmp_path / "w", fc, cb.settings(proj), [])
    man = json.loads(next((tmp_path / "w").rglob("in/manifest.json")).read_text())
    assert man["deadline_seconds"] < 1.3 * 3600 - 900


def test_a_gpu_vm_left_on_colab_is_stopped_before_anything_else(tmp_path):
    proj, led, fr, colab = _setup(tmp_path)
    sched.tick(proj, led, colab, 1, engine_set="stub")
    fc = FakeColab(tmp_path / "vms")
    fc.orphans = [{"endpoint": "gpu-a100-xyz", "accelerator": "A100"}, {"endpoint": "cpu-1", "accelerator": "NONE"}]
    cb.take_one(Release("o/r", gh=fr.gh), tmp_path / "w", fc, cb.settings(proj), [])
    assert ["unassign", "gpu-a100-xyz"] in fc.calls      # billing GPU VM stopped
    assert ["unassign", "cpu-1"] not in fc.calls          # free CPU VM left alone


def test_a_refused_gpu_keeps_colabs_words_not_its_colours(tmp_path):
    """The runner keeps 200 characters of each refusal: the CLI's colour codes are taken off first, or a long
    request URL (the high-RAM shape's) left no room for Colab's answer."""
    proj = _setup(tmp_path)[0]

    class Busy(FakeColab):
        def run(self, args, timeout=None):
            if args[0] == "new":
                self.calls.append(args)
                url = "&".join(f"\x1b[4;94m{k}\x1b[0m\x1b[4;94m=\x1b[0m\x1b[4;94m{v}\x1b[0m"
                               for k, v in (("variant", "GPU"), ("accelerator", "A100"), ("shape", "hm")))
                head = "\x1b[4;94m53be2b4\x1b[0m\x1b[4;94m........&\x1b[0m"
                return 1, f"{head}{url}\x1b[4;94m:\x1b[0m Service Unavailable"
            return super().run(args, timeout)
    r = cb.run_remote(Busy(tmp_path / "vms"), {**cb.settings(proj), "gpus": ["A100"], "high_mem_gpus": ["A100"]},
                      "mochi-x", tmp_path / "none.tgz", "b", tmp_path / "o.tgz", [])
    assert r["gpu"] is None and "\x1b" not in r["error"], r
    assert r["error"].endswith("accelerator=A100&shape=hm: Service Unavailable"), r["error"]


class _LateVm(FakeColab):
    """Colab times the request out, and the VM comes up anyway (`accelerators`: what comes up, per request)."""

    def __init__(self, root, accelerators=None, **kw):
        super().__init__(root, **kw)
        self.accelerators, self.came = accelerators, 0

    def run(self, args, timeout=None):
        if args[0] == "new":
            self.calls.append(args)
            asked = args[args.index("--gpu") + 1]
            for acc in (self.accelerators or [asked]):
                self.orphans.append({"endpoint": f"late-{acc}-{self.came}", "accelerator": acc})
                self.came += 1
            return 1, "Read timed out."
        if args[0] == "upload":                          # these tests end where the job would start
            self.calls.append(args)
            return 1, "stopped here"
        return super().run(args, timeout)


def _nowait(_seconds):
    pass


def test_a_gpu_that_comes_up_after_the_request_gave_up_is_kept_and_used(tmp_path):
    """12 Dec: the A100 request gave up with Bad Gateway, the VM came up minutes later and billed 1.8 units idle
    before the runner stopped it and asked again. It was asked for: the run opens its session on it instead."""
    proj = _setup(tmp_path)[0]
    fc = _LateVm(tmp_path / "vms")
    r = cb.run_remote(fc, cb.settings(proj), "mochi-x", tmp_path / "none.tgz", "b", tmp_path / "o.tgz", [],
                      sleep=_nowait)
    assert r["gpu"] == "A100" and r["spec"] == "A100" and r["adopted"] is True, r
    assert [c[-1] for c in fc.calls if c[0] == "new"] == ["A100"]                  # no second request after it
    assert ["adopt", "mochi-x", "late-A100-0"] in fc.calls
    assert len([c for c in fc.calls if c[0] == "upload"]) == 3                      # a kept VM's upload is retried
    assert all(c[:3] == ["upload", "-s", "mochi-x"] for c in fc.calls if c[0] == "upload")   # on its own session
    assert ["stop", "-s", "mochi-x"] in fc.calls and fc.vms == {} and fc.orphans == []   # and stopped after it
    assert r["error"].startswith("upload failed")


def test_a_late_vm_of_a_gpu_the_run_does_not_use_is_stopped(tmp_path):
    proj = _setup(tmp_path)[0]
    fc = _LateVm(tmp_path / "vms", accelerators=["H100"])        # asked A100 and L4; an H100 comes up
    r = cb.run_remote(fc, cb.settings(proj), "mochi-x", tmp_path / "none.tgz", "b", tmp_path / "o.tgz", [],
                      sleep=_nowait)
    assert r["gpu"] is None and not [c for c in fc.calls if c[0] in ("adopt", "upload")]
    assert ["unassign", "late-H100-0"] in fc.calls and ["unassign", "late-H100-1"] in fc.calls
    assert fc.orphans == []
    assert r["late_vms"] == 2 and "came up late" in r["error"]    # it never says "no GPU" alone after one ran


def test_a_second_late_vm_is_stopped_beside_the_one_kept(tmp_path):
    proj = _setup(tmp_path)[0]
    fc = _LateVm(tmp_path / "vms", accelerators=["L4", "A100"])  # both come up for the A100 request
    r = cb.run_remote(fc, cb.settings(proj), "mochi-x", tmp_path / "none.tgz", "b", tmp_path / "o.tgz", [],
                      sleep=_nowait)
    assert r["gpu"] == "A100" and r["adopted"] and r["late_vms"] == 1     # the config's first choice is kept
    assert ["adopt", "mochi-x", "late-A100-1"] in fc.calls and ["unassign", "late-L4-0"] in fc.calls
    assert ["unassign", "late-A100-1"] not in fc.calls[:fc.calls.index(["stop", "-s", "mochi-x"])]   # until the end


def test_a_kept_vm_must_be_a_gpu_the_listed_shape_and_all(tmp_path):
    """A high-RAM A100 is not the A100 the run asked for: a late VM is kept by its GPU AND its shape (the L4, one
    shape only, by its GPU)."""
    proj = _setup(tmp_path)[0]
    runner = cb.runner
    std, hm = {"accelerator": "A100", "shape": "std"}, {"accelerator": "A100", "shape": "hm"}
    assert runner._spec_of(std) == "A100" and runner._spec_of(hm) == "A100:hm"
    assert runner._spec_of({"accelerator": "L4", "shape": "hm"}) == "L4"
    assert runner._spec_of({"accelerator": "A100"}) == "A100"                      # an old listing: no shape key
    cfg = {**cb.settings(proj), "gpus": ["A100", "L4"], "high_mem_gpus": ["A100"]}
    assert runner.adoptable(cfg) == ["A100:hm", "L4"]
    assert runner.adoptable({**cfg, "adopt_gpus": ["H100", "A100:hm", "CPU", "a100"]}) == ["H100", "A100:hm", "A100"]
    assert runner.adoptable({**cfg, "gpus": ["CPU"], "high_mem_gpus": []}) == []
    fc = FakeColab(tmp_path / "vms")
    fc.orphans = [{"endpoint": "std-a100", "accelerator": "A100", "shape": "std"}]
    assert runner._adopt_late(fc, "s", set(), ["A100:hm"]) is None                    # right GPU, wrong shape
    assert runner._adopt_late(fc, "s", {"std-a100"}, ["A100"]) is None               # already there at the start
    assert runner._adopt_late(fc, "s", set(), ["A100"])["endpoint"] == "std-a100"


class _Late(FakeColab):
    """Every GPU request times out, and an H100 appears anyway (it bills until stopped)."""
    def run(self, args, timeout=None):
        if args[0] == "new":
            self.calls.append(args)
            gpu = args[args.index("--gpu") + 1]
            self.orphans.append({"endpoint": "late-" + gpu, "accelerator": "H100"})   # not one the run may keep
            self.bal -= 0.5
            return 1, "Read timed out."
        return super().run(args, timeout)


def test_a_late_gpu_is_reported_as_run_not_as_nothing_billed(tmp_path, capsys):
    proj, led, fr, colab = _setup(tmp_path)
    sched.tick(proj, led, colab, 1, engine_set="stub")
    assert cb.take_one(Release("o/r", gh=fr.gh), tmp_path / "w", _Late(tmp_path / "vms"), cb.settings(proj), []) is None
    said = capsys.readouterr().out
    assert "gpu.late" in said and "1.0 units used" in said and "nothing billed" not in said
    assert not any(n.endswith(".claim.json") for n in fr.names())    # the batch waits for the next run


def test_no_gpu_and_no_late_vm_is_reported_as_nothing_billed(tmp_path, capsys):
    proj, led, fr, colab = _setup(tmp_path)
    sched.tick(proj, led, colab, 1, engine_set="stub")
    assert cb.take_one(Release("o/r", gh=fr.gh), tmp_path / "w", FakeColab(tmp_path / "vms", grant=()),
                       cb.settings(proj), []) is None
    said = capsys.readouterr().out
    assert "gpu.none" in said and "no VM came up, nothing billed" in said


def test_unlisted_vms_are_never_reported_as_nothing_billed(tmp_path, capsys):
    proj, led, fr, colab = _setup(tmp_path)
    sched.tick(proj, led, colab, 1, engine_set="stub")
    blind = FakeColab(tmp_path / "vms", grant=())
    blind.assignments = lambda: None                    # the CLI could not list the account's VMs
    assert cb.take_one(Release("o/r", gh=fr.gh), tmp_path / "w", blind, cb.settings(proj), []) is None
    said = capsys.readouterr().out
    assert "gpu.unchecked" in said and "nothing billed" not in said


def test_a_leftover_vm_is_stopped_even_when_no_batch_waits(tmp_path):
    proj, led, fr, colab = _setup(tmp_path)
    fake = FakeColab(tmp_path / "vms")
    fake.orphans = [{"endpoint": "dead-run-a100", "accelerator": "A100"}]
    assert cb.take_one(Release("o/r", gh=fr.gh), tmp_path / "w", fake, cb.settings(proj), []) is None
    assert ["unassign", "dead-run-a100"] in fake.calls


def test_a_gpu_granted_late_while_another_runs_is_stopped_after_the_batch(tmp_path):
    proj, led, fr, colab = _setup(tmp_path)
    sched.tick(proj, led, colab, 1, engine_set="stub")

    class LateA100(FakeColab):                           # A100 times out but comes up; L4 is granted
        def run(self, args, timeout=None):
            if args[0] == "new" and "A100" in args:
                self.calls.append(args)
                return 1, "Read timed out."
            if args[0] == "upload":                      # ... the A100 appears while the L4 is busy
                self.orphans.append({"endpoint": "late-A100", "accelerator": "A100"})
            return super().run(args, timeout)
    fake = LateA100(tmp_path / "vms", grant=("L4",))
    assert cb.take_one(Release("o/r", gh=fr.gh), tmp_path / "w", fake, cb.settings(proj), [])
    assert ["unassign", "late-A100"] in fake.calls and fake.orphans == []


def test_a_run_that_does_not_finish_keeps_what_it_made(tmp_path):
    proj, led, fr, colab = _setup(tmp_path)
    sched.tick(proj, led, colab, 1, engine_set="stub")
    bid = led.active_batch("colab")["id"]

    class Dropped(FakeColab):                            # the stream drops before MOCHI-DONE; the job had
        def stream(self, args, deadline, on_line=None):  # packed its outputs as it went
            code, tail = super().stream(args, deadline, on_line)
            return 255, tail.replace("[job] MOCHI-DONE", "connection went stale")

    assert (
        cb.take_one(Release("o/r", gh=fr.gh), tmp_path / "w", Dropped(tmp_path / "vms"), cb.settings(proj), []) == bid
    )
    r = sched.tick(proj, led, colab, 1, engine_set="stub")
    assert r["action"] == "collected" and r["made"] > 0 and not r["stale"], r   # "stale" in the log drops nothing


def test_a_failed_results_download_keeps_them_in_the_release(tmp_path):
    proj, led, fr, colab = _setup(tmp_path)
    sched.tick(proj, led, colab, 1, engine_set="stub")
    bid = led.active_batch("colab")["id"]
    assert (
        cb.take_one(Release("o/r", gh=fr.gh), tmp_path / "w", FakeColab(tmp_path / "vms"), cb.settings(proj), []) == bid
    )
    fails = {"n": 1}
    def flaky(url, dest):
        if fails["n"]:
            fails["n"] -= 1
            raise OSError("connection reset")
        Release._urllib(url, dest)
    colab = cb.ColabProvider(proj, "o/r", gh=fr.gh, fetch=flaky)
    r = sched.tick(proj, led, colab, 1, engine_set="stub")
    assert r["action"] == "waiting" and r["status"] == "collecting", r
    assert f"colab-{bid}.results.tar.gz" in fr.names()            # nothing deleted after a failed download
    r = sched.tick(proj, led, colab, 1, engine_set="stub")
    assert r["action"] == "collected" and r["made"] > 0, r
    assert fr.names() == []


class _Clock:
    """time.time for the runner, moved on by its sleeps."""

    def __init__(self):
        self.now, self.slept = 1_800_000_000.0, []

    def time(self):
        return self.now

    def sleep(self, s):
        self.slept.append(s)
        self.now += s


class _GrantsLate(FakeColab):
    """Colab says Bad Gateway to every request until round `at`, then grants the A100."""

    def __init__(self, root, at, clock):
        super().__init__(root, grant=())
        self.at, self.clock, self.asked = at, clock, 0

    def run(self, args, timeout=None):
        if args[0] == "new":
            self.asked += 1
            self.clock.now += 60                          # each request takes a while to fail
            if (self.asked + 1) // 2 >= self.at:
                self.grant = {"A100", "L4"}
            elif args[args.index("--gpu") + 1] not in self.grant:
                self.calls.append(args)
                return 1, "accelerator=A100: Bad Gateway"
        if args[0] == "upload":                           # the test ends once a GPU is granted
            return 1, "stopped here"
        return super().run(args, timeout)


def test_the_runner_keeps_asking_for_a_gpu_until_one_is_granted(tmp_path, monkeypatch):
    proj = _setup(tmp_path)[0]
    clock = _Clock()
    monkeypatch.setattr(cb.runner.time, "time", clock.time)
    fc = _GrantsLate(tmp_path / "vms", at=3, clock=clock)
    r = cb.run_remote(fc, cb.settings(proj), "mochi-x", tmp_path / "none.tgz", "b", tmp_path / "o.tgz", [],
                      gpu_wait=3600, sleep=clock.sleep)
    assert r["gpu"] == "A100" and sum(clock.slept) == 2 * cb.runner.GPU_RETRY_SECONDS   # rounds 1 and 2 failed
    assert max(clock.slept) == cb.runner.LATE_POLL_SECONDS      # each wait looks for a late VM every few seconds


def test_the_runner_stops_asking_when_its_wait_is_over_and_nothing_billed(tmp_path, monkeypatch):
    proj = _setup(tmp_path)[0]
    clock = _Clock()
    monkeypatch.setattr(cb.runner.time, "time", clock.time)
    fc = _GrantsLate(tmp_path / "vms", at=99, clock=clock)
    r = cb.run_remote(fc, cb.settings(proj), "mochi-x", tmp_path / "none.tgz", "b", tmp_path / "o.tgz", [],
                      gpu_wait=900, sleep=clock.sleep)
    assert r["gpu"] is None and "round(s) of requests" in r["error"] and "Bad Gateway" in r["error"]
    assert clock.now - 1_800_000_000.0 < 900 + 2 * 60 + cb.runner.GPU_RETRY_SECONDS    # it never overstays
    assert r["late_vms"] == 0


class _ComesUp(FakeColab):
    """Every request fails; a VM Colab assigned to the first comes up `after` seconds later (by the clock)."""

    def __init__(self, root, clock, after, accelerator="A100"):
        super().__init__(root, grant=())
        self.clock, self.after, self.accelerator, self.asked, self.came = clock, after, accelerator, 0, False

    def run(self, args, timeout=None):
        if args[0] == "new":
            self.asked += 1
            self.clock.now += 60                          # each request takes a while to fail
            self.calls.append(args)
            if self.asked == 1:
                self.since = self.clock.now
            return 1, "accelerator=A100: Bad Gateway"
        if args[0] == "upload":
            self.calls.append(args)
            return 1, "stopped here"
        return super().run(args, timeout)

    def assignments(self):
        if self.asked and not self.came and self.clock.now - self.since >= self.after:
            self.came = True                              # comes up once
            self.orphans.append({"endpoint": "late-vm", "accelerator": self.accelerator})
        return super().assignments()


def test_the_wait_between_rounds_keeps_a_vm_that_comes_up_meanwhile(tmp_path, monkeypatch):
    proj = _setup(tmp_path)[0]
    clock = _Clock()
    monkeypatch.setattr(cb.runner.time, "time", clock.time)
    fc = _ComesUp(tmp_path / "vms", clock, after=100)             # while the runner waits for its second round
    r = cb.run_remote(fc, cb.settings(proj), "mochi-x", tmp_path / "none.tgz", "b", tmp_path / "o.tgz", [],
                      gpu_wait=3600, sleep=clock.sleep)
    assert r["adopted"] and r["gpu"] == "A100", r
    assert fc.asked == 2 and sum(clock.slept) < cb.runner.GPU_RETRY_SECONDS   # round 1 only, and the wait cut short
    assert ["adopt", "mochi-x", "late-vm"] in fc.calls


def test_a_run_that_is_giving_up_waits_a_little_for_a_vm_that_may_still_come_up(tmp_path, monkeypatch):
    proj = _setup(tmp_path)[0]
    clock = _Clock()
    monkeypatch.setattr(cb.runner.time, "time", clock.time)
    cfg = {**cb.settings(proj), "late_vm_wait_seconds": 150}
    fc = _ComesUp(tmp_path / "vms", clock, after=100)             # 100 s after the first request: during round 1
    r = cb.run_remote(fc, cfg, "mochi-x", tmp_path / "none.tgz", "b", tmp_path / "o.tgz", [], sleep=clock.sleep)
    assert r["adopted"] and fc.asked == 2, r
    none = _ComesUp(tmp_path / "vms2", clock, after=10_000)       # never
    t0 = clock.now
    r = cb.run_remote(none, cfg, "mochi-x", tmp_path / "none.tgz", "b", tmp_path / "o.tgz", [], sleep=clock.sleep)
    assert r["gpu"] is None and clock.now - t0 == 2 * 60 + 150 and not r.get("late_vms")   # the wait, then it ends
    off = _ComesUp(tmp_path / "vms3", clock, after=0)
    r = cb.run_remote(off, {**cfg, "late_vm_wait_seconds": 0}, "mochi-x", tmp_path / "none.tgz", "b",
                      tmp_path / "o.tgz", [], sleep=clock.sleep)
    assert r["adopted"], "the look after each failed request needs no wait at all"


def test_a_second_vm_that_came_up_while_the_request_was_asked_is_stopped_before_the_run(tmp_path):
    """The outage ended: a request that had given up is filled at the moment the next one is granted. The extra VM
    would bill for the whole run, so it is stopped as soon as the granted one is known (by its endpoint)."""
    proj = _setup(tmp_path)[0]

    class TwoVms(FakeColab):
        def run(self, args, timeout=None):
            if args[0] == "new":                          # granted, and another VM comes up beside it
                self.orphans.append({"endpoint": "late-H100", "accelerator": "H100"})
            if args[0] == "upload":
                self.calls.append(args)
                return 1, "stopped here"
            return super().run(args, timeout)
    fc = TwoVms(tmp_path / "vms", grant=("A100",))
    r = cb.run_remote(fc, cb.settings(proj), "mochi-x", tmp_path / "none.tgz", "b", tmp_path / "o.tgz", [])
    kinds = [c[0] for c in fc.calls]
    assert kinds.index("unassign") < kinds.index("upload") and ["unassign", "late-H100"] in fc.calls
    assert ["unassign", "mochi-x"] not in fc.calls[:kinds.index("upload")]       # never the granted one
    assert r["gpu"] == "A100" and r["adopted"] is False and r["late_vms"] == 1


def test_a_refusal_says_what_colab_answered_not_the_clis_stock_hint(tmp_path):
    """12 Dec: every 503 reached the log as the CLI's hint about accepting the Colab Terms (a first-time account's),
    and what Colab said was thrown away. Its answer is in the CLI's log."""
    proj = _setup(tmp_path)[0]
    hint = ("[colab] Backend returned HTTP 503 while allocating A100 GPU. If this is a newly entitled or first-time "
            "Colab account, open https://colab.research.google.com/ once in a browser to accept the Colab Terms of "
            "Service. Otherwise, capacity for this runtime may be temporarily unavailable; wait and retry.")

    class Hint(FakeColab):
        def run(self, args, timeout=None):
            if args[0] == "new":
                self.calls.append(args)
                self.said.append("503 Service Unavailable x4: the quota service is busy")
                return 1, hint
            return super().run(args, timeout)
    r = cb.run_remote(Hint(tmp_path / "vms"), {**cb.settings(proj), "gpus": ["A100"]}, "mochi-x",
                      tmp_path / "none.tgz", "b", tmp_path / "o.tgz", [])
    assert r["error"] == "no GPU granted in time: A100: 503 Service Unavailable x4: the quota service is busy", r
    assert "Terms" not in r["error"]
    quiet = FakeColab(tmp_path / "vm2", grant=())                    # no answer in the log: the CLI's own line
    r = cb.run_remote(quiet, {**cb.settings(proj), "gpus": ["A100"]}, "mochi-x", tmp_path / "none.tgz", "b",
                      tmp_path / "o.tgz", [])
    assert r["error"] == "no GPU granted in time: A100: [colab] Backend rejected accelerator"


def test_a_plan_refusal_keeps_both_what_colab_said_and_the_clis_line(tmp_path):
    proj = _setup(tmp_path)[0]

    class Plan(FakeColab):
        def run(self, args, timeout=None):
            if args[0] == "new":
                self.calls.append(args)
                self.said.append("400 Bad Request: not entitled to H100")
                return 1, "[colab] Backend rejected accelerator 'H100'. You may not have quota or entitlement."
            return super().run(args, timeout)
    r = cb.run_remote(Plan(tmp_path / "vms"), {**cb.settings(proj), "gpus": ["H100"]}, "mochi-x",
                      tmp_path / "none.tgz", "b", tmp_path / "o.tgz", [])
    assert r["error"].startswith("no GPU granted in time: H100: 400 Bad Request: not entitled to H100 | ")
    assert "Backend rejected accelerator" in r["error"]               # the race still knows it for a plan refusal


_LOG = """\
2026-12-12 10:10:01,100 - colab_cli.client - DEBUG - Request: GET /tun/m/assign?nbh=1&variant=GPU&accelerator=A100
2026-12-12 10:10:01,200 - colab_cli.client - DEBUG - Params: {'authuser': '0'}
2026-12-12 10:10:01,900 - colab_cli.client - DEBUG - Response: 200 OK
2026-12-12 10:10:01,901 - colab_cli.client - DEBUG - Response Body: {"xsrf": "x"}
2026-12-12 10:10:02,000 - colab_cli.client - DEBUG - Request: POST /tun/m/assign?nbh=1&variant=GPU&accelerator=A100
2026-12-12 10:10:02,001 - colab_cli.client - DEBUG - Request Headers: {'Authorization': 'Bearer REDACTED'}
2026-12-12 10:10:12,000 - colab_cli.client - DEBUG - Response: 503 Service Unavailable
2026-12-12 10:10:12,001 - colab_cli.client - DEBUG - Response Headers: {'content-type': 'text/html'}
2026-12-12 10:10:12,002 - colab_cli.client - DEBUG - Response Body: <html><body><h1>Service   Unavailable</h1>
<p>try again; contact someone@example.com</p></body></html>
2026-12-12 10:10:22,000 - colab_cli.client - DEBUG - Request: POST /tun/m/assign?nbh=1&variant=GPU&accelerator=A100
2026-12-12 10:10:32,000 - colab_cli.client - DEBUG - Response: 503 Service Unavailable
2026-12-12 10:10:32,002 - colab_cli.client - DEBUG - Response Body: <html><body><h1>Service   Unavailable</h1>
<p>try again; contact someone@example.com</p></body></html>
2026-12-12 10:10:40,000 - colab_cli.client - DEBUG - Request: GET /v1/other
2026-12-12 10:10:40,500 - colab_cli.client - DEBUG - Response: 500 Server Error
2026-12-12 10:10:41,000 - urllib3.connectionpool - DEBUG - "POST /tun/m/assign?nbh=1 HTTP/1.1" 503 None
"""


def test_colabs_answers_are_read_back_from_the_clis_log(tmp_path):
    log = tmp_path / "colab.log"
    log.write_text("2026-12-12 09:00:00,000 - x - DEBUG - Response: 503 Old\n")      # before this command
    cli = cb.ColabCLI()
    cli.LOG = str(log)
    mark = cli.log_mark()
    assert cli.answers_since(mark) == []
    with open(log, "a", encoding="utf-8") as f:
        f.write(_LOG)
    said = cli.answers_since(mark)
    assert said == ["503 Service Unavailable x2: Service Unavailable try again; contact <account>"], said
    assert "example.com" not in said[0] and "Bearer" not in said[0]              # emails masked; headers never read
    cli.LOG = str(tmp_path / "missing.log")
    assert cli.log_mark() == 0 and cli.answers_since(0) == []                    # no log, no answer, no error


def test_the_session_a_granted_vm_was_opened_as_is_found_by_its_endpoint(tmp_path):
    cli = cb.ColabCLI()
    cli.SESSIONS = str(tmp_path / "sessions.json")
    assert cli.endpoint("mochi-x") is None                                         # no file
    (tmp_path / "sessions.json").write_text(json.dumps({"mochi-x": {"endpoint": "gpu-a100-s-abc", "token": "T"}}))
    assert cli.endpoint("mochi-x") == "gpu-a100-s-abc" and cli.endpoint("mochi-y") is None
    (tmp_path / "sessions.json").write_text("{not json")
    assert cli.endpoint("mochi-x") is None


def test_adopting_a_vm_writes_the_clis_session_for_it(tmp_path, monkeypatch):
    """The snippet the runner runs in the CLI's own Python, against a stub of the CLI's package: it lists the
    account's VMs, finds the one asked for by its endpoint and stores a session under the run's name; an endpoint
    that is gone exits 3."""
    pkg = tmp_path / "stub" / "colab_cli"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "auth.py").write_text("class AuthProvider:\n    ADC = 1\ndef get_credentials(a, provider=None):\n"
                                 "    return None\n")
    (pkg / "client.py").write_text(
        "class Prod: pass\n"
        "class E:\n"
        "    def __init__(self, v): self.value = v; self.name = v\n"
        "class P:\n"
        "    token, url = 'TOK', 'https://proxy'\n"
        "    def expires_at(self): return 'LATER'\n"
        "class A:\n"
        "    endpoint = 'gpu-a100-s-late'; accelerator = E('A100'); machine_shape = E('HIGH_RAM')\n"
        "    runtime_proxy_info = P()\n"
        "class Client:\n"
        "    def __init__(self, *a): pass\n"
        "    def list_assignments(self): return [A()]\n"
        "    def unassign(self, e): pass\n")
    (pkg / "state.py").write_text(
        "import json, os\n"
        "class SessionState:\n"
        "    def __init__(self, **kw): self.kw = kw\n"
        "class StateStore:\n"
        "    def add(self, s): open(os.environ['STUB_STORE'], 'w').write(json.dumps(s.kw))\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "stub"))
    monkeypatch.setenv("STUB_STORE", str(tmp_path / "stored.json"))
    cli = cb.ColabCLI()
    assert cli.adopt("mochi-x", "gpu-a100-s-late") is True
    stored = json.loads((tmp_path / "stored.json").read_text())
    assert stored == {"name": "mochi-x", "token": "TOK", "url": "https://proxy", "endpoint": "gpu-a100-s-late",
                      "token_expires_at": "LATER", "variant": "GPU", "accelerator": "A100",
                      "machine_shape": "HIGH_RAM"}
    assert cli.adopt("mochi-x", "gone-since") is False
    assert cli.assignments() == [{"endpoint": "gpu-a100-s-late", "accelerator": "A100", "shape": "hm"}]


def test_a_kept_late_vm_must_be_one_the_balance_covers_at_its_own_rate(tmp_path):
    """The finish race asks one GPU at a time, so a VM of another GPU may come up while a cheap one is asked for:
    it is kept only if the balance covers the whole run at ITS rate (150 minutes at the H100's 18/h need 45
    units: 40 do not cover it, the A100's 5.4/h and the L4's 1.71/h they do)."""
    proj = _setup(tmp_path)[0]
    cfg = {**cb.settings(proj), "units_per_hour": {"A100": 5.4, "L4": 1.71, "H100": 18.05}}
    afford = cb.runner._affordable
    assert afford(cfg, 40.0, 150, "A100") and afford(cfg, 40.0, 150, "L4")
    assert not afford(cfg, 40.0, 150, "H100") and afford(cfg, 95.0, 150, "H100")
    assert not afford(cfg, 2.0, 150, "L4")                          # under the minimum balance: none
    assert afford({**cfg, "units_per_hour": {"A100:hm": 7.52}}, 40.0, 150, "A100:hm")

    class Asked(FakeColab):
        def run(self, args, timeout=None):
            if args[0] == "new":
                self.calls.append(args)
                self.orphans += [{"endpoint": "late-H100", "accelerator": "H100"},
                                 {"endpoint": "late-A100", "accelerator": "A100"}]
                return 1, "Read timed out."
            if args[0] == "upload":
                self.calls.append(args)
                return 1, "stopped here"
            return super().run(args, timeout)
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text(json.dumps({"batch_id": "ft-x", "jobs": [], "deadline_seconds": 1}))
    fc = Asked(tmp_path / "vm", balance=40.0)
    run_cfg = {**cfg, "gpus": ["L4"], "adopt_gpus": ["L4", "H100", "A100"]}      # the H100 would come first
    rj, why = cb.run_inputs(fc, run_cfg, data, "ft-x", tmp_path / "w", [], 150)
    assert ["adopt", "mochi-ft-x", "late-A100"] in fc.calls                # the H100 is skipped, the A100 kept
    assert ["unassign", "late-H100"] in fc.calls
    assert rj is not None and rj["adopted"] is True and rj["spec"] == "A100" and rj["gpu"] == "A100"


def test_the_gpu_wait_fits_the_github_job_or_is_one_round(tmp_path, monkeypatch):
    proj = _setup(tmp_path)[0]
    cfg = {**cb.settings(proj), "gpu_wait_minutes": 150, "batch_hours": 1.0, "setup_minutes": 15}
    monkeypatch.delenv("COLAB_JOB_DEADLINE", raising=False)
    assert cb.runner.gpu_wait_seconds(cfg, now=0) == 0                      # no known end: one round only
    monkeypatch.setenv("COLAB_JOB_DEADLINE", str(330 * 60))
    run = cb.runner._wait_cap(cfg)                                          # what the batch may need
    assert cb.runner.gpu_wait_seconds(cfg, now=0) == min(150 * 60, 330 * 60 - run - 300)
    four = {**cfg, "batch_hours": 4.0}                                       # a production batch: less time to ask
    assert cb.runner.gpu_wait_seconds(four, now=0) == 330 * 60 - cb.runner._wait_cap(four) - 300
    assert cb.runner.gpu_wait_seconds({**cfg, "batch_hours": 5.0}, now=0) == 0   # no time left to wait at all


def test_a_finish_test_on_colab_with_too_few_units_for_its_cap_never_opens_a_vm(tmp_path):
    proj, led, fr, prov = _setup(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text(json.dumps({"batch_id": "ft-x", "jobs": [], "deadline_seconds": 1}))
    cli = FakeColab(tmp_path / "vm", balance=4.0)
    rj, why = cb.run_inputs(cli, cb.settings(proj), data, "ft-x", tmp_path / "w", [], 150)
    assert rj is None and "does not cover 150 min" in why
    assert not [c for c in cli.calls if c[0] == "new"]


def test_gpu_status_looks_and_changes_nothing(monkeypatch, capsys):
    from engine import __main__ as cli
    from engine.providers import colab as cb
    calls = []

    class Colab:
        def run(self, args, timeout=0):
            calls.append(args)
            return 0, "Signed in as someone@example.com\nCurrent balance: 87.5 compute units\nUsage rate: 2.73/hr"

        def assignments(self):
            return [{"endpoint": "gpu-l4-xyz", "accelerator": "L4"}, {"endpoint": "cpu-1", "accelerator": "NONE"}]

        def unassign(self, endpoint):                    # never called: the status stops nothing
            raise AssertionError("gpu-status stopped a VM")
    monkeypatch.setattr(cb, "ColabCLI", Colab)
    assert cli.main(["gpu-status", "--colab"]) == 0
    out = capsys.readouterr().out
    r = json.loads(out)["colab"]
    assert r == {"balance": "87.5", "usage_rate_per_hour": "2.73", "vms": ["L4", "NONE"], "running_gpu": ["L4"]}
    assert calls == [["usage"]] and "example.com" not in out and "gpu-l4-xyz" not in out
