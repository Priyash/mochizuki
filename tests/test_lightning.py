"""Lightning AI side of the finish race (engine/providers/lightning): a fake account whose Studio is a folder and
whose job runs the real worker with stub engines, as the fake Colab does."""
from __future__ import annotations

import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from engine.providers import lightning as lt


class FakeStudio:
    """One Studio: a folder for its home; `run` plays the shell commands the runner sends."""

    def __init__(self, acct: FakeLightning, root: Path):
        self.acct, self.root = acct, root
        self.status = "Stopped"
        self.machine = None
        self.polls = 0
        (root / lt.runner.DIR).mkdir(parents=True, exist_ok=True)

    def start(self, machine: str, max_runtime: int, interruptible: bool = False) -> None:
        self.acct.calls.append(("start", machine, max_runtime, interruptible))
        if machine not in self.acct.gives:
            raise lt.Refused(f"Machine {machine} has no available capacity")
        self.status, self.machine = "Running", machine

    def stop(self) -> None:
        self.acct.calls.append(("stop", self.status))
        if self.status == "Running":
            self.acct.bal -= self.acct.spends.get(self.machine, 0.0)
        self.status = "Stopped"

    def upload(self, local: Path, remote: str) -> None:
        if self.acct.fail_upload:
            raise RuntimeError("upload broke")
        dst = self.root / remote
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(Path(local).read_bytes())

    def download(self, remote: str, local: Path) -> None:
        src = self.root / remote
        if not src.exists():
            raise FileNotFoundError(remote)
        Path(local).write_bytes(src.read_bytes())

    def run(self, cmd: str) -> tuple[str, int]:
        self.acct.calls.append(("run", cmd))
        d = self.root / lt.runner.DIR
        if "job.py" in cmd and "nohup" in cmd:
            if self.acct.job_dies:
                (d / "job.log").write_text("Traceback: the job broke\n")
                return "started", 0
            self._job(d)
            return "started", 0
        if "DONE" in cmd and "tail" in cmd:
            self.polls += 1
            log = (d / "job.log").read_text() if (d / "job.log").exists() else ""
            if (d / "DONE").exists() and self.polls >= self.acct.polls_to_done:
                return f"{lt.runner.DONE}\n{log[-200:]}", 0
            if self.acct.job_dies:
                return f"{lt.runner.GONE}\n{log[-200:]}", 0
            return log[-200:], 0
        if "cat" in cmd and "smoke.txt" in cmd:
            return f"/teamspace/studios/this_studio\n{(d / 'smoke.txt').read_text()}2.9.0", 0
        return "", 0

    def _job(self, d: Path) -> None:
        """What JOB does on the Studio, with the worker's stub engines."""
        cfg = json.loads((d / "job.json").read_text())
        with tarfile.open(d / "in.tar.gz") as t:
            t.extractall(d / "in", filter="data")
        r = subprocess.run([sys.executable, str(d / "in" / "worker.py"), "--manifest", str(d / "in" / "manifest.json"),
                            "--inputs", str(d / "in"), "--out", str(d / "out"), "--engine-set", "stub",
                            "--expect-batch", cfg["batch"]], capture_output=True, text=True)
        (d / "job.log").write_text(r.stdout + r.stderr + "[job] MOCHI-DONE\n")
        with tarfile.open(d / "out.tar.gz", "w") as t:
            t.add(d / "out", arcname="out")
        (d / "DONE").write_text(str(r.returncode))


class FakeLightning:
    """The account: its credits, which machines Lightning gives, and the one Studio the race uses."""

    def __init__(self, root: Path, gives=("L40S",), balance=5.0, spends=None):
        self.root, self.gives, self.bal = root, set(gives), balance
        self.spends = spends or {"L40S": 1.1, "A100_40GB": 1.2, "H100": 2.0, "L4": 0.5}
        self.calls: list = []
        self.studios: dict[str, FakeStudio] = {}
        self.job_dies = self.fail_upload = False
        self.polls_to_done = 1

    def balance(self):
        return self.bal

    def balances(self):
        return {"project": self.bal, "user": None, "membership": None}

    def studio(self, name):
        if name not in self.studios:
            self.studios[name] = FakeStudio(self, self.root / name)
        return self.studios[name]

    def starts(self):
        return [c[1] for c in self.calls if c[0] == "start"]


CFG = {"enabled": True, "gpus": ["A100_40GB", "L40S", "H100", "L4"],
       "credits_per_hour": {"A100_40GB": 2.19, "L40S": 2.2, "H100": 4.5, "L4": 0.79},
       "finish_minutes": 120, "finish_minutes_by_gpu": {"L4": 240}, "setup_minutes": 15, "min_minutes": 40,
       "reserve_credits": 0.25, "studio": "mochizuki-finish", "interruptible": False, "poll_seconds": 60,
       "stop_after_minutes": 15}


def _inputs(tmp_path: Path) -> Path:
    """A test's inputs: the real worker and a manifest with one stub job."""
    from engine.providers.base import WORKER
    d = tmp_path / "data"
    d.mkdir()
    (d / "worker.py").write_bytes(Path(WORKER).read_bytes())
    (d / "manifest.json").write_text(json.dumps({"batch_id": "ft-x", "deadline_seconds": 9000, "jobs": []}))
    return d


class _Clock:
    def __init__(self):
        self.t = 1_800_000_000.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += max(0.0, s)


def test_the_test_runs_on_the_first_gpu_lightning_starts_and_the_studio_is_always_stopped(tmp_path):
    acct, clock = FakeLightning(tmp_path / "lt", gives=("L40S",)), _Clock()
    data = _inputs(tmp_path)
    r, why = lt.run_inputs(acct, CFG, data, "ft-x", tmp_path / "work", ["diffusers"], 120, "A100_40GB",
                           sleep=clock.sleep, now=clock.time)
    assert r is None and why.startswith("A100_40GB: Machine A100_40GB has no available capacity"), why
    r, why = lt.run_inputs(acct, CFG, data, "ft-x", tmp_path / "work", ["diffusers"], 120, "L40S",
                           sleep=clock.sleep, now=clock.time)
    assert why == "" and r is not None and r["gpu"] == "L40S" and r["credits_used"] == 1.1, r
    st = acct.studios["mochizuki-finish"]
    assert st.status == "Stopped" and acct.calls[-1][0] == "stop"           # stopped after the run
    run_min = (5.0 - 0.25) / 2.2 * 60 - 15                                 # what 5 credits buy, under the 120
    start = [c for c in acct.calls if c[0] == "start"][-1]
    assert start[2] == int((run_min + 15) * 60 + 600) and start[3] is False   # a hard time limit, never spot
    job = json.loads((st.root / "mochi" / "job.json").read_text())
    assert job["packages"] == ["diffusers"] and job["stop_after"] == 15 * 60
    manifest = json.loads((tmp_path / "work" / "ft-x" / "in" / "manifest.json").read_text())
    assert manifest["deadline_seconds"] == pytest.approx(run_min * 60 - 300)   # the worker's own cap in this run


def test_a_run_the_credits_cannot_cover_is_never_started(tmp_path):
    acct, clock = FakeLightning(tmp_path / "lt", gives=("A100_40GB", "L4"), balance=1.5), _Clock()
    data = _inputs(tmp_path)
    r, why = lt.run_inputs(acct, CFG, data, "ft-x", tmp_path / "work", [], 120, "A100_40GB",
                           sleep=clock.sleep, now=clock.time)
    assert r is None and "1.50 credits buy 19 min at 2.19 credits/h, too short a run" in why, why
    assert acct.starts() == []                                             # nothing started, nothing spent
    r, why = lt.run_inputs(acct, CFG, data, "ft-x", tmp_path / "work", [], 240, "L4",
                           sleep=clock.sleep, now=clock.time)
    assert r is not None and r["gpu"] == "L4", why                         # the cheap GPU still fits
    start = [c for c in acct.calls if c[0] == "start"][-1]
    assert start[2] == int((((1.5 - 0.25) / 0.79 * 60 - 15) + 15) * 60 + 600)   # capped by what the credits buy


def test_a_gpu_with_no_rate_is_never_started(tmp_path):
    acct = FakeLightning(tmp_path / "lt", gives=("B200",))
    r, why = lt.run_inputs(acct, CFG, _inputs(tmp_path), "ft-x", tmp_path / "work", [], 120, "B200")
    assert r is None and "no rate in lightning.credits_per_hour" in why and acct.starts() == []


def test_a_job_that_dies_is_cut_short_and_the_studio_stopped(tmp_path):
    acct, clock = FakeLightning(tmp_path / "lt", gives=("L40S",)), _Clock()
    acct.job_dies = True
    r, why = lt.run_inputs(acct, CFG, _inputs(tmp_path), "ft-x", tmp_path / "work", [], 120, "L40S",
                           sleep=clock.sleep, now=clock.time)
    assert r is not None and "the job stopped without finishing" in r["error"], r
    assert clock.t - 1_800_000_000.0 <= 2 * 60                              # one poll, not the whole cap
    assert acct.studios["mochizuki-finish"].status == "Stopped"


def test_the_studio_is_stopped_even_when_the_run_breaks(tmp_path):
    acct, clock = FakeLightning(tmp_path / "lt", gives=("L40S",)), _Clock()
    acct.fail_upload = True
    r, why = lt.run_inputs(acct, CFG, _inputs(tmp_path), "ft-x", tmp_path / "work", [], 120, "L40S",
                           sleep=clock.sleep, now=clock.time)
    assert r is None and why == "L40S: the Studio started, but the job could not be put on it: upload broke", why
    assert acct.studios["mochizuki-finish"].status == "Stopped"             # and the race asks again later


def test_a_studio_left_running_is_stopped_before_the_race_asks(tmp_path):
    acct = FakeLightning(tmp_path / "lt")
    acct.studio("mochizuki-finish").status = "Running"
    acct.studio("mochizuki-finish").machine = "L40S"
    assert "stopped the Studio mochizuki-finish" in lt.stop_left_behind(acct, CFG)
    assert acct.studios["mochizuki-finish"].status == "Stopped"
    assert lt.stop_left_behind(acct, CFG) == ""                            # nothing to stop: nothing said


def test_the_free_smoke_round_trip_uses_the_cpu_machine(tmp_path):
    acct = FakeLightning(tmp_path / "lt", gives=("CPU",))
    r = lt.smoke(acct, CFG, tmp_path / "smoke")
    assert r["ok"] and acct.starts() == ["CPU"], r
    assert acct.studios["mochizuki-finish"].status == "Stopped"


def test_the_films_lightning_settings_price_every_gpu_and_keep_batches_off_it():
    import engine
    c = json.loads((Path(engine.__file__).parent.parent / "films/mochizuki/config.json").read_text())["lightning"]
    assert c["enabled"] and c["gpus"][0] == "A100_40GB" and not c["interruptible"]
    assert all(g in c["credits_per_hour"] for g in c["gpus"])
    sdk = pytest.importorskip("lightning_sdk")                             # the names are the SDK's own
    Machine = sdk.Machine
    assert all(getattr(Machine, g, None) is not None for g in c["gpus"] + ["CPU"])
