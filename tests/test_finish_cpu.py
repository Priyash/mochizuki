"""The AI finish on Colab CPU VMs, session after session (finish-test --backend cpu): each GitHub job opens one CPU
VM, its worker moves the clip on a few denoising steps and pauses, and the checkpoint travels on the release
finish-tests to the next job's VM, until the clip is made. Stand-ins for Colab and GitHub here."""
from __future__ import annotations

import json
import shutil
import subprocess
import tarfile

import pytest
from test_ai_finish import SHOT, _Clock, _rendered, needs_ffmpeg
from test_colab import FakeColab
from test_mac import FakeRelease

from engine.providers import colab as cb
from engine.providers.kaggle import finish_test as ft
from engine.providers.release import Release


class _CpuColab(FakeColab):
    """Colab with CPU VMs: each session's worker makes `per` more of a clip's `steps` denoising steps and pauses,
    as the resumable worker does on a CPU, until every step is made; its checkpoint (resume/<job>/state.json, as
    the worker's Checkpoint keeps it) is what the next session carries on from. Each session costs `units`.
    stuck: no step ever gets made; cut: the connection drops mid-step, so the results never say "paused"."""

    def __init__(self, root, steps=6, per=2, grant=("CPU:hm", "CPU"), units=0.3, stuck=False, cut=False, **kw):
        super().__init__(root, grant=grant, balance=95.0, rate=0.11, **kw)
        self.steps, self.per, self.units, self.stuck, self.cut, self.sessions = steps, per, units, stuck, cut, 0

    def stream(self, args, deadline, on_line=None):
        self.calls.append(args)
        vm = self.vms[args[args.index("-s") + 1]]
        with tarfile.open(vm / "in.tar.gz") as t:
            t.extractall(vm / "in", filter="data")
        m = json.loads((vm / "in" / "manifest.json").read_text())
        out = vm / "out"
        if (vm / "in" / "resume").is_dir():                # the worker starts from the last session's checkpoint
            shutil.copytree(vm / "in" / "resume", out / "resume", dirs_exist_ok=True)
        jobs, running = {}, None
        for job in m["jobs"]:
            d = out / "resume" / job["key"]
            st = json.loads((d / "state.json").read_text()) if (d / "state.json").exists() else {"steps_done": 0}
            done = st["steps_done"] if self.stuck else min(self.steps, st["steps_done"] + self.per)
            d.mkdir(parents=True, exist_ok=True)
            (d / "state.json").write_text(json.dumps({"segment": 0, "steps_done": done, "steps": self.steps,
                                                      "segments": 1, "step_seconds": [2900.0] * done}))
            (d / "seg0-steps.pt").write_bytes(b"latents and the sampler")   # what the preview decodes
            if done < self.steps:
                if self.cut:
                    running = job["key"]
                else:
                    jobs[job["key"]] = {"ok": False, "paused": True, "segment": 0, "segments": 1,
                                        "steps_done": done, "steps": self.steps, "step_seconds": 2900.0}
                break                                     # no time left in this session
            clip = out / f"{job['key']}.mp4"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(vm / "in" / job["control"]),
                            "-vf", "scale=832:480,format=yuv420p", "-t", "3", str(clip)], check=True)
            jobs[job["key"]] = {"ok": True, "file": clip.name, "gpu_seconds": 3600.0, "frames": 49,
                                "width": 832, "height": 480}
            shutil.rmtree(d)                              # the clip is made: its checkpoint is gone
        (out / "results.json").write_text(json.dumps({"batch_id": m["batch_id"], "jobs": jobs, "error": None,
                                                      "finished": running is None,
                                                      **({"running": running} if running else {})}))
        with tarfile.open(vm / "out.tar.gz", "w:gz") as t:
            t.add(out, arcname="out")
        self.bal -= self.units
        self.sessions += 1
        return (1, "Connection was lost.") if running else (0, "[job] MOCHI-DONE")


def _cpu(tmp_path, **kw):
    proj = _rendered(tmp_path)
    fr = FakeRelease(tmp_path / "finish-tests")
    rel = Release("o/r", gh=fr.gh, tag=ft.RELEASE)
    return proj, fr, rel, _Clock(), _CpuColab(tmp_path / "vm", **kw)


def _job(proj, rel, clock, vm, work, test_id=None):
    """One GitHub job of the run: a fresh work folder, the test and state read back from the release."""
    if test_id is None:
        t, st = ft.start_cpu(proj, rel, SHOT, ["ai_finish"], ["depth"], work, now=clock.time)
    else:
        st = ft.cpu_state(rel, work)
        t = ft.load(proj, rel, test_id, work)
    out = ft.cpu_session(proj, vm, cb.settings(proj), rel, t, st, clock.time() + 330 * 60, [], work, now=clock.time)
    clock.sleep(330 * 60)
    return t, out


@needs_ffmpeg
def test_a_cpu_run_goes_session_after_session_and_ends_with_the_finished_clip(tmp_path):
    pytest.importorskip("PIL")
    proj, fr, rel, clock, vm = _cpu(tmp_path)
    t, (outcome, s) = _job(proj, rel, clock, vm, tmp_path / "job1")
    assert (outcome, s) == ("continue", None)
    st = json.loads((fr.dir / ft.CPU_STATE).read_text())
    key = t["jobs"][0]["key"]
    assert st["progress"][key]["steps_done"] == 2 and st["sessions"] == 1 and st["status"] == "running"
    assert st["checkpoint"] == f"{t['test_id']}-resume.tar" and st["checkpoint"] in fr.names()
    assert st["machine"] == "CPU, high-RAM" and st["units_per_hour"] == 0.11 and st["units_used"] == 0.3
    outcomes = [_job(proj, rel, clock, vm, tmp_path / f"job{n}", t["test_id"])[1][0] for n in (2, 3)]
    assert outcomes == ["continue", "done"] and vm.sessions == 3          # 2, 4, then all 6 steps
    st = json.loads((fr.dir / ft.CPU_STATE).read_text())
    assert st["status"] == "done" and st["units_used"] == pytest.approx(0.9) and not st["progress"]
    test = t["test_id"]
    assert {f"{test}-ai_finish-depth.mp4", f"{test}-ai_finish-depth-side.mp4", f"{test}-ai_finish-depth-middle.png",
            f"{test}-summary.json"} <= set(fr.names())
    assert f"{test}-resume.tar" not in fr.names()                           # its clip is in the report now
    summary = json.loads((fr.dir / f"{test}-summary.json").read_text())
    assert summary["jobs"]["ai_finish/depth"]["ok"] and summary["gpu"] == "CPU, high-RAM"
    assert summary["units_used"] == pytest.approx(0.9) and summary["backend"] == ft.CPU


@needs_ffmpeg
def test_a_cpu_run_asks_the_high_ram_cpu_first_and_never_asks_for_or_stops_a_gpu(tmp_path):
    proj, fr, rel, clock, vm = _cpu(tmp_path, grant=("CPU",))              # no high-RAM shape on this plan
    vm.orphans = [{"endpoint": "someone-elses-a100", "accelerator": "A100"}]
    _, (outcome, _) = _job(proj, rel, clock, vm, tmp_path / "job1")
    assert outcome == "continue"
    asks = [c for c in vm.calls if c[0] == "new"]
    assert [c[3:] for c in asks] == [["--high-mem"], []]                     # CPU:hm, then the standard CPU
    assert not any("--gpu" in c for c in asks)
    assert not any(c[0] == "unassign" for c in vm.calls)                    # another run's GPU VM is left alone
    assert json.loads((fr.dir / ft.CPU_STATE).read_text())["machine"] == "CPU"


@needs_ffmpeg
def test_a_session_cut_off_mid_step_still_counts_the_steps_its_checkpoint_saved(tmp_path):
    proj, fr, rel, clock, vm = _cpu(tmp_path, cut=True)
    t, (outcome, _) = _job(proj, rel, clock, vm, tmp_path / "job1")
    assert outcome == "continue"
    st = json.loads((fr.dir / ft.CPU_STATE).read_text())
    key = t["jobs"][0]["key"]
    assert st["progress"][key]["steps_done"] == 2 and st["progress"][key]["steps"] == 6 and st["stalls"] == 0
    assert st["progress"][key]["step_seconds"] == 2900.0
    _job(proj, rel, clock, vm, tmp_path / "job2", t["test_id"])
    assert json.loads((fr.dir / ft.CPU_STATE).read_text())["progress"][key]["steps_done"] == 4   # carried on


@needs_ffmpeg
def test_a_cpu_run_that_stops_moving_on_gives_up_after_two_sessions(tmp_path):
    pytest.importorskip("PIL")
    proj, fr, rel, clock, vm = _cpu(tmp_path, stuck=True)
    t, (first, _) = _job(proj, rel, clock, vm, tmp_path / "job1")
    assert first == "continue"
    _, (outcome, s) = _job(proj, rel, clock, vm, tmp_path / "job2", t["test_id"])
    assert outcome == "gave up" and "2 sessions in a row nothing moved on" in s["error"]
    assert not s["jobs"]["ai_finish/depth"]["ok"]
    assert json.loads((fr.dir / ft.CPU_STATE).read_text())["status"] == "gave up"


@needs_ffmpeg
def test_a_cpu_run_stops_at_its_units_cap_without_opening_a_vm(tmp_path):
    pytest.importorskip("PIL")
    proj, fr, rel, clock, vm = _cpu(tmp_path)
    t, _ = _job(proj, rel, clock, vm, tmp_path / "job1")
    st = json.loads((fr.dir / ft.CPU_STATE).read_text())
    st["units_used"] = st["max_units"]                                     # as if earlier sessions had spent it
    (tmp_path / "st.json").write_text(json.dumps(st))
    shutil.copyfile(tmp_path / "st.json", fr.dir / ft.CPU_STATE)
    opened = len([c for c in vm.calls if c[0] == "new"])
    _, (outcome, s) = _job(proj, rel, clock, vm, tmp_path / "job2", t["test_id"])
    assert outcome == "gave up" and "units cap is spent" in s["error"]
    assert len([c for c in vm.calls if c[0] == "new"]) == opened


@needs_ffmpeg
def test_a_job_with_no_cpu_vm_carries_on_and_the_run_gives_up_after_its_tries(tmp_path):
    proj, fr, rel, clock, vm = _cpu(tmp_path, grant=())
    t, (outcome, _) = _job(proj, rel, clock, vm, tmp_path / "job1")
    assert outcome == "continue"
    st = json.loads((fr.dir / ft.CPU_STATE).read_text())
    assert st["no_vm"] == 1 and st["last"].startswith("no CPU VM") and st["sessions"] == 0
    for n in range(2, 7):
        _, (outcome, _) = _job(proj, rel, clock, vm, tmp_path / f"job{n}", t["test_id"])
    assert outcome == "gave up"


@needs_ffmpeg
def test_a_preview_decodes_the_last_checkpoint_beside_the_render_and_stills(tmp_path):
    pytest.importorskip("PIL")
    proj, fr, rel, clock, vm = _cpu(tmp_path)
    t, _ = _job(proj, rel, clock, vm, tmp_path / "job1")
    runs = []

    def decode(args):                                      # the stand-in decoder: the guide, cut to the frames
        runs.append(args)
        a = dict(zip(args[2::2], args[3::2]))
        guide = t["data"] / t["jobs"][0]["control"]
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(guide), "-vf", "scale=832:480,format=yuv420p",
                        "-frames:v", a["--frames"], "-r", a["--fps"], a["--out"]], check=True)
    made = ft.preview(proj, rel, t["test_id"], tmp_path / "look", decode=decode)
    key = t["jobs"][0]["key"]
    assert [m["steps_done"] for m in made] == [2] and made[0]["job"] == "ai_finish/depth"
    a = dict(zip(runs[0][2::2], runs[0][3::2]))
    assert a["--steps"].endswith(f"{key}/seg0-steps.pt") and a["--refs"] == str(len(t["jobs"][0]["refs"][:2]))
    assert a["--model"] == "Wan-AI/Wan2.1-VACE-1.3B-diffusers" and int(a["--frames"]) > 16 * proj.shot(SHOT).seconds / 2
    assert {f"{key}-preview-step2.png", f"{key}-preview-step2.mp4"} <= set(fr.names())
    st = json.loads((fr.dir / ft.CPU_STATE).read_text())
    assert st["status"] == "running" and st["progress"][key]["steps_done"] == 2   # the run itself is untouched


def test_the_films_cpu_run_asks_the_high_ram_cpu_first_and_keeps_to_a_small_cap(proj):
    c = ft.cpu_settings(proj)
    assert c["shapes"] == ["CPU:hm", "CPU"] and c["max_units"] <= 10 and c["units_per_hour"]["CPU"] < 0.5
