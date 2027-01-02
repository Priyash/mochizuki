"""Command line: python -m engine [--film films/<name>] <command>."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from . import assemble as asm
from . import ci, providers, scheduler, stages, steps
from . import plan as planner
from .cgi import config as cgi_config
from .errors import EngineError
from .film_check import FilmError
from .ledger import BudgetExceeded
from .project import CONFIG_FILE, REPO, Project, find_film
from .providers.base import WORKER_PACKAGES
from .providers.kaggle import settings as kaggle_settings
from .providers.kaggle import week_start
from .providers.kaggle.probe import notebook_ref as kaggle_probe_ref
from .providers.release import Release
from .providers.release import names as release_names
from .scheduler import Action

# `python -m engine where <what>`: the film's paths, so workflows and scripts never spell them
WHERE = {
    "film": lambda p: p.root,
    "ledger": lambda p: p.ledger_file,
    "refs": lambda p: p.refs_dir,
    "media": lambda p: p.media,
    "cgi": lambda p: cgi_config.work_dir(p, cgi_config.settings(p), ""),
    "kaggle-worker": lambda p: providers.KaggleProvider().refs(p)[1],     # <user>/<the film's worker notebook>
    "kaggle-probe": lambda p: kaggle_probe_ref(p),                         # <user>/<film>-probe
}


def load_env(root: Path) -> None:
    env = root / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                if v.strip():
                    os.environ.setdefault(k.strip(), v.strip())


def finish_test(p: Project, args) -> int:
    """`finish-test`: the shot's finish on Kaggle or Colab, the results on the release finish-tests."""
    from .providers.kaggle import finish_test as ft  # noqa: PLC0415
    from .store import ReleaseStore  # noqa: PLC0415
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    if not repo:
        print("error: set GITHUB_REPOSITORY (owner/name): the test's files go to its release", file=sys.stderr)
        return 2
    rel, work = Release(repo, tag=ft.RELEASE), Path(args.work)
    if args.race_status:                         # for colab-run.yml: a race on holds Colab
        st = ft.race_state(rel, work)
        if st and st.get("status") == ft.RACING:
            print(f"{st['test_id']} {st['shot']} {','.join(st.get('controls') or [])}")
        return 0
    if args.stop_race:
        st = ft.stop_cpu(rel, work) if args.backend == ft.CPU else ft.stop_race(rel, work)
        what = "CPU run" if args.backend == ft.CPU else "race"
        print(f"{what} {st['test_id']}: {st['status']}" if st else f"no {what}")
        return 0
    if args.preview:                             # a look at a CPU run's clip before it is done
        made = ft.preview(p, rel, args.preview, work)
        print(json.dumps({"preview": made}, indent=1))
        return 0 if made else 3
    if args.collect:
        kgc = providers.KaggleProvider() if args.backend == "kaggle" else None
        r = ft.collect(p, rel, Release(repo), args.collect, work, kgc)
        print(json.dumps(r, indent=1, default=str))
        return 0 if r["jobs"] and all(j["ok"] for j in r["jobs"].values()) and not r.get("problems") else 3
    engines = [e.strip() for e in args.engine.split(",") if e.strip()]
    controls = [c.strip() for c in args.controls.split(",") if c.strip()]
    if not args.shot and not args.resume:
        print("error: give the shot (or --collect / --resume TEST_ID)", file=sys.stderr)
        return 2
    if args.shot and args.chosen_refs and p.refs_missing():
        p.store = ReleaseStore(repo)
        done, _, lost = ci.copy_chosen_refs(p, steps.open_ledger(p))
        print(f"stills chosen in the ledger, for this test only: {', '.join(done) or 'none'}"
              + (f"; could not fetch {', '.join(lost)}" if lost else ""), flush=True)
    tweaks: dict = {}
    if args.tweak:
        if args.resume:
            print("error: --tweak changes a new test: a resumed one keeps the settings it started with",
                  file=sys.stderr)
            return 2
        try:
            tweaks = ft.tweak(p, engines, args.tweak)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(f"this test only: {json.dumps(tweaks, ensure_ascii=False)}", flush=True)
    if args.backend == ft.CPU:
        return cpu_run(p, args, ft, rel, work, engines, controls, tweaks)
    kgc = providers.KaggleProvider()
    if args.backend == ft.BOTH or args.resume:
        return race(p, args, ft, kgc, rel, work, engines, controls, tweaks)
    r = ft.run(p, kgc, rel, args.shot, engines, controls, work, args.minutes, backend=args.backend or "kaggle",
               batches=Release(repo), wait=args.wait, keep=args.keep, tweaks=tweaks, keys=args.keys)
    print("\n".join(kgc.log[-6:]))
    print(json.dumps(r, indent=1, default=str))
    return 0 if r["jobs"] and all(j["ok"] for j in r["jobs"].values()) and not r.get("problems") else 3


def cpu_run(p: Project, args, ft, rel: Release, work: Path, engines: list[str], controls: list[str],
            tweaks: dict | None = None) -> int:
    """`finish-test --backend cpu`: the test on Colab's CPU VMs, one session per GitHub job (the owner's yes, 5 Dec:
    slow and free is fine), or `--backend cpu --resume TEST_ID`: its next session. Exit 4: not finished yet, the
    next job carries on."""
    from .log import set_file  # noqa: PLC0415
    from .providers import colab as cb  # noqa: PLC0415
    set_file(os.environ.get("MOCHI_LOG_FILE") or "colab-logs/colab.jsonl")
    job_end = float(os.environ.get("RACE_JOB_DEADLINE") or time.time() + 330 * 60)
    st = ft.cpu_state(rel, work)
    if args.resume:
        if not st or st.get("test_id") != args.resume:
            print(f"error: no CPU run of {args.resume} on the release {ft.RELEASE}", file=sys.stderr)
            return 2
        t = ft.load(p, rel, args.resume, work)
    elif st and st.get("status") == ft.RUNNING:
        print(f"error: the CPU run {st['test_id']} is still on: carry it on (--resume) or stop it first",
              file=sys.stderr)
        return 2
    else:
        t, st = ft.start_cpu(p, rel, args.shot, engines, controls, work, tweaks=tweaks)
    outcome, s = ft.cpu_session(p, cb.ColabCLI(), cb.settings(p), rel, t, st, job_end, list(WORKER_PACKAGES), work)
    if outcome == "continue":
        (work / "race-continue.txt").write_text(t["test_id"])
        print(json.dumps(ft.cpu_progress(st), indent=1, default=str))
        return 4
    if s is None:
        print(f"the CPU run {t['test_id']} is {outcome}: nothing to carry on")
        return 0
    print(json.dumps(s, indent=1, default=str))
    return 0 if outcome == "done" and s["jobs"] and all(j["ok"] for j in s["jobs"].values()) \
        and not s.get("problems") else 3


def race(p: Project, args, ft, kgc, rel: Release, work: Path, engines: list[str], controls: list[str],
         tweaks: dict | None = None) -> int:
    """`finish-test --backend both`: the test raced on Kaggle and Colab (the owner's units: only with the
    owner's yes), or `--resume TEST_ID`: carried on in a new job. Exit 4: no GPU yet, the next job carries on."""
    from .log import set_file  # noqa: PLC0415
    from .providers import colab as cb  # noqa: PLC0415
    set_file(os.environ.get("MOCHI_LOG_FILE") or "colab-logs/colab.jsonl")
    job_end = float(os.environ.get("RACE_JOB_DEADLINE") or time.time() + 330 * 60)
    if args.resume:
        st = ft.race_state(rel, work)
        if not st or st.get("test_id") != args.resume:
            print(f"error: no race of {args.resume} on the release {ft.RELEASE}", file=sys.stderr)
            return 2
        t = ft.load(p, rel, args.resume, work)
    else:
        t, st = ft.start_race(p, kgc, rel, args.shot, engines, controls, work, args.minutes, args.every,
                              args.race_hours, args.colab_minutes, kaggle_role=args.kaggle_role, tweaks=tweaks,
                              keys=args.keys)
    gone = ft.take_down_kept(Release(rel.repo), t)
    if gone:
        print(f"taken down, superseded by this race: {', '.join(gone)}", flush=True)
    colab = ft.ColabSide(cb.ColabCLI(), cb.settings(p), list(WORKER_PACKAGES), float(st["colab_minutes"]), work)
    side = colab
    from .providers import lightning as lt  # noqa: PLC0415
    lcfg = lt.settings(p)
    if lcfg.get("enabled") and lt.configured():   # Lightning's free credits, asked after Colab each round
        side = ft.Sides(colab, ft.LightningSide(lt.LightningAPI(lcfg.get("teamspace")), lcfg, list(WORKER_PACKAGES),
                                                float(st["colab_minutes"]), work))
    elif lcfg.get("enabled"):
        print(f"Lightning is on in config.json, but its keys are not set (secrets {' and '.join(lt.KEYS)}): "
              "racing without it", flush=True)
    outcome, s = ft.race(p, kgc, side, rel, t, st, job_end, kaggle_fresh=bool(args.resume and args.kaggle_fresh))
    print("\n".join(kgc.log[-4:]))
    if outcome == "continue":
        (work / "race-continue.txt").write_text(t["test_id"])
        print(f"{t['test_id']}: no GPU yet; the race carries on in the next job", flush=True)
        return 4
    assert s is not None
    print(json.dumps(s, indent=1, default=str))
    return 0 if outcome == "done" and s["jobs"] and all(j["ok"] for j in s["jobs"].values()) \
        and not s.get("problems") else 3


def gpu_status(p: Project, args) -> int:
    """`gpu-status`: what the GPUs are doing, changing nothing (no VM opened or stopped, no notebook pushed)."""
    import re  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    out: dict[str, Any] = {}
    if args.colab:
        from .providers import colab as cb  # noqa: PLC0415
        cli = cb.ColabCLI()
        code, use = cli.run(["usage"], timeout=120)
        vms = cli.assignments()
        out["colab"] = {
            "balance": (m.group(1) if (m := re.search(r"Current balance:\s*([\d.]+)", use)) else None),
            "usage_rate_per_hour": (m.group(1) if (m := re.search(r"Usage rate:\s*([\d.]+)", use)) else None),
            "vms": [v.get("accelerator") for v in vms] if vms is not None else "could not list the account's VMs",
            "running_gpu": [v["accelerator"] for v in vms or [] if str(v.get("accelerator", "")).upper()
                            not in ("", "NONE", "CPU")]}
    if args.kaggle:
        from .providers.kaggle import finish_test as ft  # noqa: PLC0415

        def run(cmd: list[str]) -> str:
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                return (r.stdout + r.stderr).strip()[-1500:]
            except (OSError, subprocess.TimeoutExpired) as e:
                return f"failed: {e}"
        ref = ft.notebook_ref(p)
        out["kaggle"] = {"finish_test": run(["kaggle", "kernels", "status", ref]),
                         "finish_test_b": run(["kaggle", "kernels", "status", f"{ref}-b"]),      # finish-reel's session b
                         "worker": run(["kaggle", "kernels", "status", providers.KaggleProvider().refs(p)[1]]),
                         "mine": run(["kaggle", "kernels", "list", "--mine", "--sort-by", "dateRun"]),
                         "quota": run(["kaggle", "quota"])}
    print(json.dumps(out, indent=1, default=str))
    return 0


def sequence_cut(p: Project, args) -> int:
    """`sequence-cut`: shots one after another in their newest AI finishes, under the chapter's dialogue
    (engine/sequence.py); --upload puts it on the release finish-tests."""
    from . import sequence  # noqa: PLC0415
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    if not repo:
        print("error: set GITHUB_REPOSITORY (owner/name): the finishes are on its release", file=sys.stderr)
        return 2
    try:
        shots = sequence.shots_of(p, args.shots)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    tests = [x.strip() for x in (args.tests or "").split(",") if x.strip()] or None
    r = sequence.cut(p, args.shots, Release(repo, tag=sequence.FINISHES), Path(args.work), args.engine, args.control,
                     tests, cgi_release=Release(repo, tag=f"cgi-ch{shots[0].chapter}"), composited=args.composite)
    if args.upload:
        rel = Release(repo, tag=sequence.FINISHES)
        out = Path(r["file"])
        for f in [out, out.with_suffix(".json"), *(out.parent / x for x in r["subtitles"])]:
            rel.upload(f)
        print(f"on the release {sequence.FINISHES}: {rel.url(out.name)}")
    print(json.dumps({k: v for k, v in r.items() if k != "cut"}, indent=1))
    for c in r["cut"]:
        print(f"  {c['shot']}  {c['seconds']:>2} s  {c['from']}" + (f" ({c['test']}; check {c['check']})"
                                                                    if c.get("test") else ""))
    return 0


def finish_check(args) -> int:
    """`finish-check`: a finished shot against its 3D (engine/finish_check.py). Exit 1 when something was found."""
    from . import finish_check as fc  # noqa: PLC0415
    people = Path(args.people) if args.people else None
    report = fc.check(Path(args.finish), Path(args.guide), Path(args.out), people, depth=not args.no_depth)
    print(f"{Path(args.finish).name}: {fc.summary(report)}")
    for pic in report["pictures"]:
        print(f"  {Path(args.out).parent / pic}")
    return 0 if report["ok"] else 1


def camera_of(where: str | Path) -> dict | None:
    """The 3D camera in a guide's seen.json ({"camera": ...}), a finish batch's manifest (its job's), or given
    as JSON itself ({"lens_mm": ...}: for a finish made before its job carried the camera)."""
    text = str(where).strip()
    data = json.loads(text if text.startswith("{") else Path(text).read_text(encoding="utf-8"))
    if "lens_mm" in data:
        return data
    if isinstance(data.get("camera"), dict):
        return data["camera"]
    return next((j["camera"] for j in data.get("jobs", []) if isinstance(j.get("camera"), dict)), None)


def composite(p: Project, args) -> int:
    """`composite`: a finished shot photographed with its scene's look, by its 3D (engine/composite.py)."""
    from . import composite as cp  # noqa: PLC0415
    shot = p.shot(args.shot) if args.shot else None
    scene = args.scene or (p.scene_of(shot)[0] if shot else None)
    look = cp.look_for(steps.finish_config(p, args.engine), scene)
    for kv in args.set or []:
        name, _, value = kv.partition("=")
        if name not in cp.LOOK:
            print(f"--set {kv}: the look's steps are {', '.join(cp.LOOK)}", file=sys.stderr)
            return 2
        look[name] = float(value)
    camera = camera_of(args.camera) if args.camera else None
    if camera is None and shot is not None:
        found = steps.guide_seen(p, shot.id).get("camera")
        camera = found if isinstance(found, dict) else None
    estimate = None
    if not args.no_depth and look["focus"] > 0:
        from .finish_check import depth_anything  # noqa: PLC0415
        try:
            estimate = depth_anything()
        except (ImportError, OSError) as e:          # no torch or transformers, or the model is out of reach
            print(f"no depth model ({type(e).__name__}): no focus", file=sys.stderr)
    report = cp.composite(Path(args.finish), Path(args.guide), Path(args.out), look,
                          Path(args.people) if args.people else None, Path(args.key) if args.key else None, camera,
                          estimate)
    print(f"{Path(args.finish).name}: {', '.join(report['done']) or 'nothing (every step is 0)'} "
          f"(scene {scene or '?'}{'' if camera else '; no camera, so no focus and no air'})")
    print(f"  {Path(args.out).with_suffix('.mp4')}\n  {Path(args.out).parent / report['picture']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="engine")
    ap.add_argument("--film", help="the film's folder (default: $FILM, else the only film in films/)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def chap(p, required=True):
        p.add_argument("--chapter", type=int, required=required)

    def sync(p):
        p.add_argument("--provider", default="mock", choices=["mock", "fal"])
        p.add_argument("--shot", help="only this shot id")

    def backend(p):
        p.add_argument("--kaggle", default="real", choices=["real", "local"],
                       help="local runs the worker here with stub engines, for testing")

    a = sub.add_parser("mac-worker", help="on your Apple Silicon Mac: render stills, keyframes and video, "
                                         "run self-tests, train LoRAs (docs/mac-worker.md)")
    from .mac import cli as mac_cli  # noqa: PLC0415
    mac_cli.add_arguments(a)
    a = sub.add_parser("cgi", help="the 3D CG pipeline on your Mac: acting sheets, captures, Blender renders "
                                  "(docs/cgi-pipeline.md)")
    from .cgi import cli as cgi_cli  # noqa: PLC0415
    cgi_cli.add_arguments(a)
    a = sub.add_parser("colab-runner", help="take the waiting Colab batch and run it on a Colab VM (GitHub Actions)")
    a.add_argument("--work", default="colab-work")
    a = sub.add_parser("colab-test", help="one reference still on a Colab VM, outside the ledger")
    a.add_argument("--out", default="colab-test")
    sub.add_parser("colab-gpus", help="which Colab GPUs this account gets now, and their units per hour")
    a = sub.add_parser("gpu-status", help="a look at the GPUs, changing nothing: whether a Colab VM runs now (and "
                                          "on what), the finish test's Kaggle notebook and the Kaggle GPU quota")
    a.add_argument("--colab", action="store_true")
    a.add_argument("--kaggle", action="store_true")
    a = sub.add_parser("finish-check", help="a finished shot against its 3D: things made up where the 3D is open, "
                                            "pop-ins where it is still, jumps (exit 1 when something is found)")
    a.add_argument("--finish", required=True, help="the finished clip")
    a.add_argument("--guide", required=True, help="its depth guide (<shot>.depth.mp4)")
    a.add_argument("--people", help="its people pass (<shot>.people.mp4): the people are left out of the pop-ins")
    a.add_argument("--out", required=True, help="where the report goes: <out>-check.json and its pictures")
    a.add_argument("--no-depth", action="store_true", help="leave out the made-up check (it needs torch)")
    a = sub.add_parser("composite", help="a finished shot photographed (撮影): its scene's colour key, the air, "
                                         "the 3D camera's focus, glow, vignette and grain, by its 3D")
    a.add_argument("--finish", required=True, help="the finished clip")
    a.add_argument("--guide", required=True, help="its depth guide (<shot>.depth.mp4)")
    a.add_argument("--people", help="its people pass (<shot>.people.mp4): left out of the deflicker")
    a.add_argument("--out", required=True, help="<out>.mp4, <out>-before-after.jpg and <out>.json")
    a.add_argument("--shot", help="the shot: its scene's look, and its camera when there is no --camera")
    a.add_argument("--scene", help="the scene whose look to use (default: the shot's)")
    a.add_argument("--camera", help="the 3D camera: the guide's seen.json, the finish batch's manifest.json, or the "
                                    "camera itself as JSON")
    a.add_argument("--no-depth", action="store_true", help="no depth model (it needs torch): no focus")
    a.add_argument("--key", help="the scene's colour key: a still or a frame of the scene")
    a.add_argument("--engine", default="ai_finish_720", help="the finish engine whose composite look is used")
    a.add_argument("--set", action="append", metavar="STEP=VALUE", help="this run only: a step's strength")
    a = sub.add_parser("sequence-cut", help="shots one after another in their newest AI finishes (the release "
                                            "finish-tests), under the chapter's dialogue; a shot not finished "
                                            "yet keeps its 3D render")
    a.add_argument("shots", help="a run of shots, 1-01..1-17, or a list, 1-04,1-05")
    a.add_argument("--tests", help="only these finish tests, comma-separated (else each shot's newest)")
    a.add_argument("--engine", default="ai_finish_720", help="the finish engine whose clips are cut")
    a.add_argument("--control", default="depth", help="the guide those finishes were made from")
    a.add_argument("--work", default="sequence", help="where the cut and its parts are made")
    a.add_argument("--composite", action="store_true", help="each finish's composite (finish-check's, 撮影) where "
                                                            "it has one")
    a.add_argument("--upload", action="store_true", help="put the sequence, its report and subtitles on the "
                                                         "release finish-tests")
    a = sub.add_parser("colab-smoke", help="the Colab round trip on a free CPU VM: no GPU, no units")
    a.add_argument("--work", default="colab-smoke")
    a = sub.add_parser("colab-sweep", help="stop any Colab GPU VM left running (the colab-run workflow's last step)")
    a.add_argument("--own", action="store_true",
                   help="instead: stop the Colab VMs this machine's runs opened (a CPU run's, cut off), GPU or not")
    a = sub.add_parser("lightning-check", help="the Lightning AI account the keys belong to, its teamspace and "
                                               "credits; --smoke: a free round trip on the Studio's CPU machine")
    a.add_argument("--smoke", action="store_true")
    a.add_argument("--work", default="lightning-check")
    a = sub.add_parser("kaggle-probe", help="test the stills engine on a Kaggle T4 outside the ledger")
    a.add_argument("--variants", default="fp16,fp32", help="precisions to try, in order (fp16, fp32, bf16, config)")
    a.add_argument("--minutes", type=int, default=60)
    a.add_argument("--out", default="probe-out")
    a = sub.add_parser("key", help="a shot's key frame: its chosen first frame, which its AI finish starts from")
    a.add_argument("shot")
    a.add_argument("picture", nargs="?", help="the picture (none: forget the shot's key frame)")
    a = sub.add_parser("finish-test", help="one shot's AI finish on a Kaggle T4 (or Colab), outside the ledger "
                                          "(render it with --guides first)")
    a.add_argument("shot", nargs="?", help="the shot, or several (1-02,1-03): a reel, painted in one GPU session "
                                               "(not with --collect)")
    a.add_argument("--engine", default=steps.FINISH,
                   help="finish engines, comma-separated: ai_finish, a variant such as ai_finish_720, or both")
    a.add_argument("--controls", default="depth,lines", help="the guides to finish from, one job each")
    a.add_argument("--backend", default=None, choices=["kaggle", "colab", "both", "cpu"],
                   help="kaggle (the default), colab or both, a race: the first to give a GPU runs the test; cpu: "
                        "Colab CPU VMs, one session per job, carried on from a checkpoint (with --resume: its next "
                        "session). colab, both and cpu spend the owner's units: only with the owner's yes. With "
                        "--collect: kaggle collects the test's notebook output, else a kept Colab test's")
    a.add_argument("--minutes", type=int, default=120, help="the notebook's time limit")
    a.add_argument("--work", default="finish-test")
    a.add_argument("--keep", action="store_true",
                   help="colab: the batch stays posted until a runner gets a GPU for it; collect it later")
    a.add_argument("--wait", type=float, default=None, help="colab with --keep: minutes to wait for the results")
    a.add_argument("--collect", metavar="TEST_ID", help="collect a test whose results came back later")
    a.add_argument("--every", type=float, default=30, help="both: minutes between tries (a round of Colab "
                                                           "GPU requests, a look at Kaggle)")
    a.add_argument("--race-hours", type=float, default=72, help="both: give up after this long without a GPU")
    a.add_argument("--colab-minutes", type=int, default=150, help="both: the Colab run's time limit")
    a.add_argument("--resume", metavar="TEST_ID", help="both: carry on the race of this test in a new job; "
                                                       "cpu: the CPU run's next session")
    a.add_argument("--kaggle-fresh", action="store_true",
                   help="both, with --resume: the owner's yes to delete the test's notebook while all of it is "
                        "still queued in Kaggle, and push it once, fresh")
    a.add_argument("--kaggle-role", default="prefer-bf16", choices=["prefer-bf16", "race", "off"],
                   help="both: prefer-bf16 (bf16 GPUs first, a T4's fp16 run counts only if every clip came out "
                        "clean), race (the first to give a GPU runs it) or off (Colab alone: Kaggle's GPU hours "
                        "are kept for other notebooks)")
    a.add_argument("--keys", type=int, default=0, metavar="N", help="paint only each shot's first frame, N times, "
                   "to choose its key frame from (then: key SHOT PICTURE)")
    a.add_argument("--tweak", action="append", default=[], metavar="KEY=VALUE",
                   help="this test only, its engines' settings changed in memory (config.json stays as it is): "
                        "KEY=VALUE (VALUE as JSON where it parses), KEY.NAME=VALUE for one entry of who or crops, "
                        "or KEY+=TEXT to add to a text; repeatable. A resumed or collected test keeps its own")
    a.add_argument("--race-status", action="store_true", help="print the test, shot and guides of a race on")
    a.add_argument("--stop-race", action="store_true", help="stop the race on (--resume starts it again); with "
                                                            "--backend cpu, the CPU run")
    a.add_argument("--preview", metavar="TEST_ID",
                   help="a CPU run not done yet: the model's current guess of its clip, from the last checkpoint, "
                        "decoded to the shot's middle frame beside the render and the stills (needs torch, "
                        "diffusers and the model's VAE: the finish-preview workflow)")
    a.add_argument("--chosen-refs", action="store_true",
                   help="if style_bible/refs lacks the stills, take the candidates chosen in the ledger "
                        "(a test checkout only: nothing is committed or approved)")
    a = sub.add_parser("plan", help="dry run: GPU time and money, nothing is called")
    chap(a, False)

    # run-now steps (mock for testing, fal for the paid fallback)
    for name in ("keyframes", "video", "upscale"):
        a = sub.add_parser(name, help=f"{name} right now with a sync provider")
        chap(a)
        sync(a)

    # Kaggle
    a = sub.add_parser("batch", help="pack the next Kaggle batch for one stage")
    chap(a)
    backend(a)
    a.add_argument("--stage", required=True, choices=scheduler.STAGES)
    a.add_argument("--shot")
    a.add_argument("--engine-set", default="gpu", choices=["gpu", "stub"])
    a = sub.add_parser("submit", help="push the open batch to Kaggle")
    backend(a)
    a = sub.add_parser("collect", help="download and record the open batch if it has finished")
    backend(a)
    a = sub.add_parser("auto", help="one automation step: collect or start the next batch")
    chap(a)
    backend(a)
    a.add_argument("--loop", action="store_true", help="keep going until a person is needed")
    a.add_argument("--every", type=int, default=0, help="minutes between steps (default: poll_seconds)")
    a.add_argument("--engine-set", default="gpu", choices=["gpu", "stub"])

    # review and gates
    a = sub.add_parser("queue", help="what is waiting for a verdict")
    chap(a)
    a = sub.add_parser("verdict", help="record a critic's verdict")
    a.add_argument("key")
    a.add_argument("verdict", choices=["pass", "fail"])
    a.add_argument("--by", default="agent", choices=["agent", "human"])
    a.add_argument("--note", default="")
    a = sub.add_parser("select", help="choose the keyframe a shot will use")
    a.add_argument("key")
    a = sub.add_parser("approve", help="a person approves a gate")
    chap(a)
    a.add_argument("gate", choices=["board", "animatic"])
    a.add_argument("--by", required=True, choices=["human"])
    a = sub.add_parser("status", help="shot states, 4K progress, GPU time used")
    chap(a, False)
    a = sub.add_parser("resolve", help="close a job whose call was cut off")
    a.add_argument("key")
    a.add_argument("--charged", required=True, choices=["yes", "no"])
    a = sub.add_parser("assemble", help="cut the chapter: animatic, or --4k picture")
    chap(a)
    a.add_argument("--4k", dest="four_k", action="store_true")

    # GitHub Actions
    a = sub.add_parser("ci-step", help="one producer run on GitHub Actions")
    chap(a, False)
    a.add_argument("--state", default="state", help="checkout of the state branch")
    a.add_argument("--engine-set", default="gpu", choices=["gpu", "stub"])
    backend(a)
    a.add_argument("--no-store", action="store_true", help="keep media on this machine (testing)")
    a = sub.add_parser("gate", help="run the owner's command from an issue comment (COMMENT_BODY)")
    a.add_argument("--state", default="state")
    sub.add_parser("check", help="check the film's config.json and shots.csv; every problem at once")
    a = sub.add_parser("chain", help="where the film stands, stage by stage (one chapter, or every chapter)")
    chap(a, False)
    a = sub.add_parser("where", help="print one of the film's paths or Kaggle notebooks, for scripts and workflows")
    a.add_argument("what", nargs="?", default="film", choices=sorted(WHERE))

    args = ap.parse_args(argv)
    load_env(REPO)                       # the engine's .env: credentials, and FILM if it is set there
    try:
        root = find_film(args.film)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    load_env(root)                       # a film may add its own (its own Kaggle account, say)
    try:
        p = Project(root)
    except FilmError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if args.cmd == "check":
        chapters = sorted({s.chapter for s in p.shots})
        print(f"{p.name}: no problems. {len(p.shots)} shots in {len(chapters)} chapters, "
              f"{sum(s.seconds for s in p.shots)} s; {len(p.config['models'])} models, "
              f"{len(p.config['engines'])} engines")
        return 0

    if args.cmd == "where":
        found = WHERE[args.what](p)
        print(found.relative_to(REPO) if isinstance(found, Path) and found.is_relative_to(REPO) else found)
        return 0

    if args.cmd == "plan":
        title = f"PLAN, chapter {args.chapter}" if args.chapter else "PLAN, whole film"
        print(planner.render(planner.plan(p, args.chapter), title))
        return 0

    if args.cmd == "mac-worker":
        from .mac import cli as mac_cli  # noqa: PLC0415
        return mac_cli.run(p, args)
    if args.cmd == "cgi":
        from .cgi import cli as cgi_cli  # noqa: PLC0415
        return cgi_cli.run(p, args)
    if args.cmd == "gpu-status":
        return gpu_status(p, args)
    if args.cmd == "finish-check":
        return finish_check(args)
    if args.cmd == "sequence-cut":
        return sequence_cut(p, args)
    if args.cmd == "composite":
        return composite(p, args)
    if args.cmd in ("colab-runner", "colab-test", "colab-smoke", "colab-gpus", "colab-sweep"):
        from .log import set_file  # noqa: PLC0415
        from .providers import colab as cb  # noqa: PLC0415
        set_file(os.environ.get("MOCHI_LOG_FILE") or "colab-logs/colab.jsonl")
        cfg, cli = cb.settings(p), cb.ColabCLI()
        if args.cmd == "colab-sweep" and args.own:
            try:
                mine = cli.sessions()                   # the sessions the CLI on this machine opened, by name
            except FileNotFoundError:
                print("no colab CLI on this machine: it opened no VM")
                return 0
            stopped = [s for s in mine if cli.run(["stop", "-s", s], timeout=300)[0] == 0]
            print(f"stopped {len(stopped)} of this machine's {len(mine)} Colab VM(s): {', '.join(stopped) or 'none'}")
            return 0 if len(stopped) == len(mine) else 3
        if args.cmd == "colab-sweep":
            n = cb.stop_gpu_vms(cli, why="found by the end-of-run sweep")
            print("could not list the account's Colab VMs: check the Colab console" if n is None
                  else f"stopped {n} GPU VM(s)")
            return 0 if n is not None else 3
        if args.cmd == "colab-gpus":
            r = cb.gpu_probe(cli)
            print(json.dumps(r, indent=1, default=str))
            return 0
        if args.cmd == "colab-smoke":
            r = cb.smoke(cli, Path(args.work))
            print(json.dumps(r, indent=1, default=str))
            return 0 if r.get("ok") else 3
        if args.cmd == "colab-test":
            r = cb.test_still(p, cli, cfg, list(WORKER_PACKAGES), Path(args.out))
            print(json.dumps(r, indent=1, default=str))
            return 0 if r.get("ok") and r.get("still") else 3
        repo = os.environ.get("GITHUB_REPOSITORY", "")
        b = cb.take_one(Release(repo), Path(args.work), cli, cfg, list(WORKER_PACKAGES))
        print(f"ran {b}" if b else "nothing ran")
        return 0
    if args.cmd == "lightning-check":
        from .providers import lightning as lt  # noqa: PLC0415
        if not lt.configured():
            print(f"Lightning is not set up: add the GitHub secrets {' and '.join(lt.KEYS)}", file=sys.stderr)
            return 2
        lcfg = lt.settings(p)
        api = lt.LightningAPI(lcfg.get("teamspace"))
        r = {"user": api.whoami(), "teamspace": api.teamspace(), "credits": api.balances(),
             "studio": lcfg.get("studio", "mochizuki-finish"), "gpus": lcfg.get("gpus")}
        if args.smoke:
            r["smoke"] = lt.smoke(api, lcfg, Path(args.work))
        print(json.dumps(r, indent=1, default=str))
        return 0 if not args.smoke or r["smoke"].get("ok") else 3
    if args.cmd == "kaggle-probe":
        from .providers.kaggle import probe as kaggle_probe  # noqa: PLC0415
        kgc = providers.KaggleProvider()
        r = kaggle_probe.run(p, kgc, Path(args.out), args.variants.split(","), args.minutes)
        print("\n".join(kgc.log[-6:]))
        print(json.dumps(r, indent=1, default=str))
        return 0 if any(j.get("ok") for j in r["jobs"].values()) else 3
    if args.cmd == "key":
        print(steps.set_key(p, args.shot, Path(args.picture) if args.picture else None))
        return 0
    if args.cmd == "finish-test":
        return finish_test(p, args)
    led = steps.open_ledger(p)
    if args.cmd == "chain":
        print(stages.report(p, led, [args.chapter] if args.chapter else sorted({s.chapter for s in p.shots})))
        return 0
    if args.cmd == "ci-step":
        from .store import ReleaseStore  # noqa: PLC0415
        state = Path(args.state)
        state.mkdir(parents=True, exist_ok=True)
        if not args.no_store:
            p.store = ReleaseStore()
        backends, off = providers.available(p, args.kaggle)     # Kaggle first, then Colab, then the Mac
        for name in off:                                 # switched off: its waiting batches go back to the pool
            for b in led.active_batches():
                if b["backend"] == name:
                    scheduler.discard(led, b["id"], f"the {name} backend was switched off in {CONFIG_FILE}")
                    if not args.no_store:
                        rel = Release(os.environ.get("GITHUB_REPOSITORY", ""))
                        for asset in release_names(b["id"], name).values():
                            rel.delete(asset)
                    print(f"{name} batch {b['id']} dropped; its jobs are free again", flush=True)
        out: Any = ci.step(p, led, args.chapter or ci.chapter_of(state), state, backends, engine_set=args.engine_set)
        print(json.dumps(out["notice"], ensure_ascii=False))
        return 0
    if args.cmd == "gate":
        state = Path(args.state)
        state.mkdir(parents=True, exist_ok=True)
        if os.environ.get("GITHUB_REPOSITORY"):          # on GitHub: approved stills come from the releases
            from .store import ReleaseStore  # noqa: PLC0415
            p.store = ReleaseStore()
        print(ci.command(p, led, state, os.environ.get("COMMENT_BODY", ""),
                         os.environ.get("COMMENT_AUTHOR", ""), os.environ.get("GITHUB_REPOSITORY_OWNER", "")))
        return 0
    try:
        if args.cmd in ("keyframes", "video", "upscale"):
            ex = steps.SyncExecutor(providers.get(args.provider, p),
                                    only_provider="fal" if args.provider == "fal" else None)
            fn = {"keyframes": steps.keyframes, "video": steps.video, "upscale": steps.upscale}[args.cmd]
            out = fn(p, led, ex, args.chapter, args.shot)
        elif args.cmd == "batch":
            out = scheduler.build(p, led, args.stage, args.chapter, args.shot,
                                  provider=providers.kaggle_provider(args.kaggle, p), engine_set=args.engine_set)
        elif args.cmd == "submit":
            prov = providers.kaggle_provider(args.kaggle, p)
            b = led.active_batch(prov.name)
            if not b:
                raise ValueError("no open batch; run `batch` first")
            out = scheduler.submit(p, led, prov, b["id"])
        elif args.cmd == "collect":
            prov = providers.kaggle_provider(args.kaggle, p)
            b = led.active_batch(prov.name)
            if not b:
                raise ValueError("no open batch")
            out = scheduler.collect(p, led, prov, b["id"])
        elif args.cmd == "auto":
            prov = providers.kaggle_provider(args.kaggle, p)
            wait = (args.every * 60) or kaggle_settings(p).get("poll_seconds", 120)
            while True:
                out = scheduler.tick(p, led, prov, args.chapter, engine_set=args.engine_set)
                print(json.dumps(out, ensure_ascii=False), flush=True)
                if not args.loop or out["action"] == Action.IDLE:
                    break
                if out["action"] == Action.WAITING:
                    time.sleep(wait)
            return 0
        elif args.cmd == "queue":
            out = steps.review_queue(p, led, args.chapter)
        elif args.cmd == "verdict":
            led.verdict(args.key, args.verdict, args.by, args.note)
            out = {"ok": True}
        elif args.cmd == "select":
            led.select(args.key)
            out = {"ok": True}
        elif args.cmd == "approve":
            if args.gate == "board":
                missing = [s.id for s in p.chapter(args.chapter) if not led.selected(s.id)]
                if missing:
                    print(f"cannot approve: no keyframe selected for {missing}")
                    return 2
            led.approve(args.chapter, args.gate, args.by)
            out = {"ok": True}
        elif args.cmd == "status":
            out = steps.status(p, led, args.chapter)
            out["kaggle_gpu_hours_this_week"] = round(led.gpu_seconds_since(week_start()) / 3600, 2)
            out["kaggle_weekly_cap_hours"] = kaggle_settings(p).get("weekly_gpu_hours")
            out["open_batches"] = [dict(b) for b in led.active_batches()]
        elif args.cmd == "resolve":
            led.resolve(args.key, args.charged == "yes")
            out = {"ok": True}
        elif args.cmd == "assemble":
            out = asm.assemble(p, led, args.chapter, four_k=args.four_k)
        else:  # pragma: no cover
            return 2
    except BudgetExceeded as e:
        print(f"STOPPED, budget cap reached: {e}")
        return 3
    except (EngineError, PermissionError, ValueError, KeyError, RuntimeError) as e:
        print(f"refused: {e}")
        return 2
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
