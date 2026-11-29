"""Tests run on a copy of the project. Nothing calls Kaggle, fal or a GPU, and nothing is spent.

The sync tests use the mock provider. The end-to-end test runs the real worker script
through LocalKaggle with stub engines, so the batch contract and the 4K geometry are
exercised; the GPU models themselves are not (see README, "What is tested").
"""
import importlib.util
import json
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest
from conftest import FILM

from engine import assemble as asm
from engine import plan as planner
from engine import providers, steps
from engine import scheduler as sched
from engine.errors import BatchError, BudgetUsedUp
from engine.project import (
    CONFIG_FILE,
    REF_PROMPTS_FILE,
    REFS_DIR,
    SCENES_FILE,
    SHOTS_FILE,
    STYLE_BIBLE_DIR,
    Project,
    wan_frames,
    wan_segments,
)
from engine.providers.kaggle import KaggleError, KaggleProvider, LocalKaggle, week_start
from engine.scheduler import batches, loop

REPO = Path(__file__).resolve().parents[1]
HAS_FFMPEG = shutil.which("ffmpeg") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")


def write_png(path: Path, w: int = 64, h: int = 36) -> None:
    import struct
    import zlib
    raw = b"".join(b"\x00" + bytes([90, 110, 160]) * w for _ in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))  # noqa: E731
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def load_worker():
    spec = importlib.util.spec_from_file_location("worker", REPO / "worker" / "worker.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def copy_project(tmp_path, csv_edit=None, cfg_edit=None, scenes=False) -> Project:
    shutil.copy(FILM / CONFIG_FILE, tmp_path / CONFIG_FILE)
    shutil.copytree(FILM / STYLE_BIBLE_DIR, tmp_path / STYLE_BIBLE_DIR)
    if not scenes:                      # most tests check one thing at a time; scene tests opt in
        (tmp_path / STYLE_BIBLE_DIR / SCENES_FILE).unlink()
    for r in json.loads((FILM / STYLE_BIBLE_DIR / REF_PROMPTS_FILE).read_text())["refs"]:
        write_png(tmp_path / STYLE_BIBLE_DIR / REFS_DIR / f"{r['name']}.png")   # stand-in reference stills
    text = (FILM / SHOTS_FILE).read_text(encoding="utf-8")
    if csv_edit:
        text = csv_edit(text)
    (tmp_path / SHOTS_FILE).write_text(text, encoding="utf-8")
    cfg = json.loads((tmp_path / CONFIG_FILE).read_text())
    cfg["kaggle"]["username"] = "tester"
    if cfg_edit:
        cfg_edit(cfg)
    (tmp_path / CONFIG_FILE).write_text(json.dumps(cfg))
    return Project(tmp_path)


@pytest.fixture
def proj(tmp_path):
    return copy_project(tmp_path)


def sync(proj):
    led = steps.open_ledger(proj)
    return led, steps.SyncExecutor(providers.get("mock", proj))


def board(proj, led, ex, chapter=1):
    steps.keyframes(proj, led, ex, chapter)
    for s in proj.chapter(chapter):
        led.select(led.jobs(s.id, "keyframe")[0]["key"])
    led.approve(chapter, "board", "human")


def replace_row(text, shot_id, old, new):
    lines = text.splitlines()
    i = next(n for n, line in enumerate(lines) if line.startswith(shot_id + ","))
    assert old in lines[i]
    lines[i] = lines[i].replace(old, new)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- the plan
def test_film_is_ten_minutes_and_chapters_hit_their_targets(proj):
    assert sum(s.seconds for s in proj.shots) == 600
    per = {c: sum(s.seconds for s in proj.chapter(c)) for c in range(1, 6)}
    assert per == {1: 120, 2: 80, 3: 100, 4: 170, 5: 130}


def test_free_plan_costs_no_money_and_reports_gpu_time(proj):
    pl = planner.plan(proj)
    assert pl["shots"] == 138
    assert pl["best"] == 0 and pl["worst"] == 0
    assert 0 < pl["gpu_hours_best"] < pl["gpu_hours_worst"]
    per = [planner.plan(proj, c) for c in range(1, 6)]
    assert sum(x["gpu_hours_worst"] for x in per) == pytest.approx(pl["gpu_hours_worst"], abs=0.3)


def test_every_video_shot_runs_on_kaggle_and_stills_make_no_video(proj):
    for s in proj.shots:
        if s.type == "Still":
            assert s.takes == 0 and not proj.model(s.model).get("generates_video")
        else:
            assert proj.provider_of(s) == "kaggle" and s.takes > 0


def test_frame_counts_follow_wan_rules_and_cover_every_shot():
    for fps, cap in ((16, 81), (24, 121)):
        for seconds in range(1, 13):
            segs = wan_segments(seconds, fps, cap)
            assert all((f - 1) % 4 == 0 and 5 <= f <= cap for f in segs)
            assert sum(segs) - (len(segs) - 1) >= seconds * fps     # chained clips share one frame
            assert segs[0] == wan_frames(seconds, fps, cap)
    assert wan_segments(5, 16, 81) == [81]
    assert len(wan_segments(9, 16, 81)) == 2


def test_worker_and_pipeline_agree_on_frames():
    w = load_worker()
    for fps, cap in ((16, 81), (24, 121)):
        for seconds in (1, 3, 5, 6, 7, 10, 12):
            assert w.wan_frames(seconds, fps, cap) == wan_frames(seconds, fps, cap)
            assert w.wan_segments(seconds, fps, cap) == wan_segments(seconds, fps, cap)


@pytest.mark.parametrize("src", [(1280, 720), (1280, 704), (1664, 928), (5120, 2880), (720, 1280)])
def test_4k_geometry_covers_the_frame_exactly(src):
    w = load_worker()
    sw, sh, left, top = w.cover_crop_box(*src, 3840, 2160)
    assert sw >= 3840 and sh >= 2160
    assert left >= 0 and left + 3840 <= sw and top >= 0 and top + 2160 <= sh
    assert abs(sw / sh - src[0] / src[1]) < 0.01                # no stretching


# ---------------------------------------------------------------- keyframes and gates
def test_keyframes_are_not_made_twice(proj):
    led, ex = sync(proj)
    first = steps.keyframes(proj, led, ex, 1)
    second = steps.keyframes(proj, led, ex, 1)
    assert first["made"] == 27 * 3 and second["made"] == 0
    assert len(second["waiting_for_verdict"]) == 27


def test_second_keyframe_batch_only_after_every_candidate_fails(proj):
    led, ex = sync(proj)
    s = proj.chapter(1)[1]
    steps.keyframes(proj, led, ex, 1, only=s.id)
    first = led.jobs(s.id, "keyframe")
    led.verdict(first[0]["key"], "fail", "agent")
    assert steps.keyframes(proj, led, ex, 1, only=s.id)["made"] == 0      # two still unjudged
    for j in first[1:]:
        led.verdict(j["key"], "fail", "agent")
    assert steps.state(proj, led, s) == "needs_keyframes"
    assert steps.keyframes(proj, led, ex, 1, only=s.id)["made"] == 3
    for j in led.jobs(s.id, "keyframe"):
        led.verdict(j["key"], "fail", "agent")
    out = steps.keyframes(proj, led, ex, 1, only=s.id)                    # cap of 6 reached
    assert out["made"] == 0 and out["needs_human"] == [s.id]


def test_video_needs_board_approval(proj):
    led, ex = sync(proj)
    steps.keyframes(proj, led, ex, 1)
    with pytest.raises(PermissionError):
        steps.video(proj, led, ex, 1)


def test_upscale_needs_animatic_approval(proj):
    led, ex = sync(proj)
    board(proj, led, ex)
    with pytest.raises(PermissionError):
        steps.upscale(proj, led, ex, 1)


def test_only_a_person_can_approve_a_gate(proj):
    led, _ = sync(proj)
    for gate in ("board", "animatic"):
        with pytest.raises(PermissionError):
            led.approve(1, gate, "agent")


# ---------------------------------------------------------------- takes
def test_one_take_at_a_time_and_stop_after_a_pass(proj):
    led, ex = sync(proj)
    board(proj, led, ex)
    hero = next(s for s in proj.chapter(1) if s.type == "Hero")
    steps.video(proj, led, ex, 1)
    assert len(led.jobs(hero.id, "take")) == 1
    again = steps.video(proj, led, ex, 1)
    assert again["made"] == 0 and hero.id in again["waiting_for_verdict"]
    led.verdict(led.jobs(hero.id, "take")[0]["key"], "pass", "agent")
    steps.video(proj, led, ex, 1)
    assert len(led.jobs(hero.id, "take")) == 1
    assert steps.state(proj, led, hero) == "take_passed"


def test_take_cap_hands_the_shot_to_a_person(proj):
    led, ex = sync(proj)
    board(proj, led, ex)
    hero = next(s for s in proj.chapter(1) if s.type == "Hero")
    for _ in range(hero.takes + 3):
        steps.video(proj, led, ex, 1, only=hero.id)
        for j in led.jobs(hero.id, "take"):
            if j["verdict"] is None:
                led.verdict(j["key"], "fail", "agent")
    assert len(led.jobs(hero.id, "take")) == hero.takes
    assert steps.state(proj, led, hero) == "needs_human"


class Broken:
    def run(self, spec, out):
        raise RuntimeError("model crashed")


def test_repeated_failures_stop_and_ask_a_person(proj):
    led, ex = sync(proj)
    board(proj, led, ex)
    hero = next(s for s in proj.chapter(1) if s.type == "Hero")
    bad = steps.SyncExecutor(Broken())
    for _ in range(5):
        steps.video(proj, led, bad, 1, only=hero.id)
    assert led.failures(hero.id, "take") == proj.config["kaggle"]["max_failures_per_shot"]
    assert steps.state(proj, led, hero) == "needs_human"


def test_lip_flap_is_a_fallback_for_dialogue(tmp_path):
    base = Project(FILM)
    target = next(s for s in base.chapter(1) if s.sound.startswith("Sayo:"))
    assert target.model == "Wan 2.2 14B"                    # dialogue is animated by default
    proj = copy_project(tmp_path, csv_edit=lambda t: replace_row(
        t, target.id, "Hero,Wan 2.2 14B,4", "Still,Editor lip flap,0"))
    led, ex = sync(proj)
    board(proj, led, ex)
    lip = proj.shot(target.id)
    assert steps.state(proj, led, lip) == "needs_variants"
    steps.video(proj, led, ex, 1)
    assert len(led.jobs(lip.id, "variant")) == 3 and not led.jobs(lip.id, "take")
    assert steps.state(proj, led, lip) == "ready_for_editor"


def test_a_cut_off_job_blocks_the_shot_until_resolved(proj):
    led, _ = sync(proj)
    s = proj.chapter(1)[0]
    led.begin("cut.off.key", s.id, s.chapter, "keyframe", 99, s.model, 0)
    assert steps.state(proj, led, s) == "pending_unknown"
    led.resolve("cut.off.key", charged=False)
    assert steps.state(proj, led, s) == "todo"
    assert led.failures(s.id, "keyframe") == 0                # a cut-off is not the model's fault


# ---------------------------------------------------------------- Kaggle batches
def test_batch_respects_the_session_budget_and_defers_the_rest(tmp_path):
    proj = copy_project(tmp_path, cfg_edit=lambda c: c["kaggle"].update(session_hours=1, setup_minutes=5))
    led, ex = sync(proj)
    board(proj, led, ex)
    out = sched.build(proj, led, "video", 1, provider=LocalKaggle(proj.media), engine_set="stub")
    assert out["batch"] and out["deferred"] > 0
    assert out["est_hours"] <= 1.0
    manifest = json.loads((proj.media / "batches" / out["batch"] / "dataset" / "manifest.json").read_text())
    assert len(manifest["jobs"]) == out["jobs"]
    for job in manifest["jobs"]:
        assert (proj.media / "batches" / out["batch"] / "dataset" / job["image"]).exists()
    with pytest.raises(BatchError):                           # one open batch at a time
        sched.build(proj, led, "video", 1, provider=LocalKaggle(proj.media), engine_set="stub")


def test_weekly_gpu_cap_stops_new_batches(proj):
    led, _ = sync(proj)
    led.create_batch("old", "video", 1, 28 * 3600)
    led.set_batch("old", status="done", submitted_at=week_start() + 60)
    with pytest.raises(BudgetUsedUp, match="used up"):
        sched.build(proj, led, "keyframes", 1, provider=LocalKaggle(proj.media), engine_set="stub")


def test_a_kaggle_session_stops_just_past_the_time_its_batch_was_given(proj):
    """The notebook's hard stop follows the batch's own budget: with 2.5 h of the week left, a job that hangs
    stops about 3 h in, not at the 10.5 h a full session gets, hours past weekly_gpu_hours."""
    led, ex = sync(proj)
    board(proj, led, ex)
    led.create_batch("old", "video", 1, 25.5 * 3600)
    led.set_batch("old", status="done", submitted_at=week_start() + 60)    # 2.5 h of the 28 h week left
    stops = []

    class Timed(LocalKaggle):
        def push(self, folder, accelerator, timeout_s):
            stops.append(timeout_s)
            return super().push(folder, accelerator, timeout_s)
    kaggle = Timed(proj.media)
    r = sched.tick(proj, led, kaggle, 1, engine_set="stub")
    assert r["action"] == sched.Action.BUILT_AND_SUBMITTED, r
    manifest = json.loads((proj.media / "batches" / r["batch"] / "dataset" / "manifest.json").read_text())
    assert manifest["deadline_seconds"] + kaggle.deadline_margin_s == 2.5 * 3600    # its budget and setup
    assert stops == [3 * 3600]                                                       # and half an hour's grace
    assert kaggle.run_timeout(proj, 10 * 3600) == 10.5 * 3600                        # a full session's, as before


def test_paid_routed_shots_are_left_out_of_kaggle_batches(tmp_path):
    proj = copy_project(tmp_path, csv_edit=lambda t: replace_row(t, "1-04", "Wan 2.2 14B", "Kling 4"))
    led, ex = sync(proj)
    board(proj, led, ex)
    out = sched.build(proj, led, "video", 1, provider=LocalKaggle(proj.media), engine_set="stub")
    shots = {j["shot_id"] for j in led.batch_jobs(out["batch"])}
    assert "1-04" not in shots and "1-03" in shots


def test_kaggle_cli_parsing_with_a_fake_runner(tmp_path):
    replies = {
        ("kernels", "status"): (0, 'tester/mochizuki-worker has status "KernelWorkerStatus.COMPLETE"\n'),
        ("quota", "-v"): (0, "resource,used,remaining,total,refreshAt\nGPU,12.5h,17.5h,30h,2026-11-29\n"),
        ("datasets", "status"): (1, "404 not found"),
    }
    calls = []

    def runner(args):
        calls.append(args)
        return replies.get(tuple(args[:2]), (0, ""))

    cli = KaggleProvider(runner=runner)
    assert cli.status("tester/mochizuki-worker") == "complete"
    assert cli.gpu_hours_left() == 17.5
    assert cli.dataset_status("tester/mochizuki-inputs") == "missing"
    (tmp_path / "dataset-metadata.json").write_text(json.dumps({"id": "tester/mochizuki-inputs", "licenses": []}))
    cli.publish_dataset(tmp_path, "tester/mochizuki-inputs", "b1")
    assert calls[-1][:2] == ["datasets", "create"]            # first publish creates, later ones version
    for text, want in (('has status "running"', "running"), ('has status "ERROR"', "error"),
                       ('has status "cancelAcknowledged"', "cancelled"), ("garbage", "unknown")):
        assert KaggleProvider(runner=lambda a, t=text: (0, t)).status("x") == want


def test_kaggle_week_starts_on_saturday_utc():
    mon = 1795305600 + 86400 + 5 * 3600             # Mon 2026-11-23 05:00 UTC
    start = week_start(mon)
    assert (mon - start) == 2 * 86400 + 5 * 3600     # Sat 2026-11-21 00:00 UTC, as Kaggle's quota reports
    assert week_start(start) == start


# ---------------------------------------------------------------- the whole loop, through 4K
def short_chapter(text):
    keep = ("1-01,", "1-02,", "1-03,", "1-04,", "1-14,")       # still, 5B, 14B, 14B 6 s, 14B 7 s dialogue
    lines = text.splitlines()
    return "\n".join([lines[0]] + [x for x in lines[1:] if x.startswith(keep) or not x.startswith("1-")]) + "\n"


def drive(proj, led, backend, steps_max=30):
    seen = []
    for _ in range(steps_max):
        out = sched.tick(proj, led, backend, 1, engine_set="stub")
        seen.append(out["action"])
        if out["action"] == "idle":
            return out, seen
    raise AssertionError(f"loop did not settle: {seen}")


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height:format=duration", "-of", "json", str(path)],
                       capture_output=True, text=True, check=True)
    d = json.loads(r.stdout)
    return d["streams"][0]["width"], d["streams"][0]["height"], float(d["format"]["duration"])


@needs_ffmpeg
def test_local_kaggle_end_to_end_to_4k(tmp_path):
    proj = copy_project(tmp_path, csv_edit=short_chapter)
    led = steps.open_ledger(proj)
    local = LocalKaggle(proj.media)
    chapter = proj.chapter(1)
    length = sum(s.seconds for s in chapter)

    # keyframes: the loop runs a batch, then waits for a person
    out, seen = drive(proj, led, local)
    assert "built_and_submitted" in seen and out["to_review"] == 3 * len(chapter)
    for s in chapter:
        led.select(led.jobs(s.id, "keyframe")[0]["key"])
    assert drive(proj, led, local)[0]["reason"] == "waiting for a person"   # the board is a human gate
    led.approve(1, "board", "human")

    # takes: fail the first take of 1-03 once, pass everything else
    drive(proj, led, local)
    for item in steps.review_queue(proj, led, 1):
        led.verdict(item["key"], "fail" if item["shot"].startswith("CU small hands") else "pass", "agent")
    drive(proj, led, local)
    for item in steps.review_queue(proj, led, 1):
        led.verdict(item["key"], "pass", "agent")
    assert len(led.jobs("1-03", "take")) == 2
    assert all(steps.state(proj, led, s) in ("take_passed", "ready_for_editor") for s in chapter)

    # the 7 s shot is two chained clips: the take is the full length, not the model's 5 s cap
    take = next(j for j in led.jobs("1-14", "take") if j["verdict"] == "pass")
    assert probe(proj.fetch(take["path"]))[2] >= 7.0

    anim = asm.assemble(proj, led, 1)
    assert probe(anim["file"])[:2] == (640, 360)
    led.approve(1, "animatic", "human")

    # 4K
    drive(proj, led, local)
    assert steps.status(proj, led, 1)["4k"] == {"done": len(chapter)}
    final = asm.assemble(proj, led, 1, four_k=True)
    w, h, seconds = probe(final["file"])
    assert (w, h) == (3840, 2160)
    assert final["from"]["4k"] == len(chapter)
    assert seconds == pytest.approx(length, abs=0.1)


@needs_ffmpeg
def test_a_stale_dataset_is_not_counted_as_a_failure(tmp_path):
    proj = copy_project(tmp_path, csv_edit=short_chapter)
    led = steps.open_ledger(proj)
    local = LocalKaggle(proj.media)
    built = sched.build(proj, led, "keyframes", 1, provider=LocalKaggle(proj.media), engine_set="stub")
    manifest = proj.media / "batches" / built["batch"] / "dataset" / "manifest.json"
    m = json.loads(manifest.read_text())
    m["batch_id"] = "someone-elses-batch"              # Kaggle served an older dataset version
    manifest.write_text(json.dumps(m))
    sched.submit(proj, led, local, built["batch"])
    res = sched.collect(proj, led, local, built["batch"])
    assert res["stale"] and res["made"] == 0
    s = proj.chapter(1)[0]
    assert led.failures(s.id, "keyframe") == 0 and steps.state(proj, led, s) == "todo"


# ---------------------------------------------------------------- GitHub Actions producer
class FakeGH:
    """Stands in for `gh release ...`: each release is a folder."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def __call__(self, args):
        verb, tag = args[1], args[2]
        d = self.root / tag
        if verb == "view":
            return (0, "\n".join(sorted(f.name for f in d.iterdir()))) if d.exists() else (1, "release not found")
        if verb == "create":
            d.mkdir()
            return 0, ""
        if verb == "upload":
            shutil.copy(args[3], d / Path(args[3]).name)
            return 0, ""
        if verb == "download":
            name, dest = args[args.index("-p") + 1], Path(args[args.index("-D") + 1])
            shutil.copy(d / name, dest / name)
            return 0, ""
        return 1, "unknown"


def test_release_store_puts_each_file_in_its_chapter_release(proj):
    from engine.store import tag_for
    m = proj.media
    assert tag_for(proj, m / "keyframes" / "1-03" / "k.png") == "media-ch1"
    assert tag_for(proj, m / "takes" / "4-26" / "t.mp4") == "media-ch4"
    assert tag_for(proj, m / "4k" / "2-01" / "u.mp4") == "4k-ch2"
    assert tag_for(proj, m / "animatic" / "chapter_3_4k.mp4") == "cuts"
    assert tag_for(proj, m / "batches" / "b1" / "x") is None


def test_a_reviewer_cannot_approve_and_only_the_owner_can(proj, tmp_path):
    from engine import ci, review
    led, ex = sync(proj)
    steps.keyframes(proj, led, ex, 1)
    s = proj.chapter(1)[0]
    folder = tmp_path / "reviews"
    folder.mkdir()
    (folder / "a.json").write_text(json.dumps({"select": [led.jobs(s.id, "keyframe")[0]["key"]],
                                               "approve": {"gate": "board", "chapter": 1},
                                               "verdicts": [{"key": "nope", "verdict": "pass"}]}))
    out = review.apply(led, folder)
    assert out["applied"] == 1 and out["refused"] and out["errors"] and not list(folder.glob("*.json"))
    assert not led.approved(1, "board")
    assert ci.command(proj, led, tmp_path, "/approve board 1", "claude[bot]", "owner").startswith("Only @owner")
    assert "Not approved" in ci.command(proj, led, tmp_path, "/approve board 1", "owner", "owner")
    assert ci.command(proj, led, tmp_path, "/chapter 3", "owner", "owner").endswith("chapter 3.")
    assert ci.chapter_of(tmp_path) == 3


@needs_ffmpeg
def test_github_producer_loop_with_claude_reviews_and_owner_gates(tmp_path, monkeypatch):
    from engine import ci
    from engine.store import ReleaseStore
    (tmp_path / "proj").mkdir()
    proj = copy_project(tmp_path / "proj", csv_edit=short_chapter)
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/mochizuki")
    monkeypatch.setenv("GITHUB_REPOSITORY_OWNER", "owner")
    releases = tmp_path / "releases"
    proj.store = ReleaseStore("owner/mochizuki", runner=FakeGH(releases))
    led = steps.open_ledger(proj)
    local = LocalKaggle(proj.media)
    state = tmp_path / "state"

    def run():
        out = ci.step(proj, led, 1, state, local, engine_set="stub")
        for folder in ("keyframes", "takes", "4k"):          # every Actions run starts on a fresh machine
            shutil.rmtree(proj.media / folder, ignore_errors=True)
        return out

    def claude_reviews(n):
        q = json.loads((state / "review" / "ch1" / "queue.json").read_text())
        assert q["items"]
        verdicts, select = [], []
        for it in q["items"]:
            if it["what"] == "keyframe":
                assert (state / "review" / "ch1" / it["candidates"][0]["image"]).exists()
                select.append(it["candidates"][0]["key"])
            else:
                assert (state / "review" / "ch1" / it["image"]).exists()
                verdicts.append({"key": it["key"], "verdict": "pass", "note": "on model"})
        (state / "reviews").mkdir(exist_ok=True)
        (state / "reviews" / f"claude-{n}.json").write_text(json.dumps({"verdicts": verdicts, "select": select}))

    assert run()["notice"]["kind"] == "running"                  # keyframe batch submitted
    assert run()["notice"]["kind"] == "review"                   # collected; Claude's turn
    claude_reviews(1)
    out = run()
    assert out["notice"]["kind"] == "board" and "/approve board 1" in out["notice"]["text"]
    assert (state / "review" / "ch1" / "board.jpg").exists()
    assert not led.approved(1, "board")
    assert ci.command(proj, led, state, "/approve board 1", "owner", "owner").startswith("Approved")

    assert run()["notice"]["kind"] == "running"                  # takes
    assert run()["notice"]["kind"] == "review"
    claude_reviews(2)
    out = run()
    assert out["notice"]["kind"] == "animatic" and (releases / "cuts" / "chapter_1.mp4").exists()
    assert ci.command(proj, led, state, "/approve animatic 1", "owner", "owner").startswith("Approved")

    assert run()["notice"]["kind"] == "running"                  # 4K
    out = run()
    assert out["notice"]["kind"] == "done", out["notice"]
    w, h, seconds = probe(releases / "cuts" / "chapter_1_4k.mp4")
    assert (w, h) == (3840, 2160) and seconds == pytest.approx(sum(s.seconds for s in proj.chapter(1)), abs=0.1)
    assert all(not Path(j["path"]).is_absolute() for s in proj.chapter(1) for j in led.jobs(s.id) if j["path"])


def test_no_reference_stills_means_no_keyframe_batch(tmp_path):
    proj = copy_project(tmp_path)
    for f in (tmp_path / "style_bible" / "refs").glob("*.png"):
        f.unlink()
    (tmp_path / "style_bible" / "ref_prompts.json").unlink()
    led = steps.open_ledger(proj)
    with pytest.raises(ValueError, match="reference stills"):
        sched.build(proj, led, "keyframes", 1, provider=LocalKaggle(proj.media), engine_set="stub")
    assert not led.active_batch()


@needs_ffmpeg
def test_reference_stills_are_painted_picked_by_claude_and_approved_by_the_owner(tmp_path, monkeypatch):
    from engine import ci
    from engine.store import ReleaseStore
    proj = copy_project(tmp_path)
    for f in ("tsumugi_ch1", "sayo"):                       # two refs still to make
        (tmp_path / "style_bible" / "refs" / f"{f}.png").unlink()
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/mochizuki")
    monkeypatch.setenv("GITHUB_REPOSITORY_OWNER", "owner")
    proj.store = ReleaseStore("owner/mochizuki", runner=FakeGH(tmp_path / "releases"))
    led = steps.open_ledger(proj)
    local = LocalKaggle(proj.media)
    state = tmp_path / "state"
    assert sched.next_stage(proj, led, 1) == "refs"

    assert ci.step(proj, led, 1, state, local, engine_set="stub")["notice"]["kind"] == "running"
    out = ci.step(proj, led, 1, state, local, engine_set="stub")
    assert out["notice"]["kind"] == "review"
    q = json.loads((state / "review" / "ch1" / "queue.json").read_text())
    refs_items = [i for i in q["items"] if i["what"] == "ref"]
    assert {i["name"] for i in refs_items} == {"tsumugi_ch1", "sayo"}
    assert all(len(i["candidates"]) == 4 for i in refs_items)
    assert not [i for i in q["items"] if i["what"] == "keyframe"]          # keyframes wait for gate 1
    (state / "reviews").mkdir(exist_ok=True)
    (state / "reviews" / "c.json").write_text(json.dumps({"select": [i["candidates"][1]["key"] for i in refs_items]}))
    out = ci.step(proj, led, 1, state, local, engine_set="stub")
    assert out["notice"]["kind"] == "refs" and (state / "review" / "ch1" / "refs.jpg").exists()
    assert sched.next_stage(proj, led, 1) is None

    assert "rejected" in ci.command(proj, led, state, "/reject sayo", "owner", "owner").lower()
    assert steps.ref_state(proj, led, {"name": "sayo"}) == "review"        # three candidates left to choose from
    led.select(next(j["key"] for j in led.jobs("ref-sayo", "ref") if j["verdict"] is None))
    assert ci.command(proj, led, state, "/approve refs", "claude[bot]", "owner").startswith("Only")
    shutil.rmtree(proj.media / "refs")              # the gate runs on a fresh GitHub machine: no media here
    store, proj.store = proj.store, None
    reply = ci.command(proj, led, state, "/approve refs", "owner", "owner")
    assert reply.startswith("Nothing approved") and "`/approve refs` again" in reply   # a reply, not a crash
    assert proj.refs_missing()
    proj.store = store                                                     # the chosen stills are release files
    reply = ci.command(proj, led, state, "/approve refs", "owner", "owner")
    assert reply.startswith("Approved") and (tmp_path / "style_bible" / "refs" / "sayo.png").exists()
    assert not proj.refs_missing() and sched.next_stage(proj, led, 1) == "keyframes"


def test_the_gate_command_on_github_reads_the_release_store(tmp_path, monkeypatch):
    from engine import __main__ as cli
    from engine import ci
    from engine.store import ReleaseStore
    proj = copy_project(tmp_path)
    seen = {}

    def command(p, led, state, body, author, owner):
        seen["store"] = p.store
        return "ok"
    monkeypatch.setattr(ci, "command", command)
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/film")
    assert cli.main(["--film", str(proj.root), "gate", "--state", str(tmp_path / "state")]) == 0
    assert isinstance(seen["store"], ReleaseStore) and seen["store"].repo == "owner/film"
    monkeypatch.delenv("GITHUB_REPOSITORY")                                # on the owner's machine: local media
    assert cli.main(["--film", str(proj.root), "gate", "--state", str(tmp_path / "state")]) == 0
    assert seen["store"] is None


def test_a_batch_packed_on_another_machine_is_repacked(proj):
    led, ex = sync(proj)
    board(proj, led, ex)
    built = sched.build(proj, led, "video", 1, provider=LocalKaggle(proj.media), engine_set="stub")
    shutil.rmtree(proj.media / "batches" / built["batch"])            # the next GitHub run starts clean
    out = sched.tick(proj, led, LocalKaggle(proj.media), 1, engine_set="stub")
    assert out["action"] == "built_and_submitted" and out["batch"] != built["batch"]
    assert led.batch(built["batch"])["status"] == "failed"
    hero = next(s for s in proj.chapter(1) if s.type == "Hero")
    assert led.failures(hero.id, "take") == 0


def test_each_shot_gets_the_right_version_of_each_character(tmp_path):
    proj = copy_project(tmp_path)
    names = {r.name for r in proj.refs_for(proj.shot("1-05"))}            # CU Tsumugi laughing
    assert names == {"style.png", "tsumugi_ch1.png"}
    names = [r.name for r in proj.refs_for(proj.shot("3-02"))]            # Tsumugi (27), shrine beam
    assert names[:2] == ["style.png", "tsumugi_ch3.png"] and "coast_ch3.png" in names
    names = [r.name for r in proj.refs_for(proj.shot("1-21"))]            # Interior: hearth, tray
    assert "hearth_ch1.png" in names
    assert all(len(proj.refs_for(s)) <= 3 for s in proj.shots)
    for s in proj.chapter(4):                                             # nobody is seven on the Moon
        assert "tsumugi_ch1.png" not in [r.name for r in proj.refs_for(s)]


def test_an_aged_still_is_painted_from_the_approved_one(tmp_path):
    proj = copy_project(tmp_path)
    for f in ("tsumugi_ch3", "tsumugi_ch1"):
        (tmp_path / "style_bible" / "refs" / f"{f}.png").unlink()
    led, ex = sync(proj)
    plan = {r["name"]: r for r in proj.ref_plan()}
    assert steps.ref_state(proj, led, plan["tsumugi_ch3"]) == "waiting_source"
    assert [r["name"] for r in proj.refs_missing(1)] == ["tsumugi_ch1"]   # chapter 3 stills wait for chapter 3
    write_png(tmp_path / "style_bible" / "refs" / "tsumugi_ch1.png")
    steps.refs(proj, led, ex, 3)
    jobs = led.jobs("ref-tsumugi_ch3", "ref")
    assert len(jobs) == 4 and steps.ref_state(proj, led, plan["tsumugi_ch3"]) == "review"


def test_every_shot_is_in_exactly_one_scene_with_its_anchor():
    p = Project(FILM)
    seen = [x for sc in p.scenes().values() for x in sc["shots"]]
    assert sorted(seen) == sorted(s.id for s in p.shots)
    for sid, sc in p.scenes().items():
        assert sc["anchor"] in sc["shots"]
        after = sc.get("after")
        if after:                                   # an anchor may only follow an earlier scene
            assert after < sid and after in p.scenes()
    assert p.continuity_source(p.shot("1-04")) == "1-06"     # drawn from the scene anchor
    assert p.continuity_source(p.shot("5-17")) == "1-06"     # the ruined farmhouse follows the first one
    assert p.continuity_source(p.shot("3-01")) == "2-22"     # match cut: lights become sparks
    assert p.continuity_source(p.shot("1-06")) is None


@needs_ffmpeg
def test_scene_anchors_are_drawn_first_and_the_rest_from_them(tmp_path):
    proj = copy_project(tmp_path, scenes=True)
    led, ex = sync(proj)
    first = steps.keyframes(proj, led, ex, 1)
    anchors = {"1-06"}                                         # 1B and 1C follow 1A's anchor
    assert {s.id for s in proj.chapter(1) if led.jobs(s.id, "keyframe")} == anchors and first["made"] == 3
    assert steps.state(proj, led, proj.shot("1-04")) == "waiting_anchor"
    assert sched.next_stage(proj, led, 1) is None                 # waits for the anchor to be chosen
    led.select(led.jobs("1-06", "keyframe")[0]["key"])
    assert sched.next_stage(proj, led, 1) == "keyframes"
    steps.keyframes(proj, led, ex, 1)
    sel = led.selected("1-06")["path"]
    job = next(j for j in led.jobs("1-04", "keyframe"))
    assert job                                                  # the rest of 1A, and 1B/1C anchors, now drawn
    refs = steps.continuity_refs(proj, led, proj.shot("1-04"))
    assert refs[0] == sel and not any(Path(r).stem == "style" for r in refs) and len(refs) <= 3
    assert steps.state(proj, led, proj.shot("1-19")) == "waiting_anchor"     # 1B's anchor is not chosen yet


# ---------------------------------------------------------------- a second GPU backend beside Kaggle
@needs_ffmpeg
def test_two_backends_work_side_by_side_without_making_a_job_twice(tmp_path):
    proj = copy_project(tmp_path, csv_edit=short_chapter,
                        cfg_edit=lambda c: c["kaggle"].update(session_hours=1, setup_minutes=5))
    led, ex = sync(proj)
    board(proj, led, ex)
    kaggle, extra = LocalKaggle(proj.media), LocalKaggle(proj.media, name="extra")
    out = sched.tick_all(proj, led, [kaggle, extra], 1, engine_set="stub")
    by = {a["backend"]: a for a in out}
    assert by["kaggle"]["action"] == "built_and_submitted"
    assert by["extra"]["action"] == "built_and_submitted"          # takes what Kaggle's budget left
    k_jobs = {j["key"] for j in led.batch_jobs(by["kaggle"]["batch"])}
    e_jobs = {j["key"] for j in led.batch_jobs(by["extra"]["batch"])}
    assert k_jobs and e_jobs and not (k_jobs & e_jobs)
    out = sched.tick_all(proj, led, [kaggle, extra], 1, engine_set="stub")
    assert {a["action"] for a in out} >= {"collected"}


def test_work_stuck_in_kaggles_queue_moves_to_the_other_backend(proj):
    led, ex = sync(proj)
    board(proj, led, ex)
    queued = LocalKaggle(proj.media)
    queued.push = lambda folder, acc, t: None                 # Kaggle accepts it but never starts it
    queued.status = lambda ref, handle=None: "queued"
    cancelled = []
    queued.cancel = lambda ref, handle=None: cancelled.append(ref)
    out = sched.tick_all(proj, led, [queued], 1, engine_set="stub")
    batch = led.active_batch("kaggle")["id"]
    led.set_batch(batch, submitted_at=batch and (__import__("time").time() - 4 * 3600))
    extra = LocalKaggle(proj.media, name="extra")
    out = sched.tick_all(proj, led, [queued, extra], 1, engine_set="stub")
    acts = [(a["backend"], a["action"]) for a in out]
    assert ("kaggle", "handed_over") in acts and ("extra", "built_and_submitted") in acts
    assert led.batch(batch)["status"] == "failed"
    assert cancelled == ["tester/mochizuki-worker"]           # the queued run can't start later, unwatched
    assert "the queued run was cancelled" in led.batch(batch)["note"]
    assert sched.queue_stuck(led)
    assert not led.active_batch("kaggle")                      # Kaggle waits; the other backend took the work
    extra_jobs = {j["shot_id"] for a in out if a.get("batch") and a["backend"] == "extra"
                  for j in led.batch_jobs(a["batch"])}
    assert extra_jobs
    hero = next(s for s in proj.chapter(1) if s.type == "Hero")
    assert led.failures(hero.id, "take") == 0                 # a handover is not the shot's fault


def test_a_backend_that_cannot_start_a_batch_frees_its_jobs(proj):
    led, ex = sync(proj)
    board(proj, led, ex)
    broken = LocalKaggle(proj.media, name="extra")
    def refuse(*a, **k):
        raise RuntimeError("Please add a payment method to use L4 GPU functions.")
    broken.push = refuse
    out = sched.tick_all(proj, led, [broken], 1, engine_set="stub")
    assert out[0]["action"] == "error" and not led.active_batch("extra")
    out = sched.tick_all(proj, led, [LocalKaggle(proj.media)], 1, engine_set="stub")
    assert out[0]["action"] == "built_and_submitted"              # Kaggle takes the freed work


def test_a_handover_that_cannot_cancel_the_queued_run_says_so(proj):
    led, ex = sync(proj)
    board(proj, led, ex)
    queued = LocalKaggle(proj.media)
    queued.push = lambda folder, acc, t: None
    queued.status = lambda ref, handle=None: "queued"
    def refuse(ref, handle=None):
        raise KaggleError("kaggle kernels delete failed: 403")
    queued.cancel = refuse
    sched.tick_all(proj, led, [queued], 1, engine_set="stub")
    batch = led.active_batch("kaggle")["id"]
    led.set_batch(batch, submitted_at=time.time() - 4 * 3600)
    out = sched.tick_all(proj, led, [queued, LocalKaggle(proj.media, name="extra")], 1, engine_set="stub")
    over = next(a for a in out if a["action"] == "handed_over")
    assert over["cancelled"] is False and "could not cancel" in over["reason"]
    assert "could not be cancelled and may still start" in led.batch(batch)["note"]
    assert sched.queue_stuck(led)                                    # still recognised as a stuck Kaggle batch


def test_a_batch_that_cannot_be_packed_frees_its_jobs(proj, monkeypatch):
    led, ex = sync(proj)
    board(proj, led, ex)
    def broken_pack(*a, **k):
        raise KaggleError("input media/keyframes/1-01.png is missing")
    monkeypatch.setattr(batches, "pack", broken_pack)
    out = sched.tick_all(proj, led, [LocalKaggle(proj.media)], 1, engine_set="stub")
    assert out[0]["action"] == "error" and not led.active_batch("kaggle")
    assert led.pending() == []                                     # nothing left reserved for a batch that never was
    hero = next(s for s in proj.chapter(1) if s.type == "Hero")
    assert led.failures(hero.id, "take") == 0
    monkeypatch.undo()
    out = sched.tick_all(proj, led, [LocalKaggle(proj.media)], 1, engine_set="stub")
    assert out[0]["action"] == "built_and_submitted"               # the freed work is packed again


def _flaky_output(local, fails: int, error: str = "kaggle kernels output failed: 500 Internal Server Error"):
    real, left = local.output, {"n": fails}
    def output(ref, dest, handle=None):
        if left["n"]:
            left["n"] -= 1
            raise KaggleError(error)
        return real(ref, dest, handle)
    local.output = output


def test_a_failed_download_keeps_the_batch_open_and_tries_again(proj):
    led, ex = sync(proj)
    board(proj, led, ex)
    local = LocalKaggle(proj.media)
    _flaky_output(local, fails=2)
    bid = sched.tick(proj, led, local, 1, engine_set="stub")["batch"]
    for n in (1, 2):
        r = sched.tick(proj, led, local, 1, engine_set="stub")
        assert r["action"] == "waiting" and r["status"] == "collecting", r
        assert led.batch(bid)["status"] == "submitted" and led.batch(bid)["collect_tries"] == n
    r = sched.tick(proj, led, local, 1, engine_set="stub")
    assert r["action"] == "collected" and r["made"] > 0 and r["failed"] == 0, r   # nothing lost


def test_downloads_that_keep_failing_close_the_batch_without_blaming_a_shot(proj):
    led, ex = sync(proj)
    board(proj, led, ex)
    local = LocalKaggle(proj.media)
    _flaky_output(local, fails=99)
    bid = sched.tick(proj, led, local, 1, engine_set="stub")["batch"]
    acts = [sched.tick(proj, led, local, 1, engine_set="stub") for _ in range(sched.COLLECT_TRIES)]
    assert [a["action"] for a in acts] == ["waiting"] * (sched.COLLECT_TRIES - 1) + ["collected"]
    assert acts[-1]["made"] == 0 and acts[-1]["not_reached"] > 0
    assert "download failed 3 times" in led.batch(bid)["note"]
    hero = next(s for s in proj.chapter(1) if s.type == "Hero")
    assert led.failures(hero.id, "take") == 0


def test_a_deleted_notebook_is_not_downloaded_again(proj):
    led, ex = sync(proj)
    board(proj, led, ex)
    local = LocalKaggle(proj.media)
    _flaky_output(local, fails=99, error="kaggle kernels output failed: 404 Not Found")
    sched.tick(proj, led, local, 1, engine_set="stub")
    r = sched.tick(proj, led, local, 1, engine_set="stub")
    assert r["action"] == "collected" and r["not_reached"] > 0     # gone for good: its jobs are freed at once


def test_an_output_missing_from_the_download_is_not_the_shots_fault(proj):
    led, ex = sync(proj)
    board(proj, led, ex)
    local = LocalKaggle(proj.media)
    real = local.output
    def lossy(ref, dest, handle=None):
        real(ref, dest, handle)
        results = next(dest.rglob("results.json"))
        made = [j for j in json.loads(results.read_text())["jobs"].values() if j.get("ok")]
        (results.parent / made[0]["file"]).unlink()               # one file did not come down
    local.output = lossy
    sched.tick(proj, led, local, 1, engine_set="stub")
    r = sched.tick(proj, led, local, 1, engine_set="stub")
    assert r["action"] == "collected" and r["made"] > 0 and r["not_reached"] == 1 and r["failed"] == 0, r
    lost = [j for j in led.db.execute("SELECT * FROM jobs WHERE note=?", (sched.MISSING,))]
    assert len(lost) == 1 and led.failures(lost[0]["shot_id"], lost[0]["kind"]) == 0


def test_engine_load_failures_do_not_use_up_a_shot_and_stop_after_two_batches(tmp_path, monkeypatch):
    proj = copy_project(tmp_path)
    led = steps.open_ledger(proj)
    monkeypatch.setattr(loop, "code_time", lambda: 0.0)
    note = "engine refs failed to load: OSError('no config.json')"
    for n in range(2):
        b = f"b{n}"
        led.create_batch(b, "refs", 1, 100)
        led.begin(f"ref-style.ref{n}", "ref-style", 1, "ref", n, "m", 0, batch=b)
        led.finish(f"ref-style.ref{n}", None, ok=False, note=note)
        led.set_batch(b, status="done", finished_at=time.time())
        assert led.failures("ref-style", "ref") == 0             # not the shot's fault
        assert (sched.engine_broken(led, "kaggle", "refs") is None) == (n == 0)
    assert "made nothing in the last 2 kaggle batches" in sched.engine_broken(led, "kaggle", "refs")
    monkeypatch.setattr(loop, "code_time", lambda: time.time() + 1)
    assert sched.engine_broken(led, "kaggle", "refs") is None      # a new commit gets a fresh try


def test_the_worker_says_what_it_was_doing_when_the_machine_kills_it(tmp_path, monkeypatch):
    """results.json is saved from the start, kept current while a model loads or a job runs, and says finished
    only at the end: a worker the machine kills (out of memory) still says what it was doing, and how long."""
    w = load_worker()
    monkeypatch.setattr(w, "HEARTBEAT_S", 0.05)
    data = tmp_path / "in"
    data.mkdir()
    jobs = [{"key": f"ref-style.ref{i}", "kind": "ref", "prompt": "a bowl", "shot_id": "ref-style"} for i in range(2)]
    (data / "manifest.json").write_text(json.dumps({"batch_id": "b1", "engines": {}, "jobs": jobs}))

    def killed(*args):
        time.sleep(0.3)
        raise SystemExit(137)          # the machine's kill: nothing the worker can catch, nothing saved after it
    monkeypatch.setattr(w, "build_engine", killed)
    with pytest.raises(SystemExit):
        w.run(data / "manifest.json", data, tmp_path / "out", "stub")
    r = json.loads((tmp_path / "out" / "results.json").read_text())
    assert r["finished"] is False and r["jobs"] == {}
    assert r["loading"] == {"engine": "refs", "jobs": ["ref-style.ref0", "ref-style.ref1"]}
    assert r["elapsed"] >= 0.2                             # the heartbeat kept it current while the model loaded

    class Quick:
        def run(self, job, inputs, target):
            target.write_bytes(b"png")
    monkeypatch.setattr(w, "build_engine", lambda *args: Quick())
    r = w.run(data / "manifest.json", data, tmp_path / "out2", "stub")
    assert r["finished"] is True and "loading" not in r and "running" not in r
    assert all(j["ok"] for j in r["jobs"].values())
    assert r == json.loads((tmp_path / "out2" / "results.json").read_text())


def test_an_upscaler_that_cannot_load_is_the_engines_failure_not_every_shots(tmp_path, monkeypatch):
    """The upscale models load with the engine. Weights that won't download, or spandrel missing (here), are
    one engine failure, which doesn't count against the shots, instead of a failure of every job in the batch,
    which after two batches would leave every shot's 4K waiting for a person."""
    from engine.ledger import not_a_failure
    w = load_worker()
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))   # the GPU's torch, never reached
    monkeypatch.setitem(sys.modules, "spandrel", None)                     # an import that fails
    data = tmp_path / "in"
    data.mkdir()
    jobs = [{"key": f"4k-1-0{i}", "kind": "upscale", "shot_id": f"1-0{i}", "media": media, "source": "x"}
            for i, media in ((2, "image"), (3, "video"))]
    engines = json.loads((FILM / CONFIG_FILE).read_text())["engines"]
    (data / "manifest.json").write_text(json.dumps({"batch_id": "b4k", "engines": engines, "jobs": jobs}))
    r = w.run(data / "manifest.json", data, tmp_path / "out", "gpu")
    assert "spandrel" in r["groups"]["upscale"]["load_error"]
    errors = [j["error"] for j in r["jobs"].values()]
    assert len(errors) == 2 and all(e.startswith("engine upscale failed to load") for e in errors), errors
    assert all(not_a_failure(e) for e in errors)


class _KilledWhileLoading(LocalKaggle):
    """Kaggle whose machine kills the worker while it loads its engine: all that comes back is the results.json
    the worker saved as the load began, kept current by its heartbeat for two minutes."""

    def push(self, folder, accelerator, timeout_s):
        from engine.providers.base import Status
        meta = json.loads((folder / "kernel-metadata.json").read_text())
        m = json.loads((self.datasets[meta["dataset_sources"][0]] / "manifest.json").read_text())
        out = self.root / "killed" / m["batch_id"] / "out"
        out.mkdir(parents=True)
        (out / "results.json").write_text(json.dumps({
            "batch_id": m["batch_id"], "jobs": {}, "groups": {}, "error": None, "finished": False, "elapsed": 120.0,
            "loading": {"engine": "Wan 2.2 14B", "jobs": [j["key"] for j in m["jobs"]]}}))
        self.runs[meta["id"]], self.outputs[meta["id"]] = Status.COMPLETE, out
        return meta["id"]


def test_a_worker_killed_while_loading_rests_the_stage_after_two_batches(proj, monkeypatch):
    """The machine killed the worker as it loaded its first engine (out of memory: the likely way a first 14B
    run fails), so no job has a result. Not the shots' fault, and two such batches in a row rest the stage:
    not a new batch every run, each charged against the week (Kaggle) or paying for a VM (Colab)."""
    monkeypatch.setattr(loop, "code_time", lambda: 0.0)
    led, ex = sync(proj)
    board(proj, led, ex)
    kaggle = _KilledWhileLoading(proj.media)
    acts = [sched.tick(proj, led, kaggle, 1, engine_set="stub") for _ in range(6)]
    made = led.db.execute("SELECT * FROM batches ORDER BY created_at").fetchall()
    assert len(made) == 2 and acts[-1]["action"] == sched.Action.RESTING, [a["action"] for a in acts]
    assert "made nothing in the last 2 kaggle batches" in acts[-1]["reason"]
    notes = {j["note"] for b in made for j in led.batch_jobs(b["id"])}
    assert notes == {"engine Wan 2.2 14B failed to load: the worker stopped while loading it (out of memory?)"}
    assert all(b["gpu_seconds"] == 420 for b in made)      # what it ran (120 s, and the setup), not its estimate
    hero = next(s for s in proj.chapter(1) if s.type == "Hero")
    assert led.failures(hero.id, "take") == 0


def test_kaggles_notebook_says_so_when_the_worker_saved_nothing(tmp_path):
    """The notebook (BOOTSTRAP) leaves results that say the worker never finished when it saved nothing: it
    never started (here, its inputs were not mounted), or the machine killed it at once."""
    from engine.providers.kaggle import provider as kp
    script = kp.BOOTSTRAP.format(batch_id="b2", engine_set="stub", packages="'x'")
    compile(script, "bootstrap.py", "exec")
    script = script.replace("/kaggle/working", str(tmp_path / "working")).replace("/kaggle/input",
                                                                                    str(tmp_path / "input"))
    (tmp_path / "input").mkdir()
    (tmp_path / "bootstrap.py").write_text(script.replace('"/tmp/in"', repr(str(tmp_path / "unzipped"))))
    r = subprocess.run([sys.executable, str(tmp_path / "bootstrap.py")], capture_output=True, text=True)
    assert r.returncode != 0 and "manifest.json not found" in r.stderr
    res = json.loads((tmp_path / "working" / "out" / "results.json").read_text())
    assert res["batch_id"] == "b2" and res["finished"] is False and res["jobs"] == {}
    assert batches.no_result(res, "any-job", True).startswith("the worker stopped before any job was done")


def test_ci_step_runs_from_the_command_line(tmp_path):
    proj = copy_project(tmp_path)
    r = subprocess.run([sys.executable, "-m", "engine", "--film", str(proj.root), "ci-step", "--kaggle", "local",
                        "--no-store", "--state", str(tmp_path / "state"), "--engine-set", "stub"],
                       capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0, r.stderr[-2000:]
    assert json.loads(r.stdout.strip().splitlines()[-1])["kind"]
