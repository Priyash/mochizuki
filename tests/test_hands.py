"""Hands that do what the words say (engine/cgi/staging/hands.py), planned without Blender, and a reel's bookkeeping."""
from __future__ import annotations

import json
import math
import shutil

import pytest
from test_ai_finish import _guide
from test_mac import FakeRelease
from test_pipeline import copy_project

from engine import steps
from engine.cgi import config as cgi_config
from engine.cgi import layout_check as lc
from engine.cgi import plan as planner
from engine.cgi.staging import hands

SIDES = ("L", "R")


def _world(c, arm):
    from engine.cgi.staging import figure
    return figure.to_world(arm[3:], c["at"], c["yaw"])


def _tip(c, side: str, f: int) -> list[float]:
    """The index fingertip in the set's space, from the plan alone, as Blender places it."""
    from engine.cgi.staging import figure
    turn = c["hands"][side]["turn"][f]
    k = hands.unit(c["figure"])
    local = [x * k for x in hands.fingertip(c["hands"][side]["pose"], side)]
    return figure.to_world(hands.place(local, c["arms"][side][f][3:], turn[:3], turn[3:]), c["at"], c["yaw"])


def test_a_hand_is_right_or_left_and_its_directions_are_square():
    for along, palm in (([0, -1, 0.2], [-1, 0, 0.4]), ([0, 0, 1], [0, 0, 1])):
        a, p = hands.square(along, palm)
        assert hands.dot(a, p) == pytest.approx(0, abs=1e-9)
        assert hands.dot(a, a) == pytest.approx(1) and hands.dot(p, p) == pytest.approx(1)
    # fingers forward (-Y), palms facing each other: both thumbs are up
    for side, palm in (("L", [-1, 0, 0]), ("R", [1, 0, 0])):
        thumb = hands.place(hands.thumb("relaxed", side)[-1], [0, 0, 0], [0, -1, 0], palm)
        assert thumb[2] > 0.1, side
    point = hands.finger("point", "index", "R")
    curled = hands.finger("point", "middle", "R")
    assert point[-1][2] > curled[-1][2] + 0.15                                # one finger out, the others folded


def test_the_finger_goes_up_the_seam_and_the_seam_faces_the_camera(tmp_path):
    proj = copy_project(tmp_path, scenes=True)
    pl = planner.build(proj, "1-12", size=(320, 180))
    [girl] = pl["characters"]
    bowl = next(x for x in pl["props"] if x["kind"] == "bowl")
    cam = pl["camera"]["keys"][0]["loc"]
    foot, out = hands.seam_point(bowl["at"], bowl["rot"][2], 0.0)
    way = [cam[i] - bowl["at"][i] for i in range(2)]
    assert (out[0] * way[0] + out[1] * way[1]) / math.hypot(*way) > 0.99
    heights = []
    for f in (12, 45, 75):                                                     # it touches the seam all the way
        t = f / pl["fps"]
        act = next(a for a in planner.dirn.direction_for(proj, "1-12").actions if a["do"] == "trace")
        on, _ = hands.seam_point(bowl["motion"][f]["at"], bowl["rot"][2], hands.trace_share(act, t))
        tip = _tip(girl, "R", f)
        assert math.dist(tip, on) < 0.012, f
        heights.append(tip[2])
    assert heights == sorted(heights) and heights[-1] - heights[0] > 0.03
    assert girl["hands"]["R"]["pose"] == "point" and girl["hands"]["L"]["pose"] == "cup"


def test_her_hands_go_into_the_mortar_between_strikes_and_are_out_when_the_mallet_falls(tmp_path):
    proj = copy_project(tmp_path, scenes=True)
    pl = planner.build(proj, "1-04", size=(320, 180))
    girl = next(c for c in pl["characters"] if c["name"] == "tsumugi")
    mallet = next(x for x in pl["props"] if x["kind"] == "mallet")
    rice = next(x for x in pl["props"] if x["kind"] == "rice")

    def reach(f):                                                             # how far a hand is from the rice's middle
        return min(math.dist(_world(girl, girl["arms"][s][f])[:2], rice["at"][:2]) for s in SIDES)
    for hit in (1.6, 3.4, 5.2):
        assert reach(round(hit * 24)) > 0.27, hit
        assert mallet["motion"][round(hit * 24)]["at"][2] < 0.55
    assert reach(round(2.4 * 24)) < 0.24                                      # folding it: in, over the rice
    assert {girl["hands"][s]["pose"] for s in SIDES} == {"cup"}


def test_mochi_is_rolled_between_two_palms(tmp_path):
    proj = copy_project(tmp_path, scenes=True)
    pl = planner.build(proj, "1-09", size=(320, 180))
    [sayo] = pl["characters"]
    ball = next(x for x in pl["props"] if x["kind"] == "mochi")
    for f in (0, 30, 80):
        at = ball["motion"][f]["at"]
        low, high = (_world(sayo, sayo["arms"][s][f]) for s in SIDES)
        assert low[2] < at[2] < high[2] and max(math.dist(low, at), math.dist(high, at)) < 0.16
    assert sayo["hands"]["L"]["turn"][0][5] > 0.8 and sayo["hands"]["R"]["turn"][0][5] < -0.8    # palm up, palm down


def test_the_layout_check_finds_hands_the_words_put_to_work_and_the_3d_leaves_idle(tmp_path):
    proj = copy_project(tmp_path, scenes=True)
    acting = proj.style_bible / "acting.json"
    data = json.loads(acting.read_text(encoding="utf-8"))
    assert not [f for f in lc.check(proj, shots=["1-03", "1-04", "1-09", "1-12"]) if f.stops]
    data["shots"]["1-16"]["camera"]["framing"] = "ECU"                        # a face with no features in its depth
    data["shots"]["1-09"].pop("actions")                                      # her arms at her sides again
    data["shots"]["1-04"]["actions"] = [{"prop": "mallet", "do": "strike", "at": 1.6}]     # no one swings it
    acting.write_text(json.dumps(data), encoding="utf-8")
    found = {(f.shot, f.kind, f.subject) for f in lc.check(proj, shots=["1-04", "1-09"]) if f.stops}
    assert [f.kind for f in lc.check(proj, shots=["1-16"]) if f.stops] == ["close"]
    assert {("1-09", "work", "mochi"), ("1-04", "work", "mallet"), ("1-04", "work", "rice")} <= found
    folder = cgi_config.work_dir(proj, cgi_config.settings(proj), "1-12")
    folder.mkdir(parents=True, exist_ok=True)
    seen = folder / "1-12.seen.json"
    seen.write_text(json.dumps({"tsumugi": 0.4, "bowl": 0.08}))                # her hands framed, and out of frame
    assert [f.kind for f in lc.check(proj, shots=["1-12"]) if f.stops] == ["framed"]
    seen.write_text(json.dumps({"tsumugi": 0.4, "bowl": 0.08, "hands": {"tsumugi": 0.06}}))
    assert not [f for f in lc.check(proj, shots=["1-12"]) if f.stops]


def test_each_clip_of_a_long_finish_is_told_only_the_acting_it_plays(tmp_path):
    proj = copy_project(tmp_path, scenes=True)
    cfg = steps.finish_config(proj, "ai_finish_720")
    s = proj.shot("1-11")
    folder = cgi_config.work_dir(proj, cgi_config.settings(proj), "1-11")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "1-11.seen.json").write_text(json.dumps({"sky": 0.4, "sayo": 0.1, "tsumugi": 0.05, "bowl": 0.004,
                                                       "facing": {"sayo": "front", "tsumugi": "back"}}))
    assert [round(a, 2) for a, _ in steps.finish_windows(s, cfg)] == [0.0, 3.17]
    first, second = steps.clip_prompts(proj, s, cfg, [])
    assert "sorrow held in" in first and "sorrow" not in second and "tender and warm, a small smile" in second
    assert first.split("Acting:")[0] == second.split("Acting:")[0]             # the rest of the prompt is the shot's
    assert steps.clip_prompts(proj, proj.shot("1-05"), cfg, []) == []          # one clip: the shot's own prompt


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_an_insert_with_nobody_in_it_is_finished_without_a_still_but_a_face_never_is(tmp_path):
    proj = copy_project(tmp_path, scenes=True)
    clip = _guide(proj, "1-15")
    assert steps.finish_refs(proj, proj.shot("1-15"), steps.finish_config(proj)) == []
    assert steps.finish_spec(proj, proj.shot("1-15"), 0, clip)["refs"] == []   # the moon: painted from the words
    for f in proj.references():
        if f.stem.startswith("tsumugi"):
            f.unlink()
    assert steps.finish_spec(proj, proj.shot("1-05"), 0, _guide(proj, "1-05")) is None


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_a_reel_paints_several_shots_in_one_session_and_reports_each_as_its_own_test(tmp_path):
    pytest.importorskip("PIL")
    from engine.providers.kaggle import finish_test as ft
    from engine.providers.release import Release
    proj = copy_project(tmp_path)
    for shot in ("1-05", "1-16"):
        _guide(proj, shot)
    fr = FakeRelease(tmp_path / "gh")
    rel = Release("o/r", gh=fr.gh, tag=ft.RELEASE)
    with pytest.raises(ValueError, match="once"):
        ft.build(proj, "1-05,1-05", ["ai_finish_720"], ["depth"], tmp_path / "w0", rel)
    t = ft.build(proj, "1-05,1-16", ["ai_finish_720"], ["depth"], tmp_path / "work", rel)
    a, b = ft.parts(t["jobs"])
    assert t["test_id"].startswith("ft-reel-") and a.startswith("ft-1-05-") and b.startswith("ft-1-16-")
    ft._put_up(rel, t)
    assert {f"{t['test_id']}-inputs.tar.gz", f"{a}-inputs.tar.gz", f"{b}-inputs.tar.gz"} <= set(rel.assets())
    out = t["folder"] / "out"
    out.mkdir()
    shutil.copyfile(t["data"] / t["jobs"][0]["control"], out / "a.mp4")
    results = {"units_used": 3.0, "gpu": "A100", "jobs": {
        t["jobs"][0]["key"]: {"ok": True, "file": "a.mp4", "gpu_seconds": 200, "frames": 72},
        t["jobs"][1]["key"]: {"ok": False, "error": "out of memory", "gpu_seconds": 100}}}
    s = ft._report(proj, t, rel, results, [], 1.0, "colab")
    assert s["parts"] == [a, b] and s["jobs"]["1-05 ai_finish_720/depth"]["ok"]
    have = set(rel.assets())
    assert f"{a}-ai_finish_720-depth.mp4" in have and f"{b}-ai_finish_720-depth.mp4" not in have
    mine = json.loads((t["folder"] / a / f"{a}-summary.json").read_text())
    assert mine["shot"] == "1-05" and mine["units_used"] == 2.0 and mine["reel"] == t["test_id"]
    again = ft.load(proj, rel, t["test_id"], tmp_path / "later")               # a race's next job finds it whole
    assert list(ft.parts(again["jobs"])) == [a, b] and again["shot"] == "1-05,1-16"


def test_a_key_frame_is_chosen_from_tries_kept_for_its_staging_and_goes_with_the_finish(tmp_path):
    pil = pytest.importorskip("PIL.Image")
    from engine import steps
    from engine.providers.kaggle import finish_test as ft
    from engine.providers.release import Release
    proj = copy_project(tmp_path)
    _guide(proj, "1-05")
    rel = Release("o/r", gh=FakeRelease(tmp_path / "gh").gh, tag=ft.RELEASE)
    t = ft.build(proj, "1-05", ["ai_finish_720"], ["depth"], tmp_path / "w", rel, keys=4)
    job = t["jobs"][0]
    assert job["keys"] == 4 and job["key"].endswith("-ai_finish_720-keys") and "first" not in job
    picture = tmp_path / "try-3.png"
    pil.new("RGB", (1280, 720), (10, 20, 30)).save(picture)
    assert steps.key_frame(proj, "1-05") is None
    steps.set_key(proj, "1-05", picture)
    assert steps.key_frame(proj, "1-05") == proj.style_bible / "keys" / "1-05.png"
    job = ft.build(proj, "1-05", ["ai_finish_720"], ["depth"], tmp_path / "w2", rel)["jobs"][0]
    assert job["first"].endswith("1-05.png") and "keys" not in job
    acting = proj.style_bible / "acting.json"
    data = json.loads(acting.read_text(encoding="utf-8"))
    data["shots"]["1-05"]["camera"]["lens"] = 60
    acting.write_text(json.dumps(data), encoding="utf-8")
    assert steps.key_frame(proj, "1-05") is None                                # staged anew: another picture
    steps.set_key(proj, "1-05", None)
    assert not (proj.style_bible / "keys" / "1-05.png").exists()


def test_a_reels_shots_are_judged_by_the_pace_of_the_ones_before_not_by_a_t4s_estimate(tmp_path, monkeypatch):
    from test_ai_finish import _worker
    w = _worker()
    clock = {"t": 1000.0}
    monkeypatch.setattr(w.time, "time", lambda: clock["t"])

    class Fast:
        def run(self, job, inputs, out):
            clock["t"] += 100 * job["seconds"]                                 # an A100: a ninth of the estimate
            out.write_bytes(b"x")
            return {}
    monkeypatch.setattr(w, "build_engine", lambda *a: Fast())
    jobs = [{"key": f"j{i}", "kind": "finish", "engine": "ai_finish_720", "media": "video", "seconds": sec,
             "est_seconds": 900 * sec} for i, sec in enumerate((6, 6, 6, 7, 3))]
    (tmp_path / "manifest.json").write_text(json.dumps({"batch_id": "b", "deadline_seconds": 2300, "slow_factor": 100,
                                                        "engines": {}, "jobs": jobs}))
    r = w.run(tmp_path / "manifest.json", tmp_path, tmp_path / "out", "gpu", "b")
    assert [k for k, v in r["jobs"].items() if v["ok"]] == ["j0", "j1", "j2", "j4"]   # the 7 s one would not fit


def test_an_arm_eases_to_a_bowl_held_out_to_it_and_never_snaps(tmp_path):
    proj = copy_project(tmp_path, scenes=True)
    pl = planner.build(proj, "1-11", size=(320, 180))
    for c in pl["characters"]:
        for side in SIDES:
            arm = c["arms"][side]
            step = max(math.dist(a[3:], b[3:]) for a, b in zip(arm, arm[1:]))
            assert step < 0.09, (c["name"], side, step)                       # metres a frame: a mallet's fall, no more


def test_a_second_kaggle_session_has_a_notebook_of_its_own(tmp_path, monkeypatch):
    from engine.providers.kaggle import finish_test as ft
    proj = copy_project(tmp_path)
    monkeypatch.delenv("FINISH_NOTEBOOK", raising=False)
    first = ft.notebook_ref(proj)
    monkeypatch.setenv("FINISH_NOTEBOOK", "b")
    assert ft.notebook_ref(proj) == f"{first}-b"
    monkeypatch.setenv("FINISH_NOTEBOOK", "b/../x")
    with pytest.raises(ValueError, match="letters"):
        ft.notebook_ref(proj)


def test_sayo_walks_in_with_the_lantern_hanging_from_her_hand(tmp_path):
    proj = copy_project(tmp_path, scenes=True)
    pl = planner.build(proj, "1-19", size=(320, 180))
    [sayo] = pl["characters"]
    lantern = next(x for x in pl["props"] if x["kind"] == "lantern")
    walk = sayo["walk"]
    assert math.dist(walk[0][:2], walk[-1][:2]) > 2 and sayo["look"]["robe"]              # formal dress, on her way in
    from engine.cgi.staging import figure
    for f in (0, 60, len(walk) - 1):                                          # the hand on the cord, the lamp under it
        hand = figure.to_world(sayo["arms"]["R"][f][3:], walk[f], sayo["yaw"])
        at = lantern["motion"][f]["at"]
        assert math.dist(hand[:2], at[:2]) < 0.09 and 0.5 < hand[2] - at[2] < 0.7 and at[2] > 0.18, f
    assert sayo["hands"]["R"]["pose"] == "grip" and sayo["hands"]["L"]["pose"] == "relaxed"


def test_an_open_hand_goes_from_dish_to_dish(tmp_path):
    proj = copy_project(tmp_path, scenes=True)
    pl = planner.build(proj, "1-22", size=(320, 180))
    [sayo] = pl["characters"]
    tray = next(x for x in pl["props"] if x["kind"] == "tray")
    assert tray["dishes"] == len(hands.DISHES) and sayo["posture"] == "kneeling"
    k = hands.unit(sayo["figure"])
    for i, (u, v) in enumerate(hands.DISHES):
        f = round((0.4 + 5.4 * (i + 0.3) / len(hands.DISHES)) * pl["fps"])
        turn = sayo["hands"]["R"]["turn"][f]
        from engine.cgi.staging import figure
        palm = figure.to_world(hands.place([0, 0.035 * k, 0.62 * hands.PALM * k], sayo["arms"]["R"][f][3:], turn[:3],
                                           turn[3:]), sayo["at"], sayo["yaw"])
        dish = [tray["at"][0] + u, tray["at"][1] + v]
        assert math.dist(palm[:2], dish) < 0.12 and 0.05 < palm[2] - tray["at"][2] < 0.2, (i, palm, dish)
        assert turn[5] > 0.85                                                  # palm up
