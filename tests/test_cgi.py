"""The 3D pipeline's decisions, without Blender: acting sheets, camera layout, anime timing, face
capture and retargeting, the shot plan, and the render runner (with a stand-in Blender).
One test runs real Blender when MOCHI_BPY_PYTHON names a Python with the bpy module."""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from engine.cgi import plan as planner
from engine.cgi.acting import capture as cap
from engine.cgi.acting import direction as dirn
from engine.cgi.acting import retarget, timing
from engine.cgi.render import runner as rnd
from engine.cgi.staging import figure, layout
from engine.project import Project, Shot

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _pillow_loads() -> bool:
    try:
        from PIL import Image  # noqa: F401
        return True
    except ImportError:
        return False


needs_pillow = pytest.mark.skipif(not _pillow_loads(),
                                 reason="Pillow is not installed for this Python (pip install pillow)")


def shot(text: str, chapter: int = 1, seconds: int = 4, kind: str = "Hero", sound: str = "") -> Shot:
    return Shot("9-99", chapter, text, seconds, kind, "Editor", 0, sound)


# ---------------------------------------------------------------- acting sheets
def test_draft_reads_framing_angle_and_feeling(proj):
    d = dirn.draft(proj, shot("CU Tsumugi laughing, flour on her nose", seconds=3))
    assert (d.camera.framing, d.camera.lens, d.camera.subject) == ("CU", 85.0, "tsumugi")
    assert d.camera.move == "push"                       # an emotional close-up breathes in
    assert d.beats and d.beats[0].emotion == "joy" and d.beats[0].intensity > 0.8

    behind = dirn.draft(proj, shot("From behind: both look up at the moon", seconds=7))
    assert behind.camera.angle == "behind"
    assert behind.characters == ["sayo", "tsumugi"] and behind.camera.subject == "sayo+tsumugi"
    assert any(b.emotion == "wonder" and b.gaze == "up" for b in behind.beats)

    hands = dirn.draft(proj, shot("CU Sayo's hands present each dish", seconds=6))
    assert hands.camera.framing == "INSERT" and hands.camera.subject == "sayo:hands"

    action = dirn.draft(proj, shot("ACTION. Moonquake: the cave shudders, lamps swing", chapter=4))
    assert action.timing == "mixed" and action.camera.move == "drift"

    still = dirn.draft(proj, shot("Wide: the full moon clears the sea", kind="Still"))
    assert still.camera.framing == "WIDE" and still.camera.move == "push" and still.beats == []


def test_draft_dialogue_mallet_and_blackout(proj):
    d = dirn.draft(
        proj, shot("Two-shot: Sayo hands her the bowl", sound="Sayo: It broke the year your mother was born.")
    )
    assert d.dialogue.startswith("Sayo:") and d.camera.angle == "three-quarter"
    m = dirn.draft(proj, shot("CU mallet falls into the stone mortar, lamplight", kind="Simple"))
    assert m.impacts and any(a["do"] == "strike" for a in m.actions) and m.characters == [] and m.beats == []
    assert dirn.draft(proj, shot("Black screen. Mallet thuds begin", kind="Still")).blackout


def test_hand_written_sheet_wins_field_by_field(proj):
    d = dirn.direction_for(proj, "1-11")
    assert d.performance == "capture" and len(d.beats) >= 4
    assert any(b.restraint >= 0.8 for b in d.beats)       # Sayo holds the memory in
    assert d.scene == "1A"
    over = dirn.merge(d, {"camera": {"framing": "CU"}})
    assert over.camera.lens == 85.0 and over.camera.angle == d.camera.angle


def test_every_shot_has_a_renderable_sheet(proj):
    bad = {s.id: dirn.problems(dirn.direction_for(proj, s.id)) for s in proj.shots}
    assert {k: v for k, v in bad.items() if v} == {}


def test_problems_are_reported_in_words(proj):
    d = dirn.direction_for(proj, "1-05")
    d.beats.append(dirn.Beat(t=99, emotion="smug", who="nobody"))
    msgs = " ".join(dirn.problems(d))
    assert "smug" in msgs and "outside the shot" in msgs and "nobody" in msgs


# ---------------------------------------------------------------- camera
def test_framing_fills_the_frame_whatever_the_lens():
    for lens in (24, 50, 85, 100):
        d = layout.distance_for(0.32, lens)
        assert math.isclose(2 * d * math.tan(layout.vfov(lens) / 2), 0.32, rel_tol=1e-9)
    assert layout.distance_for(0.32, 100) > layout.distance_for(0.32, 50)


def test_angles_place_the_camera_where_they_say():
    face = [0, 0, 1.3]
    front, _, _ = layout.place(face, 0, "CU", "eye", 85)
    assert front[1] < -0.5                                   # yaw 0 faces -Y: the camera is there
    back, _, _ = layout.place(face, 0, "CU", "behind", 85)
    assert back[1] > 0.5
    low, _, _ = layout.place([0, 0, 0.3], 0, "CU", "low", 85)
    assert layout.FLOOR_CLEARANCE <= low[2] < 0.3            # below the face, never under the floor
    turned, _, _ = layout.place(face, 90, "CU", "eye", 85)
    assert turned[0] > 0.5                                   # facing +X: the camera moves with her


def test_moves():
    loc, tgt = (0, -2, 1), (0, 0, 1)
    push = layout.keys(loc, tgt, "push", 0.1, 48, 0.32)
    assert math.dist(push[-1]["loc"], tgt) == pytest.approx(1.8, abs=1e-4)
    assert math.dist(push[0]["loc"], tgt) == pytest.approx(2.0, abs=1e-4)
    static = layout.keys(loc, tgt, "static", 0, 10, 0.32)
    assert len({tuple(k["loc"]) for k in static}) == 1
    drift = layout.keys(loc, tgt, "drift", 0.35, 96, 0.95, seed=3)
    spread = max(math.dist(k["loc"], loc) for k in drift)
    assert 0 < spread < 0.01                                 # a held camera, not a shake
    assert layout.keys(loc, tgt, "drift", 0.35, 96, 0.95, seed=3) == drift


# ---------------------------------------------------------------- anime timing
def test_key_poses_keep_the_extremes():
    tri = [abs(10 - i) for i in range(21)]
    keys = timing.key_poses(tri, 0.02)
    assert {0, 10, 20} <= set(keys) and len(keys) <= 5
    assert timing.key_poses([i * 0.5 for i in range(30)], 0.01) == [0, 29]


def test_twos_threes_and_hit_stop():
    vals = [[float(i)] for i in range(10)]
    twos = timing.step(vals, 2)
    assert [v[0] for v in twos] == [0, 0, 2, 2, 4, 4, 6, 6, 8, 9]
    stopped = timing.hit_stop(vals, 4, 3)
    assert [v[0] for v in stopped] == [0, 1, 2, 3, 4, 4, 4, 4, 5, 6] and len(stopped) == len(vals)
    slow_then_fast = [[i * 0.01] for i in range(10)] + [[0.1 + i * 0.3] for i in range(1, 6)]
    m = timing.mixed(slow_then_fast)
    assert m[2] == m[3] and m[-2] != m[-3]                   # slow part on twos, the swing on ones


def test_emotion_curves_follow_the_beats():
    beats = [dirn.Beat(t=0.0, emotion="tenderness", intensity=0.5, who="sayo"),
             dirn.Beat(t=1.0, emotion="sorrow", intensity=0.6, who="sayo", restraint=0.9),
             dirn.Beat(t=2.0, emotion="bittersweet", intensity=1.0, who="sayo"),
             dirn.Beat(t=0.5, emotion="joy", intensity=1.0, who="tsumugi")]
    c = timing.emotion_curves(beats, 72, 24, dirn.EMOTIONS, "sayo")
    assert c["tenderness"][20] == pytest.approx(0.5, abs=0.02)
    assert c["sorrow"][46] == pytest.approx(0.6, abs=0.02) and c["restraint"][46] == pytest.approx(0.9, abs=0.02)
    assert c["joy"][71] > 0.5 and c["sorrow"][71] > 0.7      # bittersweet is both at once
    assert max(c["joy"][:47]) == 0.0                          # Tsumugi's joy is not Sayo's


def test_blinks_land_on_thoughts_and_are_repeatable():
    b = timing.blinks(240, 24, seed=5, per_minute=10, thoughts=[3.0, 6.0])
    assert b == timing.blinks(240, 24, seed=5, per_minute=10, thoughts=[3.0, 6.0])
    assert all(0 <= x <= 1 for x in b)
    assert max(b[74:80]) == 1.0 and max(b[146:152]) == 1.0   # a blink just after each beat
    awed = {"wonder": [1.0] * 240, "tenderness": [0.0] * 240}
    slow = timing.blinks(240, 24, seed=5, thoughts=[3.0], curves=awed)
    assert sum(1 for x in slow[74:90] if x > 0.5) > sum(1 for x in b[74:90] if x > 0.5)   # a slow, awed blink


# ---------------------------------------------------------------- capture and faces
LLF_HEADER = ("Timecode,BlendShapeCount," + ",".join(n[0].upper() + n[1:] for n in cap.ARKIT)
              + ",HeadYaw,HeadPitch,HeadRoll\n")


def write_llf(path: Path, rows: int = 120, fps: int = 60) -> Path:
    lines = [LLF_HEADER]
    for i in range(rows):
        vals = [0.0] * len(cap.ARKIT)
        vals[cap.ARKIT.index("jawOpen")] = 0.5 + 0.4 * math.sin(i / 6)
        vals[cap.ARKIT.index("eyeBlinkLeft")] = 1.0 if 30 <= i < 36 else 0.0
        tc = f"10:00:{i // fps:02d}:{i % fps:02d}.000"
        lines.append(f"{tc},52," + ",".join(f"{v:.4f}" for v in vals) + ",0.1,-0.05,0.0\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


def test_live_link_face_csv(tmp_path):
    tr = cap.read_live_link_csv(write_llf(tmp_path / "take.csv"))
    assert tr.fps == pytest.approx(60, rel=0.01) and len(tr) == 120
    assert "jawOpen" in tr.names and "headYaw" in tr.names
    r = cap.resample(tr, 24)
    assert len(r) == 48 and r.fps == 24
    assert max(r.channel("eyeBlinkLeft")) > 0.5


def test_one_euro_steadies_a_still_face():
    rnd_ = random.Random(1)
    noisy = cap.Track(60, ["browInnerUp"], [[0.4 + rnd_.uniform(-0.05, 0.05)] for _ in range(300)])
    sm = cap.smooth(noisy)
    var = lambda xs: sum((x - sum(xs) / len(xs)) ** 2 for x in xs) / len(xs)  # noqa: E731
    assert var(sm.channel("browInnerUp")[50:]) < var(noisy.channel("browInnerUp")[50:]) / 4


def test_capture_maps_onto_the_characters_face():
    tr = cap.Track(24, ["jawOpen", "eyeBlinkLeft", "headYaw"], [[0.5, 1.0, -0.3]])
    m = retarget.map_capture(tr)
    assert m.channel("Fcl_MTH_A")[0] == pytest.approx(0.575)
    assert m.channel("Fcl_EYE_Close_L")[0] == 1.0 and m.channel("head.yaw")[0] == pytest.approx(-0.3)


def test_restraint_moves_feeling_from_the_mouth_to_the_eyes():
    open_ = {"sorrow": [0.8], "restraint": [0.0]}
    held = {"sorrow": [0.8], "restraint": [0.9]}
    a, b = retarget.emotion_face(open_), retarget.emotion_face(held)
    assert b.channel("Fcl_MTH_Sorrow")[0] < a.channel("Fcl_MTH_Sorrow")[0] * 0.5
    assert b.channel("anime.tear")[0] > a.channel("anime.tear")[0]
    assert b.channel("Fcl_EYE_Sorrow")[0] > a.channel("Fcl_EYE_Sorrow")[0]
    laugh = retarget.emotion_face({"joy": [1.0]})
    assert laugh.channel("Fcl_MTH_A")[0] > 0.4               # joy past 0.75 opens into a laugh


def test_a_held_back_grief_trembles_and_wet_eyes_shimmer_but_a_light_heart_does_not():
    n = 48
    held = {"sorrow": [0.6] * n, "restraint": [0.85] * n}
    still = {k: list(retarget.emotion_face(held).channel(k)) for k in retarget.emotion_face(held).names}
    moved = retarget.micro({k: list(v) for k, v in still.items()}, held, n, 24, 7)
    lips, brows = moved["Fcl_MTH_Sorrow"], moved["Fcl_BRW_Sorrow"]
    turns = sum((b - a) * (c - b) < 0 for a, b, c in zip(lips, lips[1:], lips[2:]))
    assert 8 <= turns <= 36 and 0.02 < max(lips) - min(lips) < 0.3            # lips tremble: several times a second
    assert max(brows) - min(brows) > 0.01 and min(brows) > max(still["Fcl_BRW_Sorrow"])   # brows drawn up, unsettled
    assert max(moved["anime.highlight"]) > min(moved["anime.highlight"]) + 0.05
    assert moved == retarget.micro({k: list(v) for k, v in still.items()}, held, n, 24, 7)      # the same every render
    glad = {"joy": [0.7] * n}
    face = {k: list(retarget.emotion_face(glad).channel(k)) for k in retarget.emotion_face(glad).names}
    assert retarget.micro({k: list(v) for k, v in face.items()}, glad, n, 24, 7) == face


def test_learned_mapping_recovers_a_face():
    src = ["jawOpen", "mouthSmileLeft", "browInnerUp"]
    rng = random.Random(2)
    ex = []
    for _ in range(12):
        x = {n: rng.random() for n in src}
        ex.append((x, {"MouthOpen": 0.9 * x["jawOpen"] + 0.05, "Sad": 0.7 * x["browInnerUp"]}))
    table = retarget.fit_mapping(src, ["MouthOpen", "Sad"], ex, ridge=1e-6)
    w = dict(table["MouthOpen"])
    assert w["jawOpen"] == pytest.approx(0.9, abs=0.01) and w["_bias"] == pytest.approx(0.05, abs=0.01)
    assert dict(table["Sad"])["browInnerUp"] == pytest.approx(0.7, abs=0.01)


def test_akari_acts_with_light():
    frames = 10
    happy = retarget.lantern_channels({"joy": [1.0] * frames}, frames, [0.0] * frames)
    sad = retarget.lantern_channels({"sorrow": [1.0] * frames}, frames, [0.0] * frames)
    assert happy.channel("akari.glow")[0] > sad.channel("akari.glow")[0] * 2


# ---------------------------------------------------------------- the plan
def _project_point(cam: dict, pt, aspect=16 / 9):
    k = cam["keys"][0]
    loc, tgt = k["loc"], k["target"]
    f = [tgt[i] - loc[i] for i in range(3)]
    n = math.sqrt(sum(x * x for x in f))
    f = [x / n for x in f]
    r = [f[1], -f[0], 0.0]
    rn = math.hypot(r[0], r[1])
    r = [x / rn for x in r]
    u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]]
    v = [pt[i] - loc[i] for i in range(3)]
    z = sum(a * b for a, b in zip(v, f))
    th = math.tan(cam["vfov"] / 2)
    return (sum(a * b for a, b in zip(v, r)) / z / (th * aspect), sum(a * b for a, b in zip(v, u)) / z / th, z)


def test_mallet_falls_on_ones_and_holds_the_hit(proj):
    pl = planner.build(proj, "1-02", preview=True)
    mallet = next(x for x in pl["props"] if x["kind"] == "mallet")
    z = [m["at"][2] for m in mallet["motion"]]
    hit = timing.seconds_to_frame(1.9, 24)
    assert min(z) == pytest.approx(0.5, abs=0.01)
    lowest = z.index(min(z))
    assert abs(lowest - hit) <= 1 and z[lowest:lowest + 4] == [z[lowest]] * 4     # the hit is held
    assert z[lowest - 3] > z[lowest - 2] > z[lowest - 1] > z[lowest]              # the fall is on ones
    assert set(pl["cheated_out"]) <= {"rice"}                                     # in the mortar, unseen from below
    [sayo] = pl["characters"]                                                     # and her hands are on its handle
    for side, along in (("R", 0.62), ("L", 0.88)):
        for f in (0, hit, len(mallet["motion"]) - 1):
            m = mallet["motion"][f]
            on = [m["at"][i] + m["axis"][i] * along for i in range(3)]
            wrist = figure.to_world(sayo["arms"][side][f][3:], sayo["at"], sayo["yaw"])
            assert math.dist(on, wrist) < 0.12, (side, f)


def test_two_shot_frames_both_faces(proj):
    pl = planner.build(proj, "1-11", preview=True)
    cam = pl["camera"]
    for c in pl["characters"]:
        x, y, z = _project_point(cam, planner.head_point(c))
        assert abs(x) < 0.95 and abs(y) < 0.95 and z > 0, c["name"]
        assert c["face"]["_source"] == "beats" and len(c["face"]["Fcl_EYE_Close"]) == pl["frames"]


def test_from_behind_means_behind(proj):
    pl = planner.build(proj, "1-14", preview=True)
    cam = pl["camera"]["keys"][0]["loc"]
    for c in pl["characters"]:
        f = layout.facing_vec(c["yaw"])
        to_cam = [cam[i] - c["at"][i] for i in range(2)]
        assert f[0] * to_cam[0] + f[1] * to_cam[1] < 0, c["name"]       # the camera sees their backs


def test_props_that_hide_a_face_are_cheated_out(proj):
    pl = planner.build(proj, "1-05", preview=True)
    assert "mortar" in pl["cheated_out"]
    kept = planner.build(proj, "1-03", preview=True)
    assert "mortar" not in kept["cheated_out"]                           # the hands are in it


def test_continuity_is_data(proj):
    ch1 = planner.build(proj, "1-10", preview=True)
    assert next(x for x in ch1["props"] if x["kind"] == "bowl")["seams"] == 1
    d = dirn.direction_for(proj, "3-15")
    assert "bowl" in d.props
    cfg = planner.settings(proj)
    assert planner.by_chapter(cfg["props_state"]["bowl"], 3)["seams"] == 2


def test_eyeline_to_someone_off_screen(proj):
    pl = planner.build(proj, "1-05", preview=True)
    yaw = pl["characters"][0]["face"]["head.yaw"]
    assert abs(yaw[-1]) > 0.02 or abs(pl["characters"][0]["face"]["head.pitch"][-1]) > 0.02  # she looks to Sayo


def test_a_captured_take_replaces_the_procedural_face(proj, tmp_path):
    work = Path(planner.work_dir(proj, planner.settings(proj), "1-05"))
    tr = cap.read_live_link_csv(write_llf(tmp_path / "t.csv", rows=200))
    cap.Track.save(tr, work / "face-tsumugi.json")
    pl = planner.build(proj, "1-05", preview=True)
    face = pl["characters"][0]["face"]
    assert face["_source"] == "capture"
    assert max(face["Fcl_MTH_A"]) > 0.5 and "anime.tear" in face
    assert len(face["Fcl_MTH_A"]) == pl["frames"]


def test_plans_for_the_whole_film_build(proj):
    for s in proj.shots:
        pl = planner.build(proj, s.id, preview=True)
        assert pl["frames"] == round(s.seconds * 24) and len(pl["camera"]["keys"]) == pl["frames"]


# ---------------------------------------------------------------- the runner
FAKE_BLENDER = textwrap.dedent('''
    import json, sys, struct, zlib, os
    a = sys.argv
    plan = json.load(open(a[a.index("--plan") + 1]))
    def png(path, w, h, flat):
        raw = b"".join(b"\\x00" + b"".join(bytes([(x * 7 + y * 3) % 256 if not flat else 40, 90, 160])
                                          for x in range(w)) for y in range(h))
        ck = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
        open(path, "wb").write(b"\\x89PNG\\r\\n\\x1a\\n" + ck(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                               + ck(b"IDAT", zlib.compress(raw)) + ck(b"IEND", b""))
    print("CGI " + json.dumps({"event": "build.done", "msg": "built", "props": len(plan["props"])}))
    os.makedirs(os.path.dirname(plan["output"]["blend"]), exist_ok=True)
    open(plan["output"]["blend"], "w").write("blend")
    if "--no-render" not in a:
        out = plan["output"]["frames"]; os.makedirs(out, exist_ok=True)
        first, last = plan["frame_range"]
        for f in range(first, last + 1):
            png(os.path.join(out, f"{f:04d}.png"), 64, 36, os.environ.get("FAKE_FLAT") == "1")
            print("CGI " + json.dumps({"event": "render.frame", "frame": f, "of": last, "seconds": 0.01}))
        if plan["output"].get("guides"):                                 # what the camera sees, as guides.seen
            print("CGI " + json.dumps({"event": "guide.seen", "msg": "", "seen": {"sea": 0.4, "tsumugi": 0.35,
                                                                                    "sky": 0.25}}))
        for g, folder in plan["output"].get("guides", {}).items():      # the AI finish's guide passes
            os.makedirs(folder, exist_ok=True)
            for f in range(first, last + 1):
                png(os.path.join(folder, f"{f:04d}.png"), 64, 36, False)
    print("CGI " + json.dumps({"event": "done", "msg": plan["shot"]}))
''')


@pytest.fixture()
def fake_blender(tmp_path, monkeypatch):
    exe = tmp_path / "fakepython"
    exe.write_text(f"#!/bin/sh\nexec {sys.executable} {tmp_path / 'fake_blender.py'} \"$@\"\n")
    exe.chmod(0o755)
    (tmp_path / "fake_blender.py").write_text(FAKE_BLENDER)
    monkeypatch.setenv("BLENDER", str(exe))
    monkeypatch.setattr(rnd, "BUILD", tmp_path / "unused-build.py")
    monkeypatch.setattr(rnd, "MAC_BLENDER", str(tmp_path / "no-such-blender"))
    return exe


def test_command_line_for_blender_and_for_bpy(tmp_path):
    plan = tmp_path / "plan.json"
    b = rnd.command("/Applications/Blender.app/Contents/MacOS/Blender", plan)
    assert b[1:5] == ["-b", "--python-exit-code", "1", "--python"] and b[-2:] == ["--plan", str(plan)]
    py = rnd.command("/opt/bpy/bin/python3", plan, no_render=True)
    assert py[0] == "/opt/bpy/bin/python3" and py[-1] == "--no-render"


@needs_ffmpeg
def test_render_checks_and_encodes(proj, fake_blender, monkeypatch):
    monkeypatch.setattr(rnd, "command", lambda exe, plan_file, no_render=False:
                        [str(exe), "--plan", str(plan_file)] + (["--no-render"] if no_render else []))
    r = rnd.render_shot(proj, "1-02", preview=True, frames=(1, 12))
    assert Path(r["clip"]).exists() and r["frames"] == 12 and Path(r["blend"]).exists()
    assert Path(r["clip"]).name == "1-02-preview-f1-12.mp4"        # a part never replaces the shot's clip
    whole = rnd.render_shot(proj, "1-08", preview=True)
    assert Path(whole["clip"]).name == "1-08-preview.mp4"
    built = rnd.render_shot(proj, "1-06", preview=True, no_render=True)
    assert "clip" not in built and Path(built["plan"]).exists()



@needs_ffmpeg
def test_render_with_guides_encodes_each_beside_the_shots_clip(proj, fake_blender, monkeypatch):
    from engine import steps
    monkeypatch.setattr(rnd, "command", lambda exe, plan_file, no_render=False:
                        [str(exe), "--plan", str(plan_file)] + (["--no-render"] if no_render else []))
    r = rnd.render_shot(proj, "1-05", size=(160, 90), guides=("depth", "lines"))
    assert set(r["guides"]) == {"depth", "lines", "people"}           # a guide brings the people's masks
    for g, f in r["guides"].items():
        assert Path(f).exists() and Path(f).name == f"1-05.{g}.mp4"
    assert steps.guide_clip(proj, "1-05", "depth") == Path(r["guides"]["depth"])   # where the finish looks
    assert steps.people_clip(proj, "1-05", Path(r["guides"]["depth"])) == Path(r["guides"]["people"])
    assert steps.people_clip(proj, "1-05", Path(r["guides"]["lines"])) == Path(r["guides"]["people"])
    assert planner.build(proj, "1-05", size=(160, 90))["guides"] == []    # no guide asked: no masks either
    assert Path(r["seen"]).name == "1-05.seen.json"                                 # what the camera saw
    assert steps.guide_seen(proj, "1-05") == {"sea": 0.4, "tsumugi": 0.35, "sky": 0.25}
    with pytest.raises(ValueError, match="no guide pass"):
        planner.build(proj, "1-05", guides=("normals",))
    look = planner.build(proj, "1-05", size=(160, 90), guides=("depth",), colour_scale=0.5)
    whole = planner.build(proj, "1-05", size=(160, 90), guides=("depth",))
    assert look["colour_scale"] == 0.5 and look["resolution"] == whole["resolution"] == [160, 90]
    assert look["samples"] < whole["samples"]                         # a look at the shot, not a take
    with pytest.raises(ValueError, match="colour_scale"):
        planner.build(proj, "1-05", colour_scale=2.0)

@needs_ffmpeg
@needs_pillow
def test_a_blank_render_is_refused(proj, fake_blender, monkeypatch):
    monkeypatch.setattr(rnd, "command", lambda exe, plan_file, no_render=False:
                        [str(exe), "--plan", str(plan_file)] + (["--no-render"] if no_render else []))
    monkeypatch.setenv("FAKE_FLAT", "1")
    with pytest.raises(RuntimeError, match="blank"):
        rnd.render_shot(proj, "1-05", preview=True, frames=(1, 4))


@needs_ffmpeg
def test_board_tiles_the_shots(proj, fake_blender, monkeypatch):
    monkeypatch.setattr(rnd, "command", lambda exe, plan_file, no_render=False: [str(exe), "--plan", str(plan_file)])
    for s in ("1-02", "1-03", "1-04"):
        rnd.render_shot(proj, s, preview=True, frames=(1, 2))
    out = rnd.board(proj, ["1-02", "1-03", "1-04"], 1, cols=2, width=64)
    assert out.exists() and out.stat().st_size > 100


BPY = os.environ.get("MOCHI_BPY_PYTHON")


@pytest.mark.skipif(not BPY, reason="set MOCHI_BPY_PYTHON to a Python with the bpy module to run real Blender")
@needs_ffmpeg
def test_real_blender_builds_and_renders_a_frame(proj, monkeypatch):
    cfg = json.loads((proj.root / "config.json").read_text())
    cfg["cgi"] = {"blender": BPY, "engine": "BLENDER_WORKBENCH", "preview_resolution": [96, 54]}
    (proj.root / "config.json").write_text(json.dumps(cfg))
    p = Project(proj.root)
    r = rnd.render_shot(p, "1-11", preview=True, frames=(70, 70))
    assert Path(r["blend"]).exists() and Path(r["clip"]).exists()
    subprocess.run([BPY, "-c", "import bpy"], check=True)


@pytest.mark.skipif(not BPY, reason="set MOCHI_BPY_PYTHON to a Python with the bpy module to run real Blender")
def test_a_sleeve_ends_at_its_cuff_and_a_hand_follows_the_bare_forearm(tmp_path):
    """Every sleeve ran to the wrist and ended in a small stub: seen from behind it was a rolling pin (1-11, frames
    66-78). look.sleeve ends it at the cuff, the bare forearm follows, and the hand is a palm, fingers and a thumb."""
    render_dir = Path(rnd.__file__).parent
    sk = figure.skeleton(1.2, 7, "standing", arms="front")
    script = tmp_path / "sleeves.py"
    script.write_text(textwrap.dedent(f'''
        import json, sys
        sys.path.insert(0, {str(render_dir)!r})
        import bpy
        from blender import anime, props
        fig = {json.dumps(sk)}
        out = {{}}
        for sleeve in (None, 0.78, 0.58):
            for ob in list(bpy.data.objects):
                bpy.data.objects.remove(ob)
            look = {{"age": 7, **({{"sleeve": sleeve}} if sleeve else {{}})}}
            anime.figure(props.Kit({{}}), {{"name": "t", "look": look, "figure": fig, "face": {{}},
                                           "colour": [0.25, 0.3, 0.5], "hair": [0.1, 0.08, 0.09]}}, 1)
            dg = bpy.context.evaluated_depsgraph_get()
            dims = lambda n: [x for x in bpy.data.objects[n].evaluated_get(dg).dimensions]
            out[str(sleeve)] = {{"bare": sorted(o.name for o in bpy.data.objects if ".bare" in o.name),
                                "hand": dims("t.handL"), "jacket": dims("t.jacket")}}
        print("RESULT" + json.dumps(out))
    '''))
    run = subprocess.run([BPY, str(script)], capture_output=True, text=True, check=True)
    got = json.loads(next(ln for ln in run.stdout.splitlines() if ln.startswith("RESULT"))[len("RESULT"):])
    long, three, rolled = got["None"], got["0.78"], got["0.58"]
    assert long["bare"] == [] and three["bare"] == rolled["bare"] == ["t.bareL", "t.bareR"]   # no sleeve: as before
    assert long["jacket"][1] > three["jacket"][1] > rolled["jacket"][1]        # the shorter the sleeve, the less jacket
    assert max(long["hand"]) >= 0.45 * sk["H"]                     # a hand near half a head long ...
    assert min(long["hand"]) <= 0.35 * sk["H"]                     # ... and the thinnest across its palm


@pytest.mark.skipif(not BPY, reason="set MOCHI_BPY_PYTHON to a Python with the bpy module to run real Blender")
def test_a_kimono_is_crossed_left_over_right_and_an_open_jacket_has_no_sash(tmp_path):
    """Her left side over her right, as the living wear it; the other way round is how the dead are dressed."""
    render_dir = Path(rnd.__file__).parent
    sk = figure.skeleton(1.2, 7, "standing", arms="front")
    script = tmp_path / "front.py"
    script.write_text(textwrap.dedent(f'''
        import json, sys
        sys.path.insert(0, {str(render_dir)!r})
        import bpy
        from blender import anime, props
        out = {{}}
        for front in ("crossed", "open", None):
            for ob in list(bpy.data.objects):
                bpy.data.objects.remove(ob)
            anime.figure(props.Kit({{}}), {{"name": "t", "look": {{"age": 7, "front": front}},
                                           "figure": {json.dumps(sk)}, "face": {{}},
                                           "colour": [0.25, 0.3, 0.5], "hair": [0.1, 0.08, 0.09]}}, 1)
            out[str(front)] = {{o.name[2:]: [list(v.co) for v in o.data.vertices] for o in bpy.data.objects
                               if o.type == "MESH"
                               and o.name[2:].split(".")[0] in ("band", "inner", "sash", "collar")}}
        print("RESULT" + json.dumps(out))
    '''))
    run = subprocess.run([BPY, str(script)], capture_output=True, text=True, check=True)
    got = json.loads(next(ln for ln in run.stdout.splitlines() if ln.startswith("RESULT"))[len("RESULT"):])
    assert sorted(got["None"]) == ["collar", "sash"]                            # as it was, without a front
    assert "sash" not in got["open"] and {"inner", "band.L", "band.R"} <= set(got["open"])
    left, right = got["crossed"]["band.L"], got["crossed"]["band.R"]           # +x is her left, -y her front
    low = min(left, key=lambda v: v[2])
    assert max(left, key=lambda v: v[2])[0] > 0 > low[0]          # from her left shoulder across to her right
    assert low[2] < min(v[2] for v in right) - 0.05                             # the right's end is under it


@pytest.mark.skipif(not BPY, reason="set MOCHI_BPY_PYTHON to a Python with the bpy module to run real Blender")
def test_hair_swings_from_the_head_and_its_roots_stay(tmp_path):
    """A head that turns leaves the ends of its hair behind for a moment (staging/swing.py), not their roots."""
    render_dir = Path(rnd.__file__).parent
    sk = figure.skeleton(1.2, 7, "standing", arms="front")
    yaw = [0.0] * 8 + [0.1 * k for k in range(8)] + [0.8] * 32
    script = tmp_path / "swing.py"
    script.write_text(textwrap.dedent(f'''
        import json, sys
        sys.path.insert(0, {str(render_dir)!r})
        import bpy
        from blender import anime, props
        anime.figure(props.Kit({{}}), {{"name": "t", "look": {{"age": 7, "hair_style": "bob", "front": "open"}},
                                       "figure": {json.dumps(sk)}, "face": {{"head.yaw": {yaw}}},
                                       "colour": [0.25, 0.3, 0.5], "hair": [0.1, 0.08, 0.09]}}, {len(yaw)})
        ob = bpy.data.objects["t.back5"]
        rest = [v.co.copy() for v in ob.data.vertices]
        top, tip = max(rest, key=lambda v: v.z), min(rest, key=lambda v: v.z)
        out = []
        for f in range(1, {len(yaw)} + 1):
            bpy.context.scene.frame_set(f)
            me = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
            out.append([(me.vertices[rest.index(p)].co - p).length for p in (top, tip)])
        print("RESULT" + json.dumps({{"far": out, "jacket": bool(bpy.data.objects["t.jacket"].data.shape_keys)}}))
    '''))
    run = subprocess.run([BPY, str(script)], capture_output=True, text=True, check=True)
    got = json.loads(next(ln for ln in run.stdout.splitlines() if ln.startswith("RESULT"))[len("RESULT"):])
    roots, ends = zip(*got["far"])
    assert max(roots) < 1e-6 and max(ends) > 0.02 * sk["H"] and got["jacket"]
    assert max(ends[40:]) < 0.5 * max(ends)                                    # and it settles


@pytest.mark.skipif(not BPY, reason="set MOCHI_BPY_PYTHON to a Python with the bpy module to run real Blender")
def test_guides_render_sharp_on_black_and_put_the_scene_back(tmp_path):
    blender_dir = Path(rnd.__file__).parent / "blender"
    script = tmp_path / "guides.py"
    script.write_text(textwrap.dedent(f'''
        import json, math, sys
        sys.path.insert(0, {str(blender_dir)!r})
        import bpy
        import guides
        sc = bpy.context.scene
        cam = bpy.data.cameras.new("shot")
        ob = bpy.data.objects.new("shot", cam)
        sc.collection.objects.link(ob)
        sc.camera = ob
        cam.dof.use_dof = True
        lamp = bpy.data.objects.new("key", bpy.data.lights.new("key", "SUN"))
        sc.collection.objects.link(lamp)
        sky = sc.world
        seen = []

        def frames(out, first, last, say, name):
            bg = [n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND"]
            seen.append({{"guide": name, "dof": cam.dof.use_dof, "lamp": lamp.hide_render,
                          "view": sc.view_settings.view_transform,
                          "sky": [n.inputs["Strength"].default_value for n in bg],
                          "percent": sc.render.resolution_percentage, "samples": sc.eevee.taa_render_samples}})
            if name == "people":                                       # each mesh's colour, its ink shell's state
                seen[-1]["paint"] = {{o.name: [next(n for n in m.node_tree.nodes if n.type == "EMISSION")
                                              .inputs["Color"].default_value[0] for m in o.data.materials]
                                      for o in sc.objects if o.type == "MESH"}}
                seen[-1]["inked"] = [m.show_render for o in sc.objects for m in o.modifiers if m.name == "ink"]
        guides._render_frames = frames
        said = []
        for o in [o for o in sc.objects if o.type == "MESH"]:          # the start-up scene's cube
            bpy.data.objects.remove(o)
        bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0, 0, -6))
        bpy.context.active_object.name = "box.part"
        box = bpy.context.active_object
        box.data.materials.append(bpy.data.materials.new("wood"))
        ink = box.modifiers.new("ink", "SOLIDIFY")
        for who, at, turn in (("pat", -1.0, -90.0), ("kim", 1.0, 90.0)):   # a head's front is its -Y
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.4, location=(at, 0, -4.5))
            head = bpy.context.active_object
            head.name, head.rotation_euler = f"{{who}}.head", (math.radians(turn), 0, 0)
            head["figure"] = who                                       # as build marks every part of a figure
        ob.location = (0, 0, 0)
        plan = {{"guides": ["depth", "lines", "people"], "frame_range": [1, 1],
                 "output": {{"guides": {{"depth": {str(tmp_path / "d")!r}, "lines": {str(tmp_path / "l")!r},
                                        "people": {str(tmp_path / "p")!r}}}}}}}
        sc.render.resolution_percentage, sc.eevee.taa_render_samples = 50, 16     # a look at half size
        guides.render_guides(plan, lambda event, msg="", **k: said.append((event, k)))
        print(json.dumps({{"seen": seen, "said": said, "dof": cam.dof.use_dof, "lamp": lamp.hide_render,
                           "after": [sc.render.resolution_percentage, sc.eevee.taa_render_samples],
                           "world_back": sc.world == sky, "view": sc.view_settings.view_transform,
                           "paint_after": {{o.name: [m.name for m in o.data.materials]
                                            for o in sc.objects if o.type == "MESH"}}, "ink": ink.show_render}}))
    '''))
    out = subprocess.run([BPY, str(script)], capture_output=True, text=True, check=True).stdout
    r = json.loads(out.strip().splitlines()[-1])
    depth, lines, people = r["seen"]
    assert people["guide"] == "people" and people["view"] == "Standard" and people["sky"] == [0.0]
    assert people["paint"] == {"box.part": [0.0], "pat.head": [1.0], "kim.head": [1.0]}   # the people white
    assert people["inked"] == [False]                                   # no outline thickens a shape
    assert r["paint_after"] == {"box.part": ["wood"], "pat.head": [], "kim.head": []} and r["ink"] is True
    assert dict(r["said"])["guide.start"] == {"guide": "people", "figures": 2}
    assert depth == {"guide": "depth", "dof": False, "lamp": True, "view": "Raw", "sky": [0.0],   # disparity as is
                     "percent": 100, "samples": 6}                     # the whole size, a few samples
    assert lines == {"guide": "lines", "dof": False, "lamp": True, "view": "Standard", "sky": [0.0],
                     "percent": 100, "samples": 6}
    assert r["after"] == [50, 16]                                      # the shot's own settings back
    assert r["dof"] is True and r["lamp"] is False and r["world_back"] and r["view"] != "Raw"
    looked = dict(r["said"])["guide.seen"]["seen"]                  # the box fills the middle, the sky the rest
    shares = {k: v for k, v in looked.items() if k not in ("facing", "camera")}
    shares = {k: v for k, v in shares.items() if k not in ("heads", "where")}
    assert set(shares) == {"box", "sky", "pat", "kim"} and 0 < looked["box"] < 1
    assert abs(sum(shares.values()) - 1) < 0.01
    assert looked["facing"] == {"pat": "front", "kim": "back"}       # which way each head is turned
    lens = looked["camera"]                                          # for the compositing pass's focus and air
    assert {k: lens[k] for k in ("lens_mm", "fstop", "sensor_mm", "dof")} == {"lens_mm": 50.0, "fstop": 2.8,
                                                                               "sensor_mm": 36.0, "dof": True}
    assert lens["focus_m"] == [[1, 10.0]]                            # no focus object: its focus distance
    near, far = lens["near_far_m"]
    assert 3.5 < near < 4.5 < 5 < far                                # the heads at about 4 m, the box at 5


@needs_ffmpeg
def test_the_cut_uses_cg_renders_when_switched_on(proj):
    from engine import assemble as asm
    from engine import steps
    clip_dir = proj.root / "media" / "cgi" / "1-02"
    clip_dir.mkdir(parents=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=24",
                    "-t", "4", "-pix_fmt", "yuv420p", str(clip_dir / "1-02-preview.mp4")], check=True)
    led = steps.open_ledger(proj)
    assert asm.assemble(proj, led, 1)["from"]["cgi"] == 0          # off by default
    cfg = json.loads((proj.root / "config.json").read_text())
    cfg["cgi"] = {"use_in_cut": True}
    (proj.root / "config.json").write_text(json.dumps(cfg))
    p = Project(proj.root)
    r = asm.assemble(p, steps.open_ledger(p), 1)
    assert r["from"]["cgi"] == 1 and r["shots"] == len(p.chapter(1))


def test_close_up_follows_a_face_that_looks_up(proj):
    pl = planner.build(proj, "1-16", preview=True)
    c = pl["characters"][0]
    assert sum(c["face"]["head.pitch"]) > 0                         # she looks up at the moon
    assert pl["camera"]["keys"][0]["target"][2] > planner.head_point(c)[2]


def test_the_film_opens_on_black(proj):
    assert planner.build(proj, "1-01", preview=True)["blackout"] is True


def test_a_render_may_take_its_own_character_timing_for_one_test(proj, monkeypatch):
    from engine import __main__ as cli
    from engine.cgi import cli as cgi_cli
    from engine.cgi.config import settings
    seen = []

    def render_shot(p, sid, **kw):
        seen.append((sid, settings(p)["character_step"]))
        return {"shot": sid}
    monkeypatch.setattr(cgi_cli.rnd, "render_shot", render_shot)
    on_disk = proj.config_file.read_text()
    assert cli.main(["--film", str(proj.root), "cgi", "render", "1-05", "--size", "160x90", "--guides", "depth",
                     "--character-step", "1"]) == 0
    assert cli.main(["--film", str(proj.root), "cgi", "render", "1-05", "--size", "160x90"]) == 0
    assert seen == [("1-05", 1), ("1-05", settings(proj)["character_step"])]           # the film's own after
    assert proj.config_file.read_text() == on_disk                                     # never written
