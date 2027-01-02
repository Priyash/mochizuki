"""The AI finish: a shot's guided 3D render, repainted on a GPU provider (stand-in engines here)."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from test_pipeline import copy_project

from engine import assemble as asm
from engine import scheduler as sched
from engine import stages, steps
from engine.cgi import config as cgi_config
from engine.providers.base import WORKER
from engine.providers.kaggle import LocalKaggle

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
SHOT = "1-05"          # the laugh: a Hero close-up of 3 s


def _guide(proj, shot: str = SHOT, source: str = "testsrc=size=160x90:rate=24", control: str = "depth"):
    """A stand-in for `cgi render --guides`: the shot's guide clip where the render puts it."""
    f = cgi_config.work_dir(proj, cgi_config.settings(proj), shot) / f"{shot}.{control}.mp4"
    f.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", source, "-t", "3",
                    "-pix_fmt", "yuv420p", str(f)], check=True)
    return f


def _finished(proj, led):
    local = LocalKaggle(proj.media)
    built = sched.build(proj, led, "ai_finish", 1, SHOT, provider=local, engine_set="stub")
    sched.submit(proj, led, local, built["batch"])
    return built, sched.collect(proj, led, local, built["batch"])


@needs_ffmpeg
def test_only_shots_with_a_guided_render_get_a_finish(tmp_path):
    proj = copy_project(tmp_path)
    led = steps.open_ledger(proj)
    assert steps.finish_state(proj, led, proj.shot(SHOT)) == "no_render"
    _guide(proj)
    assert steps.finish_state(proj, led, proj.shot(SHOT)) == "needed"
    others = [s for s in steps.finish_shots(proj, 1) if s.id != SHOT]
    assert others and all(s.type == "Hero" for s in others)                    # engines.ai_finish.shots: "Hero"
    assert all(steps.finish_state(proj, led, s) == "no_render" for s in others)
    assert [s.id for s in steps.finish_shots(proj, 1, only=SHOT)] == [SHOT]


@needs_ffmpeg
def test_a_finish_goes_to_a_provider_and_comes_back(tmp_path):
    proj = copy_project(tmp_path)
    led = steps.open_ledger(proj)
    _guide(proj)
    built, res = _finished(proj, led)
    job = json.loads((sched.batch_dir(proj, built["batch"]) / "dataset" / "manifest.json").read_text())["jobs"][0]
    assert job["engine"] == "ai_finish" and job["kind"] == "finish" and job["media"] == "video"
    assert job["control"].endswith(f"{SHOT}.depth.mp4") and job["refs"]       # shipped beside the inputs
    assert "people" not in job                                                 # a render from before the pass
    assert res["made"] == 1 and res["failed"] == 0, res
    out = proj.root / led.jobs(SHOT, "finish")[0]["path"]
    assert out.exists() and out.parent.parent.name == "finished"
    assert steps.finish_state(proj, led, proj.shot(SHOT)) == "done"


@needs_ffmpeg
def test_a_finish_ships_the_people_pass_rendered_with_its_guide(tmp_path):
    proj = copy_project(tmp_path)
    led = steps.open_ledger(proj)
    clip = _guide(proj)
    people = _guide(proj, control="people", source="color=c=black:size=160x90:rate=24")
    assert steps.people_clip(proj, SHOT, clip) == people
    spec = steps.finish_spec(proj, proj.shot(SHOT), 0, clip)
    assert spec["people"] == proj.rel(people)
    render = clip.with_name(f"{SHOT}.mp4")          # and its colours, when it starts from them
    render.write_bytes(clip.read_bytes())
    assert "colours" not in spec
    proj.config["engines"]["ai_finish"]["colour_start"] = 0.95
    built, res = _finished(proj, led)
    data = sched.batch_dir(proj, built["batch"]) / "dataset"
    job = json.loads((data / "manifest.json").read_text())["jobs"][0]
    assert job["people"].endswith(f"{SHOT}.people.mp4") and (data / job["people"]).exists()
    assert job["colours"].endswith(f"{SHOT}.mp4") and (data / job["colours"]).exists()
    assert res["made"] == 1, res
    old = time.time() - 7200                                                   # another, older render's mask
    os.utime(people, (old, old))
    assert steps.people_clip(proj, SHOT, clip) is None and "people" not in steps.finish_spec(proj, proj.shot(SHOT),
                                                                                              1, clip)


@needs_ffmpeg
def test_a_new_render_is_finished_again_and_the_same_render_never_is(tmp_path):
    proj = copy_project(tmp_path)
    led = steps.open_ledger(proj)
    _guide(proj)
    _finished(proj, led)
    again = sched.build(proj, led, "ai_finish", 1, SHOT, provider=LocalKaggle(proj.media), engine_set="stub")
    assert again["batch"] is None                                              # nothing changed: no new job
    _guide(proj, source="color=c=red:size=160x90:rate=24")                     # the shot was rendered again
    assert steps.finish_state(proj, led, proj.shot(SHOT)) == "needed"
    _finished(proj, led)
    keys = [j["key"] for j in led.jobs(SHOT, "finish")]
    assert len(keys) == 2 and keys[0] != keys[1]


@needs_ffmpeg
def test_the_finish_stays_out_of_the_producers_loop_until_switched_on(tmp_path):
    proj = copy_project(tmp_path)
    led = steps.open_ledger(proj)
    _guide(proj)
    stage = stages.BY_NAME["ai_finish"]
    assert not stage.wants(proj, led, 1) and "auto off" in stage.progress(proj, led, 1)
    proj.config["engines"]["ai_finish"]["auto"] = True
    assert stage.wants(proj, led, 1)



@needs_ffmpeg
def test_no_finish_without_approved_reference_stills(tmp_path):
    proj = copy_project(tmp_path)
    for f in proj.refs_dir.glob("*.png"):
        f.unlink()                                                             # gate 1 not passed yet
    led = steps.open_ledger(proj)
    _guide(proj)
    out = steps.finish(proj, led, steps.BatchExecutor("b", 3600), 1, SHOT)
    assert out["made"] == 0 and out["no_reference_stills"] == [SHOT]

def _no_finish(cfg):
    for name in [n for n in cfg["engines"] if n.startswith("ai_finish")]:
        cfg["engines"].pop(name)


def test_a_film_without_the_finish_is_told_so(tmp_path):
    proj = copy_project(tmp_path, cfg_edit=_no_finish)
    led = steps.open_ledger(proj)
    with pytest.raises(ValueError, match="not set up"):
        steps.finish(proj, led, steps.BatchExecutor("b", 3600), 1)
    assert stages.BY_NAME["ai_finish"].progress(proj, led, 1) == "not set up"


@needs_ffmpeg
def test_the_cut_takes_a_finish_only_when_switched_on_and_never_a_failed_one(tmp_path):
    proj = copy_project(tmp_path)
    led = steps.open_ledger(proj)
    _guide(proj)
    _finished(proj, led)
    assert asm.finished_clip(proj, led, SHOT) is None                           # use_in_cut is off
    proj.config["engines"]["ai_finish"]["use_in_cut"] = True
    assert asm.finished_clip(proj, led, SHOT).endswith(".mp4")
    led.verdict(led.jobs(SHOT, "finish")[0]["key"], "fail", "human", "off model")
    assert asm.finished_clip(proj, led, SHOT) is None


def _worker():
    spec = importlib.util.spec_from_file_location("worker_for_finish", WORKER)
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    return w


@needs_ffmpeg
def test_the_worker_reads_a_guide_clip_at_the_finishs_size_and_frame_rate(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image
    w = _worker()
    clip = tmp_path / "g.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=24",
                    "-t", "1", "-pix_fmt", "yuv420p", str(clip)], check=True)
    frames = w.guide_frames(clip, 25, 64, 48, 16)                               # 1 s at 16 fps, asked for 25
    assert len(frames) == 25 and all(f.size == (64, 48) for f in frames)
    assert frames[-1] is frames[-2]                                             # a short clip holds its last frame
    tall = tmp_path / "tall.png"
    Image.new("RGB", (20, 80), (10, 20, 30)).save(tall)
    ref = w.letterbox(tall, 64, 48)
    assert ref.size == (64, 48) and ref.getpixel((0, 0)) == (255, 255, 255)    # whole, on white, never cropped
    assert w.generator_for("ai_finish", [{"kind": "finish"}]) == "ai_finish"


@needs_ffmpeg
def test_the_finish_paints_the_stills_look_not_the_toon_render(tmp_path):
    proj = copy_project(tmp_path)
    led = steps.open_ledger(proj)
    _guide(proj)
    ex = steps.BatchExecutor("b", 3600)
    assert steps.finish(proj, led, ex, 1, SHOT)["made"] == 1
    prompt = ex.specs[0]["prompt"]
    style_txt = proj.style_file.read_text(encoding="utf-8").strip()
    assert "cel-shaded" in style_txt and "cel-shaded" not in prompt            # style.txt is the 3D render's look
    assert prompt.startswith(proj.engine("ai_finish")["style"])
    assert proj.engine("ai_finish")["who"]["tsumugi_ch1"] in prompt            # who the still shows
    assert proj.shot(SHOT).shot in prompt
    assert proj.prompt(proj.shot(SHOT)).startswith(style_txt)                  # keyframes keep style.txt


@needs_ffmpeg
def test_the_finish_never_takes_the_style_scene_and_cuts_a_sheet_to_one_view(tmp_path):
    image = pytest.importorskip("PIL.Image")
    proj = copy_project(tmp_path)
    s = proj.shot(SHOT)
    assert [r.stem for r in proj.refs_for(s)] == ["style", "tsumugi_ch1"]            # keyframes: style first
    cfg = steps.finish_config(proj)
    refs = steps.finish_refs(proj, s, cfg)
    assert len(refs) == 2 and all(r.name.startswith("tsumugi_ch1.") for r in refs)   # no style scene: her
    # sheet's front view, then the close-up her moment asks for (laughing, flour on her nose)
    assert refs[0].parent == proj.media / "finished" / "refs"                         # never in the refs release
    sheet = image.open(proj.ref_path("tsumugi_ch1")).size
    assert image.open(refs[0]).size == (round(sheet[0] * 0.32), sheet[1])            # the front view only
    clip = _guide(proj)
    key = steps.finish_spec(proj, s, 0, clip)["key"]
    proj.config["engines"]["ai_finish"]["crops"]["tsumugi_ch1"] = [0.0, 0.0, 0.3, 1.0]
    moved = steps.finish_refs(proj, s, steps.finish_config(proj))
    assert moved[0] != refs[0] and steps.finish_spec(proj, s, 0, clip)["key"] != key  # a new box is a new job
    del proj.config["engines"]["ai_finish"]["crops"]["tsumugi_ch1"]
    assert steps.finish_refs(proj, s, steps.finish_config(proj)) == [proj.ref_path("tsumugi_ch1")]   # no box: whole


@needs_ffmpeg
def test_a_sheet_cut_to_several_views_gives_each_as_a_still_in_order(tmp_path):
    image = pytest.importorskip("PIL.Image")
    proj = copy_project(tmp_path)
    s = proj.shot(SHOT)
    clip = _guide(proj)
    one = steps.finish_spec(proj, s, 0, clip)
    face, whole = [0.07, 0.01, 0.22, 0.41], [0.0, 0.0, 0.32, 1.0]
    proj.config["engines"]["ai_finish"]["crops"]["tsumugi_ch1"] = [face, whole]
    refs = steps.finish_refs(proj, s, steps.finish_config(proj))
    sheet = image.open(proj.ref_path("tsumugi_ch1")).size
    assert [image.open(r).size for r in refs] == [(round(sheet[0] * 0.22), round(sheet[1] * 0.41)),
                                                  (round(sheet[0] * 0.32), sheet[1])]   # her face first
    assert refs[1] == steps.finish_refs(proj, s, {**steps.finish_config(proj),
                                                  "crops": {"tsumugi_ch1": whole}})[0]
    two = steps.finish_spec(proj, s, 0, clip)
    assert len(two["refs"]) == 2 and two["key"] != one["key"]
    who = proj.config["engines"]["ai_finish"]["who"]["tsumugi_ch1"]
    assert two["prompt"].count(who) == 1                                  # one person, named once
    proj.config["engines"]["ai_finish"]["max_refs"] = 1
    assert len(steps.finish_refs(proj, s, steps.finish_config(proj))) == 1


@needs_ffmpeg
def test_a_finish_is_painted_from_everyone_in_its_render(tmp_path):
    pytest.importorskip("PIL")
    proj = copy_project(tmp_path)
    hands = proj.shot("1-03")                                 # "CU small hands dart in and turn the rice"
    assert [r.stem for r in proj.refs_for(hands, limit=9)] == ["style"]       # the words name no one
    assert steps.finish_cast(proj, hands) == ["tsumugi"]                       # her hands, in her sleeves
    cfg = steps.finish_config(proj)
    assert [r.name.split(".")[0] for r in steps.finish_refs(proj, hands, cfg)] == ["tsumugi_ch1"]   # no face: hands
    girl = steps.hands_words(cfg["who"]["tsumugi_ch1"])        # her sleeves, not her face or hair
    assert girl.startswith("Tsumugi, a seven-year-old girl: an indigo sashiko-stitched cotton jacket with wide")
    assert steps.hands_words(cfg["who"]["sayo"]).startswith("Sayo, a grandmother in her seventies: a plain faded")
    s = proj.shot("1-11")                                     # "Two-shot: Sayo hands her the bowl"
    assert steps.finish_cast(proj, s) == ["sayo", "tsumugi"]
    assert [r.name.split(".")[0] for r in steps.finish_refs(proj, s, cfg)] == ["sayo", "tsumugi_ch1"]
    who = cfg["who"]
    prompt = steps.finish_prompt(proj, s, cfg, steps.finish_refs(proj, s, cfg))
    assert who["sayo"] in prompt and who["tsumugi_ch1"] in prompt
    face, whole = [0.07, 0.01, 0.22, 0.41], [0.0, 0.0, 0.32, 1.0]
    cfg["crops"] = {**cfg["crops"], "tsumugi_ch1": [face, whole], "sayo": [whole, face]}
    two = steps.finish_refs(proj, s, cfg)                      # each one's first view before anyone's second
    assert [r.name.split(".")[0] for r in two] == ["sayo", "tsumugi_ch1"]
    assert two == [steps.crop_ref(proj, proj.ref_path("sayo"), whole),
                   steps.crop_ref(proj, proj.ref_path("tsumugi_ch1"), face)]
    assert len(steps.finish_refs(proj, s, {**cfg, "max_refs": 4})) == 4


@needs_ffmpeg
def test_a_sheet_gives_the_close_up_its_moment_asks_for(tmp_path):
    pytest.importorskip("PIL")
    proj = copy_project(tmp_path)
    cfg = steps.finish_config(proj)
    views = cfg["crops"]["tsumugi_ch1"]
    box = {v["name"]: v["box"] for v in views}
    flour = box["laughing, flour on her nose"]
    assert steps.sheet_views(views, "cu tsumugi laughing, flour on her nose") == [box["front"], flour, box["face"]]
    assert steps.sheet_views(views, "ms sayo swings, tsumugi (7) turns") == [box["front"]]
    assert steps.sheet_views([0, 0, 0.5, 1], "anything") == [[0, 0, 0.5, 1]]      # one box, as before
    assert steps.sheet_views(None, "anything") == [None]                          # the whole sheet
    assert steps.sheet_views([{"box": [0, 0, 1, 1], "match": ["rain"]}], "sun") == [None]
    sheet = proj.ref_path("tsumugi_ch1")
    laugh = steps.finish_refs(proj, proj.shot("1-05"), cfg)       # "CU Tsumugi laughing, flour on her nose"
    assert laugh == [steps.crop_ref(proj, sheet, box["front"]), steps.crop_ref(proj, sheet, flour)]
    seam = steps.finish_refs(proj, proj.shot("1-12"), cfg)        # "CU Tsumugi traces the gold seam": her hands and
    assert seam == [steps.crop_ref(proj, sheet, box["front"]),    # the bowl they hold, and no close-up of her face
                    steps.crop_ref(proj, proj.ref_path("bowl_ch1"), cfg["crops"]["bowl_ch1"])]
    two = steps.finish_refs(proj, proj.shot("1-04"), cfg)         # a two-shot: both whole figures
    assert [r.name.split(".")[0] for r in two] == ["sayo", "tsumugi_ch1"]


@needs_ffmpeg
def test_a_sheet_shows_each_character_the_way_the_camera_sees_her(tmp_path):
    """As an animator turns to the model sheet's view that matches the drawing: her profile when the camera sees
    her side, her front when it sees her face, and no still at all from behind (given her face for a back, the
    model put the girl's face on the grandmother and painted the girl as a pot of rice, 1-11, 7 Dec)."""
    pytest.importorskip("PIL")
    proj = copy_project(tmp_path)
    cfg = steps.finish_config(proj)
    views = cfg["crops"]["tsumugi_ch1"]
    box = {v["name"]: v["box"] for v in views}
    assert steps.sheet_views(views, "ms sayo swings, tsumugi (7) turns") == [box["front"]]     # no one knows: front
    assert steps.sheet_views(views, "ms sayo swings, tsumugi (7) turns", "front") == [box["front"]]
    assert steps.sheet_views(views, "ms sayo swings, tsumugi (7) turns", "side") == [box["side"]]
    assert steps.sheet_views(views, "cu tsumugi laughing, flour on her nose", "side") == [
        box["side"], box["laughing, flour on her nose"], box["face"]]
    assert steps.sheet_views(views, "anything", "back") == []
    front_only = [{"box": [0, 0, 0.3, 1], "facing": ["front"]}]
    assert steps.sheet_views(front_only, "anything", "side") == [[0, 0, 0.3, 1]]   # no profile: the front it has
    s = proj.shot("1-11")                                     # "Two-shot: Sayo hands her the bowl"
    folder = cgi_config.work_dir(proj, cgi_config.settings(proj), "1-11")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "1-11.seen.json").write_text(json.dumps({"sky": 0.3, "sayo": 0.1, "tsumugi": 0.05,
                                                       "facing": {"sayo": "front", "tsumugi": "back"}}))
    refs = steps.finish_refs(proj, s, cfg)
    assert refs == [steps.crop_ref(proj, proj.ref_path("sayo"), cfg["crops"]["sayo"][0]["box"]),   # her front,
                    steps.crop_ref(proj, proj.ref_path("bowl_ch1"), cfg["crops"]["bowl_ch1"])]     # the bowl alone
    prompt = steps.finish_prompt(proj, s, cfg, refs)
    assert steps.from_behind(cfg["who"]["tsumugi_ch1"]) in prompt and "Tsumugi is seen from behind" in prompt
    assert cfg["who"]["bowl_ch1"] in prompt and "gold kintsugi" in prompt     # the sheet's note: its one gold seam
    (folder / "1-11.seen.json").write_text(json.dumps({"sky": 0.3, "sayo": 0.1, "tsumugi": 0.05,
                                                       "facing": {"sayo": "side", "tsumugi": "side"}}))
    side = {n: next(v["box"] for v in cfg["crops"][n] if v["name"] == "side") for n in ("sayo", "tsumugi_ch1")}
    assert steps.finish_refs(proj, s, cfg) == [steps.crop_ref(proj, proj.ref_path("sayo"), side["sayo"]),
                                               steps.crop_ref(proj, proj.ref_path("tsumugi_ch1"), side["tsumugi_ch1"])]


def test_the_finish_prompt_names_only_what_the_camera_sees(tmp_path):
    proj = copy_project(tmp_path, scenes=True)
    cfg = steps.finish_config(proj, "ai_finish_720")
    s = proj.shot("1-05")
    refs = [proj.ref_path("tsumugi_ch1")]
    assert "farmhouse" in steps.finish_prompt(proj, s, cfg, refs)          # an old render: the scene's words
    folder = cgi_config.work_dir(proj, cgi_config.settings(proj), "1-05")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "1-05.seen.json").write_text(json.dumps({"sea": 0.35, "tsumugi": 0.33, "sky": 0.31, "mallet": 0.002}))
    prompt = steps.finish_prompt(proj, s, cfg, refs)
    lines = prompt.splitlines()
    assert lines[0] == cfg["style_anime3d"] and lines[1] == "On the Noto coast of Japan."   # the look, where we are,
    assert lines[2] == steps.without_moon(cfg["light"]["1A"])                          # the scene's light
    assert lines[3] == s.shot and lines[4] == cfg["who"]["tsumugi_ch1"]           # who she is, before anything else
    assert lines[5] == "Acting: Tsumugi: a bright, open smile."                   # what her face does,
    assert lines[6] == "In the frame: the sea, the sky." and len(lines) == 7
    for word in ("farmhouse", "lantern", "terraces", "mortar", "mallet"):  # none of it is in this close-up
        assert word not in prompt
    wide = proj.shot("1-11")
    folder = cgi_config.work_dir(proj, cgi_config.settings(proj), "1-11")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "1-11.seen.json").write_text(json.dumps({"sky": 0.33, "sea": 0.33, "floor": 0.08, "sayo": 0.08,
                                                       "mortar": 0.04, "eaves": 0.04, "lantern": 0.005}))
    frame = steps.finish_prompt(proj, wide, cfg, [proj.ref_path("sayo")]).splitlines()[-1]
    assert frame == ("In the frame: the sky, the sea, the wooden porch boards, a plain rough grey granite mortar, "
                     "bare undecorated stone, the eaves and corner posts of the open porch, "
                     "a paper lantern.")                                      # the set's own floor: wood
    (folder / "1-11.seen.json").write_text(json.dumps({"sky": 0.3, "sea": 0.2, "terraces": 0.1, "ridges": 0.01,
                                                       "village": 0.02, "pines": 0.03, "sayo": 0.08}))
    land = steps.finish_prompt(proj, wide, cfg, [proj.ref_path("sayo")]).splitlines()[-1]
    assert land == ("In the frame: the sky, the sea, small terraced rice paddies of the Noto coast stepping down "
                    "the hillside to the sea, harvested to stubble, earth banks along their curving edges, the far "
                    "mountain range across the bay, layer behind layer, old Noto farmhouses down the slope, glazed "
                    "black tile roofs, a few windows lit warm, Japanese black pines, dark green clouds of "
                    "spiky needles on crooked dark trunks.")   # the place, as built
    (folder / "1-11.seen.json").write_text(json.dumps({"sky": 0.4, "sayo": 0.1, "tsumugi": 0.05,
                                                       "facing": {"sayo": "side", "tsumugi": "back"}}))
    both = steps.finish_prompt(proj, wide, cfg, [proj.ref_path("sayo"), proj.ref_path("tsumugi_ch1")])
    assert both.splitlines()[-1] == "In the frame: the sky."
    turned = next(x for x in both.splitlines() if x.startswith("Sayo is seen"))
    assert turned == ("Sayo is seen in profile. Tsumugi is seen from behind: the back of the head and the hair, "
                      "no face.")
    assert "deeply lined kind face" in both and "a short black bob, an indigo" in both      # her back says no face
    assert "rosy cheeks" not in both and "fringe" not in both


def test_a_full_frame_never_pushes_the_people_out_of_the_prompt(tmp_path):
    """The text model reads 512 tokens: 1-04 with everything in view was longer, and lost who Sayo is."""
    proj = copy_project(tmp_path, scenes=True)
    cfg = steps.finish_config(proj, "ai_finish_720")
    s = proj.shot("1-04")
    folder = cgi_config.work_dir(proj, cgi_config.settings(proj), "1-04")
    folder.mkdir(parents=True, exist_ok=True)
    seen = {"sky": 0.3, "sea": 0.1, "eaves": 0.09, "floor": 0.08, "ridges": 0.05, "sayo": 0.05, "mortar": 0.04,
            "tsumugi": 0.03, "racks": 0.03, "pampas": 0.03, "mallet": 0.02, "pines": 0.02, "islet": 0.02,
            "terraces": 0.01, "moon": 0.01, "lantern": 0.01, "rice": 0.01,
            "facing": {"sayo": "side", "tsumugi": "side"},
            "where": {"moon": [[0.9, 0.1], [0.9, 0.1]]}, "heads": {"mallet": 0.6}}
    (folder / "1-04.seen.json").write_text(json.dumps(seen), encoding="utf-8")
    refs = [proj.ref_path("sayo"), proj.ref_path("tsumugi_ch1")]
    for prompt in [steps.finish_prompt(proj, s, cfg, refs), *steps.clip_prompts(proj, s, cfg, refs)]:
        assert steps.units(prompt) <= steps.PROMPT_UNITS
        assert cfg["who"]["sayo"] in prompt and cfg["who"]["tsumugi_ch1"] in prompt
        assert prompt.index(cfg["who"]["tsumugi_ch1"]) < prompt.index("In the frame")
        for kept in ("lantern", "full moon high at the right", "mallet", "rice"):       # what the shot is about stays
            assert kept in prompt.splitlines()[-1]


def test_a_shot_with_nobody_in_it_is_told_the_look_of_a_place(tmp_path):
    proj = copy_project(tmp_path, scenes=True)
    cfg = steps.finish_config(proj, "ai_finish_720")
    for sid, seen, look in (("1-13", {"sky": 0.5, "sea": 0.2, "moon": 0.01}, "style_nobody"),
                            ("1-05", {"sky": 0.3, "tsumugi": 0.4, "facing": {"tsumugi": "front"}}, "style")):
        s = proj.shot(sid)
        folder = cgi_config.work_dir(proj, cgi_config.settings(proj), sid)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{sid}.seen.json").write_text(json.dumps(seen), encoding="utf-8")
        assert cfg["look"] == "anime3d"                        # the owner's choice, 2 Jan
        assert steps.finish_prompt(proj, s, cfg, []).startswith(cfg[look.replace("style", "style_anime3d")]), sid
        assert steps.finish_prompt(proj, s, {**cfg, "look": None}, []).startswith(cfg[look]), sid
        drawn = {**cfg, "look": "drawn"}                       # style.txt's look, for the finish: one for every shot
        assert steps.finish_prompt(proj, s, drawn, []).startswith(cfg["style_drawn"]), sid


def test_the_moon_is_not_named_where_the_camera_does_not_see_it(tmp_path):
    """Her eyes are on a moon in front of her: named for its light alone, one was painted in the sky behind her."""
    proj = copy_project(tmp_path, scenes=True)
    cfg = steps.finish_config(proj, "ai_finish_720")
    s = proj.shot("1-16")
    folder = cgi_config.work_dir(proj, cgi_config.settings(proj), s.id)
    folder.mkdir(parents=True, exist_ok=True)
    seen = {"sky": 0.5, "tsumugi": 0.3, "facing": {"tsumugi": "front"}}
    (folder / "1-16.seen.json").write_text(json.dumps(seen), encoding="utf-8")
    said = steps.finish_prompt(proj, s, cfg, []).lower()
    assert "moon" not in said and "cool silver light and" in said and "light reflected" in said
    (folder / "1-16.seen.json").write_text(json.dumps({**seen, "moon": 0.02}), encoding="utf-8")
    assert "moonlight" in steps.finish_prompt(proj, s, cfg, [])


def test_a_face_close_up_is_painted_from_her_head_not_her_whole_figure():
    assert steps.head_of([0.0, 0.0, 0.32, 1.0]) == [0.0, 0.0, 0.32, 0.45]       # a standing figure's view
    assert steps.head_of([0.8, 0.05, 0.17, 0.28]) == [0.8, 0.05, 0.17, 0.28]    # an expression panel, as it is


def test_a_resting_mallet_is_said_as_its_handle_and_the_moon_with_its_place(tmp_path):
    """1-13 told of "a mallet with a thick head" where only its handle stood, the finish drew one on the moon."""
    proj = copy_project(tmp_path)
    cfg = steps.finish_config(proj, "ai_finish_720")
    seen = {"sky": 0.5, "mallet": 0.02, "moon": 0.01, "heads": {"mallet": 0.1},
            "where": {"moon": [[0.5, 0.85], [0.5, 0.67]], "mallet": [[0.1, 0.5], [0.1, 0.5]]}}
    said = steps.in_frame(proj, proj.shot("1-13"), cfg, seen, set())
    assert said == ("In the frame: the sky, the long plain wooden handle of a mallet resting head down in the "
                    "mortar, the full moon rising, low in the middle of the picture.")
    seen["heads"] = {"mallet": 0.5}                         # half its head shows: a block of stone, if it is not said
    assert "head half sunk in the white rice" in steps.in_frame(proj, proj.shot("1-13"), cfg, seen, set())
    seen["heads"] = {"mallet": 0.9}
    assert "barrel-shaped" in steps.in_frame(proj, proj.shot("1-13"), cfg, seen, set())      # its head shows
    seen["heads"] = {"mallet": 0.3}
    assert "barrel-shaped" in steps.in_frame(proj, proj.shot("1-04"), cfg, seen, set())      # she swings it
    assert steps.place_words([[0.96, 0.15], [0.96, 0.15]]) == "high at the right of the picture"


def test_a_finish_test_tweaks_its_engines_in_memory_only(tmp_path):
    from engine.providers.kaggle import finish_test as ft
    proj = copy_project(tmp_path)
    on_disk = proj.config_file.read_text()
    engines = proj.config["engines"]
    who, sayo = engines["ai_finish"]["who"]["tsumugi_ch1"], engines["ai_finish"]["who"]["sayo"]
    done = ft.tweak(proj, ["ai_finish_720"], ["conditioning_scale=0.7", "who.tsumugi_ch1+=Bare-headed.",
                                              "crops.tsumugi_ch1=[[0.07, 0.01, 0.22, 0.41], [0, 0, 0.32, 1]]"])
    assert done == {"conditioning_scale": 0.7, "who.tsumugi_ch1+": "Bare-headed.",
                    "crops.tsumugi_ch1": [[0.07, 0.01, 0.22, 0.41], [0, 0, 0.32, 1]]}
    big, base = steps.finish_config(proj, "ai_finish_720"), steps.finish_config(proj)
    assert big["conditioning_scale"] == 0.7 and base["conditioning_scale"] == 1.0     # the base stays as it was
    assert big["who"]["tsumugi_ch1"] == f"{who} Bare-headed." and big["who"]["sayo"] == sayo   # a new sentence
    assert base["who"]["tsumugi_ch1"] == who and len(big["crops"]["tsumugi_ch1"]) == 2
    assert big["crops"]["sayo"] == base["crops"]["sayo"]
    assert proj.config_file.read_text() == on_disk                           # never written

    (tmp_path / "again").mkdir()
    proj = copy_project(tmp_path / "again")
    ft.tweak(proj, ["ai_finish", "ai_finish_720"], ["who.tsumugi_ch1+=Bare-headed."])
    for e in ("ai_finish", "ai_finish_720"):                                            # added once to each
        assert steps.finish_config(proj, e)["who"]["tsumugi_ch1"] == f"{who} Bare-headed."
    ft.tweak(proj, ["ai_finish"], ["negative_prompt+=hat"])                             # CFG 5: it is read
    assert steps.finish_config(proj)["negative_prompt"] == f"{proj.config['engines']['negative_prompt']}, hat"
    for bad, why in (("negative_prompt+=hat", "without CFG"), ("conditoning_scale=0.7", "no setting"),
                     ("crops.tsumugi_ch1=[0.9, 0, 0.32, 1]", "a crop is"), ("style.x=1", "does not map"),
                     ("steps+=2", "not text"), ("who.=x", "give KEY"), ("conditioning_scale", "give KEY")):
        with pytest.raises(ValueError, match=why):
            ft.tweak(proj, ["ai_finish_720"], [bad])
    # the sheets' and the set's own strengths: null in the config (as the guide), so a test can set them
    assert ft.tweak(proj, ["ai_finish_720"], ["ref_conditioning_scale=1.0", "set_conditioning_scale=0.9"]) == {
        "ref_conditioning_scale": 1.0, "set_conditioning_scale": 0.9}
    big = steps.finish_config(proj, "ai_finish_720")
    assert big["ref_conditioning_scale"] == 1.0 and big["set_conditioning_scale"] == 0.9
    assert steps.finish_config(proj)["set_conditioning_scale"] is None


@needs_ffmpeg
def test_a_tweaked_finish_test_carries_its_tweaks_to_the_worker_and_its_summary(tmp_path):
    pytest.importorskip("PIL")
    from test_mac import FakeRelease

    from engine.providers.kaggle import finish_test as ft
    from engine.providers.release import Release
    proj = _rendered(tmp_path)
    rel = Release("o/r", gh=FakeRelease(tmp_path / "release").gh, tag=ft.RELEASE)
    plain = ft.build(proj, SHOT, ["ai_finish_720"], ["depth"], tmp_path / "plain", rel)
    tweaks = ft.tweak(proj, ["ai_finish_720"], ["conditioning_scale=0.7", "who.tsumugi_ch1+=Bare-headed.",
                                                "crops.tsumugi_ch1=[[0.07, 0.01, 0.22, 0.41], [0, 0, 0.32, 1]]"])
    t = ft.build(proj, SHOT, ["ai_finish_720"], ["depth"], tmp_path / "work", rel, tweaks=tweaks)
    m = json.loads((t["data"] / "manifest.json").read_text())
    assert m["tweaks"] == tweaks and "tweaks" not in json.loads((plain["data"] / "manifest.json").read_text())
    assert m["engines"]["ai_finish_720"]["conditioning_scale"] == 0.7               # what the worker reads
    job = m["jobs"][0]
    assert len(job["refs"]) == 2 and "straw sandals. Bare-headed." in job["prompt"]
    assert "Bare-headed" not in plain["jobs"][0]["prompt"] and len(plain["jobs"][0]["refs"]) == 2
    rel.upload(t["archive"])
    (tmp_path / "later-film").mkdir()
    fresh = copy_project(tmp_path / "later-film")                                     # a later job: config.json
    again = ft.load(fresh, rel, t["test_id"], tmp_path / "later")                     # as it is, no tweaks
    assert again["tweaks"] == tweaks
    assert steps.finish_config(fresh, "ai_finish_720")["conditioning_scale"] == 0.7  # what it ran with
    assert ft.summary(fresh, again, {}, [], 0, "kaggle")["tweaks"] == tweaks
    assert "tweaks" not in ft.summary(proj, plain, {}, [], 0, "kaggle")


def test_finish_test_takes_its_tweaks_from_the_command_line(tmp_path, monkeypatch, capsys):
    from engine import __main__ as cli
    from engine.providers.kaggle import finish_test as ft
    proj = copy_project(tmp_path)
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    seen: dict = {}

    def run(p, kgc, rel, shot, engines, controls, work, minutes, **kw):
        seen.update(kw, scale=steps.finish_config(p, engines[0])["conditioning_scale"])
        return {"jobs": {"ai_finish_720/depth": {"ok": True}}}

    class Kaggle:
        log: list = []
    monkeypatch.setattr(ft, "run", run)
    monkeypatch.setattr(cli.providers, "KaggleProvider", Kaggle)
    base = ["--film", str(proj.root), "finish-test", "--engine", "ai_finish_720", "--controls", "depth",
            "--work", str(tmp_path / "work")]
    assert cli.main([*base, SHOT, "--tweak", "conditioning_scale=0.7"]) == 0
    assert seen["tweaks"] == {"conditioning_scale": 0.7} and seen["scale"] == 0.7
    assert cli.main([*base, "--resume", "ft-1-05-x", "--tweak", "conditioning_scale=0.7"]) == 2
    assert "keeps the settings it started with" in capsys.readouterr().err
    assert cli.main([*base, SHOT, "--tweak", "negative_prompt+=hat"]) == 2      # the 14B runs without CFG
    assert "without CFG" in capsys.readouterr().err


@needs_ffmpeg
def test_a_variant_finish_is_its_own_job_at_its_own_size(tmp_path):
    proj = copy_project(tmp_path)
    s = proj.shot(SHOT)
    clip = _guide(proj)
    base = steps.finish_spec(proj, s, 0, clip)
    big = steps.finish_spec(proj, s, 0, clip, engine="ai_finish_720")
    assert big["engine"] == "ai_finish_720" and big["key"] != base["key"] and big["refs"] == base["refs"]
    cfg = steps.finish_config(proj, "ai_finish_720")
    assert (cfg["width"], cfg["height"], cfg["fps"]) == (1280, 720, proj.engine("ai_finish")["fps"])
    lines = _guide(proj, control="lines")
    assert steps.finish_spec(proj, s, 0, lines, control="lines")["key"] != base["key"]   # each guide its own job


def _fake_gpu_stack(calls: dict, gpu_gb: float = 15.0, capability=(7, 5), gpu: bool = True):
    """Stand-ins for torch and diffusers that record what the finish engine asks of them (a T4 by default;
    gpu=False: a machine with no GPU, a Colab CPU VM)."""
    import types
    torch = types.ModuleType("torch")
    torch.float16, torch.float32, torch.bfloat16 = "fp16", "fp32", "bf16"
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: gpu, get_device_capability=lambda *a: capability,
        is_bf16_supported=lambda: capability[0] >= 8, memory_allocated=lambda *a: 0,
        get_device_properties=lambda i: types.SimpleNamespace(total_memory=gpu_gb * 2**30))
    torch.set_num_threads = lambda n: calls.__setitem__("threads", n)
    torch.get_num_threads = lambda: calls.get("threads", 1)
    torch.device = lambda name: f"device:{name}"
    torch.Generator = lambda dev: types.SimpleNamespace(manual_seed=lambda seed: ("generator", dev, seed))
    import contextlib
    torch.inference_mode = contextlib.nullcontext
    d = types.ModuleType("diffusers")

    class Module:
        def __init__(self, name):
            self.name = name

        def to(self, dev):
            calls.setdefault("moved", []).append((self.name, dev))
            return self

        def enable_tiling(self):
            pass

        def enable_group_offload(self, **kw):
            calls["group_offload"] = kw

        def enable_layerwise_casting(self, **kw):
            calls["layerwise"] = kw

    class Pipe:
        _execution_device = "cuda:0"

        def __init__(self, local, **kw):
            calls["pipeline"] = (local, kw)
            self.transformer = kw.get("transformer") or Module("transformer")
            self.vae, self.scheduler = kw["vae"], types.SimpleNamespace(config={"use_flow_sigmas": True})

        def __call__(self, **kw):
            import numpy as np
            calls.setdefault("calls", []).append(kw)
            n, h, w = kw["num_frames"], kw["height"], kw["width"]
            frames = np.linspace(0, 1, n * h * w * 3, dtype="float32").reshape(n, h, w, 3)
            return types.SimpleNamespace(frames=[frames])

        def to(self, dev):
            calls["pipeline_to"] = dev
            return self

        def enable_model_cpu_offload(self):
            calls["model_offload"] = True

        def set_progress_bar_config(self, **kw):
            pass

    def scheduler(kind):
        return types.SimpleNamespace(from_config=lambda config, **kw: calls.__setitem__("scheduler", (kind, kw))
                                     or (kind, kw))
    d.AutoencoderKLWan = types.SimpleNamespace(from_pretrained=lambda *a, **k: Module("vae"))
    d.WanVACEPipeline = types.SimpleNamespace(from_pretrained=lambda local, **kw: Pipe(local, **kw))
    d.GGUFQuantizationConfig = lambda compute_dtype: ("gguf", compute_dtype)
    d.WanVACETransformer3DModel = types.SimpleNamespace(
        from_single_file=lambda path, **kw: calls.__setitem__("single_file", (path, kw)) or Module("gguf"))
    d.UniPCMultistepScheduler, d.FlowMatchEulerDiscreteScheduler = scheduler("unipc"), scheduler("euler")
    return torch, d


def _finish_engine(monkeypatch, cfg: dict, gguf_in: str = "QuantStack", gpu_gb: float = 15.0, capability=(7, 5),
                   gpu: bool = True, ram_gb: float = 12.0):
    import sys
    w, calls = _worker(), {}
    torch, diffusers = _fake_gpu_stack(calls, gpu_gb, capability, gpu)
    monkeypatch.setattr(w, "ram_gb", lambda: ram_gb)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    monkeypatch.setattr(w, "snapshot", lambda model, skip: calls.__setitem__("snapshot", (model, skip)) or "/hf")
    class Embeds:
        def __init__(self, text):
            self.text = text

        def to(self, dev):
            return (self.text, dev)
    monkeypatch.setattr(w, "encode_prompts", lambda local, texts, device="cpu": calls.__setitem__(
        "encoded_on", device) or {t: Embeds(t) for t in texts})
    monkeypatch.setattr(w, "gpu_room_gb", lambda headroom: gpu_gb - headroom if gpu else None)  # as the worker's
    monkeypatch.setattr(w, "find_gguf", lambda repo, sub, prefer, room: calls.setdefault("gguf", []).append(
        (repo, room)) or (f"/{repo}.gguf" if gguf_in in repo else None))
    calls["engine"] = w.WanFinish(cfg, "auto", ["a prompt"], "a negative")
    return calls


def test_the_14b_finish_comes_as_a_gguf_and_goes_to_a_t4_a_block_at_a_time(tmp_path, monkeypatch):
    proj = copy_project(tmp_path)
    calls = _finish_engine(monkeypatch, steps.finish_config(proj, "ai_finish_720"))
    assert calls["snapshot"] == ("Wan-AI/Wan2.1-VACE-14B-diffusers", ["transformer"])   # the GGUF replaces it
    assert calls["gguf"] == [("QuantStack/Wan2.1_T2V_14B_LightX2V_StepCfgDistill_VACE-GGUF", 15)]  # sized by RAM
    path, kw = calls["single_file"]
    assert path.startswith("/QuantStack") and kw["config"] == "/hf" and kw["subfolder"] == "transformer"
    assert kw["quantization_config"] == ("gguf", "fp16")                    # a T4 computes in fp16
    assert calls["pipeline"][1]["transformer"].name == "gguf" and calls["pipeline"][1]["text_encoder"] is None
    assert calls["group_offload"]["offload_type"] == "block_level" and "model_offload" not in calls
    assert ("vae", "device:cuda") in calls["moved"] and "pipeline_to" not in calls
    assert calls["encoded_on"] == "cpu"                                     # UMT5 overflows in fp16
    assert calls["scheduler"] == ("unipc", {"solver_order": 1, "disable_corrector": [0, 1, 2, 3], "flow_shift": 5.0})


def test_on_an_a100_the_whole_finish_sits_on_the_gpu_as_the_stills_engine_does(tmp_path, monkeypatch):
    proj = copy_project(tmp_path)
    calls = _finish_engine(monkeypatch, steps.finish_config(proj, "ai_finish_720"), gpu_gb=40.0, capability=(8, 0))
    assert calls["pipeline_to"] == "cuda" and "group_offload" not in calls and "model_offload" not in calls
    assert calls["encoded_on"] == "cuda"                                    # seconds instead of minutes
    assert calls["single_file"][1]["quantization_config"] == ("gguf", "bf16")
    small = _finish_engine(monkeypatch, steps.finish_config(proj), gpu_gb=40.0, capability=(8, 0))
    assert small["pipeline_to"] == "cuda" and "gguf" not in small


def test_a_missing_gguf_repo_falls_back_to_the_next(tmp_path, monkeypatch):
    proj = copy_project(tmp_path)
    calls = _finish_engine(monkeypatch, steps.finish_config(proj, "ai_finish_720"), gguf_in="lym00")
    assert [r for r, _ in calls["gguf"]] == ["QuantStack/Wan2.1_T2V_14B_LightX2V_StepCfgDistill_VACE-GGUF",
                                            "lym00/Wan2.1_T2V_14B_LightX2V_StepCfgDistill_VACE-GGUF"]
    assert calls["single_file"][0].startswith("/lym00")


def test_the_small_finish_loads_whole_and_offloads_by_model_on_a_t4(tmp_path, monkeypatch):
    proj = copy_project(tmp_path)
    calls = _finish_engine(monkeypatch, steps.finish_config(proj))
    assert calls["snapshot"] == ("Wan-AI/Wan2.1-VACE-1.3B-diffusers", [])
    assert "gguf" not in calls and "transformer" not in calls["pipeline"][1]
    assert calls["model_offload"] and "group_offload" not in calls and calls["encoded_on"] == "cpu"
    assert calls["scheduler"] == ("unipc", {"flow_shift": 3.0})


def test_with_no_gpu_the_finish_runs_on_the_cpu_in_fp32_maths_and_can_be_resumed(tmp_path, monkeypatch):
    import os
    proj = copy_project(tmp_path)
    calls = _finish_engine(monkeypatch, steps.finish_config(proj), gpu=False, ram_gb=12.0)   # a 12 GB Colab CPU VM
    e = calls["engine"]
    assert e.resumable and type(e.pipe).__name__.startswith("Resumable")
    assert "model_offload" not in calls and "pipeline_to" not in calls and "group_offload" not in calls
    assert calls["pipeline"][1]["torch_dtype"] == "fp32" and calls["encoded_on"] == "cpu"
    assert calls["layerwise"] == {"storage_dtype": "bf16", "compute_dtype": "fp32"}     # bf16 weights: it fits
    assert calls["threads"] == (os.cpu_count() or 1)
    roomy = _finish_engine(monkeypatch, steps.finish_config(proj), gpu=False, ram_gb=51.0)   # the high-RAM VM
    assert "layerwise" not in roomy and roomy["pipeline"][1]["torch_dtype"] == "fp32"
    big = _finish_engine(monkeypatch, steps.finish_config(proj, "ai_finish_720"), gpu=False, ram_gb=51.0)
    assert big["single_file"][1]["quantization_config"] == ("gguf", "fp32") and "layerwise" not in big
    assert big["gguf"][0][1] is None                                       # no GPU to size the GGUF by


def test_no_gguf_anywhere_is_a_clear_error(tmp_path, monkeypatch):
    proj = copy_project(tmp_path)
    with pytest.raises(RuntimeError, match="no GGUF in QuantStack/.*, lym00/"):
        _finish_engine(monkeypatch, steps.finish_config(proj, "ai_finish_720"), gguf_in="nowhere")


class _KaggleHere:
    """Kaggle for the finish test, run here: the notebook's archive comes from the fake release and the
    worker runs with its stand-in engines."""

    def __init__(self, release_dir, tmp):
        self.release_dir, self.tmp, self.log, self.pushed = release_dir, tmp, [], []

    def push(self, folder, accelerator, timeout_s):
        import re
        import sys
        import tarfile
        script = (folder / "finish_test.py").read_text()
        name = re.search(r"urlretrieve\('([^']+)'", script).group(1).rsplit("/", 1)[1]
        test_id = re.search(r'"--expect-batch", \'([^\']+)\'', script).group(1)
        self.pushed.append((json.loads((folder / "kernel-metadata.json").read_text()), accelerator, timeout_s))
        inputs = self.tmp / "in"
        with tarfile.open(self.release_dir / name) as t:
            t.extractall(inputs, filter="data")
        subprocess.run([sys.executable, str(inputs / "worker.py"), "--manifest", str(inputs / "manifest.json"),
                        "--inputs", str(inputs), "--out", str(self.tmp / "working" / "out"), "--engine-set", "stub",
                        "--expect-batch", test_id], check=True)

    def status(self, ref):
        return "complete"

    def output(self, ref, dest):
        shutil.copytree(self.tmp / "working", dest, dirs_exist_ok=True)


def _rendered(tmp_path):
    """A film with shot 1-05 rendered: its 3D render and both guides."""
    (tmp_path / "film").mkdir()
    proj = copy_project(tmp_path / "film")
    for control in ("depth", "lines"):
        _guide(proj, control=control)
    render = cgi_config.work_dir(proj, cgi_config.settings(proj), SHOT) / f"{SHOT}.mp4"   # the 3D render itself
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "smptebars=size=320x180:rate=24",
                    "-t", "3", "-pix_fmt", "yuv420p", str(render)], check=True)
    return proj


@needs_ffmpeg
def test_a_finish_test_runs_one_shot_outside_the_ledger_and_lays_it_beside_the_render(tmp_path):
    pytest.importorskip("PIL")
    from test_mac import FakeRelease

    from engine.providers.kaggle import finish_test as ft
    from engine.providers.release import Release
    proj = _rendered(tmp_path)
    fr = FakeRelease(tmp_path / "release")
    kaggle = _KaggleHere(fr.dir, tmp_path / "kaggle")
    r = ft.run(proj, kaggle, Release("o/r", gh=fr.gh, tag=ft.RELEASE), SHOT, ["ai_finish_720"], ["depth", "lines"],
               tmp_path / "work", minutes=120, poll=0, sleep=lambda s: None)
    assert set(r["jobs"]) == {"ai_finish_720/depth", "ai_finish_720/lines"}, r
    assert all(j["ok"] for j in r["jobs"].values()), r
    assert r["jobs"]["ai_finish_720/depth"]["size"] == "1280x720" and r["backend"] == "kaggle"
    assert r["engines"] == {"ai_finish_720": "Wan-AI/Wan2.1-VACE-14B-diffusers"}
    meta, accelerator, timeout = kaggle.pushed[0]
    assert meta["id"] == "tester/film-finish-test" and meta["enable_internet"] == "true"   # its own notebook
    assert accelerator == "" and timeout == 120 * 60                    # no flag: enable_gpu gives GPU T4 x2
    test = r["test"]
    names = set(fr.names())
    assert {f"{test}-inputs.tar.gz", f"{test}-ai_finish_720-depth.mp4", f"{test}-ai_finish_720-depth-side.mp4",
            f"{test}-ai_finish_720-depth-middle.png", f"{test}-ai_finish_720-lines-middle.png",
            f"{test}-summary.json", f"{test}-worker.jsonl"} <= names
    assert all(u.startswith(f"https://github.com/o/r/releases/download/{ft.RELEASE}/") for u in r["files"])
    from PIL import Image
    middle = Image.open(fr.dir / f"{test}-ai_finish_720-depth-middle.png")
    assert middle.height == 720 and middle.width > 2 * 1280                         # render, finish, the still
    assert steps.open_ledger(proj).jobs(SHOT, "finish") == []                         # the ledger never knew


class _ColabRunnerHere:
    """The scheduled Colab runner, run here when the test waits: it takes the waiting batch from the
    batches release, runs the worker with its stand-in engines and uploads the results as the runner does."""

    def __init__(self, rel, tmp, take=True):
        self.rel, self.tmp, self.take, self.taken = rel, tmp, take, []

    def __call__(self, seconds):
        import sys
        import tarfile
        names = self.rel.names()
        for name in names:
            if not (name.startswith("colab-") and name.endswith(".tar.gz")) or name.endswith(".results.tar.gz"):
                continue
            bid = name[len("colab-"):-len(".tar.gz")]
            if not self.take or f"colab-{bid}.results.tar.gz" in names:
                continue
            d = self.tmp / bid
            with tarfile.open(self.rel.dir / name) as t:
                t.extractall(d / "in", filter="data")
            assert not (d / "in" / "worker.py").exists()                         # the runner brings its own
            shutil.copyfile(WORKER, d / "in" / "worker.py")
            claim = d / f"colab-{bid}.claim.json"
            claim.write_text("{}")
            self.rel.gh(["release", "upload", "batches", str(claim)])
            subprocess.run([sys.executable, str(d / "in" / "worker.py"), "--manifest", str(d / "in" / "manifest.json"),
                            "--inputs", str(d / "in"), "--out", str(d / "out"), "--engine-set", "stub",
                            "--expect-batch", bid], check=True)
            res = json.loads((d / "out" / "results.json").read_text())
            res.update(vm_seconds=900, gpu="L4", units_used=0.4)
            (d / "out" / "results.json").write_text(json.dumps(res))
            results = d / f"colab-{bid}.results.tar.gz"
            with tarfile.open(results, "w:gz") as t:
                t.add(d / "out", arcname="out")
            self.rel.gh(["release", "upload", "batches", str(results)])
            self.taken.append(bid)


@needs_ffmpeg
def test_a_finish_test_on_colab_waits_for_the_runner_and_tidies_up(tmp_path):
    pytest.importorskip("PIL")
    from test_mac import FakeRelease

    from engine.providers.kaggle import finish_test as ft
    from engine.providers.release import Release
    proj = _rendered(tmp_path)
    fr, fb = FakeRelease(tmp_path / "finish-tests"), FakeRelease(tmp_path / "batches")
    runner = _ColabRunnerHere(fb, tmp_path / "vm")
    r = ft.run(proj, None, Release("o/r", gh=fr.gh, tag=ft.RELEASE), SHOT, ["ai_finish", "ai_finish_720"], ["depth"],
               tmp_path / "work", poll=0, sleep=runner, backend="colab", batches=Release("o/r", gh=fb.gh))
    assert runner.taken == [r["test"]] and r["backend"] == "colab"             # both engines in one VM session
    assert set(r["jobs"]) == {"ai_finish/depth", "ai_finish_720/depth"} and all(j["ok"] for j in r["jobs"].values())
    assert r["jobs"]["ai_finish/depth"]["size"] == "832x480" and r["jobs"]["ai_finish_720/depth"]["size"] == "1280x720"
    assert (r["gpu"], r["units_used"]) == ("L4", 0.4)                           # what the owner's units paid for
    assert fb.names() == []                                                     # nothing left for a later run
    assert {f"{r['test']}-ai_finish-depth-middle.png", f"{r['test']}-ai_finish_720-depth-middle.png"} <= set(fr.names())


@needs_ffmpeg
def test_a_colab_test_no_runner_takes_is_taken_down(tmp_path, monkeypatch):
    from test_mac import FakeRelease

    from engine.providers.kaggle import finish_test as ft
    from engine.providers.release import Release
    proj = _rendered(tmp_path)
    fr, fb = FakeRelease(tmp_path / "finish-tests"), FakeRelease(tmp_path / "batches")
    monkeypatch.setattr(ft, "COLAB_PICKUP_MINUTES", -1)                         # the wait is over at once
    r = ft.run(proj, None, Release("o/r", gh=fr.gh, tag=ft.RELEASE), SHOT, ["ai_finish"], ["depth"],
               tmp_path / "work", poll=0, sleep=_ColabRunnerHere(fb, tmp_path / "vm", take=False),
               backend="colab", batches=Release("o/r", gh=fb.gh))
    assert "no Colab runner took the batch" in r["error"] and not r["jobs"]["ai_finish/depth"]["ok"]
    assert fb.names() == []                                                     # no unit is spent on it later


@needs_ffmpeg
def test_a_finish_test_kaggle_will_not_start_says_why(tmp_path):
    from test_mac import FakeRelease

    from engine.providers.kaggle import KaggleError
    from engine.providers.kaggle import finish_test as ft
    from engine.providers.release import Release

    class Busy(_KaggleHere):
        def push(self, folder, accelerator, timeout_s):
            raise KaggleError("kaggle kernels push failed: Maximum batch GPU session count of 2 reached.")
    proj = copy_project(tmp_path)
    _guide(proj)
    fr = FakeRelease(tmp_path / "release")
    r = ft.run(proj, Busy(fr.dir, tmp_path / "k"), Release("o/r", gh=fr.gh, tag=ft.RELEASE), SHOT, ["ai_finish"],
               ["depth"], tmp_path / "work", poll=0, sleep=lambda s: None)
    assert "GPU session count" in r["error"] and r["statuses"] == ["not started"]
    assert not r["jobs"]["ai_finish/depth"]["ok"] and f"{r['test']}-summary.json" in fr.names()


@needs_ffmpeg
def test_the_finish_hands_the_pipeline_its_prompt_on_the_pipelines_device(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    proj = copy_project(tmp_path)
    clip = _guide(proj)
    refs = steps.finish_refs(proj, proj.shot(SHOT), steps.finish_config(proj))
    shutil.copyfile(clip, tmp_path / "guide.mp4")
    shutil.copyfile(refs[0], tmp_path / "still.png")
    calls = _finish_engine(monkeypatch, steps.finish_config(proj), gpu_gb=40.0, capability=(8, 0))
    job = {"key": "k", "seconds": 3, "control": "guide.mp4", "refs": ["still.png"], "prompt": "a prompt"}
    info = calls["engine"].run(job, tmp_path, tmp_path / "out.mp4")
    kw = calls["calls"][0]
    assert kw["prompt_embeds"] == ("a prompt", "cuda:0")                 # given embeddings: moved here, not there
    assert kw["negative_prompt_embeds"] == ("a negative", "cuda:0")
    frames = 3 * steps.finish_config(proj)["fps"] + 1                     # 3 s at the film's frame rate, 4k+1
    assert len(kw["video"]) == kw["num_frames"] == frames + 8 and len(kw["reference_images"]) == 1
    assert (kw["width"], kw["height"], kw["num_inference_steps"]) == (832, 480, 30)
    assert info["frames"] == frames and (tmp_path / "out.mp4").exists()    # eight frames held before it, and cut off


@needs_ffmpeg
def test_a_long_finish_goes_on_from_the_last_clips_frames_kept_as_they_are(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    proj = copy_project(tmp_path)
    clip = _guide(proj, source="testsrc=size=160x90:rate=24")
    refs = steps.finish_refs(proj, proj.shot(SHOT), steps.finish_config(proj))
    shutil.copyfile(clip, tmp_path / "guide.mp4")
    shutil.copyfile(refs[0], tmp_path / "still.png")
    cfg = {**steps.finish_config(proj), "width": 96, "height": 64}
    calls = _finish_engine(monkeypatch, cfg, gpu_gb=40.0, capability=(8, 0))
    w = _worker()
    job = {"key": "k", "seconds": 6, "control": "guide.mp4", "refs": ["still.png"], "prompt": "a prompt"}
    info = calls["engine"].run(job, tmp_path, tmp_path / "out.mp4")
    first, second = calls["calls"]
    ov = w.FINISH_OVERLAP
    assert info["segments"] == [81, 77] and info["frames"] == 6 * 24 + 1               # eight held before it, cut off
    assert first["mask"] is None and len(first["reference_images"]) == 1               # the first clip: all painted
    assert len(second["reference_images"]) == 1                                        # no last frame as a still
    made = (np.clip(np.linspace(0, 1, 81 * 64 * 96 * 3, dtype="float32").reshape(81, 64, 96, 3), 0, 1)
            * 255).round().astype("uint8")                                              # what the fake made first
    assert [np.asarray(f).tolist() for f in second["video"][:ov]] == [f.tolist() for f in made[-ov:]]
    assert [m.getextrema() for m in second["mask"]] == [(0, 0)] * ov + [(255, 255)] * (77 - ov)
    assert len(second["video"]) == len(second["mask"]) == second["num_frames"] == 77


def test_a_chained_clip_takes_the_colour_of_the_frames_it_went_on_from():
    np = pytest.importorskip("numpy")
    w = _worker()
    rng = np.random.default_rng(1)
    given = rng.integers(40, 200, (5, 8, 8, 3)).astype("uint8")                 # the last clip's last frames
    warmer = np.clip(given.astype(int) * [1.05, 1.0, 0.9] + [6, 2, -4], 0, 255).astype("uint8")
    clip = np.concatenate([warmer, warmer[::-1]])                              # what came back, a little warmer
    fixed = w.match_colour(clip, clip[:5], given)
    assert fixed.dtype == np.uint8 and fixed.shape == clip.shape
    assert np.abs(fixed[:5].reshape(-1, 3).mean(0) - given.reshape(-1, 3).mean(0)).max() < 0.6
    assert np.abs(fixed[:5].astype(int) - given.astype(int)).mean() < 2         # back to the frames it was given


@needs_ffmpeg
def test_a_kept_colab_test_waits_for_a_gpu_and_is_collected_when_it_comes(tmp_path):
    pytest.importorskip("PIL")
    from test_mac import FakeRelease

    from engine.providers.kaggle import finish_test as ft
    from engine.providers.release import Release
    proj = _rendered(tmp_path)
    fr, fb = FakeRelease(tmp_path / "finish-tests"), FakeRelease(tmp_path / "batches")
    rel, batches = Release("o/r", gh=fr.gh, tag=ft.RELEASE), Release("o/r", gh=fb.gh)
    r = ft.run(proj, None, rel, SHOT, ["ai_finish"], ["depth"], tmp_path / "work", poll=0,
               sleep=_ColabRunnerHere(fb, tmp_path / "vm", take=False), backend="colab", batches=batches,
               wait=-1, keep=True)                                          # Colab has no GPU tonight
    test = r["test"]
    assert f"--collect {test}" in r["error"] and fb.names() == [f"colab-{test}.tar.gz"]   # still posted
    assert ft.collect(proj, rel, batches, test, tmp_path / "later")["error"] == "no results yet (waiting)"
    _ColabRunnerHere(fb, tmp_path / "vm")(0)                                # a runner gets a GPU at last
    done = ft.collect(proj, rel, batches, test, tmp_path / "later")
    assert done["jobs"]["ai_finish/depth"]["ok"] and done["statuses"] == ["collected"]
    assert f"{test}-ai_finish-depth-middle.png" in fr.names() and fb.names() == []


class _Clock:
    """The race's time, moved on only by its own sleeps."""

    def __init__(self):
        self.t = 1_800_000_000.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += max(0.0, s)


class _KaggleQueue(_KaggleHere):
    """Kaggle with a queue: the pushed notebook waits until `starts_at` seconds have passed on the clock, then
    runs (the worker with stand-in engines); `gone`: the notebook was deleted before it ever ran."""

    def __init__(self, release_dir, tmp, clock, starts_at=None, gone=False, runs_for=0.0, broken=False):
        super().__init__(release_dir, tmp)
        self.clock, self.starts_at, self.gone, self.state, self.t0 = clock, starts_at, gone, "none", clock.time()
        self.runs_for, self.broken = runs_for, broken

    def push(self, folder, accelerator, timeout_s):
        self.folder = folder
        self.pushed.append((json.loads((folder / "kernel-metadata.json").read_text()), accelerator, timeout_s))
        self.state = "queued"
        self.last_pushed = getattr(self, "lands_as", None)

    used = 0.0                                            # this week's GPU hours, as Kaggle's quota reports them

    def gpu_hours_used(self):
        return self.used

    def call(self, *args):
        self.calls = getattr(self, "calls", []) + [args]
        if args[:2] == ("kernels", "delete"):
            self.state = "none"
        return ""

    def status(self, ref):
        if self.gone:
            return "error"
        if self.state == "running" and self.clock.time() - self.t0 >= self.starts_at + self.runs_for:
            super().push(self.folder, *self.pushed[-1][1:])   # it ran while nobody looked
            self.pushed.pop()
            self.state = "complete"
            if self.broken:                                     # an fp16 overflow: the worker's guard failed it
                rj = next((self.tmp / "working").rglob("results.json"))
                r = json.loads(rj.read_text())
                for j in r["jobs"].values():
                    j.update(ok=False, error="RuntimeError('finish came out blank or NaN; this GPU may not handle '"
                                             "'the chosen dtype.')")
                rj.write_text(json.dumps(r))
        elif self.state == "queued" and self.starts_at is not None and self.clock.time() - self.t0 >= self.starts_at:
            self.state = "running"
        return self.state


def _race(tmp_path, kaggle_starts_at=None, kaggle_gone=False, grant=(), hours=72.0, role="prefer-bf16",
          kaggle_runs_for=0.0, kaggle_broken=False):
    from test_colab import FakeColab
    from test_mac import FakeRelease

    from engine.providers import colab as cb
    from engine.providers.kaggle import finish_test as ft
    from engine.providers.release import Release
    proj = _rendered(tmp_path)
    fr = FakeRelease(tmp_path / "finish-tests")
    rel = Release("o/r", gh=fr.gh, tag=ft.RELEASE)
    clock = _Clock()
    kaggle = _KaggleQueue(fr.dir, tmp_path / "kaggle", clock, kaggle_starts_at, kaggle_gone, kaggle_runs_for,
                          kaggle_broken)
    vm = FakeColab(tmp_path / "vm", grant=grant, balance=95.0)   # about the account's: an H100 run must fit it
    colab = ft.ColabSide(vm, cb.settings(proj), [], 150, tmp_path / "work")
    t, st = ft.start_race(proj, kaggle, rel, SHOT, ["ai_finish", "ai_finish_720"], ["depth"], tmp_path / "work",
                          300, 30, hours, 150, now=clock.time, kaggle_role=role)
    return proj, fr, rel, clock, kaggle, vm, colab, t, st


@needs_ffmpeg
def test_a_first_wins_race_runs_on_kaggle_when_its_queue_moves_first_and_then_never_asks_colab(tmp_path):
    pytest.importorskip("PIL")
    from engine.providers.kaggle import finish_test as ft
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path, kaggle_starts_at=45 * 60, role="race")
    outcome, s = ft.race(proj, kaggle, colab, rel, t, st, clock.time() + 330 * 60, sleep=clock.sleep,
                         now=clock.time)
    assert outcome == "done" and s["backend"] == "kaggle", s
    assert set(s["jobs"]) == {"ai_finish/depth", "ai_finish_720/depth"} and all(j["ok"] for j in s["jobs"].values())
    meta, accelerator, timeout = kaggle.pushed[0]
    assert len(kaggle.pushed) == 1 and (accelerator, timeout) == ("", 300 * 60)   # one fresh version, no flag
    asks = [c for c in vm.calls if c[0] == "new"]
    per_round = [g.partition(":")[0] for g in colab.gpus]                  # the film's finish GPUs, in order
    assert [c[c.index("--gpu") + 1] for c in asks] == per_round * 2          # at 0 and 30 min, not after
    state = json.loads((fr.dir / ft.RACE).read_text())
    assert (state["status"], state["winner"], state["colab_rounds"]) == ("done", "kaggle", 2)
    assert f"{t['test_id']}-ai_finish_720-depth-middle.png" in fr.names()


@needs_ffmpeg
def test_a_race_runs_on_colab_when_a_gpu_comes_free_first_and_leaves_kaggle_queued(tmp_path):
    pytest.importorskip("PIL")
    from engine.providers.colab import SESSION_PREFIX
    from engine.providers.kaggle import finish_test as ft
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path)

    def sleep(s):                                         # an L4 comes free after an hour
        clock.sleep(s)
        if clock.time() - st["started"] >= 3600:
            vm.grant = {"L4"}
    outcome, s = ft.race(proj, kaggle, colab, rel, t, st, clock.time() + 330 * 60, sleep=sleep, now=clock.time)
    assert outcome == "done" and s["backend"] == "colab" and s["gpu"] == "L4", s
    assert all(j["ok"] for j in s["jobs"].values()) and s["race"]["colab_rounds"] == 3     # 0, 30 and 60 min
    assert s["where"].startswith("a Colab VM the race opened") and vm.vms == {}           # the VM is stopped
    manifest = json.loads((tmp_path / "vm" / f"{SESSION_PREFIX}{t['test_id'][-11:]}" / "in" / "manifest.json")
                          .read_text())
    assert manifest["deadline_seconds"] == 150 * 60 - 600                                 # Colab's own cap
    assert kaggle.state == "queued"                                                       # free: left in its queue
    assert json.loads((fr.dir / ft.RACE).read_text())["winner"] == "colab"
    assert f"{t['test_id']}-ai_finish-depth-side.mp4" in fr.names()


@needs_ffmpeg
def test_a_race_on_colab_alone_never_pushes_to_kaggle(tmp_path):
    """kaggle_role off: a chain of shots raced one after another would spend the week's Kaggle GPU hours, which
    the account's other notebooks need; Colab runs each test alone."""
    pytest.importorskip("PIL")
    from engine.providers.kaggle import finish_test as ft
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path, grant={"L4"}, role="off")
    assert kaggle.pushed == [] and st["kaggle"].startswith("out: not raced")
    outcome, s = ft.race(proj, kaggle, colab, rel, t, st, clock.time() + 330 * 60, sleep=clock.sleep,
                         now=clock.time)
    assert outcome == "done" and s["backend"] == "colab" and s["gpu"] == "L4", s
    assert kaggle.pushed == []


@needs_ffmpeg
def test_a_race_colab_won_is_over_even_when_its_report_cannot_be_uploaded(tmp_path):
    """The state that ends the race is saved before the report (and saved again if GitHub refuses it once): a
    report that fails halfway must never leave the race "racing", or colab-run would carry it on and Colab
    would run the test a second time on the owner's units."""
    pytest.importorskip("PIL")
    from engine.providers.kaggle import finish_test as ft
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path, grant=("L4",))
    real, refused = rel._gh, []

    def flaky(args):
        if args[:2] == ["release", "upload"]:
            name = Path(args[3]).name
            ending = name == ft.RACE and json.loads(Path(args[3]).read_text())["status"] == ft.DONE
            if name.endswith("-side.mp4") or (ending and ft.RACE not in refused):
                refused.append(name)
                return 1, "HTTP 502: Bad Gateway"
        return real(args)
    rel._gh = flaky
    before = clock.time()
    outcome, s = ft.race(proj, kaggle, colab, rel, t, st, clock.time() + 330 * 60, sleep=clock.sleep,
                         now=clock.time)
    assert outcome == "done" and s["backend"] == "colab" and s["gpu"] == "L4", s
    assert ft.race_state(rel, tmp_path / "look")["status"] == ft.DONE         # colab-run takes Colab back
    assert refused.count(ft.RACE) == 1 and clock.time() - before >= ft.FINAL_SAVE_WAIT_S   # saved on its 2nd try
    sides = [n for n in refused if n.endswith("-side.mp4")]
    assert sides and all(any(n in x for x in s["problems"]) for n in sides), s.get("problems")
    assert f"{t['test_id']}-summary.json" in fr.names()                        # the rest still went up
    assert f"{t['test_id']}-ai_finish-depth-middle.png" in fr.names()
    assert not any(n.endswith("-side.mp4") for n in fr.names()) and vm.vms == {}


@needs_ffmpeg
def test_a_race_ends_when_kaggle_is_overdue_even_if_its_status_turns_unknown(tmp_path):
    """Kaggle started the test, then could not be asked any more (a rotated token answers 401: "unknown"). The
    race ends once Kaggle's run is overdue, whatever Kaggle says, instead of holding Colab for ever."""
    from engine.providers.kaggle import KaggleError
    from engine.providers.kaggle import finish_test as ft
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path, kaggle_starts_at=45 * 60, role="race")
    real = kaggle.status
    kaggle.status = lambda ref: "unknown" if kaggle.state == "running" else real(ref)

    def no_output(ref, dest):
        raise KaggleError("401 - Unauthorized")
    kaggle.output = no_output
    state, tt, outcomes = st, t, []
    for job in range(4):                                  # each GitHub job carries the race on
        outcome, s = ft.race(proj, kaggle, colab, rel, tt, state, clock.time() + 330 * 60, sleep=clock.sleep,
                             now=clock.time)
        outcomes.append(outcome)
        if outcome != "continue":
            break
        clock.sleep(300)                                  # the next job, minutes later
        state = ft.race_state(rel, tmp_path / f"look{job}")
        tt = ft.load(proj, rel, t["test_id"], tmp_path / f"work{job}")
    assert outcomes == ["continue", "done"], outcomes
    assert s["backend"] == "kaggle" and "still said unknown long after" in s["error"], s
    assert ft.race_state(rel, tmp_path / "end")["status"] == ft.DONE      # Colab is free for colab-run again
    asks = [c for c in vm.calls if c[0] == "new"]
    assert len(asks) == 2 * len(colab.gpus)               # at 0 and 30 min; never once Kaggle had started it


def _slow_requests(vm, clock, seconds):
    """Every GPU request Colab refuses takes `seconds` on the race's clock (the fake refuses at once)."""
    real = vm.run

    def run(args, timeout=None):
        code, out = real(args, timeout)
        if args[0] == "new" and code != 0:
            clock.sleep(seconds)
        return code, out
    vm.run = run


@needs_ffmpeg
def test_a_colab_round_stops_asking_once_kaggle_has_started_the_test(tmp_path):
    """Kaggle is looked at again before each of a round's GPU requests: once it runs the test, the round stops,
    so Colab never runs it beside Kaggle (the G4, last in the round, would have been granted)."""
    pytest.importorskip("PIL")
    from engine.providers.kaggle import finish_test as ft
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path, kaggle_starts_at=10 * 60, grant=("G4",),
                                                           role="race")
    _slow_requests(vm, clock, 20 * 60)
    outcome, s = ft.race(proj, kaggle, colab, rel, t, st, clock.time() + 330 * 60, sleep=clock.sleep,
                         now=clock.time)
    assert outcome == "done" and s["backend"] == "kaggle", s
    asks = [c[c.index("--gpu") + 1] for c in vm.calls if c[0] == "new"]
    assert asks == [colab.gpus[0]], asks                  # the first request only: by the next, Kaggle had it
    assert vm.vms == {} and ft.race_state(rel, tmp_path / "look")["winner"] == "kaggle"


@needs_ffmpeg
def test_a_colab_round_stops_asking_when_a_run_would_outlast_the_job(tmp_path):
    """A round may start with a run's time left in the job, but each refused request uses some of it: before
    each, a run must still fit, or the next job asks (a job cut off mid-run loses the units it spent)."""
    from engine.providers.kaggle import finish_test as ft
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path, grant=("L4",))
    _slow_requests(vm, clock, 30 * 60)
    job_end = clock.time() + colab.cap_seconds + 20 * 60   # room for one run, and 20 minutes more
    outcome, s = ft.race(proj, kaggle, colab, rel, t, st, job_end, sleep=clock.sleep, now=clock.time)
    assert (outcome, s) == ("continue", None)
    asks = [c[c.index("--gpu") + 1] for c in vm.calls if c[0] == "new"]
    assert asks == [colab.gpus[0]], asks                  # the L4 would have been granted too late
    saved = ft.race_state(rel, tmp_path / "look")
    assert saved["status"] == ft.RACING and "no time left in this job" in saved["colab_last"], saved


@needs_ffmpeg
def test_a_race_with_no_gpu_carries_on_in_the_next_job_and_gives_up_when_its_time_is_up(tmp_path):
    from engine.providers.kaggle import finish_test as ft
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path, hours=4)
    outcome, s = ft.race(proj, kaggle, colab, rel, t, st, clock.time() + 330 * 60, sleep=clock.sleep,
                         now=clock.time)
    assert (outcome, s) == ("continue", None)
    saved = ft.race_state(rel, tmp_path / "look")
    assert (saved["status"], saved["colab_rounds"]) == ("racing", 5)       # while a 150-min run still fit the job
    assert clock.time() - st["started"] < 2.6 * 3600                        # ... then it hands over, at once
    clock.sleep(300)                                                        # the next job, minutes later
    t2 = ft.load(proj, rel, t["test_id"], tmp_path / "work2")
    outcome, s = ft.race(proj, kaggle, colab, rel, t2, saved, clock.time() + 330 * 60, sleep=clock.sleep,
                         now=clock.time)
    assert outcome == "gave up" and "no GPU from Kaggle or Colab in 4 h" in s["error"], s
    assert s["where"].startswith("nowhere")
    assert s["race"]["jobs"] == 2 and not any(j["ok"] for j in s["jobs"].values())
    assert ft.race_state(rel, tmp_path / "look")["status"] == "gave up"    # Colab is free for colab-run again
    assert not [c for c in vm.calls if c[0] == "upload"]                    # no VM ever came up


@needs_ffmpeg
def test_kaggle_gone_before_it_ran_leaves_colab_racing_alone(tmp_path):
    pytest.importorskip("PIL")
    from engine.providers.kaggle import finish_test as ft
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path, kaggle_gone=True, grant=("A100",))
    outcome, s = ft.race(proj, kaggle, colab, rel, t, st, clock.time() + 330 * 60, sleep=clock.sleep,
                         now=clock.time)
    assert outcome == "done" and s["backend"] == "colab" and s["gpu"] == "A100", s
    assert s["race"]["kaggle"] == "out: error before it ran"


@needs_ffmpeg
def test_a_race_holds_colab_until_it_ends_or_its_run_is_cancelled(tmp_path):
    from engine.providers.kaggle import finish_test as ft
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path)
    assert ft.race_state(rel, tmp_path / "a")["status"] == ft.RACING        # colab-run carries it on, never runs
    assert ft.stop_race(rel, tmp_path / "b")["status"] == ft.STOPPED
    assert ft.race_state(rel, tmp_path / "c")["status"] == ft.STOPPED       # not carried on any more
    assert ft.stop_race(rel, tmp_path / "d")["status"] == ft.STOPPED        # twice is once


def test_kaggle_output_from_another_run_is_never_taken_as_the_tests(tmp_path):
    from engine.providers.kaggle import finish_test as ft

    class Other:
        def output(self, ref, dest):
            dest.mkdir(parents=True)
            (dest / "results.json").write_text(json.dumps({"batch_id": "ft-1-05-older", "jobs": {"k": {"ok": True}}}))
    r = ft._kaggle_results(Other(), {"folder": tmp_path, "ref": "u/n", "test_id": "ft-1-05-new"})
    assert "another run's (ft-1-05-older)" in r["error"] and not r.get("jobs")


def test_a_race_takes_down_a_kept_colab_test_of_its_shot_and_nothing_else(tmp_path):
    from test_mac import FakeRelease

    from engine.providers.kaggle import finish_test as ft
    from engine.providers.release import Release
    fb = FakeRelease(tmp_path / "batches")
    for name in ("colab-ft-1-05-20261128-212507.tar.gz", "colab-ft-1-05-20261128-212507.claim.json",
                 "colab-ft-1-05-20261128-212507.progress.json", "colab-ft-1-05-20261127-101010.results.tar.gz",
                 "colab-ft-2-01-20261128-111111.tar.gz", "colab-b20261129-000000-abcd.tar.gz"):
        (tmp_path / name).write_text("x")
        fb.gh(["release", "upload", "batches", str(tmp_path / name)])
    gone = ft.take_down_kept(Release("o/r", gh=fb.gh), {"shot": "1-05", "test_id": "ft-1-05-20261129-050000"})
    assert gone == ["colab-ft-1-05-20261128-212507.claim.json", "colab-ft-1-05-20261128-212507.progress.json",
                    "colab-ft-1-05-20261128-212507.tar.gz"]
    assert sorted(fb.names()) == ["colab-b20261129-000000-abcd.tar.gz", "colab-ft-1-05-20261127-101010.results.tar.gz",
                                  "colab-ft-2-01-20261128-111111.tar.gz"]       # other shots and the film's own stay


@needs_ffmpeg
def test_a_race_round_asks_each_bf16_gpu_in_turn_the_80_gb_a100_by_its_high_ram_shape(tmp_path):
    pytest.importorskip("PIL")
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path, grant=("G4",))
    colab.gpus = ["A100", "L4", "A100:hm", "G4"]
    results, why = colab.attempt(t)
    asks = [c[c.index("--gpu") + 1:] for c in vm.calls if c[0] == "new"]
    assert asks == [["A100"], ["L4"], ["A100", "--high-mem"], ["G4"]]
    assert results is not None and results["gpu"] == "G4" and all(j["ok"] for j in results["jobs"].values())
    from test_colab import FakeColab
    colab.cli = vm = FakeColab(tmp_path / "vm2", grant={"A100"})
    colab.gpus = ["A100:hm"]
    results, why = colab.attempt(t)
    assert [c[c.index("--gpu") + 1:] for c in vm.calls if c[0] == "new"] == [["A100", "--high-mem"]]
    assert results["gpu"] == "A100 80GB"


@needs_ffmpeg
def test_a_vm_that_comes_up_late_for_another_gpu_runs_the_test_and_the_report_names_that_gpu(tmp_path, capsys):
    """12 Dec: the A100 request gave up, its VM came up while the next GPU was asked for, and the race stopped it
    and asked again for two hours. It is kept: the test runs on it, the report says it was the A100 (not the GPU
    that was being asked for), and nothing else was left up."""
    pytest.importorskip("PIL")
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path, grant=())
    colab.gpus = ["A100", "L4", "G4"]
    real = vm.run

    def run(args, timeout=None):
        if args[0] == "new":
            vm.calls.append(args)
            if args[args.index("--gpu") + 1] == "L4":              # the A100's request, minutes after it gave up
                vm.orphans.append({"endpoint": "late-a100", "accelerator": "A100"})
            return 1, "Read timed out."
        return real(args, timeout)
    vm.run = run
    results, why = colab.attempt(t)
    assert results is not None and results["gpu"] == "A100" and results["precision"] == "bf16", (results, why)
    assert all(j["ok"] for j in results["jobs"].values()) and "spec" not in results and "adopted" not in results
    assert _asks(vm) == [["A100"], ["L4"]]                          # G4 never asked: the test ran
    assert "kept, and the test ran on it" in capsys.readouterr().out
    assert vm.vms == {} and vm.orphans == []                         # stopped after the run, nothing else up


@needs_ffmpeg
def test_a_vm_that_comes_up_between_two_requests_is_not_mistaken_for_one_the_account_had(tmp_path):
    """Each request is its own run: the account's VMs were listed when the RACE began, not at each request, or a
    late VM that came up between two of them would be taken for the owner's, spared and left billing."""
    pytest.importorskip("PIL")
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path, grant=())
    colab.gpus = ["A100", "L4"]
    real_balance, calls = vm.balance, {"n": 0}

    def balance():
        calls["n"] += 1
        if calls["n"] == 2:                                        # the second request is about to begin
            vm.orphans.append({"endpoint": "late-a100", "accelerator": "A100"})
        return real_balance()
    vm.balance = balance
    results, why = colab.attempt(t)
    assert results is not None and results["gpu"] == "A100", (results, why)
    assert any(c[0] == "adopt" and c[2] == "late-a100" for c in vm.calls)     # kept, not spared and forgotten


def test_the_race_names_the_gpus_a_late_vm_may_be_kept_on():
    from engine.providers.colab import config as cc
    from engine.providers.kaggle import finish_test as ft
    side = ft.ColabSide.__new__(ft.ColabSide)
    side.runner = __import__("engine.providers.colab.runner", fromlist=["x"])
    side.cfg = {**cc.DEFAULTS, "units_per_hour": {"A100": 5.4}, "late_vm_wait_seconds": 90}
    side.gpus = ["H100", "A100", "L4", "A100:hm", "G4", "T4:hm"]
    assert side._cfg("L4")["adopt_gpus"] == ["L4", "H100", "A100", "A100:hm", "G4"]          # no T4 for a bf16 ask
    assert side._cfg("T4:hm")["adopt_gpus"] == ["T4:hm", "H100", "A100", "L4", "A100:hm", "G4"]   # a better one is fine
    assert side._cfg("A100", last=False)["late_vm_wait_seconds"] == 0     # the next request is the wait
    assert side._cfg("G4")["late_vm_wait_seconds"] == 90                  # the round's last request waits itself


def test_a_refused_gpu_line_carries_a_short_excerpt_of_colabs_answer():
    from engine.providers.kaggle import finish_test as ft
    side = ft.ColabSide.__new__(ft.ColabSide)
    assert side._refused("A100", "no GPU granted in time: A100: 503 Service Unavailable x4: the quota service is "
                                 "busy (1 GPU VM(s) came up late and were stopped)") == \
        "A100: Service Unavailable x4 (none free): the quota service is busy"
    assert side._refused("A100", "no GPU granted in time: A100: 503 Service Unavailable") == \
        "A100: Service Unavailable (none free)"


@needs_ffmpeg
def test_a_gpu_the_colab_plan_lacks_is_said_plainly_and_the_round_goes_on_at_once(tmp_path):
    """The owner, 30 Nov: check Colab's higher-end GPU. Each round asks the H100 first; Colab refuses it to an
    account whose plan lacks it at once, and the race says so in plain words (no CLI colours, which reached
    race.json), then asks the next GPU."""
    pytest.importorskip("PIL")
    from engine.providers.kaggle import finish_test as ft
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path, grant=("L4",))
    real = vm.run

    def run(args, timeout=None):                          # the colab CLI's real answers, colours and all
        if args[0] == "new":
            g = args[args.index("--gpu") + 1]
            if g == "H100":
                vm.calls.append(args)
                return 1, ("\x1b[1m[colab]\x1b[0m Backend rejected accelerator 'H100'. You may not have quota or "
                           "entitlement for this accelerator on your account. Try a different one (e.g. --gpu T4) "
                           "or omit --gpu/--tpu for a CPU runtime.")
            if g == "A100":
                vm.calls.append(args)
                return 1, "\x1b[4;94m1814ee2\x1b[0m\x1b[4;94m........&variant=GPU&accelerator=A100\x1b[0m: Bad Gateway"
        return real(args, timeout)
    vm.run = run
    colab.gpus = ["H100", "A100", "L4"]
    results, why = colab.attempt(t)
    assert _asks(vm) == [["H100"], ["A100"], ["L4"]] and results["gpu"] == "L4"   # on to the next at once
    colab.gpus = ["H100", "A100"]
    results, why = colab.attempt(t)
    assert results is None and "\x1b" not in why, why
    assert why == "H100: not on this account's Colab plan (no quota or entitlement); A100: Bad Gateway (none free)"
    outcome, s = ft.race(proj, kaggle, colab, rel, t, st, clock.time() + 330 * 60, sleep=clock.sleep,
                         now=clock.time)
    saved = ft.race_state(rel, tmp_path / "look")
    assert outcome == "continue" and "\x1b" not in saved["colab_last"], saved
    assert saved["colab_last"].startswith("H100: not on this account's Colab plan"), saved   # all of a round fits


def test_a_refused_gpu_is_one_short_line_whatever_colab_said():
    from engine.providers.kaggle import finish_test as ft
    side = ft.ColabSide.__new__(ft.ColabSide)
    assert side._refused("A100:hm", "no GPU granted in time: A100: \x1b[4;94mabc\x1b[0m........&variant=GPU&"
                                    "accelerator=A100&shape=hm: Bad Gateway") == "A100 80GB: Bad Gateway (none free)"
    assert side._refused("A100:hm", "no GPU granted in time: A100: 53be2b4........&variant=GPU&accelerator=A100&"
                                    "shape=hm: Service Unavailable") == "A100 80GB: Service Unavailable (none free)"
    assert side._refused("L4", "no GPU granted in time: L4: Read timed out. (read timeout=120)") == \
        "L4: Read timed out. (read timeout=120)"
    assert side._refused("H100", "balance 40.0 units does not cover 150 min at 18.05 units/h") == \
        "H100: balance 40.0 units does not cover 150 min at 18.05 units/h"


def test_the_films_finish_race_asks_bf16_gpus_first_and_a_t4_last_and_its_batches_keep_theirs():
    import json as _json
    from pathlib import Path as _Path
    c = _json.loads((_Path(__file__).resolve().parents[1] / "films" / "mochizuki" / "config.json")
                    .read_text())["colab"]
    assert c["gpus"] == ["A100", "L4"]                                        # the stills: bf16 GPUs only
    fp16 = [g for g in c["finish_gpus"] if g.partition(":")[0] == "T4"]
    assert fp16 == ["T4:hm"] and c["finish_gpus"][-1] == "T4:hm"             # bf16 first, then fp16
    assert all(g in c["units_per_hour"] for g in c["finish_gpus"]) and c["finish_minutes"]["T4:hm"] > 150
    assert c["finish_gpus"][0] == "H100" and "H100" not in c["gpus"]         # asked first; batches keep theirs


def _asks(vm):
    return [c[c.index("--gpu") + 1:] for c in vm.calls if c[0] == "new"]


@needs_ffmpeg
def test_a_clean_fp16_run_on_kaggle_ends_the_race_when_no_bf16_gpu_came_first(tmp_path):
    pytest.importorskip("PIL")
    from engine.providers.kaggle import finish_test as ft
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path, kaggle_starts_at=45 * 60)
    assert st["kaggle_role"] == "prefer-bf16"
    outcome, s = ft.race(proj, kaggle, colab, rel, t, st, clock.time() + 330 * 60, sleep=clock.sleep, now=clock.time)
    assert outcome == "done" and s["backend"] == "kaggle" and s["precision"].startswith("fp16"), s
    assert all(j["ok"] for j in s["jobs"].values())
    asks = _asks(vm)
    assert asks.count(["T4", "--high-mem"]) == 2 and asks[-1] == ["G4"]   # 0 and 30 min; none while Kaggle ran it
    n = len(colab.gpus)
    assert len(asks) == n + n + (n - 1)                                   # the third round: bf16 only


@needs_ffmpeg
def test_an_fp16_run_that_does_not_hold_up_is_reported_on_its_own_and_bf16_carries_on(tmp_path):
    pytest.importorskip("PIL")
    from engine.providers.kaggle import finish_test as ft
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path, kaggle_starts_at=45 * 60, kaggle_broken=True)

    def sleep(s):                                         # an A100 comes free after two hours
        clock.sleep(s)
        if clock.time() - st["started"] >= 120 * 60:
            vm.grant = {"A100"}
    outcome, s = ft.race(proj, kaggle, colab, rel, t, st, clock.time() + 330 * 60, sleep=sleep, now=clock.time)
    assert outcome == "done" and s["backend"] == "colab" and s["precision"] == "bf16" and s["gpu"] == "A100", s
    assert s["race"]["fp16"] == "failed on kaggle: NaN or blank frames (fp16 overflow)"
    assert s["race"]["kaggle_check"]["ok"] == 0 and all(j["ok"] for j in s["jobs"].values())
    assert _asks(vm).count(["T4", "--high-mem"]) == 2                    # never again once fp16 broke
    names = fr.names()
    assert f"{t['test_id']}-kaggle-summary.json" in names and f"{t['test_id']}-summary.json" in names
    assert f"{t['test_id']}-kaggle-ai_finish-depth-middle.png" not in names   # a broken run has no clips to show


@needs_ffmpeg
def test_a_colab_t4_runs_the_test_in_fp16_when_every_bf16_gpu_is_refused(tmp_path):
    pytest.importorskip("PIL")
    from engine.providers.colab import SESSION_PREFIX
    from engine.providers.kaggle import finish_test as ft
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path, grant=("T4",))
    outcome, s = ft.race(proj, kaggle, colab, rel, t, st, clock.time() + 330 * 60, sleep=clock.sleep, now=clock.time)
    assert outcome == "done" and s["backend"] == "colab" and (s["gpu"], s["precision"]) == ("T4", "fp16"), s
    assert _asks(vm) == [["H100"], ["A100"], ["L4"], ["A100", "--high-mem"], ["G4"], ["T4", "--high-mem"]]
    manifest = json.loads((tmp_path / "vm" / f"{SESSION_PREFIX}{t['test_id'][-11:]}" / "in" / "manifest.json")
                          .read_text())
    assert manifest["deadline_seconds"] == 240 * 60 - 600                 # the T4's own, longer limit


@needs_ffmpeg
def test_a_bf16_gpu_still_wins_while_kaggle_runs_its_fp16(tmp_path):
    pytest.importorskip("PIL")
    from engine.providers.kaggle import finish_test as ft
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path, kaggle_starts_at=0, kaggle_runs_for=3 * 3600)

    def sleep(s):                                         # an A100 comes free after half an hour
        clock.sleep(s)
        if clock.time() - st["started"] >= 30 * 60:
            vm.grant = {"A100"}
    outcome, s = ft.race(proj, kaggle, colab, rel, t, st, clock.time() + 330 * 60, sleep=sleep, now=clock.time)
    assert outcome == "done" and s["backend"] == "colab" and s["precision"] == "bf16", s
    assert ["T4", "--high-mem"] not in _asks(vm) and kaggle.state == "running"   # fp16 was under way: no T4 asked


def test_a_kaggle_push_names_no_accelerator_unless_one_is_set():
    from engine.providers.kaggle import KaggleProvider
    k = KaggleProvider()
    calls = []
    k.call = lambda *a: calls.append(a) or ""
    k.push(Path("kern"), "", 600)
    k.push(Path("kern"), "NvidiaTeslaT4", 600)
    assert calls == [("kernels", "push", "-p", "kern", "-t", "600"),
                     ("kernels", "push", "-p", "kern", "--accelerator", "NvidiaTeslaT4", "-t", "600")]


@needs_ffmpeg
def test_a_race_pushes_kaggle_a_fresh_version_once_when_the_push_setting_changed(tmp_path):
    from engine.providers.kaggle import finish_test as ft
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path)
    assert st["kaggle_accelerator"] == ""
    st["kaggle_accelerator"] = "NvidiaTeslaT4"          # a race pushed before the setting changed
    t2 = ft.load(proj, rel, t["test_id"], tmp_path / "work2")     # the next job: the test from the release
    job_end = clock.time() + 30 * 60                     # no time for a Colab run: Kaggle alone this job
    assert ft.race(proj, kaggle, colab, rel, t2, st, job_end, sleep=clock.sleep, now=clock.time) == ("continue", None)
    assert [p[1:] for p in kaggle.pushed] == [("", 300 * 60), ("", 300 * 60)]      # once more, without the flag
    meta = json.loads((kaggle.folder / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] == "true" and t["test_id"] in (kaggle.folder / "finish_test.py").read_text()
    saved = ft.race_state(rel, tmp_path / "look")
    assert (saved["kaggle_accelerator"], saved["kaggle_pushes"]) == ("", 2)
    ft.race(proj, kaggle, colab, rel, t2, saved, clock.time() + 30 * 60, sleep=clock.sleep, now=clock.time)
    assert len(kaggle.pushed) == 2                        # not again: the setting has not changed since


def test_kaggle_quota_and_the_notebook_a_push_landed_in_are_read_from_its_answers():
    from engine.providers.kaggle import KaggleProvider
    answers = {"quota": (0, "resource,used,remaining,total,refreshAt\nGPU,1.25h,28.75h,30.00h,2026-12-05\n"),
               "kernels": (0, "Kernel version 1 successfully pushed.  Please check progress at "
                              "https://www.kaggle.com/code/someone/mochizuki-finish-test-1")}
    k = KaggleProvider(runner=lambda args: answers[args[0]])
    assert k.gpu_hours_used() == 1.25
    k.push(Path("kern"), "", 600)
    assert k.last_pushed == "someone/mochizuki-finish-test-1"
    assert KaggleProvider(runner=lambda args: (1, "401 Unauthorized")).gpu_hours_used() is None


@needs_ffmpeg
def test_the_owners_kaggle_reset_deletes_a_notebook_only_while_all_of_it_is_queued_and_pushes_it_once(tmp_path):
    from engine.providers.kaggle import finish_test as ft
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path)
    job_end = clock.time() + 30 * 60                      # no time for a Colab run: Kaggle alone this job
    kaggle.used = 0.5                                     # a version has run this week: nothing is deleted
    ft.race(proj, kaggle, colab, rel, t, st, job_end, sleep=clock.sleep, now=clock.time, kaggle_fresh=True)
    assert not [c for c in getattr(kaggle, "calls", []) if c[:2] == ("kernels", "delete")] and len(kaggle.pushed) == 1
    kaggle.used, kaggle.lands_as = 0.0, "someone/mochizuki-finish-test-1"
    saved = ft.race_state(rel, tmp_path / "look")
    t2 = ft.load(proj, rel, t["test_id"], tmp_path / "work2")
    ft.race(proj, kaggle, colab, rel, t2, saved, clock.time() + 30 * 60, sleep=clock.sleep, now=clock.time,
            kaggle_fresh=True)
    assert [c for c in kaggle.calls if c[:2] == ("kernels", "delete")] == [("kernels", "delete", t["ref"], "-y")]
    assert len(kaggle.pushed) == 2 and kaggle.pushed[-1][1] == ""                 # one fresh version, no flag
    saved = ft.race_state(rel, tmp_path / "look2")
    assert saved["kaggle_ref"] == t2["ref"] == "someone/mochizuki-finish-test-1"   # followed where Kaggle put it
    assert saved["kaggle_pushes"] == 2
    assert any(x.startswith("deleted its queued versions") for x in saved["kaggle_seen"])
    t3 = ft.load(proj, rel, t["test_id"], tmp_path / "work3")                     # the next job follows it too
    ft.race(proj, kaggle, colab, rel, t3, saved, clock.time() + 30 * 60, sleep=clock.sleep, now=clock.time)
    assert t3["ref"] == "someone/mochizuki-finish-test-1" and len(kaggle.pushed) == 2   # and pushes nothing


@needs_ffmpeg
def test_when_colab_has_no_gpu_the_round_goes_on_to_lightning_which_runs_the_test(tmp_path):
    """The owner, 1 Dec: start Lightning. Each round asks Colab first (its units are paid for), then Lightning's
    free credits: the first GPU Lightning starts runs the test, and the race says where."""
    pytest.importorskip("PIL")
    from test_lightning import CFG, FakeLightning

    from engine.providers.kaggle import finish_test as ft
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path, grant=())
    acct = FakeLightning(tmp_path / "lt", gives=("L40S",))
    side = ft.Sides(colab, ft.LightningSide(acct, CFG, [], 150, tmp_path / "work"))
    outcome, s = ft.race(proj, kaggle, side, rel, t, st, clock.time() + 330 * 60, sleep=clock.sleep, now=clock.time)
    assert outcome == "done" and s["backend"] == "lightning" and "Lightning AI Studio" in s["where"], s
    assert s["precision"] == "bf16" and all(j["ok"] for j in s["jobs"].values()), s
    asks = [c[c.index("--gpu") + 1] for c in vm.calls if c[0] == "new"]
    assert asks == [g.partition(":")[0] for g in colab.gpus]               # Colab's whole round came first
    assert acct.starts() == ["A100_40GB", "L40S"]                          # then Lightning, in its order
    assert acct.studios["mochizuki-finish"].status == "Stopped"
    state = json.loads((fr.dir / ft.RACE).read_text())
    assert (state["status"], state["winner"], state["colab_rounds"]) == ("done", "lightning", 1)
    assert f"{t['test_id']}-ai_finish_720-depth-middle.png" in fr.names()


def test_a_round_where_lightning_gives_nothing_either_says_so_after_colab(tmp_path):
    from test_lightning import CFG, FakeLightning

    from engine.providers.kaggle import finish_test as ft
    proj, fr, rel, clock, kaggle, vm, colab, t, st = _race(tmp_path, grant=())
    acct = FakeLightning(tmp_path / "lt", gives=(), balance=1.0)
    side = ft.Sides(colab, ft.LightningSide(acct, CFG, [], 150, tmp_path / "work"))
    results, why = side.attempt(t)
    assert results is None and why.index("A100") < why.index("Lightning: "), why   # Colab's answers come first
    assert "A100_40GB: 1.00 credits buy 6 min at 2.19 credits/h, too short a run" in why, why
    assert "H100: 1.00 credits buy 0 min at 4.5 credits/h" in why, why
    assert why.endswith("L4: Machine L4 has no available capacity") and acct.starts() == ["L4"], why   # 1 credit:
    assert side.cap_seconds == min(colab.cap_seconds, ft.LightningSide(acct, CFG, [], 150, tmp_path).cap_seconds)


def test_lightning_is_not_asked_once_kaggle_has_started_the_test_or_when_no_run_fits(tmp_path):
    from test_lightning import CFG, FakeLightning

    from engine.providers.kaggle import finish_test as ft
    acct = FakeLightning(tmp_path / "lt", gives=("A100_40GB",))
    side = ft.LightningSide(acct, CFG, [], 150, tmp_path / "work")
    t = {"data": tmp_path, "test_id": "ft-x", "folder": tmp_path}
    results, why = side.attempt(t, stop=lambda: True)
    assert results is None and why == "Lightning: Kaggle started the test" and acct.starts() == []
    results, why = side.attempt(t, fits=lambda cap: False)
    assert results is None and acct.starts() == [] and "no time left in this job for a A100_40GB run" in why


def test_two_chained_clips_pass_into_each_other_over_the_frames_they_share():
    """The second clip's kept frames come back near, not equal, to the first's: the shot fades from one to the
    other over them instead of cutting on one frame (a jump 20 times a frame's usual change on 1-11)."""
    np = pytest.importorskip("numpy")
    w = _worker()
    old, new = np.zeros((5, 2, 2, 3), np.uint8), np.full((5, 2, 2, 3), 120, np.uint8)
    assert [int(f[0, 0, 0]) for f in w.crossfade(old, new)] == [20, 40, 60, 80, 100]


def test_a_props_still_has_its_own_strength_and_a_characters_sheet_hers(tmp_path):
    """A layout sets a prop's size, and its sheet only its design: at a character's strength the bowl's still
    was pasted at its own size, as big as the grandmother, floating beside her (1-11, 8 Dec)."""
    pytest.importorskip("PIL")
    proj = copy_project(tmp_path)
    s = proj.shot("1-11")
    folder = cgi_config.work_dir(proj, cgi_config.settings(proj), "1-11")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "1-11.seen.json").write_text(json.dumps({"sky": 0.3, "sayo": 0.1, "tsumugi": 0.05,
                                                       "facing": {"sayo": "front", "tsumugi": "back"}}))
    cfg = steps.finish_config(proj)
    refs = steps.finish_refs(proj, s, cfg)                     # her front, the bowl
    assert steps.still_strengths(proj, s, cfg, refs) is None   # props have no strength of their own: as before
    cfg = {**cfg, "ref_conditioning_scale": 0.8, "prop_conditioning_scale": 0.5}
    assert steps.still_strengths(proj, s, cfg, refs) == [0.8, 0.5]
    assert steps.still_strengths(proj, s, {**cfg, "ref_conditioning_scale": None}, refs) == [
        float(cfg["conditioning_scale"]), 0.5]                 # the sheets as the guide, the bowl its own


def _seen_1_11(proj, bowl: float = 0.003):
    folder = cgi_config.work_dir(proj, cgi_config.settings(proj), "1-11")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "1-11.seen.json").write_text(json.dumps({"sky": 0.3, "sayo": 0.1, "tsumugi": 0.05, "bowl": bowl,
                                                       "facing": {"sayo": "front", "tsumugi": "back"}}))
    return proj.shot("1-11")


def test_the_prompt_says_how_the_faces_it_sees_act(tmp_path):
    """The depth guide has a head's shape and turn, not its face: told nothing of the acting, every finish gave
    a pleasant, generic smile, whatever the beat."""
    pytest.importorskip("PIL")
    proj = copy_project(tmp_path)
    s = _seen_1_11(proj)
    cfg = steps.finish_config(proj)
    prompt = steps.finish_prompt(proj, s, cfg, steps.finish_refs(proj, s, cfg))
    acting = next(ln for ln in prompt.splitlines() if ln.startswith("Acting:"))
    assert acting.startswith("Acting: Sayo: tender and warm, looking at the bowl; then sorrow held in")
    assert "a small smile, looking at Tsumugi" in acting and acting.endswith("Sayo speaks.")
    assert "Tsumugi:" not in acting                       # seen from behind: her face is not the camera's
    order = [i for i, ln in enumerate(prompt.splitlines()) if ln.startswith(("Acting:", "Tsumugi is seen", "Sayo, a"))]
    assert len(order) == 3 and order == sorted(order)     # after who is turned away, before who each still shows
    _seen_1_11(proj, bowl=0.0)
    assert "looking at the bowl" not in steps.acting_line(proj, s, steps.guide_seen(proj, "1-11"), {"sayo"})


def test_the_prompt_says_what_the_hands_of_a_person_seen_from_behind_do(tmp_path):
    """A back has no face to act with and the sheets have no back view: all the finish had of Tsumugi reaching
    for the bowl was a sleeve ending in a stub, and it painted two rolling pins (1-11, frames 66-78)."""
    pytest.importorskip("PIL")
    proj = copy_project(tmp_path)
    s = _seen_1_11(proj)
    cfg = steps.finish_config(proj)
    prompt = steps.finish_prompt(proj, s, cfg, steps.finish_refs(proj, s, cfg))
    turned = next(ln for ln in prompt.splitlines() if ln.startswith("Tsumugi is seen"))
    assert turned == ("Tsumugi is seen from behind: the back of the head and the hair, no face. "
                      "Tsumugi's two bare hands take the bowl from Sayo, then hold it.")
    assert "Sayo's two bare hands" not in prompt          # she is seen from the front: her sheet and acting line
    seen = steps.guide_seen(proj, "1-11")
    assert steps.hands_line(proj, s, {**seen, "facing": {"sayo": "back", "tsumugi": "front"}},
                            {"sayo", "tsumugi"}) == "Sayo's two bare hands hold out the bowl to Tsumugi."
    assert steps.hands_line(proj, s, {**seen, "facing": {"sayo": "front", "tsumugi": "side"}}, {"tsumugi"}) == ""
    assert steps.hands_line(proj, s, {**seen, "bowl": 0.0}, {"sayo", "tsumugi"}) == ""     # the bowl is not in frame
    assert steps.hands_line(proj, s, seen, {"sayo"}) == ""                  # Tsumugi is not one the prompt names


def test_an_expression_panel_is_chosen_by_the_characters_acting(tmp_path):
    """As an animator turns to the expression sheet the cut calls for: matched by the shot's one line alone,
    none of Sayo's expressions reached 1-11, where she speaks of the bowl's breaking with sorrow held in, then
    lifts her eyes to the child with a small smile. One still is painted into the whole clip, so the face she
    holds longest comes first: her smile (3.4 s of 6) before her sorrow (1.4 s), which the prompt carries."""
    pytest.importorskip("PIL")
    proj = copy_project(tmp_path)
    s = _seen_1_11(proj)
    cfg = steps.finish_config(proj)
    name = {tuple(v["box"]): v["name"] for v in cfg["crops"]["sayo"]}
    words, timed = steps.acting_words(proj, s), steps.acting_times(proj, s)
    assert "sorrow" in words["sayo"] and "wonder" not in words["sayo"]     # hers, not the child's
    assert [round(t, 1) for _, t in timed["sayo"]] == [1.2, 1.4, 3.4]       # each beat, to the next or the end
    assert steps.sheet_views(cfg["crops"]["sayo"], s.shot.lower(), "front") == [cfg["crops"]["sayo"][0]["box"]]
    picked = steps.sheet_views(cfg["crops"]["sayo"], words["sayo"], "front", timed["sayo"])
    assert [name[tuple(b)] for b in picked] == ["front", "gentle smile", "sad, eyes wet"]
    by_sheet = steps.sheet_views(cfg["crops"]["sayo"], words["sayo"], "front")
    assert [name[tuple(b)] for b in by_sheet] == ["front", "sad, eyes wet", "gentle smile"]   # untimed: as drawn
    refs = steps.finish_refs(proj, s, {**cfg, "max_refs": 3})
    smile = next(v["box"] for v in cfg["crops"]["sayo"] if v["name"] == "gentle smile")
    assert refs[2] == steps.crop_ref(proj, proj.ref_path("sayo"), smile)  # her front, the bowl, her smile
    assert len(steps.finish_refs(proj, s, cfg)) == 2                      # two stills still means two
