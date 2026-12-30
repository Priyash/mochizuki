"""Props in hands and the layout check: what the words ask for is staged in the 3D before the finish paints it
(engine/cgi/acting/holds.py, engine/cgi/plan.py held_motion, engine/cgi/layout_check.py)."""
from __future__ import annotations

import json
import math

from engine.cgi import continuity
from engine.cgi import layout_check as lc
from engine.cgi import plan as planner
from engine.cgi.acting import direction as dirn
from engine.cgi.acting import holds
from engine.cgi.config import settings, work_dir
from engine.cgi.staging import body, figure

WORDS = dirn.PROP_WORDS


def sheet(props, characters, beats=(), actions=(), seconds=6.0, layout=None) -> dirn.Direction:
    return dirn.Direction(shot="9-01", seconds=seconds, type="Hero", characters=list(characters), props=list(props),
                          beats=[dirn.Beat(t=t, emotion="neutral", intensity=0.3, who=who, action=a)
                                 for t, who, a in beats],
                          actions=list(actions), layout=dict(layout or {}))


def test_a_give_is_read_from_a_giving_beat_and_a_taking_one():
    d = sheet(["bowl"], ["sayo", "tsumugi"], beats=[
        (0.0, "sayo", "she looks at the bowl first: the bowl holds a memory"),   # the bowl holds: not a hand
        (2.6, "sayo", "She lifts her eyes to Tsumugi and offers the bowl with both hands"),
        (3.6, "tsumugi", "takes it with both hands, carefully")])                # "it": the bowl, just named
    assert holds.infer(d, "Two-shot: Sayo hands her the bowl", WORDS) == [
        {"prop": "bowl", "do": "give", "who": "sayo", "to": "tsumugi", "at": 2.6, "until": 3.6, "from": "beats"}]


def test_a_give_in_the_description_alone_goes_to_the_other_person_in_the_shot():
    d = sheet(["bowl"], ["sayo", "tsumugi"])
    [a] = holds.infer(d, "Two-shot: Sayo hands her the bowl", WORDS)
    assert (a["do"], a["who"], a["to"], a["from"]) == ("give", "sayo", "tsumugi", "description")
    assert 0 < a["at"] < a["until"] <= d.seconds


def test_holds_are_read_where_a_verb_of_hands_acts_on_the_prop():
    one = sheet(["bowl"], ["tsumugi"], beats=[(0.0, "tsumugi", "both hands hold out the bowl; a tiny tremble")])
    assert holds.infer(one, "CU child's hands holding out the bowl", WORDS) == [
        {"prop": "bowl", "do": "hold", "who": "tsumugi", "at": 0.0, "from": "beats"}]
    tray = sheet(["tray"], ["akari"])
    assert holds.infer(tray, "Akari, its casing a web of gold seams, carries a tray inside", WORDS)[0]["who"] == "akari"
    offered = sheet(["bowl"], ["tsumugi", "sayo"])       # an offering to the moon, no one to take it: held out
    assert holds.infer(offered, "Tsumugi kneels and copies the offering with her bowl", WORDS)[0]["do"] == "hold"
    worn = sheet(["mallet", "jacket"], ["tsumugi"], actions=[{"prop": "mallet", "do": "strike", "at": 2.7}])
    assert holds.infer(worn, "Tsumugi (87) lifts the mallet; the jacket heavily patched", WORDS) == []
    picked = sheet(["bowl"], ["sayo"], beats=[(1.5, "sayo", "she lifts the bowl from the tray")])
    assert holds.infer(picked, "", WORDS) == [{"prop": "bowl", "do": "hold", "who": "sayo", "at": 1.5, "from": "beats"}]


def test_nothing_is_read_for_a_prop_the_sheet_stages_or_without_anyone_to_hold_it():
    staged = sheet(["bowl"], ["sayo"], actions=[{"prop": "bowl", "do": "hold", "who": "sayo"}])
    assert holds.infer(staged, "Sayo holds the bowl", WORDS) == []
    accepted = sheet(["bowl"], ["sayo"], layout={"bowl": "on the table beside her: she only looks at it"})
    assert holds.infer(accepted, "Sayo holds the bowl", WORDS) == []
    assert holds.infer(sheet(["mallet"], []), "Hold: mallet resting in the mortar, moonlight", WORDS) == []
    assert holds.infer(sheet(["bowl"], ["sayo"]), "the bowl holds rice", WORDS) == []


def test_a_bad_hold_or_give_is_a_problem_in_words():
    d = sheet(["bowl"], ["sayo", "tsumugi"], actions=[
        {"prop": "bowl", "do": "give", "who": "sayo", "to": "sayo", "at": 2.0, "until": 1.0},
        {"prop": "bowl", "do": "hold", "who": "akari"}])
    found = " ".join(dirn.problems(d))
    assert "give it to someone else" in found and "0 <= at < until" in found and "'akari' is not in the shot" in found
    assert holds.holders(sheet(["bowl"], ["sayo", "tsumugi"], actions=[
        {"prop": "bowl", "do": "give", "who": "sayo", "to": "tsumugi", "at": 1, "until": 2}])) == {"sayo", "tsumugi"}


def test_the_bowl_goes_from_her_hands_to_the_childs_and_they_hold_their_hands_out(proj):
    pl = planner.build(proj, "1-11", size=(320, 180))
    chars = {c["name"]: c for c in pl["characters"]}
    bowl = next(x for x in pl["props"] if x["kind"] == "bowl")
    assert bowl["held"][0]["do"] == "give" and len(bowl["motion"]) == pl["frames"]
    assert {c["figure"]["arms"] for c in chars.values()} == {"front"}       # both hold their hands out
    fps = pl["fps"]
    for t, who in ((0.0, "sayo"), (2.5, "sayo"), (3.7, "tsumugi"), (pl["frames"] / fps - 0.05, "tsumugi")):
        at = bowl["motion"][int(t * fps)]["at"]
        assert math.dist(at, planner.hand_spot(chars[who])) < 0.01, (t, who)
    mid = bowl["motion"][int(3.1 * fps)]["at"]                           # on its way, a little above the line
    line = [(planner.hand_spot(chars["sayo"])[i] + planner.hand_spot(chars["tsumugi"])[i]) / 2 for i in range(3)]
    assert mid[2] > line[2] and math.dist(mid[:2], line[:2]) < 0.15
    assert bowl["at"] == bowl["motion"][0]["at"] and "bowl" not in pl["cheated_out"]


def test_she_looks_at_the_bowl_where_it_is(proj):
    pl = planner.build(proj, "1-11", size=(320, 180))
    sayo = next(c for c in pl["characters"] if c["name"] == "sayo")
    bowl = next(x for x in pl["props"] if x["kind"] == "bowl")
    looked = planner.gaze_point("bowl", sayo, {}, {"bowl": bowl}, [0, -5, 1.5], frame=1)
    assert math.dist(looked[:2], planner.hand_spot(sayo)[:2]) < 0.01      # at her own hands, not the floor
    assert looked[2] < planner.head_point(sayo)[2]


def test_two_props_in_the_same_hands_go_one_to_each(proj):
    acting = proj.style_bible / "acting.json"
    data = json.loads(acting.read_text(encoding="utf-8"))
    data["shots"]["1-11"]["props"] = ["bowl", "rice"]
    data["shots"]["1-11"]["actions"] = [{"prop": "bowl", "do": "hold", "who": "sayo"},
                                       {"prop": "rice", "do": "hold", "who": "sayo"}]
    acting.write_text(json.dumps(data), encoding="utf-8")
    pl = planner.build(proj, "1-11", size=(320, 180))
    got = {x["kind"]: x["motion"][0]["at"] for x in pl["props"] if x.get("held")}
    assert set(got) == {"bowl", "rice"} and math.dist(got["bowl"], got["rice"]) > 0.1


def test_the_layout_check_finds_what_the_words_ask_and_the_3d_does_not_stage(proj):
    acting = proj.style_bible / "acting.json"
    data = json.loads(acting.read_text(encoding="utf-8"))
    assert lc.check(proj, shots=["1-11", "1-12"]) == []                 # staged: read from the beats, and 1-12's
    trace = {"prop": "bowl", "do": "trace", "who": "tsumugi", "at": 0.4, "until": 3.2}
    data["shots"]["1-12"]["actions"] = [trace]                          # no one holds it now in 1-12
    data["shots"]["1-11"]["layout"] = {}
    acting.write_text(json.dumps(data), encoding="utf-8")
    scenes = {"scenes": {"1A": {"shots": ["1-11", "1-12"]}}}
    (proj.style_bible / "scenes.json").write_text(json.dumps(scenes), encoding="utf-8")
    [carry] = lc.check(proj, shots=["1-12"])
    assert (carry.kind, carry.subject, carry.stops) == ("carry", "bowl", True) and "end of 1-11" in carry.message
    data["shots"]["1-12"]["layout"] = {"bowl": "she set it down on the boards before the cut"}
    acting.write_text(json.dumps(data), encoding="utf-8")
    [ok] = lc.check(proj, shots=["1-12"])
    assert ok.accepted and not ok.stops
    folder = work_dir(proj, settings(proj), "1-11")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "1-11.seen.json").write_text(json.dumps({"sky": 0.4, "sayo": 0.2, "facing": {"tsumugi": "back"}}))
    found = {(f.kind, f.subject): f for f in lc.check(proj, shots=["1-11"])}
    assert found[("unseen", "bowl")].stops                               # named, but the camera does not see it
    assert not found[("views", "tsumugi")].stops and "back view" in found[("views", "tsumugi")].message
    (folder / "1-11.seen.json").write_text(json.dumps({"sky": 0.4, "bowl": 0.004, "facing": {"sayo": "front"}}))
    assert lc.check(proj, shots=["1-11"]) == []


def test_words_that_put_a_prop_in_hands_with_no_hold_stop_a_finish(proj, capsys):
    from engine.cgi.cli import layout_cmd
    acting = proj.style_bible / "acting.json"
    data = json.loads(acting.read_text(encoding="utf-8"))
    data["shots"]["1-11"]["actions"] = [{"prop": "bowl", "do": "sway"}]     # it moves on its own: not held ...
    data["shots"]["1-11"]["beats"] = [{"t": 0.5, "who": "sayo", "emotion": "tenderness", "intensity": 0.4,
                                       "action": "she holds the bowl out to her"}]
    acting.write_text(json.dumps(data), encoding="utf-8")
    assert layout_cmd(proj, None, "1-11") == 0                           # ... a sway is staged by its own motion
    data["shots"]["1-11"]["actions"] = []
    data["shots"]["1-11"]["layout"] = {}
    acting.write_text(json.dumps(data), encoding="utf-8")
    capsys.readouterr()
    assert layout_cmd(proj, None, "1-11") == 0                           # read from the words: Sayo hands it over
    out = capsys.readouterr().out
    assert "bowl       give by sayo to tsumugi" in out and "(read from the description)" in out, out


def test_a_held_prop_is_no_continuity_finding_for_being_held(proj):
    found = [f for f in continuity.check(proj, 1) if f.rule == "props" and "held" in f.message]
    assert found == []


def test_a_prop_with_no_3d_model_is_a_note_and_clothes_and_black_frames_are_no_props(proj):
    [radio] = lc.check(proj, shots=["2-04"])
    assert (radio.kind, radio.subject, radio.stops) == ("unbuilt", "radio", False) and "props.py" in radio.message
    assert lc.check(proj, shots=["1-01", "5-14"]) == []                 # a black frame; a jacket she wears
    assert {"bowl", "mallet", "shoji"} <= lc.built()                    # read from the Blender builders' source


def test_the_arms_move_with_the_bowl_and_both_hold_it_for_a_moment(proj):
    pl = planner.build(proj, "1-11", size=(320, 180))
    chars = {c["name"]: c for c in pl["characters"]}
    bowl = next(x for x in pl["props"] if x["kind"] == "bowl")
    fps = pl["fps"]

    def wrists(who, t):
        c = chars[who]
        f = int(t * fps)
        return [figure.to_world(c["arms"][side][f][3:], c["at"], c["yaw"]) for side in ("L", "R")]

    def on_bowl(who, t, near=0.16):
        at = bowl["motion"][int(t * fps)]["at"]
        centre = [at[0], at[1], at[2] + planner.PROP_CENTRE["bowl"]]
        return all(math.dist(w, centre) < near for w in wrists(who, t))
    assert set(chars["sayo"]["arms"]) == {"L", "R"} and len(chars["sayo"]["arms"]["L"]) == pl["frames"]
    assert on_bowl("sayo", 0.5) and not on_bowl("tsumugi", 0.5)          # hers to begin with
    assert on_bowl("sayo", 3.1, 0.3) and on_bowl("tsumugi", 3.1, 0.3)    # a moment where both have it
    assert on_bowl("tsumugi", 5.0) and not on_bowl("sayo", 5.0)          # the child's after
    rest = figure.skeleton(chars["sayo"]["height"], 78, "standing")["joints"]
    assert math.dist(chars["sayo"]["arms"]["L"][-1][3:], rest["wrist_L"]) < 0.03   # her arms down again
    j = chars["sayo"]["figure"]["joints"]
    still = {s: {"along": [0.0, 0.0, -1.0], "palm": [0.0, 1.0, 0.0]} for s in body.SIDES}
    for f in range(0, pl["frames"], 7):                                  # the bones keep their lengths
        e, w = chars["sayo"]["arms"]["L"][f][:3], chars["sayo"]["arms"]["L"][f][3:]
        shoulder = body.at_frame(chars["sayo"], f, still)[0]["shoulder_L"]        # where her back has it now
        assert abs(math.dist(shoulder, e) - math.dist(j["shoulder_L"], j["elbow_L"])) < 0.005
        assert abs(math.dist(e, w) - math.dist(j["elbow_L"], j["wrist_L"])) < 0.005


def test_a_held_prop_her_body_would_hide_is_cheated_to_the_camera(proj):
    pl = planner.build(proj, "1-11", size=(320, 180))
    chars = {c["name"]: c for c in pl["characters"]}
    assert set(pl["presented"]) == {"tsumugi"}                           # seen from behind, holding it in front
    bowl = next(x for x in pl["props"] if x["kind"] == "bowl")
    end = bowl["motion"][-1]["at"]
    locs = [pl["camera"]["keys"][0]["loc"], pl["camera"]["keys"][-1]["loc"]]
    assert not any(planner.occludes(b, r, loc, end, 0.06) for b, r in planner.body_spheres(chars["tsumugi"])
                   for loc in locs)                                      # now the camera sees it
    assert "present" not in chars["sayo"]                                # she faces the camera: nothing to cheat
