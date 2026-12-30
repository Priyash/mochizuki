"""The skeleton (staging/body.py) and the pounded rice (staging/dough.py): what moves, moves as a body does."""
from __future__ import annotations

import math

import pytest
from test_pipeline import copy_project

from engine import steps
from engine.cgi import plan as planner
from engine.cgi.staging import body, dough

LIMBS = (("shoulder", "elbow"), ("elbow", "wrist"), ("hip", "knee"), ("knee", "ankle"))


def _chars(pl: dict) -> dict:
    return {c["name"]: c for c in pl["characters"]}


def _joints(c: dict, frames: int) -> list[dict]:
    home = {s: {"along": [0.0, 0.0, -1.0], "palm": [0.0, 1.0, 0.0]} for s in body.SIDES}
    return [body.at_frame(c, f, home)[0] for f in range(frames)]


@pytest.mark.parametrize("shot", ["1-03", "1-04", "1-11", "1-14", "1-19"])
def test_bones_keep_their_length_and_nothing_jumps(tmp_path, shot):
    pl = planner.build(copy_project(tmp_path, scenes=True), shot)
    for c in _chars(pl).values():
        if not c.get("figure"):
            continue
        rest, track = c["figure"]["joints"], _joints(c, pl["frames"])
        for f, now in enumerate(track):
            for a, b in LIMBS:
                for s in body.SIDES:
                    was = math.dist(rest[f"{a}_{s}"], rest[f"{b}_{s}"])
                    assert math.dist(now[f"{a}_{s}"], now[f"{b}_{s}"]) == pytest.approx(was, abs=0.004), (a, s, f)
        for was, now in zip(track, track[1:]):
            assert max(math.dist(was[k], now[k]) for k in ("chest", "neck", "shoulder_L", "shoulder_R")) < 0.06


def test_the_back_goes_into_the_blow_and_the_reach(tmp_path):
    pl = planner.build(copy_project(tmp_path, scenes=True), "1-04")
    chars, hit = _chars(pl), round(1.6 * pl["fps"])
    sayo, girl = chars["sayo"]["body"], chars["tsumugi"]["body"]
    assert sayo["bend"][hit + 2] > 15 > 0 > min(sayo["bend"][:hit])            # bowed on the hit, arched before it
    assert sayo["sink"][hit + 2] > 0.01                                         # her knees give, her feet stay
    a, b = (_joints(chars["sayo"], hit + 3)[f] for f in (0, hit + 2))
    assert all(math.dist(a[f"ankle_{s}"], b[f"ankle_{s}"]) < 0.002 for s in body.SIDES)
    assert max(girl["bend"][round(2.1 * pl["fps"]):round(2.8 * pl["fps"])]) > 10    # she leans in to turn the rice
    assert min(girl["bend"][hit - 4:hit + 4]) < 3                                    # and is out of the way of the blow
    assert max(sayo["breath"]) > 0.9 and min(sayo["breath"]) < 0.1


def test_whoever_leans_leans_towards_the_other_and_who_walks_steps(tmp_path):
    proj = copy_project(tmp_path, scenes=True)
    c = _chars(planner.build(proj, "1-14"))["tsumugi"]
    assert abs(c["body"]["roll"][-1]) > 5 > 1.5 > abs(c["body"]["roll"][0])
    pl = planner.build(proj, "1-19")
    feet = _chars(pl)["sayo"]["feet"]
    apart = [f["L"][1] - f["R"][1] for f in feet]
    assert max(apart) > 0.05 and min(apart) < -0.05                             # one foot passes the other
    assert max(f["L"][2] for f in feet) - min(f["L"][2] for f in feet) > 0.02   # and is lifted to do it


def test_a_bones_move_takes_its_ends_where_the_joints_are(tmp_path):
    c = _chars(planner.build(copy_project(tmp_path, scenes=True), "1-04"))["sayo"]
    was = body.bind(c["figure"]["joints"], c["figure"]["H"])
    home = {s: {"along": [0.0, 0.0, -1.0], "palm": [0.0, 1.0, 0.0]} for s in body.SIDES}
    now, ch, palms = body.at_frame(c, 40, home)
    moves = body.deltas(was, now, ch, palms=palms)
    for bone in ("upper_L", "fore_R", "thigh_L", "shin_R", "hand_L"):
        turn, place = moves[bone]
        for joint in body.BONES[bone][1:]:
            assert math.dist(body.add(body.turn(turn, was[joint]), place), now[joint]) < 0.01, (bone, joint)


def _rice(pl: dict) -> tuple[dict, list[dict]]:
    w = next(x for x in pl["props"] if x["kind"] == "rice")["work"]
    return w, dough.states(w["frames"], w["fps"], w["touch"], w["turns"])


def test_the_mallet_never_goes_through_the_rice_and_leaves_its_print(tmp_path):
    pl = planner.build(copy_project(tmp_path, scenes=True), "1-04")
    w, states = _rice(pl)
    still = dough.volume(dough.points(states[0]))
    pressed = 0
    for s, c in zip(states, w["touch"]):
        pts = dough.points(s)
        if s["fold"] == 0:
            assert dough.volume(pts) == pytest.approx(still, rel=0.12)          # moved aside, not gone
        if c is None or s["keep"] < 1.0:
            continue
        pressed += 1
        top = [p for p in pts[:1 + dough.RINGS * dough.AROUND]
               if math.hypot(p[0] - c["c"][0], p[1] - c["c"][1]) < dough.HEAD_R * 0.7]
        cx, cy, cz = c["c"]
        nx, ny, nz = c["n"]
        for x, y, z in top:
            floor = dough.floor_at(math.hypot(x, y)) + dough.LEFT_UNDER
            assert z <= max(floor, cz - ((x - cx) * nx + (y - cy) * ny) / nz) + 0.004
        assert max(p[2] for p in pts) > cz + 0.05                               # it has risen round the mallet
    assert pressed >= 6
    hit = round(1.6 * pl["fps"])
    assert max(s["pull"] for s in states[hit:hit + 14]) > 0.03                  # it clings as the mallet lifts
    assert states[hit + 14]["keep"] > 0.5                                       # and the print stays
    end = round(2.95 * pl["fps"]) + 1
    assert states[end]["mark"] is None and states[end]["seed"] != states[hit + 14]["seed"]      # folded: fresh


def test_the_rice_folds_and_does_not_jump_and_the_porch_feels_the_blow(tmp_path):
    proj = copy_project(tmp_path, scenes=True)
    pl = planner.build(proj, "1-03")
    _, states = _rice(pl)
    assert max(s["fold"] for s in states) == 1.0
    shapes = [dough.points(s) for s in states[:50]]
    assert max(math.dist(p, q) for a, b in zip(shapes, shapes[1:]) for p, q in zip(a, b)) < 0.1
    n = len(shapes[0])
    assert all(0 <= i < n for f in dough.faces() for i in f)
    lantern = next(x for x in planner.build(proj, "1-04")["props"] if x["kind"] == "lantern")
    tilt = [abs(m["rot"][1]) for m in lantern["motion"]]
    assert max(tilt[:38]) == 0 and 0.5 < max(tilt) < 5
    assert "sticky mass" in steps.work_line(proj, proj.shot("1-04"), {"rice": 0.01, "mallet": 0.02})
