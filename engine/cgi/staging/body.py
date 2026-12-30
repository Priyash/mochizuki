"""The skeleton: where every joint of a figure is on every frame, and how each bone has turned to get there.

A figure was a statue with separate tubes for arms: the arms and head moved and the body never did, so Sayo swung a
mallet with a back like a post, and at the elbow two tubes met end to end. A person moves from the hips. Here a
figure's joints (staging/figure.py, its bind pose) are driven by a few channels a frame,

    bend, twist, roll   the spine, degrees: forward, to her left, towards her left side; shared over three joints
    sink, back          the hips, metres: down (the knees bend, the feet stay) and back
    breath              0-1, the chest filling

and the arms and legs follow by two-bone IK: wrists where their work is, feet where they stand. deltas() turns two
sets of joints into each bone's rigid move from bind to frame, which the renderer gives to its armature; one skin
is weighted to the bones, so a sleeve bends at the elbow and a jacket creases at the waist.

Pure Python: planned, tested and rendered from the same numbers. Figure space: she faces -Y, her left is +X, Z up."""
from __future__ import annotations

import math

SIDES = ("L", "R")
BONES = {               # bone: (its parent, the joint it starts at, the joint it points to)
    "hips": ("", "pelvis", "waist"), "spine": ("hips", "waist", "chest"), "chest": ("spine", "chest", "neck"),
    "neck": ("chest", "neck", "head_base"), "head": ("neck", "head_base", "head_top"),
    **{f"upper_{s}": ("chest", f"shoulder_{s}", f"elbow_{s}") for s in SIDES},
    **{f"fore_{s}": (f"upper_{s}", f"elbow_{s}", f"wrist_{s}") for s in SIDES},
    **{f"hand_{s}": (f"fore_{s}", f"wrist_{s}", f"palm_{s}") for s in SIDES},
    **{f"thigh_{s}": ("hips", f"hip_{s}", f"knee_{s}") for s in SIDES},
    **{f"shin_{s}": (f"thigh_{s}", f"knee_{s}", f"ankle_{s}") for s in SIDES},
    **{f"foot_{s}": (f"shin_{s}", f"ankle_{s}", f"toe_{s}") for s in SIDES},
}
CHANNELS = ("bend", "twist", "roll", "sink", "back", "breath")
SHARE = (0.25, 0.60, 1.0)              # of the spine's turn, by the waist, the chest, the shoulders
KNEE_POLE = (0.0, -1.0, 0.15)          # knees bend forward

Vec = list[float]
Mat = list[list[float]]


def add(a, b, k: float = 1.0) -> Vec:
    return [a[i] + b[i] * k for i in range(3)]


def sub(a, b) -> Vec:
    return [a[i] - b[i] for i in range(3)]


def dot(a, b) -> float:
    return sum(a[i] * b[i] for i in range(3))


def cross(a, b) -> Vec:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def norm(a, other=(0.0, 0.0, 1.0)) -> Vec:
    n = math.sqrt(dot(a, a))
    return [x / n for x in a] if n > 1e-9 else list(other)


def mul(a: Mat, b: Mat) -> Mat:
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def turn(m: Mat, v) -> Vec:
    return [dot(m[i], v) for i in range(3)]


def transposed(m: Mat) -> Mat:
    return [[m[j][i] for j in range(3)] for i in range(3)]


ONE: Mat = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def about(axis, angle: float) -> Mat:
    """The turn of `angle` radians about a unit axis."""
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    t = 1 - c
    return [[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c]]


def onto(a, b) -> Mat:
    """The least turn that takes direction a to direction b."""
    a, b = norm(a), norm(b)
    c = max(-1.0, min(1.0, dot(a, b)))
    axis = cross(a, b)
    if dot(axis, axis) < 1e-14:
        if c > 0:
            return [row[:] for row in ONE]
        axis = cross(a, (1.0, 0.0, 0.0)) if abs(a[0]) < 0.9 else cross(a, (0.0, 1.0, 0.0))
    return about(norm(axis), math.acos(c))


def spine(ch: dict, share: float) -> Mat:
    """How far the back has turned by a joint that has `share` of it. +X turns up towards -Y: she bows forward."""
    b, w, r = (math.radians(float(ch.get(k, 0.0))) * share for k in ("bend", "twist", "roll"))
    return mul(about((0, 0, 1), w), mul(about((0, 1, 0), r), about((1, 0, 0), b)))


def _ik(top, end, upper: float, lower: float, pole) -> tuple[Vec, Vec]:
    """The middle joint of two bones from `top` to `end` (bent towards `pole`), and the end, no further than they go."""
    d = sub(end, top)
    dist = max(1e-6, math.sqrt(dot(d, d)))
    most, least = (upper + lower) * 0.998, abs(upper - lower) * 1.02 + 1e-4
    if not least <= dist <= most:
        dist2 = min(most, max(least, dist))
        end, dist = add(top, [x / dist for x in d], dist2), dist2
    way = norm(sub(end, top))
    along = (upper * upper - lower * lower + dist * dist) / (2 * dist)
    off = math.sqrt(max(0.0, upper * upper - along * along))
    side = add(pole, way, -dot(pole, way))
    return add(add(top, way, along), norm(side, (0.0, -1.0, 0.0)), off), list(end)


def joints(rest: dict, ch: dict, H: float, seated: bool = False, feet: dict | None = None) -> dict[str, Vec]:
    """The trunk's, head's and legs' joints for a frame's channels, from the figure's own (its bind pose). `feet`:
    the ankles' places when she walks. The arms are the plan's (its hands have work to do): they are carried along."""
    j = {k: list(map(float, v)) for k, v in rest.items()}
    move = [0.0, float(ch.get("back", 0.0)), -float(ch.get("sink", 0.0))]
    turns = [spine(ch, s) for s in SHARE]
    out = dict(j)
    out["pelvis"] = add(j["pelvis"], move)
    out["waist"] = add(out["pelvis"], turn(turns[0], sub(j["waist"], j["pelvis"])))
    out["chest"] = add(out["waist"], turn(turns[1], sub(j["chest"], j["waist"])))
    fill = 0.022 * H * float(ch.get("breath", 0.0))
    for k in ("neck", "shoulder_L", "shoulder_R"):
        out[k] = add(add(out["chest"], turn(turns[2], sub(j[k], j["chest"]))), (0.0, -0.35, 1.0), fill)
    out["head_base"] = add(out["neck"], turn(spine(ch, 0.8), sub(j["head_base"], j["neck"])))
    for s in SIDES:
        gone = sub(out[f"shoulder_{s}"], j[f"shoulder_{s}"])
        for k in ("elbow", "wrist"):
            out[f"{k}_{s}"] = add(j[f"{k}_{s}"], gone)
        hip = out[f"hip_{s}"] = add(j[f"hip_{s}"], move)
        thigh, shin = math.dist(j[f"hip_{s}"], j[f"knee_{s}"]), math.dist(j[f"knee_{s}"], j[f"ankle_{s}"])
        foot = (feet or {}).get(s)
        if foot is None and not any(abs(x) > 1e-6 for x in move):
            continue                                       # she stands, or sits, as the figure has her
        ankle = foot or j[f"ankle_{s}"]
        pole = sub(j[f"knee_{s}"], j[f"hip_{s}"]) if seated else KNEE_POLE
        out[f"knee_{s}"], at = _ik(hip, ankle, thigh, shin, pole)
        out[f"ankle_{s}"] = at
        out[f"toe_{s}"] = add(at, sub(j[f"toe_{s}"], j[f"ankle_{s}"]))
    return out


def bind(rest: dict, H: float) -> dict[str, Vec]:
    """The pose the skin is made and weighted in: the figure's own, with the arms held away from the body, so that a
    sleeve's cloth is never nearer to her ribs than to her arm."""
    j = {k: list(map(float, v)) for k, v in rest.items()}
    for s, sx in (("L", 1.0), ("R", -1.0)):
        way = norm((sx * 0.80, -0.05, -0.60))
        upper = math.dist(j[f"shoulder_{s}"], j[f"elbow_{s}"])
        fore = math.dist(j[f"elbow_{s}"], j[f"wrist_{s}"])
        j[f"elbow_{s}"] = add(j[f"shoulder_{s}"], way, upper)
        j[f"wrist_{s}"] = add(j[f"elbow_{s}"], way, fore)
        j[f"palm_{s}"] = add(j[f"wrist_{s}"], way, 0.25 * H)
    j["head_top"] = add(j["head_base"], (0.0, 0.0, 1.0), 0.8 * H)
    return j


def hand_frame(along, palm) -> Mat:
    """A hand's axes as columns: its thumb's side, its palm's way, its fingers' (staging/hands.py's own space)."""
    z = norm(along)
    y = norm(add(palm, z, -dot(palm, z)), (0.0, 1.0, 0.0))
    return transposed([cross(y, z), y, z])


def bind_hand(side: str) -> Mat:
    sx = 1.0 if side == "L" else -1.0
    return hand_frame((sx * 0.80, -0.05, -0.60), (-sx * 0.60, 0.0, -0.80))


def deltas(was: dict, now: dict, ch: dict, head=(0.0, 0.0, 0.0),
           palms: dict | None = None) -> dict[str, tuple[Mat, Vec]]:
    """Each bone's move from bind to a frame: (turn, place), a point of the bind pose p going to turn·p + place.
    head: her head's own pitch (up), yaw and roll, radians, in the figure's space (she looks where she looks however
    her back bends). palms: {side: [along, palm]} for the hands, in the figure's space."""
    turns: dict[str, Mat] = {"hips": spine(ch, SHARE[0]), "spine": spine(ch, SHARE[1]), "chest": spine(ch, SHARE[2])}
    pitch, yaw, roll = head
    turns["head"] = mul(about((0, 0, 1), yaw), mul(about((0, 1, 0), roll), about((1, 0, 0), -pitch)))
    for name in BONES:
        parent, a, b = BONES[name]
        if name in turns:
            continue
        side = name[-1]
        if name.startswith("hand_") and palms and palms.get(side):
            turns[name] = mul(hand_frame(*palms[side]), transposed(bind_hand(side)))
            continue
        base = turns[parent] if not name.startswith("thigh_") else ONE
        if name.startswith("foot_"):
            turns[name] = ONE
            continue
        if name.startswith("hand_"):
            turns[name] = base
            continue
        turns[name] = mul(onto(turn(base, sub(was[b], was[a])), sub(now[b], now[a])), base)
    return {n: (turns[n], sub(now[BONES[n][1]], turn(turns[n], was[BONES[n][1]]))) for n in BONES}


def step(phase: float, stride: float, lift: float) -> tuple[float, float]:
    """A walking foot (phase 0-1 of two steps) from under the hip: (ahead, up), metres. Half the time it stands and
    the body passes over it; then it swings forward."""
    phase %= 1.0
    if phase < 0.5:
        return stride * (0.25 - phase), 0.0
    t = (phase - 0.5) * 2
    k = t * t * (3 - 2 * t)
    return stride * (-0.25 + 0.5 * k), lift * math.sin(math.pi * t)


def eased(vals: list[float], reach: int) -> list[float]:
    """Smoothed over `reach` frames each way: a back has weight, it starts before the hand and settles after it."""
    if reach <= 0 or len(vals) < 2:
        return list(vals)
    w = [math.exp(-0.5 * (i / (0.5 * reach)) ** 2) for i in range(-reach, reach + 1)]
    n = len(vals)
    return [sum(w[i + reach] * vals[max(0, min(n - 1, f + i))] for i in range(-reach, reach + 1)) / sum(w)
            for f in range(n)]


def at_frame(c: dict, f: int, home: dict) -> tuple[dict[str, Vec], dict, dict]:
    """A character's joints, channels and palms on a frame (0-based), from the plan's entry: its figure, "body" (the
    channels), "feet" (a walk), "arms" and "hands" (their work). home: {side: hands.at_rest} for hands at rest."""
    fig, track = c["figure"], c.get("body") or {}
    ch = {k: v[min(f, len(v) - 1)] for k, v in track.items() if v}
    feet = c.get("feet")
    now = joints(fig["joints"], ch, fig["H"], fig["posture"] in ("kneeling", "seiza"), feet[f] if feet else None)
    palms = {}
    for s in SIDES:
        arm, hand = (c.get("arms") or {}).get(s), (c.get("hands") or {}).get(s)
        if arm:
            now[f"elbow_{s}"], now[f"wrist_{s}"] = list(arm[f][:3]), list(arm[f][3:])
        palms[s] = [hand["turn"][f][:3], hand["turn"][f][3:]] if hand else [home[s]["along"], home[s]["palm"]]
        now[f"palm_{s}"] = add(now[f"wrist_{s}"], norm(palms[s][0]), 0.25 * fig["H"])
    now["head_top"] = add(now["head_base"], (0.0, 0.0, 1.0), 0.8 * fig["H"])
    return now, ch, palms
