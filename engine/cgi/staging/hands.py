"""Hands that do what the words say: where each hand is, which way its fingers point and its palm faces, and the
shape it makes, frame by frame. Plain geometry in metres; Blender (render/blender/anime.py) only builds the hand
and puts it there.

A layout artist draws the hands doing the thing: on the mallet's handle, under the rice, along the seam. The
stand-in's hands hung at its sides or sat on a prop as mittens, so 1-09 ("Sayo shapes the mochi") was a woman with
her arms down, and in 1-03 ("small hands dart in and turn the rice") there was no hand in the frame. The finish
paints what the 3D shows, so these became actions of the acting sheet, beside hold and give (acting/holds.py):

    {"prop": "mallet", "do": "strike", "who": "sayo", "at": 1.6}          her hands swing it: grip()
    {"prop": "rice", "do": "turn", "who": "tsumugi", "at": 0.7, "until": 1.5}    in, fold it over, out
    {"prop": "mochi", "do": "shape", "who": "sayo"}                         rolled between her palms
    {"prop": "bowl", "do": "trace", "who": "tsumugi", "at": 0.4, "until": 3.2}   a fingertip along its seam, the
                                                                            other hand holding it

A hand is a wrist, the way its fingers point (`along`) and the way its palm faces (`palm`), in one space (the
set's, or the figure's), and a shape (POSES). In its own space a hand points along +Z with its palm facing +Y, and
the thumb is at +X on the left hand and -X on the right.
"""
from __future__ import annotations

import math

SIZE = {"child": 1.0, "adult": 1.15, "old": 1.1}          # a hand's unit, as a share of the head height H: the
                                                           # hand is about half of it long
PALM = 0.25            # the palm's length, in hand units; its middle is half of this from the wrist
FINGERS = {            # each finger's place across the palm (towards the thumb is +), and its length
    "index": (0.075, 0.215), "middle": (0.025, 0.235), "ring": (-0.026, 0.215), "little": (-0.074, 0.17)}
POSES: dict[str, dict] = {   # how far each joint bends towards the palm, in degrees: (knuckle, middle, tip)
    "relaxed": {"index": (12, 18, 10), "middle": (16, 22, 12), "ring": (20, 26, 14), "little": (24, 28, 16),
                "thumb": "open"},
    "cup": {"index": (20, 26, 14), "middle": (22, 28, 15), "ring": (24, 30, 16), "little": (28, 32, 18),
            "thumb": "open"},
    "flat": {"index": (4, 6, 3), "middle": (4, 6, 3), "ring": (6, 8, 4), "little": (8, 10, 5), "thumb": "open"},
    "grip": {"index": (62, 82, 42), "middle": (66, 84, 44), "ring": (68, 84, 44), "little": (70, 82, 42),
             "thumb": "across"},
    "point": {"index": (6, 8, 5), "middle": (68, 88, 48), "ring": (72, 88, 48), "little": (72, 86, 46),
              "thumb": "across"},
}
WORK = ("turn", "shape", "trace", "present")               # actions of the hands on a prop, besides hold and give

Vec = list  # [x, y, z]


def band(age: float) -> str:
    return "child" if age < 13 else "old" if age >= 60 else "adult"


def unit(fig: dict) -> float:
    """The hand's unit in metres."""
    return SIZE[band(float(fig.get("age", 30)))] * float(fig["H"])


# ---------------------------------------------------------------- small vector helpers
def add(a, b, k: float = 1.0) -> Vec:
    return [a[i] + k * b[i] for i in range(3)]


def dot(a, b) -> float:
    return sum(a[i] * b[i] for i in range(3))


def cross(a, b) -> Vec:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def norm(a, fallback=(0.0, 0.0, 1.0)) -> Vec:
    n = math.sqrt(dot(a, a))
    return [x / n for x in a] if n > 1e-9 else list(fallback)


def lerp(a, b, t: float) -> Vec:
    return [a[i] + (b[i] - a[i]) * t for i in range(3)]


def smooth(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def square(along, palm) -> tuple[Vec, Vec]:
    """`along` a unit vector, `palm` made square to it (the palm's side is kept, the fingers' line wins)."""
    a = norm(along)
    p = add(palm, a, -dot(palm, a))
    if dot(p, p) < 1e-8:                                   # the palm along the fingers: any side square to them
        p = cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
    return a, norm(p)


# ---------------------------------------------------------------- the hand's own geometry
def finger(pose: str, name: str, side: str) -> list[Vec]:
    """A finger's joints in the hand's own space, in hand units: knuckle, middle joint, tip joint, tip."""
    sx = 1.0 if side == "L" else -1.0
    x, length = FINGERS[name]
    bends = POSES[pose][name]
    pts = [[sx * x, 0.0, PALM - (0.012 if name in ("index", "ring") else 0.03 if name == "little" else 0.0)]]
    angle, fan = 0.0, sx * x * (0.0 if pose in ("grip", "point") else 0.55)       # an open hand's fingers fan a little
    for share, bend in zip((0.44, 0.31, 0.25), bends):
        angle += math.radians(float(bend))
        step = length * share
        p = pts[-1]
        pts.append([p[0] + fan * step, p[1] + math.sin(angle) * step, p[2] + math.cos(angle) * step])
    return pts


def thumb(pose: str, side: str) -> list[Vec]:
    """The thumb's joints: from the palm's base, open beside the palm, or laid across it (a grip, a point)."""
    sx = 1.0 if side == "L" else -1.0
    if POSES[pose]["thumb"] == "across":
        return [[sx * 0.07, 0.01, 0.05], [sx * 0.125, 0.06, 0.13], [sx * 0.085, 0.115, 0.19], [sx * 0.02, 0.13, 0.215]]
    return [[sx * 0.07, 0.01, 0.045], [sx * 0.14, 0.03, 0.115], [sx * 0.165, 0.05, 0.18], [sx * 0.175, 0.065, 0.235]]


def fingertip(pose: str, side: str) -> Vec:
    """The pad of the index finger's tip in the hand's own space, in hand units."""
    return add(finger(pose, "index", side)[-1], [0.0, 0.02, 0.0])


def place(local, wrist, along, palm) -> Vec:
    """A point of the hand's own space (in metres) where the hand is."""
    a, p = square(along, palm)
    x = cross(p, a)
    return [wrist[i] + x[i] * local[0] + p[i] * local[1] + a[i] * local[2] for i in range(3)]


def wrist_for(point, local, along, palm) -> Vec:
    """The wrist that puts `local` (a point of the hand's own space, in metres) at `point`."""
    off = place(local, [0.0, 0.0, 0.0], along, palm)
    return [point[i] - off[i] for i in range(3)]


def palm_on(point, along, palm, k: float, thick: float = 0.05) -> Vec:
    """The wrist of a hand whose palm rests on `point`."""
    return wrist_for(point, [0.0, thick * k, 0.62 * PALM * k], along, palm)


# ---------------------------------------------------------------- what the hands do
def at_rest(fig: dict, side: str) -> dict:
    """A hand at rest, in the figure's space: on from the forearm, its palm in (or down, in a lap)."""
    j = fig["joints"]
    el, wr = j[f"elbow_{side}"], j[f"wrist_{side}"]
    along = norm(add(wr, el, -1.0))
    palm = [-1.0 if side == "L" else 1.0, 0.0, 0.0]
    if fig.get("arms") == "lap":
        along, palm = norm([along[0] * 0.5, -1.0, -0.12]), [0.0, 0.0, -1.0]
    along, palm = square(along, palm)
    return {"wrist": list(wr), "along": along, "palm": palm, "pose": "relaxed"}


def inward(facing, side: str) -> Vec:
    """The way a hand on `side` faces when it faces the other hand. facing: the way the figure looks (flat)."""
    left = [-facing[1], facing[0], 0.0]                    # the figure's left: facing turned a quarter to the left
    return [-x for x in left] if side == "L" else left


def on_side(shoulder, centre, gap: float, facing, side: str, k: float) -> dict:
    """A hand on its own side of a held prop: the palm to the prop and a little up, so it carries it."""
    n = norm(add(inward(facing, side), [0.0, 0.0, 0.45]))
    point = add(centre, inward(facing, side), -gap)
    reach = norm(add(point, shoulder, -1.0))               # on from the arm, but flatter: under it, not hanging
    along, n = square([reach[0], reach[1], 0.25 * reach[2]], n)
    return {"wrist": palm_on(point, along, n, k), "along": along, "palm": n, "pose": "cup"}


def under(shoulder, centre, drop: float, facing, side: str, k: float) -> dict:
    """A hand under a prop, palm up."""
    along, n = square(add(facing, inward(facing, side), 0.55), [0.0, 0.0, 1.0])
    return {"wrist": palm_on(add(centre, [0.0, 0.0, -drop]), along, n, k), "along": along, "palm": n, "pose": "cup"}


GRIP = {"R": 0.62, "L": 0.88}      # where each hand holds the mallet's handle, metres from the head's middle
HANDLE = 0.022                     # the handle's radius


def grip(head, axis, facing, side: str, k: float) -> dict:
    """A hand round the mallet's handle: `head` the mallet's head, `axis` the way the handle runs from it. The palm
    faces the other hand's side; the fingers go round the handle, square to it, forward or down."""
    n = norm(add(inward(facing, side), axis, -dot(inward(facing, side), axis)))
    along = cross(n, axis)
    if dot(along, add(facing, [0.0, 0.0, -0.7])) < 0:
        along = [-x for x in along]
    along, n = square(along, n)
    point = add(head, axis, GRIP[side])
    return {"wrist": wrist_for(point, [0.0, (0.055 * k + HANDLE), 0.24 * k], along, n), "along": along, "palm": n,
            "pose": "grip"}


SWING = {        # the mallet through a stroke: its grip's place from who swings it (ahead, up as a share of her
                 # height) and the handle's turn: the angle of the way from the head to the hands, from straight up
    "up": (0.32, 0.73, 140.0), "high": (0.27, 0.78, 152.0), "hit": (0.345, 0.55, 67.0), "rebound": (0.34, 0.57, 74.0)}
GRIP_MIDDLE = 0.78                 # the point of the handle SWING places: between the two hands


def swing_pose(key: str, at, facing, height: float) -> tuple[Vec, float]:
    """The point between the hands on the handle, and the handle's angle, for a key of the stroke."""
    ahead, up, angle = SWING[key]
    k = height / 1.45
    return [at[0] + facing[0] * ahead * k, at[1] + facing[1] * ahead * k, at[2] + up * height], angle


def swing_axis(angle: float, facing) -> Vec:
    """The handle's way from the mallet's head to the hands, leaning back towards who swings it."""
    a = math.radians(angle)
    return [-facing[0] * math.sin(a), -facing[1] * math.sin(a), math.cos(a)]


TURN_KEYS = (    # turning the rice: (share of the time, in towards the rice 0-1, up from it, palms: 0 down 1 in,
                 # how far apart). In between strikes, under its edge, fold it over, press, out.
    (0.0, 0.0, 0.05, 0.0, 1.0), (0.22, 0.95, 0.015, 0.35, 1.05), (0.42, 1.0, 0.035, 1.0, 0.75),
    (0.60, 1.05, 0.07, 1.0, 0.45), (0.76, 1.0, 0.025, 0.1, 0.6), (1.0, 0.0, 0.05, 0.0, 1.0))


def turn_rice(rice, who_at, share: float, side: str, k: float, radius: float, top: float, rim: float) -> dict:
    """A hand turning the rice in the mortar at `share` (0-1) of the move; before and after it waits at the rim.
    rice: the middle of its mound's foot; radius, top: how wide and high it is; rim: the mortar's rim, how far out."""
    share = max(0.0, min(1.0, share))
    j = max(i for i in range(len(TURN_KEYS)) if TURN_KEYS[i][0] <= share + 1e-9)
    a, b = TURN_KEYS[j], TURN_KEYS[min(j + 1, len(TURN_KEYS) - 1)]
    t = smooth((share - a[0]) / (b[0] - a[0])) if b[0] > a[0] else 0.0
    into, up, turned, apart = (a[i] + (b[i] - a[i]) * t for i in range(1, 5))
    away = norm([who_at[0] - rice[0], who_at[1] - rice[1], 0.0], (1.0, 0.0, 0.0))
    facing = [-away[0], -away[1], 0.0]
    out = rim - 0.02 + (radius * 0.55 - rim + 0.02) * into
    edge = add(rice, away, out)
    point = add(edge, inward(facing, side), -0.085 * apart)
    point[2] = rice[2] + top * (0.55 + 0.45 * into) + up + 0.05 * (1 - into)
    n = norm(add([0.0, 0.0, -(1.0 - turned)], inward(facing, side), turned + 0.12))
    along, n = square(add(facing, [0.0, 0.0, -0.35]), n)
    return {"wrist": palm_on(point, along, n, k), "along": along, "palm": n, "pose": "cup"}


SHAPE_RATE, SHAPE_ROUND = 0.9, 0.018      # rolling a ball between the palms: rounds a second, and how wide


def shape(centre, facing, t: float, side: str, k: float, radius: float) -> dict:
    """A ball of mochi rolled between the palms: the left hand under it, the right over it, going round."""
    a = math.tau * SHAPE_RATE * t
    left = side == "L"
    off = [(-0.35 if left else 1.0) * SHAPE_ROUND * x for x in (math.cos(a), math.sin(a), 0.0)]
    point = add(add(centre, off), [0.0, 0.0, (-1.0 if left else 1.0) * radius * 0.92])
    along, n = square(add([x * 0.75 for x in facing], inward(facing, side), 0.8), [0.0, 0.0, 1.0 if left else -1.0])
    return {"wrist": palm_on(point, along, n, k, 0.035), "along": along, "palm": n, "pose": "cup" if left else "flat"}


BOWL_WALL = ((0.035, 0.0), (0.05, 0.005), (0.068, 0.025), (0.077, 0.05), (0.078, 0.058))    # (radius, height): the
                                                                                           # bowl's outside (props.bowl)


def seam_point(bowl_at, turn_deg: float, u: float) -> tuple[Vec, Vec]:
    """A point of the bowl's first gold seam, u from its foot (0) to its rim (1), and the way out of the bowl there.
    The seam runs up the bowl's own -Y side; `turn_deg` is the bowl's turn about its own middle."""
    z = BOWL_WALL[1][1] + (BOWL_WALL[-1][1] - BOWL_WALL[1][1]) * max(0.0, min(1.0, u))
    r = BOWL_WALL[-1][0]
    for (r0, z0), (r1, z1) in zip(BOWL_WALL, BOWL_WALL[1:]):
        if z0 <= z <= z1:
            r = r0 + (r1 - r0) * (z - z0) / max(1e-9, z1 - z0)
            break
    a = math.radians(turn_deg)
    out = [math.sin(a), -math.cos(a), 0.0]
    return [bowl_at[0] + out[0] * r, bowl_at[1] + out[1] * r, bowl_at[2] + z], out


def trace(bowl_at, turn_deg: float, u: float, facing, k: float) -> dict:
    """The right hand with its index fingertip on the seam: it comes across the front of the bowl from its own side,
    the palm to the bowl."""
    tip, out = seam_point(bowl_at, turn_deg, u)
    across = inward(facing, "R")                           # from the right hand's side towards the left
    along, n = square(add(add(across, out, -0.25), [0.0, 0.0, -0.42]), [-x for x in out])
    local = [x * k for x in fingertip("point", "R")]
    return {"wrist": wrist_for(add(tip, out, 0.004), local, along, n), "along": along, "palm": n, "pose": "point"}


DISHES = ((-0.11, 0.055), (0.0, -0.055), (0.115, 0.06), (0.11, -0.065))     # where each dish stands on the tray
                                                                          # (props.tray): rice, fish, soup, pickles


def present(tray_at, turn_deg: float, facing, share: float, k: float) -> dict:
    """The right hand offering one dish after another: open, palm up, resting over each and moving on to the next."""
    n = len(DISHES)
    x = max(0.0, min(0.999, share)) * n
    i, t = int(x), smooth((x - int(x) - 0.65) / 0.35)      # two thirds of each dish's time still, then on
    a = math.radians(turn_deg)
    spots = [[tray_at[0] + math.cos(a) * u - math.sin(a) * v, tray_at[1] + math.sin(a) * u + math.cos(a) * v,
              tray_at[2] + 0.13] for u, v in DISHES]
    point = add(lerp(spots[i], spots[min(i + 1, n - 1)], t), facing, -0.06)    # short of it: the hand shows, not covers
    point[2] += 0.02 * math.sin(math.pi * t)
    along, n_ = square(add(add(facing, inward(facing, "R"), 0.35), [0.0, 0.0, -0.18]), [0.0, 0.0, 1.0])
    return {"wrist": palm_on(point, along, n_, k, 0.035), "along": along, "palm": n_, "pose": "flat"}


HUNG = {"lantern": 0.60}           # a prop carried by the cord it hangs from: the hand this far above its middle
CARRY = (0.34, 0.17, 0.62)         # where that hand is: ahead, to the right, up as a share of her height


def carry_spot(prop: str, at, facing, height: float) -> Vec:
    """Where a prop hangs from the right hand of someone carrying it by its cord."""
    k = height / 1.45
    right = inward(facing, "L")
    p = add(add(at, facing, CARRY[0] * k), right, CARRY[1] * k)
    return [p[0], p[1], at[2] + CARRY[2] * height - HUNG[prop]]


def carry(prop: str, prop_at, facing, k: float) -> dict:
    """The right hand closed round the cord."""
    along, n = square(add(facing, [0.0, 0.0, -0.25]), inward(facing, "R"))
    return {"wrist": wrist_for(add(prop_at, [0.0, 0.0, HUNG[prop]]), [0.0, 0.06 * k, 0.24 * k], along, n),
            "along": along, "palm": n, "pose": "grip"}


def trace_share(action: dict, t: float) -> float:
    """How far along the seam the finger is at `t` seconds, 0 (the foot) to 1 (the rim): slowly, and slower where
    the seam turns, halfway up."""
    t0, t1 = float(action.get("at", 0.0)), float(action["until"])
    x = max(0.0, min(1.0, (t - t0) / max(1e-6, t1 - t0)))
    return x - 0.35 * math.sin(math.tau * x) / math.tau


def problems(d) -> list[str]:
    """What is wrong with a sheet's hand work, in words."""
    out = []
    for a in d.actions:
        do, name = a.get("do"), f"{a.get('do')} {a.get('prop', '?')}"
        if do == "strike" and a.get("who") and a["who"] not in d.characters:
            out.append(f"{name}: {a['who']!r} is not in the shot {d.characters}")
        if do not in WORK:
            continue
        if a.get("who") not in d.characters:
            out.append(f"{name}: {a.get('who')!r} is not in the shot {d.characters}")
        timed = do in ("turn", "trace", "present")
        if timed and not 0 <= float(a.get("at", 0)) < float(a.get("until", -1)) <= d.seconds:
            out.append(f"{name}: needs 0 <= at < until <= {d.seconds}")
    return out
