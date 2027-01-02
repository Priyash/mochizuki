"""One shot, fully decided: the JSON file Blender builds and renders, and nothing else.

    build(p, shot_id, preview=False) -> dict

folds together the acting sheet (direction), the scene's set (style_bible/sets.json), the
light (palette), the camera (layout), the props' motion and the faces (timing, capture,
retarget). Every number Blender needs is in the plan, so a shot renders the same every time
and the whole decision can be read, diffed and tested without Blender.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from ..audio import dialogue
from ..generators import GUIDES, MASKS, seed_for
from ..project import SETS_FILE
from .acting import direction as dirn
from .acting import holds, retarget, timing
from .acting.capture import Track, resample, smooth
from .config import by_chapter, settings, work_dir
from .staging import body, costume, dough, figure, hands, layout, palette

POSTURE_HEAD = {"standing": 0.9, "walking": 0.9, "kneeling": 0.54, "seiza": 0.52}   # eye height / body height
POSTURE_HANDS = {"standing": 0.55, "walking": 0.55, "kneeling": 0.36, "seiza": 0.34}

PROP_CENTRE = {"mortar": 0.4, "mallet": 0.0, "bowl": 0.03, "lantern": 0.0, "rice": 0.04, "cushion": 0.04,
               "tray": 0.03, "dumplings": 0.12, "pampas": 0.5, "mochi": 0.0}
PROP_FRAME = {"mortar": 1.1, "bowl": 0.2, "lantern": 0.5, "rice": 0.45, "cushion": 0.7, "tray": 0.45,
              "dumplings": 0.38, "pampas": 1.2, "mallet": 0.9, "hearth": 1.2, "mochi": 0.3}   # the whole thing
CAMERA_HOME = (0.0, -3.2, 1.0)          # where a camera stands to look at something far away (the moon)
CROWD_SPACING = 0.9


def load_sets(p) -> dict:
    f = p.style_bible / SETS_FILE
    return json.loads(f.read_text(encoding="utf-8")).get("sets", {}) if f.exists() else {}


def set_for(p, scene: str) -> dict:
    sets = load_sets(p)
    return sets.get(scene) or sets.get("_default") or {"front_yaw": 0, "pieces": [], "props": {}, "marks": {},
                                                       "vista": [0, 20, 3]}


def _add(a, b, k=1.0):
    return [a[i] + k * b[i] for i in range(3)]


# ---------------------------------------------------------------- characters
def costume_words(p) -> dict:
    """The words the finish is given for each person and thing (engines.ai_finish.who): the costume's, whose
    sleeves the 3D stand-in follows (staging/costume.py)."""
    finish = (p.config.get("engines") or {}).get("ai_finish") or {}
    who = finish.get("who")
    return who if isinstance(who, dict) else {}


def character_entries(p, cfg: dict, d, chapter: int, the_set: dict) -> list[dict]:
    """Who is in the shot, where, in what posture, and as what: a model file if there is one, else a
    procedural anime figure (engine/cgi/staging/figure.py) whose joints the camera and eyelines use."""
    out = []
    for i, name in enumerate(d.characters):
        spec = cfg["characters"].get(name, {})
        mark = d.marks.get(name) or the_set.get("marks", {}).get(name)
        if mark is None:                                   # no mark yet: stand side by side, facing the front
            mark = {"at": [(i - (len(d.characters) - 1) / 2) * CROWD_SPACING, 0, 0], "yaw": 0}
        posture = d.posture.get(name) or mark.get("posture") or "standing"
        height = by_chapter(spec.get("height_m", {}), chapter, 1.5)
        model = by_chapter(spec.get("model", {}), chapter, "") or ""
        model_path = (p.root / model) if model else None
        has_model = bool(model_path and model_path.exists())
        look = dict(by_chapter(spec.get("look", {}), chapter, {}) or {})
        if "sleeve" not in look:                           # the costume's words say how long it is (look.sleeve wins)
            reach = costume.sleeve_reach(costume.costume_line(costume_words(p), name, chapter))
            if reach is not None:
                look["sleeve"] = reach
        look.update(mark.get("look") or {})                # what she wears in this scene (formal dress)
        fig = None
        stand_in = cfg.get("stand_in", "anime")
        if not spec.get("procedural") and not has_model and stand_in == "anime":
            framed = d.camera.subject == f"{name}:hands" and posture in ("standing", "walking")
            busy = name in holds.holders(d) or any(
                a.get("who") == name and a.get("do") in (*hands.WORK, "strike") for a in d.actions)
            arms = "front" if framed or busy else ""     # hands in front: they hold something
            fig = figure.skeleton(height, float(look.get("age", 30)), posture, arms=arms)
        out.append({"name": name, "at": list(mark["at"]), "yaw": float(mark.get("yaw", 0)), "posture": posture,
                    "height": height, "colour": spec.get("colour", [0.5, 0.5, 0.5]),
                    "hair": spec.get("hair", [0.1, 0.1, 0.1]),
                    "procedural": spec.get("procedural", ""),
                    "model": str(model_path) if has_model else "",
                    "model_wanted": model, "face_names": spec.get("face_names", {}),
                    "eye_height_m": spec.get("eye_height_m", {}), "look": look, "figure": fig,
                    "stand_in": stand_in, "path": mark.get("walk") or {}})
    return out


STEPS_A_SECOND, STEP_RISE = 1.7, 0.012      # a slow walk's bob


def walk_motion(props: dict, chars: dict, frames: int, fps: int) -> None:
    """Someone who walks through the shot ("walk": {"from": [x, y, z], "to": [x, y, z]} on their mark, whose "at" is
    where the camera and their eyelines have them, the middle): c["walk"], where they are at each frame, with the
    small rise of each step. What they hold goes with them."""
    for c in chars.values():
        path = c.pop("path", None)
        if not path:
            continue
        a, b = list(path["from"]), list(path["to"])
        track = []
        for f in range(frames):
            p = [a[i] + (b[i] - a[i]) * f / max(1, frames - 1) for i in range(3)]
            p[2] += STEP_RISE * abs(math.sin(math.pi * STEPS_A_SECOND * f / fps))
            track.append([round(x, 4) for x in p])
        c["walk"] = track
        pace = [(b[i] - a[i]) * fps / max(1, frames - 1) for i in range(3)]          # metres a second
        go = _turned(pace, c["yaw"])
        speed = math.hypot(go[0], go[1])
        if c.get("figure") and speed > 0.05:
            j, H = c["figure"]["joints"], c["figure"]["H"]
            way = [go[0] / speed, go[1] / speed]
            stride = speed * 2 / STEPS_A_SECOND
            c["feet"] = []
            for f in range(frames):
                rise = track[f][2] - (a[2] + (b[2] - a[2]) * f / max(1, frames - 1))
                foot = {}
                for side, half in (("L", 0.0), ("R", 0.5)):
                    ahead, up = body.step(f / fps * STEPS_A_SECOND / 2 + half, stride, 0.22 * H)
                    an = j[f"ankle_{side}"]
                    foot[side] = [round(an[0] + way[0] * ahead, 4), round(an[1] + way[1] * ahead, 4),
                                  round(an[2] + up - rise, 4)]
                c["feet"].append(foot)
        for pr in props.values():
            if any(h.get("who") == c["name"] for h in pr.get("held") or []) and pr.get("motion"):
                pr["motion"] = [{**m, "at": [round(m["at"][i] + track[f][i] - c["at"][i], 4) for i in range(3)]}
                                for f, m in enumerate(pr["motion"])]
                pr["at"] = list(pr["motion"][0]["at"])


def mark_entry(cfg: dict, name: str, mark: dict, chapter: int) -> dict:
    """Someone standing on their mark, in the shot or not: enough for eyelines and continuity."""
    spec = cfg["characters"].get(name, {})
    return {"name": name, "at": list(mark["at"]), "yaw": float(mark.get("yaw", 0)),
            "posture": mark.get("posture", "standing"), "height": by_chapter(spec.get("height_m", {}), chapter, 1.5),
            "procedural": spec.get("procedural", "")}


def head_point(c: dict) -> list[float]:
    """Where the eyes are. A character's measured eye heights (config cgi.characters.<name>.eye_height_m,
    by posture) win over the anime-proportion defaults."""
    if c.get("procedural") == "lantern":
        return [c["at"][0], c["at"][1], c["at"][2] + 1.1]
    if c.get("figure"):
        return figure.to_world(c["figure"]["eyes"], c["at"], c["yaw"])
    eye = (c.get("eye_height_m") or {}).get(c["posture"])
    z = eye if eye else c["height"] * POSTURE_HEAD.get(c["posture"], 0.9)
    return [c["at"][0], c["at"][1], c["at"][2] + z]


def hands_point(c: dict) -> list[float]:
    if c.get("figure"):
        return figure.to_world(c["figure"]["hands"], c["at"], c["yaw"])
    f = layout.facing_vec(c["yaw"])
    reach = 0.28 * c["height"] / 1.45
    return [c["at"][0] + f[0] * reach, c["at"][1] + f[1] * reach,
            c["at"][2] + c["height"] * POSTURE_HANDS.get(c["posture"], 0.55)]


def prop_at(pr: dict, frame: int | None = None) -> list[float]:
    """Where a prop is at `frame` (1-based): its motion's, if it moves (a held bowl goes where the hands go)."""
    motion = pr.get("motion")
    if motion and frame is not None:
        return list(motion[max(0, min(len(motion) - 1, frame - 1))]["at"])
    return list(pr["at"])


def gaze_point(gaze: str, me: dict, chars: dict, props: dict, cam: list[float],
               frame: int | None = None) -> list[float] | None:
    h = head_point(me)
    f = layout.facing_vec(me["yaw"])
    if not gaze:
        return None
    if gaze == "camera":
        return list(cam)
    if gaze == "up":
        return [h[0] + f[0] * 2, h[1] + f[1] * 2, h[2] + 2.2]
    if gaze == "down":
        return [h[0] + f[0] * 0.6, h[1] + f[1] * 0.6, h[2] - 0.8]
    if gaze == "away":
        return [h[0] - f[1] * 2, h[1] + f[0] * 2, h[2]]
    if gaze in chars:
        return head_point(chars[gaze])
    if gaze in props:
        at = prop_at(props[gaze], frame)
        return [at[0], at[1], at[2] + PROP_CENTRE.get(gaze, 0.05)]
    return None


def head_angles_to(me: dict, target: list[float]) -> tuple[float, float]:
    """Yaw and pitch (radians, relative to the body's facing) that point the face at `target`."""
    h = head_point(me)
    v = [target[i] - h[i] for i in range(3)]
    face = math.radians(me["yaw"])
    world_yaw = math.atan2(v[0], -v[1])
    rel = (world_yaw - face + math.pi) % (2 * math.pi) - math.pi
    pitch = math.atan2(v[2], math.hypot(v[0], v[1]) or 1e-6)
    return rel, pitch


def gaze_curves(d, me: dict, chars: dict, props: dict, cam: list[float], frames: int, fps: int) -> dict:
    """head.yaw / head.pitch / eyes.yaw / eyes.pitch per frame: the head turns most of the way and the
    eyes lead it, as people (and good animation) do."""
    keys_h, keys_p = [(0, 0.0)], [(0, 0.0)]
    for b in sorted((b for b in d.beats if b.who in ("", me["name"])), key=lambda b: b.t):
        f0 = timing.seconds_to_frame(b.t, fps)
        tgt = gaze_point(b.gaze, me, chars, props, cam, f0 + int(0.3 * fps))   # where it is as the look lands
        if tgt is None:
            continue
        yaw, pitch = head_angles_to(me, tgt)
        keys_h += [(f0, keys_h[-1][1]), (f0 + int(0.3 * fps), max(-1.05, min(1.05, yaw)))]
        keys_p += [(f0, keys_p[-1][1]), (f0 + int(0.3 * fps), max(-0.7, min(0.7, pitch)))]
    yaw_c = timing.ease_curve(frames, keys_h)
    pitch_c = timing.ease_curve(frames, keys_p)
    lead = int(0.12 * fps)                                 # the eyes arrive a few frames before the head
    eyes_y = [yaw_c[min(frames - 1, f + lead)] - yaw_c[f] * 0.65 for f in range(frames)]
    eyes_p = [pitch_c[min(frames - 1, f + lead)] - pitch_c[f] * 0.65 for f in range(frames)]
    return {"head.yaw": [y * 0.65 for y in yaw_c], "head.pitch": [x * 0.65 for x in pitch_c],
            "eyes.yaw": eyes_y, "eyes.pitch": eyes_p}


MOUTHS = ("Fcl_MTH_A", "Fcl_MTH_I", "Fcl_MTH_U", "Fcl_MTH_E", "Fcl_MTH_O")


def talking(manifest: dict | None, who: str, frames: int, language: str | None = None) -> dict:
    """This character's lip-sync curves in the shot (from cgi voices), summed over their on-screen lines,
    for `language` (default: the primary one, whose curves every manifest has)."""
    out: dict = {}
    for ln in (manifest or {}).get("lines", []):
        if ln["who"] != who or not ln.get("on_screen", True):
            continue
        mouths = (ln.get("mouths") or {}).get(language) if language else None
        for ch, vals in (mouths or ln["mouth"]).items():
            row = out.setdefault(ch, [0.0] * frames)
            for i in range(min(frames, len(vals))):
                row[i] = max(row[i], vals[i])
    return out


def overlay_talk(channels: dict, talk: dict) -> dict:
    """The voice drives the mouth while someone speaks; the feeling still shows around it. For Akari
    the voice is light: its glow pulses as it speaks."""
    if not talk:
        return channels
    voice = talk.get("voice", [])
    if "akari.glow" in channels:
        channels["akari.glow"] = [g + 0.6 * (voice[i] if i < len(voice) else 0.0)
                                  for i, g in enumerate(channels["akari.glow"])]
        return channels
    n = len(next(iter(channels.values()))) if channels else len(voice)
    speaking = [i < len(voice) and voice[i] > 0.18 for i in range(n)]
    for ch in MOUTHS:
        base = channels.get(ch, [0.0] * n)
        flap = talk.get(ch, [0.0] * n)
        channels[ch] = [flap[i] if speaking[i] else base[i] for i in range(n)]
    for ch in ("Fcl_MTH_Joy", "Fcl_MTH_Sorrow", "Fcl_MTH_Angry", "Fcl_MTH_Surprised"):
        if ch in channels:
            channels[ch] = [v * (0.6 if speaking[i] else 1.0) for i, v in enumerate(channels[ch])]
    return channels


def face_track(p, cfg: dict, d, me: dict, frames: int, fps: int, gaze: dict, shot_dir: Path,
               talk: dict | None = None) -> dict:
    """Per-frame face channels for one character: a captured performance if there is one
    (media/cgi/<shot>/face-<name>.json, from `cgi capture`), with the anime layer from the
    beats on top; else the beats alone. Returns {channel: [values]}."""
    curves = timing.emotion_curves(d.beats, frames, fps, dirn.EMOTIONS, me["name"])
    thoughts = [b.t for b in d.beats if b.who in ("", me["name"])]
    blink = timing.blinks(frames, fps, seed_for(d.shot + me["name"]), cfg["blinks_per_minute"], thoughts, curves)
    if me.get("procedural") == "lantern":
        wob = timing.wobble(frames, fps, seed_for(d.shot + "bob"), 0.03)
        tr = retarget.lantern_channels(curves, frames, wob)
        return {**overlay_talk({n: tr.channel(n) for n in tr.names}, talk or {}), "_source": "beats"}
    emo = retarget.emotion_face(curves, blink)
    captured = shot_dir / f"face-{me['name']}.json"
    source = "beats"
    if captured.exists():
        cap = Track.load(captured)
        cap = resample(smooth(cap), fps, frames)
        mapped = retarget.map_capture(cap)
        anime = Track(emo.fps, [n for n in emo.names if n.startswith("anime.")],
                      [[row[emo.names.index(n)] for n in emo.names if n.startswith("anime.")] for row in emo.values])
        tr = retarget.combine(mapped, anime)
        source = "capture"
    else:
        tr = emo
    channels: dict[str, Any] = {n: tr.channel(n) for n in tr.names}
    if source == "beats":
        channels.update(gaze)
    on = cfg["character_step"]
    for n, vals in channels.items():
        if n.startswith("Fcl_EYE_Close"):
            continue                                       # blinks stay on ones: snappy
        channels[n] = [v[0] for v in timing.timed(vals, {1: "ones", 2: "twos", 3: "threes"}.get(on, "twos"))]
    if source == "beats":                                  # a captured face has its own
        channels = retarget.micro(channels, curves, frames, fps, seed_for(d.shot + me["name"] + "micro"))
    channels = overlay_talk(channels, talk or {})
    if me.get("face_names"):
        channels = {me["face_names"].get(n, n): v for n, v in channels.items()}
    channels["_source"] = source + ("+voice" if talk else "")
    return channels


# ---------------------------------------------------------------- props and their motion
def mallet_motion(frames: int, fps: int, strikes: list[float]) -> list[dict]:
    """The mallet's head (origin) and tilt on every frame: lifted, a little higher (anticipation),
    a fall on ones that accelerates, the hit held, a small rebound, then a slow lift."""
    up = {"at": [0.26, 0.0, 1.06], "rot": [0, 38, 0]}         # the handle leans towards whoever swings (+X)
    high = {"at": [0.31, 0.0, 1.14], "rot": [0, 30, 0]}
    hit = {"at": [-0.04, 0.0, 0.5], "rot": [0, 72, 0]}          # its lower end in the middle of the rice
    rebound = {"at": [-0.01, 0.0, 0.57], "rot": [0, 67, 0]}
    keys: list[tuple[int, dict, str]] = [(0, up, "ease")]
    for t in sorted(strikes):
        fi = timing.seconds_to_frame(t, fps)
        keys += [(max(1, fi - 9), high, "ease"), (fi, hit, "fall"), (fi + 3, hit, "hold"),
                 (fi + 9, rebound, "ease"), (fi + 30, up, "ease")]
    keys = sorted(((f, k, how) for f, k, how in keys), key=lambda x: x[0])
    out: list[dict[str, Any]] = []
    for f in range(frames):
        prev = max((k for k in keys if k[0] <= f), key=lambda k: k[0])
        nxt = min((k for k in keys if k[0] > f), key=lambda k: k[0], default=None)
        if nxt is None:
            pose = prev[1]
        else:
            t = (f - prev[0]) / (nxt[0] - prev[0])
            k = t * t if nxt[2] == "fall" else (0.0 if nxt[2] == "hold" else timing.ease(t, 0.8))
            pose = {key: [prev[1][key][i] + (nxt[1][key][i] - prev[1][key][i]) * k for i in range(3)]
                    for key in ("at", "rot")}
        out.append({"frame": f + 1, "at": [round(x, 4) for x in pose["at"]], "rot": [round(x, 3) for x in pose["rot"]]})
    vals = [o["at"] + o["rot"] for o in out]
    stepped = timing.mixed(vals, fast=0.06)
    return [{"frame": i + 1, "at": v[:3], "rot": v[3:]} for i, v in enumerate(stepped)]


def swing_motion(props: dict, chars: dict, d, frames: int, fps: int) -> list[str]:
    """The mallet through the strokes of whoever swings it (a strike with a "who"): lifted over the mortar at her
    arms' reach, a little higher (anticipation), down on ones, held on the hit, a small rebound. Its handle runs
    back to her hands (staging/hands.py SWING), and her hands stay on it (arm_motion). Without a "who" it moves by
    itself (mallet_motion), as an insert of the mortar may show it. Returns who swings."""
    pr = props.get("mallet")
    acts = [a for a in d.actions if a.get("prop") == "mallet" and a.get("do") == "strike" and a.get("who") in chars]
    if pr is None or not acts:
        return []
    c = chars[acts[0]["who"]]
    facing = list(layout.facing_vec(c["yaw"]))
    keys: list[tuple[int, str, str]] = [(0, "up", "ease")]
    for t in sorted(float(a["at"]) for a in acts):
        fi = timing.seconds_to_frame(t, fps)
        keys += [(max(1, fi - 9), "high", "ease"), (fi, "hit", "fall"), (fi + 3, "hit", "hold"),
                 (fi + 9, "rebound", "ease"), (fi + 26, "up", "ease")]
    keys.sort(key=lambda x: x[0])
    vals: list[list[float]] = []
    for f in range(frames):
        prev = max((k for k in keys if k[0] <= f), key=lambda k: k[0])
        nxt = min((k for k in keys if k[0] > f), key=lambda k: k[0], default=None)
        g0, a0 = hands.swing_pose(prev[1], c["at"], facing, c["height"])
        k = 0.0
        g1, a1 = g0, a0
        if nxt is not None:
            t = (f - prev[0]) / (nxt[0] - prev[0])
            k = t * t if nxt[2] == "fall" else (0.0 if nxt[2] == "hold" else timing.ease(t, 0.8))
            g1, a1 = hands.swing_pose(nxt[1], c["at"], facing, c["height"])
        vals.append([*hands.lerp(g0, g1, k), a0 + (a1 - a0) * k])
    turn = math.degrees(math.atan2(-facing[1], -facing[0]))
    motion: list[dict[str, Any]] = []
    for i, v in enumerate(timing.mixed(vals, fast=0.06)):
        axis = hands.swing_axis(v[3], facing)
        head = hands.add(v[:3], axis, -hands.GRIP_MIDDLE)
        motion.append({"frame": i + 1, "at": [round(x, 4) for x in head], "rot": [0.0, round(v[3], 3), round(turn, 3)],
                       "axis": [round(x, 5) for x in axis]})
    pr.update(motion=motion, at=[*motion[0]["at"]], rot=[*motion[0]["rot"]])
    return [c["name"]]


MOCHI_AHEAD = 0.05       # a ball of mochi being shaped is held this far ahead of the wrists at rest


def _give(k: float) -> list[float]:
    """A soft ball pressed by `k` of its height, as wide as that makes it: it keeps its volume."""
    return [round((1 - k) ** -0.5, 4), round((1 - k) ** -0.5, 4), round(1 - k, 4)]


def work_motion(props: dict, chars: dict, d, frames: int, fps: int) -> None:
    """What hand work does to its prop: mochi goes round between the palms that shape it; the mound of rice lifts
    and turns over as it is folded; a bowl whose seam is traced turns that seam to the camera's side."""
    for a in d.actions:
        pr, c = props.get(a.get("prop", "")), chars.get(a.get("who", ""))
        if a.get("do") not in hands.WORK or pr is None or c is None:
            continue
        if a["do"] == "shape":
            at = hands.add(hands_point(c), layout.facing_vec(c["yaw"]), MOCHI_AHEAD)
            pr["motion"] = [{"frame": f + 1, "at": [round(x, 4) for x in at],
                             "rot": [0.0, round(6 * math.sin(math.tau * hands.SHAPE_RATE * f / fps), 2),
                                     round(-120.0 * hands.SHAPE_RATE * f / fps, 2)],
                             "scale": _give(0.10 * math.sin(2 * math.tau * hands.SHAPE_RATE * f / fps))}
                            for f in range(frames)]
            pr["at"] = list(at)
        elif a["do"] == "turn":
            rest, base = pr.get("motion"), list(pr["at"])
            t0, t1 = float(a.get("at", 0)), float(a["until"])
            if a["prop"] == "rice":                        # soft: it folds (rice_work), it is not tipped
                continue
            away = math.degrees(math.atan2(c["at"][1] - base[1], c["at"][0] - base[0]))
            motion = rest or [{"frame": f + 1, "at": list(base), "rot": [0.0, 0.0, 0.0]} for f in range(frames)]
            for f in range(frames):
                x = (f / fps - t0) / (t1 - t0)
                if 0.22 < x < 0.8:                         # lifted by its near edge, over, and pressed down again
                    up = math.sin(math.pi * (x - 0.22) / 0.58)
                    motion[f] = {"frame": f + 1, "at": [base[0], base[1], round(base[2] + 0.028 * up, 4)],
                                 "rot": [0.0, round(-24.0 * up, 2), round(away, 2)]}
                else:
                    motion[f] = {**motion[f], "rot": [0.0, motion[f]["rot"][1], round(away, 2)]}
            pr["motion"] = motion


def rice_work(props: dict, chars: dict, d, frames: int, fps: int) -> None:
    """What the rice in the mortar goes through (staging/dough.py): where the mallet's end is on each frame, as it is
    staged, and when hands fold it over, and from which side."""
    rice, mallet = props.get("rice"), props.get("mallet")
    if rice is None:
        return
    touch = dough.contacts(rice["at"], (mallet or {}).get("motion") or [])
    turns = []
    for a in d.actions:
        c = chars.get(a.get("who", ""))
        if a.get("prop") == "rice" and a.get("do") == "turn" and c is not None:
            way = hands.norm([c["at"][0] - rice["at"][0], c["at"][1] - rice["at"][1], 0.0], (1.0, 0.0, 0.0))
            turns.append({"from": float(a.get("at", 0)), "to": float(a["until"]),
                          "away": [round(way[0], 4), round(way[1], 4)]})
    if any(touch) or turns:
        rice["work"] = {"touch": touch, "turns": turns, "frames": frames, "fps": fps}


QUAKE = {"lantern": (1.6, 1.1, 0.9), "pampas": (1.3, 3.1, 0.35)}    # what a blow sets moving: degrees, swings a
                                                                     # second, seconds it takes to die down
LANTERN_CORD = 0.645     # a hung lantern swings from the top of its cord, this far over its middle


def quake(props: dict, d, frames: int, fps: int) -> None:
    """A blow on the mortar goes through the porch: the lantern on its cord and the grass in its vase stir, and
    settle. Things already moving, or in someone's hands, keep what they do."""
    hits = [float(a["at"]) for a in d.actions if a.get("prop") == "mallet" and a.get("do") == "strike"]
    for name, (deg, rate, dies) in QUAKE.items():
        pr = props.get(name)
        if not hits or pr is None or pr.get("motion"):
            continue
        at, rot = list(pr["at"]), list(pr.get("rot", [0, 0, 0]))
        motion = []
        for f in range(frames):
            a = sum(deg * math.exp(-(f / fps - t) / dies) * math.sin(math.tau * rate * (f / fps - t))
                    for t in hits if f / fps >= t)
            drop = LANTERN_CORD if name == "lantern" else 0.0
            r = math.radians(a)
            motion.append({"frame": f + 1, "at": [round(at[0] - drop * math.sin(r), 4), at[1],
                                                  round(at[2] + drop * (1 - math.cos(r)), 4)],
                           "rot": [rot[0], round(rot[1] + a, 3), rot[2]]})
        pr["motion"] = motion


def seam_to(props: dict, d, loc: list[float]) -> None:
    """A bowl whose seam someone traces is turned so the seam (on its own -Y side) is towards the camera: a layout
    artist shows what the shot is about."""
    for a in d.actions:
        pr = props.get(a.get("prop", ""))
        if a.get("do") == "trace" and pr is not None:
            at = pr["at"]
            pr["rot"] = [0.0, 0.0, round(math.degrees(math.atan2(loc[0] - at[0], -(loc[1] - at[1]))), 2)]
            for m in pr.get("motion") or []:
                m["rot"] = list(pr["rot"])


def sway(frames: int, fps: int, seed: int, base: dict, degrees: float = 3.0) -> list[dict]:
    a = timing.wobble(frames, fps, seed, degrees, 0.3)
    b = timing.wobble(frames, fps, seed + 1, degrees * 0.7, 0.23)
    vals = [[base["at"][0], base["at"][1], base["at"][2], a[f], b[f], 0.0] for f in range(frames)]
    vals = timing.step(vals, 2)
    return [{"frame": f + 1, "at": v[:3], "rot": v[3:]} for f, v in enumerate(vals)]


def rise(frames: int, base: dict, by: float = 9.0) -> list[dict]:
    out = []
    for f in range(frames):
        k = 1 - (1 - f / max(1, frames - 1)) ** 2
        out.append({"frame": f + 1, "at": [base["at"][0], base["at"][1], base["at"][2] - by * (1 - k)],
                    "rot": base.get("rot", [0, 0, 0])})
    return out


def prop_entries(p, cfg: dict, d, chapter: int, the_set: dict, frames: int, fps: int) -> dict:
    props = {}
    for name, spec in the_set.get("props", {}).items():
        props[name] = {**spec, "kind": name, "at": list(spec.get("at", [0, 0, 0])),
                       "rot": list(spec.get("rot", [0, 0, 0]))}
    for name in d.props:
        props.setdefault(name, {"kind": name, "at": [0, 0, 0], "rot": [0, 0, 0]})
    for name, state in cfg.get("props_state", {}).items():
        if name in props:
            props[name].update(by_chapter(state, chapter, {}) or {})
    for name, state in d.props_state.items():
        props.setdefault(name, {"kind": name, "at": [0, 0, 0], "rot": [0, 0, 0]}).update(state)
    for name, pr in props.items():
        strikes = [a["at"] for a in d.actions if a.get("prop") == name and a.get("do") == "strike"]
        if name == "mallet" and strikes:
            pr["motion"] = mallet_motion(frames, fps, strikes)
        if any(a.get("prop") == name and a.get("do") == "sway" for a in d.actions):
            pr["motion"] = sway(frames, fps, seed_for(d.shot + name), pr)
    return props


HELD_DROP = 0.03         # a held prop sits on the hands: its base this far below the wrists
HELD_APART = 0.12        # two props in the same hands: one in each, this far each side of the middle
HELD_ARC = 0.06          # a prop passed between two pairs of hands rises this much on the way
PICK_SECONDS = 0.5       # a prop picked up goes from its place in the set to the hands in this long


def hand_spot(c: dict, side: str = "") -> list[float]:
    """Where a prop held by `c` sits: on the hands, or, with two props in them, one in each (side "L" or "R":
    HELD_APART to that side); moved to where the camera sees it if her body would hide it (present_to_camera)."""
    w = figure.to_world(c["figure"]["hands"], c["at"], c["yaw"]) if c.get("figure") else hands_point(c)
    f = layout.facing_vec(c["yaw"])
    k = (HELD_APART if side == "L" else -HELD_APART if side else 0.0) + c.get("present", [0.0, 0.0])[0]
    return [w[0] - f[1] * k, w[1] + f[0] * k, w[2] - HELD_DROP + c.get("present", [0.0, 0.0])[1]]


def held_keys(acts: list[dict], spot, rest: list[float], seconds: float) -> list[tuple[float, list[float]]]:
    """(seconds, place) keys of a held prop: in its holder's hands, picked up from `rest` (its place in the set),
    passed from one pair of hands to the next over a little arc. `spot(name)` is where name's hands hold it."""
    acts = sorted(acts, key=lambda a: float(a.get("at", 0)))
    first = acts[0]
    owner = first["who"] if first["do"] == "give" or float(first.get("at", 0)) <= 0 else None

    def here(who: str | None) -> list[float]:
        return spot(who) if who else list(rest)
    keys = [(0.0, here(owner))]
    for a in acts:
        t = float(a.get("at", 0))
        if a["do"] == "hold":
            if owner != a["who"]:
                keys += [(t, here(owner)), (min(seconds, t + PICK_SECONDS), spot(a["who"]))]
                owner = a["who"]
            continue
        t1 = float(a["until"])
        if owner != a["who"]:                            # the giver had not got it: picked up just before
            keys += [(max(0.0, t - PICK_SECONDS), here(owner)), (t, spot(a["who"]))]
        a0, a1 = spot(a["who"]), spot(a["to"])
        mid = [(a0[i] + a1[i]) / 2 for i in range(3)]
        mid[2] += HELD_ARC
        keys += [(t, a0), ((t + t1) / 2, mid), (t1, a1)]
        owner = a["to"]
    keys.append((seconds, here(owner)))
    return keys


def held_motion(props: dict, chars: dict, d, frames: int, fps: int) -> dict[str, list[dict]]:
    """The props in someone's hands (hold and give actions: acting/holds.py), placed in those hands frame by
    frame, as a layout artist stages them before anyone paints: the finish holds the set (props too) to the 3D,
    so it paints a held bowl where the 3D has it, as big as it is. Two props in the same hands go one to each.
    Returns each held prop's actions."""
    out: dict[str, list[dict]] = {}
    acts_of: dict[str, list[dict]] = {}
    for a in d.actions:
        if a.get("do") in holds.HELD and a.get("prop") in props and a.get("who") in chars and (
                a["do"] == "hold" or a.get("to") in chars):
            acts_of.setdefault(a["prop"], []).append(a)
    per_hands: dict[str, list[str]] = {}
    for prop, acts in acts_of.items():
        for who in {a["who"] for a in acts} | {a["to"] for a in acts if a.get("to")}:
            per_hands.setdefault(who, []).append(prop)
    seconds = (frames - 1) / fps
    for prop, acts in acts_of.items():
        pr = props[prop]

        def spot(who: str, prop: str = prop) -> list[float]:
            if prop in hands.HUNG:
                c = chars[who]
                return hands.carry_spot(prop, c["at"], layout.facing_vec(c["yaw"]), c["height"])
            mine = per_hands.get(who, [])
            side = ("L", "R")[mine.index(prop) % 2] if len(mine) > 1 else ""
            return hand_spot(chars[who], side)

        keys = held_keys(acts, spot, list(pr.setdefault("rest", list(pr["at"]))), seconds)
        motion: list[dict[str, Any]] = []
        for f in range(frames):
            t = f / fps
            j = max(i for i in range(len(keys)) if keys[i][0] <= t + 1e-9)
            if j >= len(keys) - 1 or keys[j + 1][0] <= keys[j][0]:
                at = keys[j][1]
            else:
                k = (t - keys[j][0]) / (keys[j + 1][0] - keys[j][0])
                k = k * k * (3 - 2 * k)
                at = [keys[j][1][i] + k * (keys[j + 1][1][i] - keys[j][1][i]) for i in range(3)]
            motion.append({"frame": f + 1, "at": [round(x, 4) for x in at], "rot": list(pr.get("rot", [0, 0, 0]))})
        pr["motion"] = motion
        pr["at"] = list(motion[0]["at"])
        pr["held"] = [{k: v for k, v in a.items() if k != "prop"} for a in acts]
        out[prop] = acts
    return out


PRESENT_STEPS = [(0.0, 0.0), (0.1, 0.0), (0.0, 0.1), (0.1, 0.1), (0.2, 0.1), (0.2, 0.2), (0.3, 0.2), (0.3, 0.3)]
                         # (to the side, up), metres: a held prop is moved the least that shows it to the camera


def body_spheres(c: dict) -> list[tuple[list[float], float]]:
    """A character's body as spheres along the spine, for what it hides from the camera."""
    fig = c.get("figure")
    if not fig:
        h = head_point(c)
        return [(h, 0.13), ([h[0], h[1], h[2] - 0.3 * c["height"] / 1.45], 0.2)]
    width = 0.5 * fig["H"] * (2.2 if fig.get("age", 30) <= 8 else 2.0)
    return [(figure.to_world(fig["joints"][k], c["at"], c["yaw"]), width) for k in ("neck", "chest", "waist", "pelvis")]


def present_to_camera(props: dict, chars: dict, cam: dict, d, frames: int, fps: int) -> dict[str, list[float]]:
    """A held prop that its holder's own body would hide from the camera (a child seen from behind, holding the
    bowl in front of her) is moved the least, out to the side the camera is on and up, that shows it: a layout
    artist cheats a prop to camera. Unseen, the finish painted the bowl back into the grandmother's hands.
    Returns each moved holder's offset (to her side, up), and stages the held props again."""
    held = {pr["kind"]: pr for pr in props.values() if pr.get("held")}
    if not held:
        return {}
    locs = [cam["keys"][0]["loc"], cam["keys"][-1]["loc"]]
    moved: dict[str, list[float]] = {}
    for who in sorted({a["to"] if a["do"] == "give" else a["who"] for pr in held.values() for a in pr["held"]}):
        c = chars.get(who)
        if c is None:
            continue
        f = layout.facing_vec(c["yaw"])
        right = [-f[1], f[0]]
        toward = [locs[0][0] - c["at"][0], locs[0][1] - c["at"][1]]
        sign = 1.0 if right[0] * toward[0] + right[1] * toward[1] >= 0 else -1.0
        body = body_spheres(c)
        for side, up in PRESENT_STEPS:
            c["present"] = [sign * side, up]
            spot = hand_spot(c)
            if not any(occludes(b, r, loc, spot, 0.06) for b, r in body for loc in locs):
                break
        if c["present"] != [0.0, 0.0]:
            moved[who] = list(c["present"])
        else:
            c.pop("present")
    if moved:
        held_motion(props, chars, d, frames, fps)
    return moved


HANDOFF = 0.15           # of a give's time: the taker's hands are on the prop this long before its middle, the
                         # giver's leave this long after: for a moment both hold it, as a hand-over goes


REACH_AHEAD = 0.4        # seconds before a give begins that the taker's hands set out


def _smooth01(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def hands_on(acts: list[dict], who: str, t: float) -> float:
    """How far `who`'s hands are on a prop at `t` seconds, 0 (at rest) to 1 (holding it), from its holds and
    gives: a pick-up reaches for it, a give's taker reaches before its middle and its giver lets go after."""
    w = 0.0
    for a in sorted(acts, key=lambda a: float(a.get("at", 0))):
        t0 = float(a.get("at", 0))
        if a["do"] == "hold" and a["who"] == who:
            w = 1.0 if t0 <= 0 else max(w, _smooth01((t - (t0 - PICK_SECONDS)) / PICK_SECONDS))
        elif a["do"] == "give":
            t1 = float(a["until"])
            mid, span = (t0 + t1) / 2, t1 - t0
            if a["who"] == who:
                w = 1.0 if t < mid + HANDOFF * span else 1.0 - _smooth01((t - mid - HANDOFF * span)
                                                                          / max(1e-6, t1 - mid - HANDOFF * span))
            elif a["to"] == who:
                began = t0 - REACH_AHEAD                   # she reaches as it is held out to her, not after
                w = _smooth01((t - began) / max(1e-6, mid - HANDOFF * span - began)) if t < mid else 1.0
    return w


def _turned(v: list[float], yaw_deg: float) -> list[float]:
    """A direction of the set in the figure's own space."""
    return figure.to_local(v, [0.0, 0.0, 0.0], yaw_deg)


def hand_targets(props: dict, c: dict, acts_of: dict, d, f: int, fps: int, side: str) -> list[tuple[float, dict]]:
    """Where one hand of `c` is to be at frame `f` (0-based), as (how far it is there 0-1, the hand in the set's
    space), each over the one before: the prop it holds, then the work it does (the mallet it swings, the rice it
    turns, the mochi it shapes, the seam it traces)."""
    who, t, k = c["name"], f / fps, hands.unit(c["figure"])
    facing = list(layout.facing_vec(c["yaw"]))
    shoulder = figure.to_world(c["figure"]["joints"][f"shoulder_{side}"], c["at"], c["yaw"])
    out: list[tuple[float, dict]] = []
    on = sorted(((hands_on(acts, who, t), prop) for prop, acts in acts_of.items()), reverse=True)
    on = [(w, prop) for w, prop in on if w > 0][:2]
    if on and on[0][1] in hands.HUNG:
        if side == "R":
            out.append((_smooth01(on[0][0]), hands.carry(on[0][1], prop_at(props[on[0][1]], f + 1), facing, k)))
    elif on:
        w, prop = on[0] if len(on) == 1 else on[0 if side == "L" else 1]
        at = prop_at(props[prop], f + 1)
        centre = [at[0], at[1], at[2] + PROP_CENTRE.get(prop, 0.05)]
        radius = PROP_SIZE.get(prop, (0.05, 0.1))[1]
        out.append((w, hands.on_side(shoulder, centre, radius, facing, side, k) if len(on) == 1 else
                    hands.under(shoulder, centre, 0.03, facing, side, k)))
    for a in d.actions:
        pr = props.get(a.get("prop", ""))
        if a.get("who") != who or pr is None:
            continue
        if a["do"] == "strike" and (pr.get("motion") or [{}])[0].get("axis"):
            m = pr["motion"][f]
            out.append((1.0, hands.grip(m["at"], m["axis"], facing, side, k)))
        elif a["do"] == "shape":
            out.append((1.0, hands.shape(prop_at(pr, f + 1), facing, t, side, k, PROP_SIZE["mochi"][1])))
        elif a["do"] == "present" and side == "R":
            share = (t - float(a.get("at", 0))) / (float(a["until"]) - float(a.get("at", 0)))
            out.append((_smooth01(t / PICK_SECONDS + 0.5), hands.present(prop_at(pr, f + 1), float(pr["rot"][2]),
                                                                        facing, share, k)))
        elif a["do"] == "trace" and side == "R":
            near = _smooth01((t - (float(a.get("at", 0)) - PICK_SECONDS)) / PICK_SECONDS)
            out.append((near, hands.trace(prop_at(pr, f + 1), float(pr["rot"][2]), hands.trace_share(a, t), facing, k)))
    turns = [a for a in d.actions if a.get("do") == "turn" and a.get("who") == who and props.get(a.get("prop", ""))]
    if turns:                                              # between turns the hands wait at the mortar's rim
        a = next((x for x in turns if t <= float(x["until"])), turns[-1])
        share = (t - float(a.get("at", 0))) / (float(a["until"]) - float(a.get("at", 0)))
        base = props[a["prop"]]["at"]
        out.append((1.0, hands.turn_rice(base, c["at"], share, side, k, PROP_SIZE["rice"][1], 0.067,
                                         PROP_SIZE["mortar"][1])))
    return out


REACH_EASY = 0.92        # an arm this much of its length out is as far as it goes before the back comes with it
BEND_MOST = 36.0
SWING_BEND = (-8.0, 24.0)                  # her back over a stroke: arched with the mallet up, bowed over the blow
LEANS = re.compile(r"\bleans?\b|\bleaning\b", re.I)


def stretch(fig: dict, bend: float, targets: list) -> float:
    """The furthest a hand (targets: [(side, wrist, figure space)]) is from its shoulder with her back bowed `bend`
    degrees, as a share of her arm."""
    j = fig["joints"]
    arm = math.dist(j["shoulder_L"], j["elbow_L"]) + math.dist(j["elbow_L"], j["wrist_L"])
    now = body.joints(j, {"bend": bend}, fig["H"])
    return max((math.dist(now[f"shoulder_{s}"], at) / arm for s, at in targets), default=0.0)


def bow(fig: dict, targets: list, share: float) -> float:
    """The least bow that brings her hands to their work with her arms no more than `share` of their length out."""
    return next((float(b) for b in range(0, int(BEND_MOST) + 1, 2) if stretch(fig, b, targets) <= share), BEND_MOST)


def body_motion(props: dict, chars: dict, d, frames: int, fps: int) -> None:
    """The body of everyone in the shot (staging/body.py's channels, a value a frame): it breathes and shifts its
    weight; the back bows as far as the hands need to reach their work, and turns with a hand that works alone; the
    one who swings the mallet arches back as it rises and goes down with it, knees giving; whoever a beat says leans
    towards the other does. c["body"]. An arm that moved on a body that did not was a puppet's."""
    acts_of: dict[str, list[dict]] = {pr["kind"]: [{**a, "prop": pr["kind"]} for a in pr["held"]]
                                      for pr in props.values() if pr.get("held")}
    for c in chars.values():
        fig = c.get("figure")
        if not fig:
            continue
        rest, H = fig["joints"], fig["H"]
        seated = fig["posture"] in ("kneeling", "seiza")
        swings = any(a.get("do") == "strike" and a.get("who") == c["name"] for a in d.actions)
        phase = (seed_for(d.shot + c["name"]) % 628) / 100.0
        arm = math.dist(rest["shoulder_L"], rest["elbow_L"]) + math.dist(rest["elbow_L"], rest["wrist_L"])
        needs: list[list] = []
        wants, twist, sink = [], [], []

        for f in range(frames):
            at: list[tuple] = []
            on: dict[str, float] = {}
            for side in ("L", "R"):
                got = [(w, h) for w, h in hand_targets(props, c, acts_of, d, f, fps, side) if w > 0]
                if got:
                    w, h = got[-1]
                    at.append((side, figure.to_local(h["wrist"], c["at"], c["yaw"])))
                    on[side] = w
            weight = max(on.values(), default=0.0)
            bend = bow(fig, at, REACH_EASY) * weight
            needs.append(at if weight >= 1.0 else [])
            down = 0.0
            if swings and at:
                high = (max(p[2] for _, p in at) - rest["shoulder_L"][2]) / arm
                down = max(0.0, min(1.0, (0.35 - high) / 1.0))
                bend = SWING_BEND[0] + (SWING_BEND[1] - SWING_BEND[0]) * down
            wants.append(bend)
            sink.append(0.0 if seated else 0.16 * H * down * down)
            twist.append(6.0 * ((on.get("L", 0.0) < on.get("R", 0.0)) - (on.get("R", 0.0) < on.get("L", 0.0))))
        bends = body.eased(wants, 5)
        for f, targets in enumerate(needs):                # the back settles late, but a hand at its work stays there
            if targets and stretch(fig, bends[f], targets) > 0.985:
                bends[f] = max(bends[f], bow(fig, targets, 0.98))
        lean = lean_curve(d, c, chars, frames, fps)
        slow = [math.sin(math.tau * 0.085 * f / fps + phase) for f in range(frames)]
        c["body"] = {
            "bend": [round(b + 0.5 * math.sin(math.tau * 0.13 * f / fps + phase), 3) for f, b in enumerate(bends)],
            "twist": [round(t + 0.8 * slow[f], 3) for f, t in enumerate(body.eased(twist, 6))],
            "roll": [round(lean[f] + 0.7 * slow[f], 3) for f in range(frames)],
            "sink": [round(x, 4) for x in body.eased(sink, 4)],
            "back": [0.0 if seated else round(0.30 * H * math.sin(math.radians(max(0.0, b))), 4) for b in bends],
            "breath": [round(0.5 - 0.5 * math.cos(math.tau * 0.27 * f / fps + phase), 3) for f in range(frames)]}


def lean_curve(d, c: dict, chars: dict, frames: int, fps: int, degrees: float = 7.0) -> list[float]:
    """How far someone leans towards the other, degrees a frame, from the beats that say so ("leans a little closer
    to her grandmother"): eased in over half a second, and kept."""
    out = [0.0] * frames
    others = [o for n, o in chars.items() if n != c["name"]]
    for b in d.beats:
        if b.who != c["name"] or not others or not LEANS.search(b.action or ""):
            continue
        side = figure.to_local(others[0]["at"], c["at"], c["yaw"])[0]       # +X, her left
        for f in range(frames):
            out[f] = max(out[f], degrees * _smooth01((f / fps - b.t) / 0.9), key=abs) if side > 0 else \
                min(out[f], -degrees * _smooth01((f / fps - b.t) / 0.9))
    return out


def arm_motion(props: dict, chars: dict, d, frames: int, fps: int) -> list[str]:
    """The arms and hands of everyone who holds, takes, gives or works a prop, frame by frame: each hand where its
    target is (hand_targets), blended from rest by how far it is on it, and each elbow by two-bone IK
    (figure.reach). c["arms"] has each side's elbow and wrist, c["hands"] the way the fingers point and the palm
    faces, and the hand's shape, all in the figure's own space. Key animation moves the arms with the prop;
    without them the bowl passed through empty air and the finish hung it from her hand on a stick. Returns who
    moves their arms. Figures only."""
    acts_of: dict[str, list[dict]] = {}
    for pr in props.values():
        if pr.get("held"):
            acts_of[pr["kind"]] = [{**a, "prop": pr["kind"]} for a in pr["held"]]
    busy = {n for acts in acts_of.values() for a in acts for n in (a["who"], a.get("to")) if n}
    busy |= {a["who"] for a in d.actions if a.get("do") in (*hands.WORK, "strike") and a.get("who")}
    who_moves = sorted(busy & {n for n, c in chars.items() if c.get("figure")})
    for who in who_moves:
        c = chars[who]
        fig = c["figure"]
        rest = figure.skeleton(c["height"], float(c["look"].get("age", 30)), c["posture"])
        home_moves = rest["arms"] != "lap"                 # arms that hang go with the shoulders; on her lap, they lie
        arms: dict[str, list[list[float]]] = {"L": [], "R": []}
        figures = []
        for f in range(frames):
            ch = {k: v[f] for k, v in (c.get("body") or {}).items()}
            seated = fig["posture"] in ("kneeling", "seiza")
            figures.append(tuple({**fig, "joints": body.joints(fig["joints"], x, fig["H"], seated)}
                                 for x in (ch, {**ch, "breath": 0.0, "roll": 0.0, "twist": 0.0})))
        turned: dict[str, dict] = {}
        for side in ("L", "R"):
            home, track, pose = hands.at_rest(rest, side), [], "relaxed"
            for f in range(frames):
                fig, still = figures[f]                    # her shoulders are where her back has them now
                gone = hands.add(still["joints"][f"shoulder_{side}"], rest["joints"][f"shoulder_{side}"], -1.0)
                wrist = hands.add(home["wrist"], gone) if home_moves else home["wrist"]
                along, palm, moved = home["along"], home["palm"], 0.0
                for w, h in hand_targets(props, c, acts_of, d, f, fps, side):
                    if w <= 0:
                        continue
                    # as far towards it as the arm goes, then eased there: eased towards a bowl still in someone
                    # else's hands, out of reach, the arm was straight a third of the way in: it snapped out
                    _, there = figure.reach(fig, side, figure.to_local(h["wrist"], c["at"], c["yaw"]))
                    wrist = hands.lerp(wrist, there, w)
                    along = hands.norm(hands.lerp(along, _turned(h["along"], c["yaw"]), w))
                    palm = hands.lerp(palm, _turned(h["palm"], c["yaw"]), w)
                    pose, moved = h["pose"], max(moved, w)
                along, palm = hands.square(along, palm)
                elbow, wrist = figure.reach(fig, side, wrist)
                arms[side].append([round(x, 4) for x in (*elbow, *wrist)])
                track.append([round(x, 4) for x in (*along, *palm)])
            turned[side] = {"pose": pose, "turn": track}
        c["arms"], c["hands"] = arms, turned
    return who_moves


def piece_entries(the_set: dict, d, frames: int) -> list[dict]:
    out = []
    for piece in the_set.get("pieces", []):
        pc = dict(piece)
        pc.setdefault("rot", [0, 0, 0])
        if any(a.get("prop") == pc["kind"] and a.get("do") == "rise" for a in d.actions):
            pc["motion"] = rise(frames, pc)
        out.append(pc)
    return out


# ---------------------------------------------------------------- camera
def camera_entry(cfg: dict, d, the_set: dict, chars: dict, props: dict, pieces: list, frames: int, res: list) -> dict:
    c = d.camera
    aspect = res[0] / res[1]
    subject = c.subject or (d.characters[0] if d.characters else (d.props[0] if d.props else "vista"))
    yaw = float(the_set.get("front_yaw", 0))
    fh = c.frame
    far = None
    if subject == "vista":
        target = list(the_set.get("vista", [0, 20, 3]))
        loc, target, fh = list(CAMERA_HOME), target, fh or layout.FRAME_HEIGHT.get(c.framing, 7.0)
        far = True
    elif "+" in subject:
        a, b = (chars.get(x) for x in subject.split("+", 1))
        if not a or not b:
            raise ValueError(f"camera.subject {subject!r}: both must be in the shot {list(chars)}")
        ha, hb = head_point(a), head_point(b)
        v = [hb[0] - ha[0], hb[1] - ha[1]]
        n = [-v[1], v[0]]
        front = layout.facing_vec(yaw)
        if n[0] * front[0] + n[1] * front[1] < 0:
            n = [-n[0], -n[1]]
        yaw = math.degrees(math.atan2(n[0], -n[1]))
        dy = (a["yaw"] - b["yaw"] + 180) % 360 - 180
        if abs(dy) < 60:                                   # side by side, looking the same way: frame by that
            yaw = a["yaw"] - dy / 2
        span = math.hypot(*v)
        fh = fh or max(layout.FRAME_HEIGHT.get(c.framing, 0.95), (span + 0.7) / aspect, abs(ha[2] - hb[2]) + 0.6)
        target = [(ha[i] + hb[i]) / 2 for i in range(3)]
        top = max([ha[2], hb[2]] + [m["at"][2] - 0.05 for pr in props.values() for m in pr.get("motion") or []
                                    if m.get("axis")])     # head room above the taller one, or a mallet swung
        target[2] = top + 0.2 - fh / 2
        az, _el = layout.ANGLE.get(c.angle, (0.0, 0.0))
        if az and c.angle in ("three-quarter", "profile"):  # favour the first named: look past the second at them
            side = layout.orbit_vec(yaw, az, 0)
            if side[0] * (hb[0] - ha[0]) + side[1] * (hb[1] - ha[1]) < 0:
                yaw = yaw - 2 * az
    elif ":" in subject:
        who, part = subject.split(":", 1)
        me = chars.get(who)
        if not me:
            raise ValueError(f"camera.subject {subject!r}: {who} is not in the shot")
        target = hands_point(me) if part == "hands" else head_point(me)
        held = next((pr for pr in props.values() if part == "hands" and any(
            a.get("who") == who and a.get("prop") == pr["kind"] for a in d.actions)), None)
        if held:                                           # the hands and what they work on, where it is
            target = [held["at"][0], held["at"][1], held["at"][2] + PROP_CENTRE.get(held["kind"], 0.05)]
        yaw = me["yaw"]
    elif subject in chars:
        me = chars[subject]
        target = head_point(me)
        if c.framing in ("MS", "MLS", "WIDE"):
            target[2] -= 0.25 * layout.FRAME_HEIGHT.get(c.framing, 0.95)
        yaw = me["yaw"]
    elif subject in props:
        at = props[subject]["at"]
        target = [at[0], at[1], at[2] + PROP_CENTRE.get(subject, 0.05)]
        if c.framing in ("INSERT", "CU", "ECU"):
            whole = PROP_FRAME.get(subject, layout.FRAME_HEIGHT[c.framing])
            fh = fh or whole * {"ECU": 0.45, "CU": 0.7}.get(c.framing, 1.0)
    else:
        piece = next((x for x in pieces if x["kind"] == subject), None)
        if piece is None:                                  # not built in this set yet: frame the place instead
            target, loc, far = list(the_set.get("vista", [0, 20, 3])), list(CAMERA_HOME), True
            subject = "vista"
        else:
            target, loc, far = list(piece["at"]), list(CAMERA_HOME), True
    if far:
        frame_h = fh or layout.FRAME_HEIGHT.get(c.framing, 7.0)
        if c.angle == "low":
            loc = [loc[0], loc[1], 0.45]
        if c.height is not None:
            loc = [loc[0], loc[1], float(c.height)]
        loc = [loc[0] + float(c.side), loc[1], loc[2]]
    else:
        loc, target, frame_h = layout.place(target, yaw, c.framing, c.angle, c.lens, cfg["sensor_mm"], aspect, fh,
                                          orbit=(c.azimuth, c.elevation))
        loc = list(loc)
    keys = layout.keys(loc, target, c.move, c.amount, frames, frame_h, seed_for(d.shot + "cam"))
    focus = c.focus or subject
    focus_pt = target
    if focus in chars:
        focus_pt = head_point(chars[focus])
    return {"lens": c.lens, "sensor_mm": cfg["sensor_mm"], "fstop": c.fstop, "keys": keys,
            "focus_point": [round(x, 4) for x in focus_pt], "frame_h": round(frame_h, 4), "subject": subject,
            "vfov": layout.vfov(c.lens, cfg["sensor_mm"], aspect)}


def follow_head(cam: dict, c: dict, eye_radius: float = 0.1) -> None:
    """In a close-up the eyes stay where the camera aimed: the camera moves with the head's average
    turn over the shot (a face looking up at the moon lifts its eyes out of a fixed frame)."""
    face = c["face"]
    n = len(face.get("head.pitch", [])) or 1
    pitch = sum(face.get("head.pitch", [0.0])) / n
    yaw = sum(face.get("head.yaw", [0.0])) / n
    if abs(pitch) < 0.02 and abs(yaw) < 0.02:
        return
    f = layout.facing_vec(c["yaw"])
    side = (-f[1], f[0])
    dz = eye_radius * math.sin(pitch)
    dside = eye_radius * math.sin(yaw)
    back = eye_radius * (1 - math.cos(pitch) * math.cos(yaw))
    delta = [side[0] * dside - f[0] * back, side[1] * dside - f[1] * back, dz]
    for k in cam["keys"]:
        k["loc"] = [round(k["loc"][i] + delta[i], 5) for i in range(3)]
        k["target"] = [round(k["target"][i] + delta[i], 5) for i in range(3)]
    cam["focus_point"] = [round(cam["focus_point"][i] + delta[i], 4) for i in range(3)]


# ---------------------------------------------------------------- keeping the view clear
PROP_SIZE = {"mortar": (0.21, 0.37), "rice": (0.0, 0.16), "bowl": (0.03, 0.08), "lantern": (0.0, 0.17),
             "cushion": (0.04, 0.3), "tray": (0.02, 0.2), "dumplings": (0.1, 0.13), "pampas": (0.5, 0.25),
             "mochi": (0.0, 0.05)}


def _seg_dist(p, a, b) -> float:
    ab = [b[i] - a[i] for i in range(3)]
    ap = [p[i] - a[i] for i in range(3)]
    t = max(0.0, min(1.0, sum(x * y for x, y in zip(ap, ab)) / (sum(x * x for x in ab) or 1e-9)))
    return math.dist(p, [a[i] + ab[i] * t for i in range(3)])


def prop_points(pr: dict) -> list[tuple[list, float]]:
    """Points along a prop with a radius each: what can block the camera."""
    at = pr["at"]
    if pr["kind"] == "mallet":
        rot = pr.get("rot", [0, 0, 0])
        rx, ry, rz = (math.radians(x) for x in rot)
        a = [math.cos(rx) * math.sin(ry), -math.sin(rx), math.cos(rx) * math.cos(ry)]   # the handle: XYZ euler of +Z
        axis = [a[0] * math.cos(rz) - a[1] * math.sin(rz), a[0] * math.sin(rz) + a[1] * math.cos(rz), a[2]]
        pts = [(list(at), 0.1)]
        pts += [([at[i] + axis[i] * (0.1 + 0.05 * k) for i in range(3)], 0.03) for k in range(19)]
        return pts
    up, r = PROP_SIZE.get(pr["kind"], (0.05, 0.1))
    return [([at[0], at[1], at[2] + up], r)]


def occludes(pt, r: float, loc, subj, subj_r: float) -> bool:
    """True when the sphere (pt, r) sits between the camera and the sphere (subj, subj_r) and covers
    part of it on screen: their angular discs overlap and it is nearer."""
    vp = [pt[i] - loc[i] for i in range(3)]
    vs = [subj[i] - loc[i] for i in range(3)]
    dp, ds = math.sqrt(sum(x * x for x in vp)), math.sqrt(sum(x * x for x in vs))
    if dp < 0.02 or dp >= ds:
        return False
    cosang = max(-1.0, min(1.0, sum(a * b for a, b in zip(vp, vs)) / (dp * ds)))
    return math.acos(cosang) < math.atan(r / dp) + math.atan(subj_r / ds)


def subject_points(cam: dict, chars: dict) -> list[tuple[list, float]]:
    """What the shot is about, as spheres: each framed character's head and chest, or the target."""
    pts = []
    if ":" in cam["subject"]:                              # a part (hands): just that point
        who, part = cam["subject"].split(":", 1)
        c = chars.get(who)
        if c:
            return [(hands_point(c) if part == "hands" else head_point(c), 0.1)]
    names = cam["subject"].split("+")
    for n in names:
        c = chars.get(n)
        if c:
            h = head_point(c)
            pts += [(h, 0.13), ([h[0], h[1], h[2] - 0.3 * c["height"] / 1.45], 0.2)]
    return pts or [(cam["keys"][0]["target"], 0.15)]


def cheat_props(props: dict, cam: dict, d, chars: dict | None = None) -> list[str]:
    """A prop that would hide what the shot is about (a face, a body, the prop it frames) is taken out
    of the shot (hidden), the way a camera crew cheats a prop out of frame. Props the shot names,
    its subject, moving props, and anything in a wide never are."""
    hidden: list[str] = []
    if d.camera.framing == "WIDE" or cam["subject"] == "vista":
        return hidden                                      # a wide shows the place as it is
    loc = cam["keys"][0]["loc"]
    targets = subject_points(cam, chars or {})
    for name, pr in props.items():
        if name in d.props or name == cam["subject"] or pr.get("motion"):
            continue
        if any(occludes(pt, r, loc, sp, sr) for pt, r in prop_points(pr) for sp, sr in targets):
            pr["hidden"] = True
            hidden.append(name)
    return hidden


# ---------------------------------------------------------------- the plan
def build(p, shot_id: str, preview: bool = False, frames_only: tuple[int, int] | None = None,
          size: tuple[int, int] | None = None, guides: tuple[str, ...] = (), language: str | None = None,
          colour_scale: float = 1.0) -> dict:
    """One shot's plan. `language`: whose lips and voice it renders (default: the dialogue's primary
    language); another language is a dub, whose frames and clip carry its code (1-11.ja.mp4).
    `colour_scale`: the shot's own frames at that share of the size, its guides at the whole size (a
    finish test, whose 3D render is only looked at beside the finish)."""
    if not 0.1 <= colour_scale <= 1.0:
        raise ValueError(f"colour_scale must be between 0.1 and 1, not {colour_scale}")
    unknown = set(guides) - set(GUIDES)
    if unknown:
        raise ValueError(f"no guide pass called {', '.join(sorted(unknown))}; there are {', '.join(GUIDES)}")
    cfg = settings(p)
    s = next((x for x in p.shots if x.id == shot_id), None)
    if s is None:
        raise KeyError(f"no shot {shot_id} in shots.csv")
    d = dirn.direction_for(p, shot_id)
    bad = dirn.problems(d)
    if bad:
        raise ValueError(f"{shot_id}: the acting sheet has problems:\n  " + "\n  ".join(bad))
    fps = int(cfg["fps"])
    frames = max(1, int(round(d.seconds * fps)))
    res = list(size) if size else list(cfg["preview_resolution"] if preview else cfg["resolution"])
    the_set = set_for(p, d.scene)
    rig = palette.rig_for(p, s.chapter, d.scene, shot_id)
    chars = {c["name"]: c for c in character_entries(p, cfg, d, s.chapter, the_set)}
    props = prop_entries(p, cfg, d, s.chapter, the_set, frames, fps)
    held_motion(props, chars, d, frames, fps)              # props in hands go where the hands go
    swing_motion(props, chars, d, frames, fps)             # a mallet someone swings goes with her arms
    work_motion(props, chars, d, frames, fps)
    rice_work(props, chars, d, frames, fps)
    quake(props, d, frames, fps)
    pieces = piece_entries(the_set, d, frames)
    cam = camera_entry(cfg, d, the_set, chars, props, pieces, frames, res)
    shot_dir = work_dir(p, cfg, shot_id)
    hidden = cheat_props(props, cam, d, chars)
    presented = present_to_camera(props, chars, cam, d, frames, fps)   # a held prop her body would hide
    seam_to(props, d, cam["keys"][0]["loc"])
    body_motion(props, chars, d, frames, fps)              # backs that bow to the work, breathe, lean
    arm_motion(props, chars, d, frames, fps)               # arms and hands that hold, take, give and work it
    walk_motion(props, chars, frames, fps)
    # eyelines match across cuts: someone on their mark off screen can still be looked at
    seen_by = dict(chars)
    for name, mark in {**the_set.get("marks", {}), **d.marks}.items():
        if name not in seen_by:
            seen_by[name] = mark_entry(cfg, name, mark, s.chapter)
    spoken = dialogue.shot_manifest(p, shot_id)
    primary = (spoken or {}).get("primary")
    if language and spoken and language not in spoken.get("languages", []):
        raise ValueError(f"{shot_id}: no {language} voices; it is voiced in {', '.join(spoken['languages'])}")
    dub = bool(language and language != primary and language in dialogue.dubbed_languages(spoken))
    for c in chars.values():
        gaze = gaze_curves(d, c, seen_by, props, cam["keys"][0]["loc"], frames, fps)
        c["face"] = face_track(p, cfg, d, c, frames, fps, gaze, shot_dir,
                               talking(spoken, c["name"], frames, language if dub else None))
        if d.camera.framing in ("ECU", "CU", "MCU") and cam["subject"] == c["name"]:
            follow_head(cam, c)
    tag = "preview" if preview else "final"
    passes = [*guides, *MASKS] if guides else []       # a guide brings the people's masks: the finish holds the set
    dub_tag = f"-{language}" if dub else ""            # a dub's frames and guides: frames-preview-640x360-ja
    dub_suffix = f".{language}" if dub else ""         # its clip, plan and scene: 1-11.ja.mp4
    first, last = frames_only or (1, frames)
    return {
        "version": 1, "shot": shot_id, "chapter": s.chapter, "scene": d.scene, "description": s.shot,
        "status": d.status, "fps": fps, "frames": frames, "frame_range": [first, last],
        "resolution": res, "colour_scale": colour_scale, "engine": cfg["engine"],
        "samples": cfg["preview_samples"] if preview or colour_scale < 1 else cfg["samples"],   # a look, not a take
        "outline_px": cfg["outline_px"], "blackout": d.blackout,
        "rig": rig, "pieces": pieces, "props": list(props.values()), "characters": list(chars.values()),
        "camera": cam, "timing": d.timing, "notes": d.notes, "cheated_out": hidden, "presented": presented,
        "audio": (spoken or {}).get("audio", {}),
        "language": language if dub else primary,
        "output": {"dir": str(shot_dir), "frames": str(shot_dir / f"frames-{tag}-{res[0]}x{res[1]}{dub_tag}"),
                   "clip_suffix": dub_suffix,
                   "blend": str(shot_dir / f"{shot_id}{dub_suffix}.blend"),
                   "guides": {g: str(shot_dir / f"guide-{tag}-{res[0]}x{res[1]}{dub_tag}-{g}") for g in passes}},
        "guides": passes,
    }


def write(plan: dict) -> Path:
    out = Path(plan["output"]["dir"])
    out.mkdir(parents=True, exist_ok=True)
    name = "plan-preview" if "preview" in plan["output"]["frames"] else "plan"
    f = out / f"{name}{plan['output'].get('clip_suffix', '')}.json"       # a dub's plan beside the primary's
    f.write_text(json.dumps(plan, indent=1), encoding="utf-8")
    return f
