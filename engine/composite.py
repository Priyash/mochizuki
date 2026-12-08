"""Compositing (撮影, satsuei): the last pass of a shot, where the painted frame is photographed. In an anime
studio the photography department stacks the cels, the background art and the 3D into one picture: it grades
every shot of a scene to the scene's colour key, lays the air between the camera and the far hills, puts what
the lens would not hold out of focus, gives the lights their diffusion glow and adds grain. The finish model
paints each shot on its own, sharp everywhere (its guides are); this pass, driven by the 3D's own depth and
camera, makes the shots of a scene one film. It adds nothing that is not in the frame: every step moves
colour, light or focus.

    deflicker  the shot's colour is held steady: AI frames breathe in brightness and tint. Each frame's mean
               colour (the people left out: their light is their acting) moves towards the mean of the frames
               around it, by at most MAX_GAIN.
    key        the shot moves part of the way to its scene's colour key, as every background of a location is
               painted from its art board (美術ボード): its colour cast fully, its brightness and contrast half,
               in Lab, by one change for the whole shot.
    air        aerial perspective: a surface fades towards the colour of the sky at the horizon by its distance
               in metres (the depth guide's disparity, with the 3D's near and far): half its own light at `air`
               metres. The sky and the brightest lights keep theirs. None without sky in the shot.
    focus      the 3D camera's own depth of field, which the guides leave out: each pixel's circle of confusion
               by the thin-lens formula, from the shot's lens, f-stop, sensor and focus distance (`focus` times
               it; MAX_BLUR at most). The painted figures do not sit exactly on the 3D's (hair is fuller, a
               sleeve wider), and a blur by the 3D's depth softened what they paint past it, so the depth is
               first grown (by EDGE, and around the people by RAMP, fading): the background right around a
               figure keeps nearly its focus, and goes soft a little further out. And what the finish painted
               nearer than the 3D (a bowl held out where the 3D's hands are empty) takes the finish's own depth
               (Depth Anything, as finish_check's made-up check): blurred by the 3D's depth, it went soft as
               the hills behind it. So focus needs the depth model; without it there is none.
    glow       diffusion (透過光): the brightest light blooms, in two sizes.
    vignette   the corners darken a little.
    grain      fine film grain, new each frame, `grain` levels (of 255) strong.

There is no light wrap (the background's light over the figures' edges): it follows a matte, and the painted
figures do not sit exactly on the 3D's, so it drew a second, ghostly outline.

Needs numpy, pillow and ffmpeg. The look is engines.ai_finish.composite.look (a scene can set its own in
.scenes); 0 turns a step off. Focus and air need the shot's camera (seen.json's, or the finish job's).
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

FLOOR = 0.06            # the depth guide's grey for its farthest surface (guides.DEPTH_FLOOR); the sky is black
SKY = 0.03              # below this grey the guide has no surface: the sky
MAX_GAIN = 0.04         # deflicker moves a frame's mean colour by at most this share
WINDOW = 9              # frames around each frame that deflicker steadies it towards (about 0.4 s at 24 fps)
KEY_SCALE = (0.75, 1.33)    # the key never changes a channel's spread more than this
HORIZON = 0.04          # the band of sky above its lowest row, as a share of the frame's height: the air's colour
MAX_BLUR = 24.0         # the widest circle of confusion, in pixels at 720 lines (a gathered blur wider than
                        # this smears more than it focuses)
EDGE = 0.01             # the guide grown by this share of the frame's height before the focus is measured
RAMP = 0.03             # and around the people, their depth carried this far out and faded over as far again
OPEN = 0.12             # the guide's grey up to which the camera sees sky or far set (finish_check.OPEN)
NEARER = 0.2            # the finish's own depth is taken where it is nearer than the 3D's by this much (grey)
LOOK_EVERY = 6          # frames between the depth model's looks at the finish; each serves the frames around it
LOOK_SIZE = (640, 360)  # and the size it looks at
GLOW_FROM = 0.65        # light above this (0-1) blooms
GLOW_SIZES = ((0.012, 0.6), (0.05, 0.4))    # the bloom's two sizes (share of the frame's height) and weights
LOOK = {"deflicker": 0.0, "key": 0.0, "air": 0.0, "focus": 0.0, "glow": 0.0, "vignette": 0.0, "grain": 0.0}


def look_for(cfg: dict, scene: str | None) -> dict:
    """A scene's look: engines.ai_finish.composite.look, with the scene's own (composite.scenes[scene]) over it."""
    comp = cfg.get("composite") or {}
    out = {**LOOK, **{k: v for k, v in (comp.get("look") or {}).items() if k in LOOK}}
    out.update({k: v for k, v in ((comp.get("scenes") or {}).get(scene or "") or {}).items() if k in LOOK})
    return out


def _frames(path: Path, w: int, h: int, colour: bool, count: int | None = None):
    import numpy as np  # noqa: PLC0415
    args = ["ffmpeg", "-loglevel", "error", "-i", str(path), "-vf", f"scale={w}:{h}"]
    if count:
        args += ["-frames:v", str(count)]
    raw = subprocess.run([*args, "-f", "rawvideo", "-pix_fmt", "rgb24" if colour else "gray", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape((-1, h, w, 3) if colour else (-1, h, w))


def _probe(path: Path) -> tuple[int, int, float]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = (int(x) for x in s["r_frame_rate"].split("/"))
    return int(s["width"]), int(s["height"]), num / den if den else 24.0


def _blur(a, sigma: float):
    """A Gaussian blur (pillow's, fast) of an [h, w] or [h, w, 3] float image in 0-1."""
    import numpy as np  # noqa: PLC0415
    from PIL import Image, ImageFilter  # noqa: PLC0415
    if sigma <= 0.3:
        return a
    im = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype("uint8"))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(sigma)), dtype="float32") / 255.0


def _grow(a, n: int):
    """`a` ([h, w]) with each pixel the largest within n pixels across and down (a square dilation)."""
    import numpy as np  # noqa: PLC0415
    out = a.copy()
    for axis in (1, 0):
        src = out.copy()
        for d in range(1, n + 1):
            if axis == 1:
                out[:, d:] = np.maximum(out[:, d:], src[:, :-d])
                out[:, :-d] = np.maximum(out[:, :-d], src[:, d:])
            else:
                out[d:] = np.maximum(out[d:], src[:-d])
                out[:-d] = np.maximum(out[:-d], src[d:])
    return out


def _smooth(v, n: int):
    """A centred moving average over the first axis, the ends mirrored."""
    import numpy as np  # noqa: PLC0415
    if n <= 1 or len(v) < 2:
        return v
    r = min(n // 2, len(v) - 1)
    pad = np.concatenate([v[r:0:-1], v, v[-2:-r - 2:-1]], axis=0)
    c = np.cumsum(np.concatenate([np.zeros_like(v[:1]), pad], axis=0), axis=0)
    return (c[2 * r + 1:] - c[:-2 * r - 1]) / (2 * r + 1)


def _screen(a, b):
    return 1.0 - (1.0 - a) * (1.0 - b)


def _luma(f):
    return f[..., 0] * 0.2126 + f[..., 1] * 0.7152 + f[..., 2] * 0.0722


# -- colour: sRGB <-> Lab (D65), for the key ---------------------------------------------------------------

_M = ((0.4124, 0.3576, 0.1805), (0.2126, 0.7152, 0.0722), (0.0193, 0.1192, 0.9505))
_WHITE = (0.95047, 1.0, 1.08883)


def lab(rgb_):
    """[..., 3] sRGB in 0-1 -> Lab."""
    import numpy as np  # noqa: PLC0415
    c = np.where(rgb_ <= 0.04045, rgb_ / 12.92, ((rgb_ + 0.055) / 1.055) ** 2.4)
    xyz = (c @ np.array(_M, dtype="float32").T) / np.array(_WHITE, dtype="float32")
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def rgb(lab_):
    """Lab -> [..., 3] sRGB in 0-1 (clipped)."""
    import numpy as np  # noqa: PLC0415
    fy = (lab_[..., 0] + 16) / 116
    f = np.stack([fy + lab_[..., 1] / 500, fy, fy - lab_[..., 2] / 200], axis=-1)
    xyz = np.where(f > 0.206893, f ** 3, (f - 16 / 116) / 7.787) * np.array(_WHITE, dtype="float32")
    c = np.clip(xyz @ np.linalg.inv(np.array(_M, dtype="float32")).T, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055).astype("float32")


def lab_stats(images) -> tuple[list[float], list[float]]:
    """Mean and spread of L, a and b over some images ([n, h, w, 3] or [h, w, 3], 0-255 or 0-1)."""
    import numpy as np  # noqa: PLC0415
    a = np.asarray(images, dtype="float32")
    if a.max() > 1.5:
        a = a / 255.0
    px = lab(a.reshape(-1, 3)[:: max(1, a.size // 3 // 200_000)])
    return px.mean(axis=0).tolist(), (px.std(axis=0) + 1e-3).tolist()


def key_change(shot: tuple, key: tuple, strength: float) -> tuple[list[float], list[float]]:
    """The change towards a colour key, per Lab channel (scale, then shift): x -> x * scale + shift. The colour
    cast (a and b means) moves `strength` of the way; brightness, contrast and the colours' spread half that."""
    (ms, ss), (mk, sk) = shot, key
    scale, shift = [], []
    for c in range(3):
        part = strength * (0.5 if c == 0 else 1.0)
        s = 1.0 + 0.5 * strength * (min(max(sk[c] / ss[c], KEY_SCALE[0]), KEY_SCALE[1]) - 1.0)
        target = ms[c] + part * (mk[c] - ms[c])
        scale.append(s)
        shift.append(target - ms[c] * s)
    return scale, shift


# -- the 3D's depth and camera --------------------------------------------------------------------------------

def distance(g, near: float, far: float):
    """Metres from the camera of the depth guide's grey `g` (0-1): the guide maps near / z from near / far ..
    1 onto FLOOR .. 1 (guides._depth_material). The sky (below SKY) is infinitely far."""
    import numpy as np  # noqa: PLC0415
    g = np.asarray(g, dtype="float32")
    k = near / far
    inv = k + (g - FLOOR) * (1 - k) / (1 - FLOOR)
    return np.where(g < SKY, np.inf, near / np.maximum(inv, k))


def blur_circle(z, at: float, camera: dict, width: int):
    """The thin lens's circle of confusion, its diameter in pixels across `width`, of what is `z` metres away
    when the lens is focused `at` metres: f^2 / (N (at - f)) * |z - at| / z, on a sensor `sensor_mm` wide."""
    import numpy as np  # noqa: PLC0415
    f = camera["lens_mm"] / 1000.0
    at = max(at, f * 1.05)
    z = np.asarray(z, dtype="float32")
    seen = np.isfinite(z)
    zs = np.where(seen, z, 1.0)
    rel = np.where(seen, np.abs(zs - at) / np.maximum(zs, 1e-3), 1.0)
    return f * f / (camera["fstop"] * (at - f)) * rel / (camera["sensor_mm"] / 1000.0) * width


def focus_at(camera: dict, n: int) -> list[float]:
    """The focus distance at each of the shot's n frames, from the camera's (frame, metres) samples."""
    import numpy as np  # noqa: PLC0415
    samples = sorted(camera.get("focus_m") or [])
    if not samples:
        return []
    frames = [s[0] - samples[0][0] for s in samples]
    return np.interp(np.arange(n), frames, [s[1] for s in samples]).tolist()


def horizon_colour(frames, guides) -> list[float] | None:
    """The sky's colour at the horizon over the shot: the band of sky just above its lowest row, in every
    column that has sky. None when the shot has no sky."""
    import numpy as np  # noqa: PLC0415
    picks = []
    for f, g in zip(frames, guides):
        sky = g < SKY
        cols = np.flatnonzero(sky.any(axis=0))
        if len(cols) < sky.shape[1] * 0.05:
            continue
        h = sky.shape[0]
        low = h - 1 - np.argmax(sky[::-1, cols], axis=0)          # each column's lowest sky row
        rows = (low[None, :] - np.arange(max(1, int(HORIZON * h)))[:, None]).clip(0)
        ok = sky[rows, cols[None, :]]
        picks.append(f[rows, cols[None, :]][ok])
    if not picks:
        return None
    return np.concatenate(picks).mean(axis=0).tolist()


# -- the steps, on one frame (float, 0-1) -------------------------------------------------------------------

def air(f, g, near: float, far: float, half: float, colour) -> Any:
    import numpy as np  # noqa: PLC0415
    z = distance(g, near, far)
    w = np.where(np.isfinite(z), 1.0 - np.exp(-math.log(2) * np.where(np.isfinite(z), z, 0) / half), 0.0)
    w = w * (1.0 - np.clip((_luma(f) - 0.7) / 0.25, 0, 1))          # a far lantern still shines through
    return f + w[..., None].astype("float32") * (np.asarray(colour, dtype="float32") - f)


def painted_nearer(est, g, people):
    """The guide's grey (0-1) of what the finish painted nearer than the 3D, 0 elsewhere: the finish's own depth
    (`est`, a depth model's disparity, no units) put on the guide's scale by two levels both agree on: the open
    space's (the guide's grey under OPEN, the model's 10th percentile there) and the near things' (the 75th
    percentile of the solid pixels in both), and kept where it is NEARER than the guide. None when the frame has
    too little open or solid to measure."""
    import numpy as np  # noqa: PLC0415
    open_, solid = g <= OPEN, g > OPEN
    if people is not None:
        open_, solid = open_ & ~people, solid | people
    if open_.mean() < 0.02 or solid.mean() < 0.01:
        return None
    lo, hi = float(np.quantile(est[open_], 0.10)), float(np.quantile(est[solid], 0.75))
    g_lo, g_hi = float(np.median(g[open_])), float(np.quantile(g[solid], 0.75))
    if hi - lo <= 1e-6:
        return None
    theirs = np.clip(g_lo + (est - lo) / (hi - lo) * (g_hi - g_lo), 0, 1)
    return np.where(theirs - g > NEARER, theirs, 0.0).astype("float32")


def held_depth(g, people, h: int):
    """The guide (uint8 [h, w]) as the focus measures it, 0-1: grown by EDGE, and the people's depth carried
    RAMP out from them and faded over RAMP again, so the background around a figure ramps from its focus."""
    import numpy as np  # noqa: PLC0415
    grown = _grow(g, max(1, int(EDGE * h))).astype("float32") / 255.0
    if people is None or not people.any():
        return grown
    theirs = _grow(np.where(people, g, 0).astype("uint8"), max(1, int(RAMP * h))).astype("float32") / 255.0
    return np.maximum(grown, _blur(theirs, RAMP * h))


def focus(f, circle):
    """Each pixel blurred by its circle of confusion (`circle`, diameters in pixels), between four levels of
    blur: none, a third, two thirds and all of the widest."""
    import numpy as np  # noqa: PLC0415
    widest = float(circle.max())
    if widest < 1.0:
        return f
    levels = [f] + [_blur(f, widest * k / 3 / 4) for k in (1, 2, 3)]   # a disc of diameter d: sigma d / 4
    t = np.clip(circle / (widest / 3), 0, 3)
    i = np.minimum(t.astype("int32"), 2)
    frac = (t - i)[..., None]
    stack = np.stack(levels)
    rows, cols = np.indices(i.shape)
    return (1 - frac) * stack[i, rows, cols] + frac * stack[i + 1, rows, cols]


def glow(f, strength: float, h: int):
    import numpy as np  # noqa: PLC0415
    hi = f * np.clip((_luma(f) - GLOW_FROM) / (1 - GLOW_FROM), 0, 1)[..., None]
    bloom = sum(weight * _blur(hi, size * h) for size, weight in GLOW_SIZES)
    return _screen(f, np.clip(bloom * strength * 1.5, 0, 1))


def vignette(h: int, w: int, strength: float):
    import numpy as np  # noqa: PLC0415
    y, x = np.mgrid[0:h, 0:w].astype("float32")
    d = np.sqrt(((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2) / math.sqrt(2)
    t = np.clip((d - 0.45) / 0.55, 0, 1)
    return (1.0 - strength * t * t * (3 - 2 * t))[..., None]


def grain(h: int, w: int, levels: float, k: int):
    import numpy as np  # noqa: PLC0415
    return np.random.default_rng(1000 + k).normal(0, levels / 255.0, (h, w, 1)).astype("float32")


# -- the shot -------------------------------------------------------------------------------------------------

def composite(finish: Path, guide: Path, out: Path, look: dict, people: Path | None = None,
              key: Path | None = None, camera: dict | None = None, estimate=None) -> dict:
    """`finish` photographed with `look` (look_for), by its depth `guide` and its people pass: <out>.mp4, a
    picture of its middle frame before and after (<out>-before-after.jpg) and what was done
    (<out>.json). `key` is the scene's colour key (a frame or a still: the art board); `camera` the
    3D camera (seen.json's "camera"), without which there is no focus and no air; `estimate` a depth model
    (finish_check.depth_anything()), without which there is no focus. Returns what was done."""
    import numpy as np  # noqa: PLC0415
    w, h, fps = _probe(finish)
    fin = _frames(finish, w, h, True)
    gd = _frames(guide, w, h, False, count=len(fin))
    ppl = _frames(people, w, h, False, count=len(fin)) > 127 if people is not None and people.exists() else None
    n = min(len(fin), len(gd), len(ppl) if ppl is not None else len(fin))
    fin, gd = fin[:n], gd[:n]
    ppl = ppl[:n] if ppl is not None else None
    report: dict[str, Any] = {"finish": finish.name, "frames": n, "look": dict(look), "done": []}

    gains = np.ones((n, 3), dtype="float32")
    if look["deflicker"] > 0 and n > 2:
        small = fin[:, ::4, ::4].astype("float32") / 255.0
        keep = ~ppl[:, ::4, ::4] if ppl is not None else np.ones(small.shape[:3], dtype=bool)
        means = np.stack([small[k][keep[k]].mean(axis=0) if keep[k].any() else small[k].reshape(-1, 3).mean(0)
                          for k in range(n)]) + 1e-3
        gains = 1.0 + look["deflicker"] * (_smooth(means, WINDOW) / means - 1.0)
        gains = np.clip(gains, 1 - MAX_GAIN, 1 + MAX_GAIN).astype("float32")
        report["done"].append("deflicker")
        report["deflicker"] = {"most": round(float(np.abs(gains - 1).max()), 4)}

    change = None
    scale, shift = 1.0, 0.0
    if look["key"] > 0 and key is not None and key.exists():
        from PIL import Image  # noqa: PLC0415
        kimg = np.asarray(Image.open(key).convert("RGB"))
        change = key_change(lab_stats(fin[:: max(1, n // 12)]), lab_stats(kimg), float(look["key"]))
        scale, shift = np.array(change[0], dtype="float32"), np.array(change[1], dtype="float32")
        report["done"].append("key")
        report["key"] = {"from": key.name, "scale": [round(x, 3) for x in change[0]],
                         "shift": [round(x, 2) for x in change[1]]}

    def steady(k: int):
        f = np.clip(fin[k].astype("float32") / 255.0 * gains[k], 0, 1)
        return rgb(lab(f) * scale + shift) if change is not None else f

    cam = camera if isinstance(camera, dict) else {}
    near_far = cam.get("near_far_m")
    colour = None
    if look["air"] > 0 and near_far:
        picks = range(0, n, max(1, n // 8))
        colour = horizon_colour([steady(k) for k in picks], [gd[k] / 255.0 for k in picks])
        if colour is not None:
            report["done"].append("air")
            report["air"] = {"colour": [round(c, 3) for c in colour], "half_m": look["air"], "near_far_m": near_far}
    lens_on = look["focus"] > 0 and cam.get("dof") and near_far and cam.get("lens_mm")
    at = focus_at(cam, n) if lens_on and estimate is not None else []
    if lens_on and estimate is None:
        report["focus"] = {"skipped": "no depth model (torch and transformers) for what the finish painted nearer"}
    nearer: dict[int, Any] = {}
    if estimate is not None and (at or colour is not None):
        from PIL import Image  # noqa: PLC0415
        lw, lh = LOOK_SIZE
        looks = list(range(0, n, LOOK_EVERY))
        small = [np.asarray(Image.fromarray(fin[k]).resize((lw, lh), Image.BILINEAR)) for k in looks]
        for k, e in zip(looks, estimate(small)):
            gs = np.asarray(Image.fromarray(gd[k]).resize((lw, lh), Image.BILINEAR), dtype="float32") / 255.0
            ps = (np.asarray(Image.fromarray(ppl[k].astype("uint8") * 255).resize((lw, lh), Image.NEAREST)) > 127
                  if ppl is not None else None)
            m = painted_nearer(np.asarray(e, dtype="float32"), gs, ps)
            if m is not None and m.any():
                nearer[k] = np.asarray(Image.fromarray(m, mode="F").resize((w, h), Image.BILINEAR), dtype="float32")
        report["painted_nearer"] = {"looked_at": len(looks), "frames_with_some": len(nearer)}
    if at:
        report["done"].append("focus")
        report["focus"] = {"lens_mm": cam["lens_mm"], "fstop": cam["fstop"],
                           "at_m": [round(min(at), 2), round(max(at), 2)], "widest_px": 0.0}
    for step in ("glow", "vignette", "grain"):
        if look[step] > 0:
            report["done"].append(step)
    shade = vignette(h, w, float(look["vignette"])) if look["vignette"] > 0 else None
    cap = MAX_BLUR * h / 720

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                            f"{w}x{h}", "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-crf", "16",
                            "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                            str(out.with_suffix(".mp4"))], stdin=subprocess.PIPE)
    middle, after_mid = n // 2, None
    try:
        for k in range(n):
            f = steady(k)
            g = gd[k].astype("float32") / 255.0
            if nearer:                                  # the nearest look at the finish's own depth
                g = np.maximum(g, nearer[min(nearer, key=lambda j: abs(j - k))])
            if colour is not None and near_far:
                f = air(f, g, near_far[0], near_far[1], float(look["air"]), colour)
            if at and near_far:
                held = held_depth((g * 255 + 0.5).astype("uint8"), ppl[k] if ppl is not None else None, h)
                circle = blur_circle(distance(held, *near_far), at[k], cam, w) * float(look["focus"])
                circle = np.minimum(circle, cap)
                report["focus"]["widest_px"] = max(report["focus"]["widest_px"], round(float(circle.max()), 1))
                f = focus(f, circle)
            if look["glow"] > 0:
                f = glow(f, float(look["glow"]), h)
            if shade is not None:
                f = f * shade
            if look["grain"] > 0:
                f = f + grain(h, w, float(look["grain"]), k)
            frame = (np.clip(f, 0, 1) * 255 + 0.5).astype("uint8")
            if k == middle:
                after_mid = frame
            assert enc.stdin is not None
            enc.stdin.write(frame.tobytes())
    finally:
        if enc.stdin is not None:
            enc.stdin.close()
        enc.wait()
    if enc.returncode:
        raise RuntimeError(f"ffmpeg could not write {out.with_suffix('.mp4')}")
    from PIL import Image, ImageDraw  # noqa: PLC0415
    pair = Image.fromarray(np.concatenate([fin[middle], after_mid], axis=1))
    draw = ImageDraw.Draw(pair)
    draw.text((8, 6), "finish", fill=(255, 255, 0))
    draw.text((w + 8, 6), "composited: " + ", ".join(report["done"]), fill=(255, 255, 0))
    pair.save(f"{out}-before-after.jpg", quality=90)
    report["clip"] = out.with_suffix(".mp4").name
    report["picture"] = f"{out.name}-before-after.jpg"
    Path(f"{out}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report
