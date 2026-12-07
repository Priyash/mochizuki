"""Is a finished shot made up? It is checked against its 3D by a program, so a made-up detail is found before
anyone watches the shot, and the same way every time:

    made_up   something near where the 3D has open space: the finish's own depth (Depth Anything V2 Small,
              Apache 2.0, on the CPU) against the 3D's depth guide. A railing over the sea, a house or a
              lantern where the camera sees sky comes out nearer than the 3D, which has nothing there.
    pop_ins   a patch that changes suddenly where the 3D does not change: steam that comes and goes, flour
              that appears on a nose. Each patch is weighed against its own usual change over the shot, so
              the sea's glitter or a drifting cloud is not one; the people are left out (their faces act).
    seams     a frame that changes all over, far more than the shot's frames usually do: two chained
              clips that do not meet.

Frames are counted from 0, as the clip's frames are (frame 81 is the 82nd).

Each finding has its frames and a picture: the frame with what was found in red. Needs numpy and ffmpeg;
made_up also needs torch and transformers, and is left out (with a note) without them.
"""
from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

SIZE = (640, 360)              # the frames are looked at this size: details, not pixels
BLOCK = 20                     # a patch for pop_ins: 20 x 20 at 640 x 360
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"   # Apache 2.0 (the larger ones are not for commerce)
STILL = 1.5                    # a patch of the depth guide that changes less than this (of 255) has not moved
POP = 4.0                      # a sudden change: this many times the patch's own usual change ...
POP_MIN = 10.0                 # ... and at least this much (of 255)
SEAM = 6.0                     # a frame that changes this many times the shot's usual change: a jump
OPEN = 0.12                    # where the 3D's disparity is at most this, the camera sees sky or far set
NEARER = 0.15                  # the finish nearer than the 3D by this (disparity, 0-1) there: made up
SAMPLES = 9                    # frames given to the depth model, evenly over the shot
LIMITS = {"made_up": 0.02, "pop_ins": 0.01, "seams": 0}    # beyond these, the shot needs another look


def frames(path: Path, size: tuple[int, int] = SIZE, colour: bool = False, count: int | None = None):
    """A clip's frames at `size`, grey ([n, h, w]) or colour ([n, h, w, 3]), as uint8."""
    import numpy as np  # noqa: PLC0415
    w, h = size
    args = ["ffmpeg", "-loglevel", "error", "-i", str(path), "-vf", f"scale={w}:{h}"]
    if count:
        args += ["-frames:v", str(count)]
    raw = subprocess.run([*args, "-f", "rawvideo", "-pix_fmt", "rgb24" if colour else "gray", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape((-1, h, w, 3) if colour else (-1, h, w))


def _blur(a, s: float = 1.0):
    """A Gaussian blur over the last two axes."""
    import numpy as np  # noqa: PLC0415
    r = max(1, int(3 * s + 0.5))
    x = np.arange(-r, r + 1)
    k = np.exp(-x * x / (2 * s * s))
    k /= k.sum()
    a = a.astype("float32")
    pad = np.pad(a, [(0, 0)] * (a.ndim - 2) + [(r, r), (0, 0)], mode="edge")
    a = sum(k[i] * pad[..., i:i + a.shape[-2], :] for i in range(2 * r + 1))
    pad = np.pad(a, [(0, 0)] * (a.ndim - 1) + [(r, r)], mode="edge")
    return sum(k[i] * pad[..., i:i + a.shape[-1]] for i in range(2 * r + 1))


def _patches(a, b: int = BLOCK):
    """The mean of each b x b patch: [n, h, w] -> [n, h // b, w // b]."""
    n, h, w = a.shape
    return a[:, : h // b * b, : w // b * b].reshape(n, h // b, b, w // b, b).mean(axis=(2, 4))


def seams(fin) -> list[dict]:
    """Frames that change all over from the one before, SEAM times the shot's usual change or more."""
    import numpy as np  # noqa: PLC0415
    f = _blur(fin)
    change = np.abs(np.diff(f, axis=0)).mean(axis=(1, 2))
    usual = float(np.median(change)) or 1e-6
    return [{"frame": int(t) + 1, "times": round(float(change[t] / usual), 1)}
            for t in np.flatnonzero(change > SEAM * usual)]


def pop_ins(fin, guide, people=None) -> dict:
    """Patches that change suddenly where the 3D does not: each frame's share of the still patches that changed
    POP times their own usual change (and POP_MIN at least). `people`: [n, h, w] masks of who is in the frame,
    left out with the patches round them (a face acts where its depth does not change)."""
    import numpy as np  # noqa: PLC0415
    f, g = _blur(fin), _blur(guide)
    d = np.diff(f, axis=0)
    df = _patches(np.abs(d - d.mean(axis=(1, 2), keepdims=True)))     # a change of brightness is not a pop-in
    still = _patches(np.abs(np.diff(g, axis=0))) < STILL
    if people is not None:
        theirs = _patches(np.asarray(people[: len(fin)], dtype="float32"))
        near = (theirs[1:] > 0) | (theirs[:-1] > 0)
        grown = near.copy()
        grown[:, 1:] |= near[:, :-1]
        grown[:, :-1] |= near[:, 1:]
        grown[:, :, 1:] |= near[:, :, :-1]
        grown[:, :, :-1] |= near[:, :, 1:]
        still &= ~grown
    usual = np.median(df, axis=0, keepdims=True)
    hit = still & (df > np.maximum(POP * usual, POP_MIN))
    share = hit.sum(axis=(1, 2)) / np.maximum(still.sum(axis=(1, 2)), 1)
    worst = int(share.argmax()) if len(share) else 0
    return {"share": round(float(share.max()) if len(share) else 0.0, 4), "frame": worst + 1,
            "frames": [int(t) + 1 for t in np.flatnonzero(share > LIMITS["pop_ins"])], "hits": hit}


def depth_anything() -> Callable:
    """Depth Anything V2 Small on the CPU: images (uint8 [h, w, 3]) -> their relative disparity (nearer is
    more), each at its image's size."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from transformers import pipeline  # noqa: PLC0415
    torch.set_num_threads(max(1, torch.get_num_threads()))
    pipe = pipeline("depth-estimation", model=DEPTH_MODEL, device="cpu")

    def estimate(images) -> list:
        out = []
        for im in images:
            d = pipe(Image.fromarray(im))["predicted_depth"]
            d = torch.nn.functional.interpolate(d.reshape(1, 1, *d.shape[-2:]).float(), size=im.shape[:2],
                                                mode="bilinear", align_corners=False)[0, 0]
            out.append(np.asarray(d, dtype="float32"))
        return out
    return estimate


def _fit(est, guide, use):
    """`est` scaled and shifted to `guide` over the pixels `use` (least squares, the worst fifth left out once):
    the depth model's disparity has no units of its own."""
    import numpy as np  # noqa: PLC0415
    x, y = est[use].astype("float64"), guide[use].astype("float64")
    if x.size < 100 or x.std() < 1e-6:
        return est * 0 + guide.mean()
    for _ in range(2):
        a, b = np.polyfit(x, y, 1)
        r = np.abs(a * x + b - y)
        keep = r <= np.quantile(r, 0.8)
        x, y = x[keep], y[keep]
    return (a * est + b).astype("float32")


def made_up(fin_rgb, guide, people=None, estimate: Callable | None = None) -> dict:
    """Where the finish is nearer than the 3D by NEARER, in what the 3D leaves open (its disparity at most OPEN:
    sky, far sea), on SAMPLES frames: each frame's share of that open space, and the masks."""
    import numpy as np  # noqa: PLC0415
    n = len(fin_rgb)
    picks = sorted({int(round(i)) for i in np.linspace(0, n - 1, min(SAMPLES, n))})
    est = (estimate or depth_anything())([fin_rgb[i] for i in picks])
    shares, masks = [], []
    for i, e in zip(picks, est):
        g = guide[i].astype("float32") / 255.0
        open_ = g <= OPEN
        if people is not None:
            open_ &= ~np.asarray(people[i], dtype=bool)
        solid = g > OPEN                           # fitted on what the 3D has near: what is made up is in the open,
        fitted = _fit(e, g, solid if solid.mean() > 0.01 else g > 0.02)     # and would pull a fit over it askew
        hit = open_ & (fitted - g > NEARER)
        masks.append(hit)
        shares.append(float(hit.sum()) / max(int(open_.sum()), 1) if open_.sum() > 0.02 * g.size else 0.0)
    worst = int(np.argmax(shares)) if shares else 0
    return {"share": round(max(shares), 4) if shares else 0.0, "frame": picks[worst] if picks else 0,
            "frames": [picks[k] for k, s in enumerate(shares) if s > LIMITS["made_up"]],
            "masks": dict(zip(picks, masks))}


def _pair(before, after, out: Path, label: str) -> Path:
    """Two frames side by side, labelled: a jump, from the frame before it to the frame after."""
    import numpy as np  # noqa: PLC0415
    from PIL import Image, ImageDraw  # noqa: PLC0415
    im = Image.fromarray(np.concatenate([before, after], axis=1))
    ImageDraw.Draw(im).text((8, 6), label, fill=(255, 255, 0))
    im.save(out)
    return out


def _picture(frame, mask, out: Path, label: str) -> Path:
    """`frame` with `mask` (the frame's size, or patches) in red, and a label."""
    import numpy as np  # noqa: PLC0415
    from PIL import Image, ImageDraw  # noqa: PLC0415
    h, w = frame.shape[:2]
    m = np.asarray(mask, dtype=bool)
    if m.shape != (h, w):
        m = np.kron(m, np.ones((h // m.shape[0], w // m.shape[1]), dtype=bool))
        m = np.pad(m, ((0, h - m.shape[0]), (0, w - m.shape[1])))
    rgb = (np.stack([frame] * 3, axis=-1) if frame.ndim == 2 else frame).astype("float32")
    rgb[m] = rgb[m] * 0.4 + np.array([255.0, 40.0, 40.0]) * 0.6
    im = Image.fromarray(rgb.clip(0, 255).astype("uint8"))
    ImageDraw.Draw(im).text((8, 6), label, fill=(255, 255, 0))
    im.save(out)
    return out


def check(finish: Path, guide: Path, out: Path, people: Path | None = None, depth: bool = True,
          estimate: Callable | None = None) -> dict:
    """The three checks of `finish` against its depth `guide` (and its people pass, if it has one), written to
    <out>-check.json with a picture of each finding (<out>-made-up.png, -pop-in.png, -seam.png). Returns the
    report: each finding, `ok` (all within LIMITS) and the pictures' names."""
    import numpy as np  # noqa: PLC0415
    fin = frames(finish, colour=True)
    g = frames(guide, count=len(fin))
    p = frames(people, count=len(fin)) > 127 if people is not None and people.exists() else None
    n = min(len(fin), len(g), len(p) if p is not None else len(fin))
    fin, g = fin[:n], g[:n]
    p = p[:n] if p is not None else None
    grey = fin.astype("float32") @ np.array([0.299, 0.587, 0.114], dtype="float32")
    report: dict[str, Any] = {"finish": finish.name, "frames": n, "people_pass": p is not None, "pictures": []}
    report["seams"] = seams(grey)
    pops = pop_ins(grey, g, p)
    report["pop_ins"] = {k: v for k, v in pops.items() if k != "hits"}
    if report["seams"]:
        t = max(report["seams"], key=lambda s: s["times"])["frame"]
        report["pictures"].append(_pair(fin[t - 1], fin[t], Path(f"{out}-seam.png"),
                                        f"frames {t - 1} and {t}: the whole frame jumps").name)
    if pops["share"] > LIMITS["pop_ins"]:
        t = pops["frame"]
        report["pictures"].append(_picture(fin[t], pops["hits"][t - 1], Path(f"{out}-pop-in.png"),
                                           f"frame {t}: changes where the 3D does not").name)
    if depth:
        try:
            m = made_up(fin, g, p, estimate)
        except ImportError as e:
            report["made_up"] = {"skipped": f"needs torch and transformers ({e.name} is missing)"}
        else:
            report["made_up"] = {k: v for k, v in m.items() if k != "masks"}
            if m["share"] > LIMITS["made_up"]:
                t = m["frame"]
                report["pictures"].append(_picture(fin[t], m["masks"][t], Path(f"{out}-made-up.png"),
                                                   f"frame {t}: nearer than the 3D, where it is open").name)
    made = report.get("made_up", {})
    report["ok"] = (len(report["seams"]) <= LIMITS["seams"] and report["pop_ins"]["share"] <= LIMITS["pop_ins"]
                    and float(made.get("share", 0.0)) <= LIMITS["made_up"])
    Path(f"{out}-check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def summary(report: dict) -> str:
    """One line for a person: what was found, or that nothing was."""
    parts = []
    if report["seams"]:
        parts.append("a jump at frame " + ", ".join(str(s["frame"]) for s in report["seams"]))
    if report["pop_ins"]["share"] > LIMITS["pop_ins"]:
        parts.append(f"things popping in where the 3D is still ({report['pop_ins']['share']:.0%} of it at frame "
                     f"{report['pop_ins']['frame']})")
    made = report.get("made_up", {})
    if float(made.get("share", 0.0)) > LIMITS["made_up"]:
        parts.append(f"made-up things where the 3D is open ({made['share']:.0%} of it at frame {made['frame']})")
    elif "skipped" in made:
        parts.append(f"made-up check skipped: {made['skipped']}")
    return "; ".join(parts) if parts else "nothing made up, popping in or jumping"
