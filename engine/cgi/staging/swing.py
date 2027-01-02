"""What hangs follows late: hair, an apron, the skirt of a jacket, each on a damped spring of its own.

A head that turned took its hair with it like a helmet, and a back that bowed took its apron like a board. In life a
loose end starts after what it hangs from, runs past it when it stops, and settles; animators draw it by hand as
follow-through. Here the end of each hanging thing is a weight on a spring: where it would be if it were stiff is
known (staging/body.py's moves), and how far it lags behind is

    x'' = -w^2 x - 2 z w x' - a          w its own slow beat, z how fast it settles, a what it hangs from speeding up

with a night breeze too light to see but for what hangs in it. Pure Python, no chance in it beyond the shot's seed:
the same shot always swings the same way."""
from __future__ import annotations

import math

Vec = list[float]                   # by itself, as body.py is: Blender loads this file alone
Mat = list[list[float]]

# beat (a second), settling (1: no overshoot), the most it may swing and the breeze's share, in head heights
HAIR = {"hz": 1.7, "settle": 0.32, "most": 0.11, "breeze": 0.010}
APRON = {"hz": 1.2, "settle": 0.30, "most": 0.16, "breeze": 0.008}
SKIRT = {"hz": 1.9, "settle": 0.45, "most": 0.05, "breeze": 0.003}
SUBSTEPS = 4


def add(a, b, k: float = 1.0) -> Vec:
    return [a[i] + b[i] * k for i in range(3)]


def turn(m: Mat, v) -> Vec:
    return [sum(m[i][k] * v[k] for k in range(3)) for i in range(3)]


def transposed(m: Mat) -> Mat:
    return [[m[j][i] for j in range(3)] for i in range(3)]


def carried(moves: list[dict[str, tuple[Mat, Vec]]], bone: str, point) -> list[Vec]:
    """Where a point of the bind pose goes, frame by frame, were it fixed to `bone`."""
    return [add(turn(m[bone][0], point), m[bone][1]) for m in moves]


def lag(path: list[Vec], fps: int, kind: dict, H: float, phase: float = 0.0, quick: float = 1.0) -> list[Vec]:
    """How far the end of something that hangs is from where `path` has it, each frame, metres. It hangs at rest when
    the shot begins. phase: of the breeze, so that two locks do not wave as one; quick: its own beat's share."""
    n = len(path)
    if n < 2:
        return [[0.0, 0.0, 0.0] for _ in path]
    dt = 1.0 / fps
    w, z, most = math.tau * kind["hz"] * quick, kind["settle"], kind["most"] * H
    x: Vec = [0.0, 0.0, 0.0]
    v: Vec = [0.0, 0.0, 0.0]
    out = []
    for f in range(n):
        a, b, c = path[max(0, f - 1)], path[f], path[min(n - 1, f + 1)]
        push = [(a[i] - 2 * b[i] + c[i]) / dt ** 2 if 0 < f < n - 1 else 0.0 for i in range(3)]
        t = f * dt
        air = kind["breeze"] * H * w * w
        blow = (air * (0.6 * math.sin(math.tau * 0.23 * t + phase) + 0.4 * math.sin(math.tau * 0.61 * t + 2.1 * phase)),
                0.5 * air * math.sin(math.tau * 0.31 * t + 1.3 * phase), 0.0)
        h = dt / SUBSTEPS
        for _ in range(SUBSTEPS):
            v = [v[i] + h * (-w * w * x[i] - 2 * z * w * v[i] - push[i] + blow[i]) for i in range(3)]
            x = [x[i] + h * v[i] for i in range(3)]
        far = math.sqrt(sum(k * k for k in x))
        # near its most it gives less and less, as cloth drawn tight does; it never stops dead against a limit
        out.append([k * most * math.tanh(far / most) / far for k in x] if far > 1e-9 else [0.0, 0.0, 0.0])
    return out


def within(moves: list[dict[str, tuple[Mat, Vec]]], bone: str, lags: list[Vec]) -> list[Vec]:
    """The lags as the bind pose sees them (the renderer's shape keys bend it before its bones move it)."""
    return [turn(transposed(m[bone][0]), x) for m, x in zip(moves, lags)]


def kept_out(lags: list[Vec], outward, share: float = 0.2) -> list[Vec]:
    """Lags of something lying against a body: outwards freely, inwards only a `share` of it, so hair does not
    swing into a cheek nor a jacket into a leg. outward: a unit direction, level."""
    out = []
    for x in lags:
        inward = -(x[0] * outward[0] + x[1] * outward[1])
        if inward > 0:
            x = add(x, [outward[0], outward[1], 0.0], inward * (1 - share))
        out.append(x)
    return out


def drop_weight(z: float, top: float, end: float, power: float = 1.6) -> float:
    """How much of the swing a point at height z has: none at `top`, where it is held, all at its `end`."""
    return max(0.0, min(1.0, (top - z) / max(1e-9, top - end))) ** power

