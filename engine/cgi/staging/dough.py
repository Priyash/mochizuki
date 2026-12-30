"""Rice being pounded: what a soft, sticky mass does under a mallet and in a pair of hands.

The rice in the mortar was one hard egg. The mallet went through it to the stone, and Tsumugi's fold tipped it as
she would a pebble; the finish painted a hard egg, with a hole where the mallet had been. Here it is a body with a
volume, worked out for every frame from what touches it:

    pressed   the mallet's end is where the plan has it; no rice is left inside it. What it displaces rises round it
              and the mass spreads.
    sticks    as the mallet lifts, the rice it touched comes up with it, thinner as it goes, then lets go and sinks.
    keeps     the print stays when the mallet has gone, closing slowly, until hands turn the rice.
    folded    turned, the near side is lifted, laid over the rest and pressed in: a fresh, uneven mound.

Pure Python: the plan says what touches the rice (contacts, turns), the renderer asks for each frame's points, and
the tests can hold it to account. The rice's own space: its origin, Z up, metres (as the plan's "at")."""
from __future__ import annotations

import math

RADIUS, TOP = 0.165, 0.067             # the mound at rest: how wide, and how high over its origin
FLOOR = ((0.0, -0.065), (0.09, -0.055), (0.18, -0.025), (0.25, 0.025), (0.30, 0.06))   # the mortar's bowl under it
RINGS, AROUND = 16, 56                 # the grid of its top, and of its underside
HEAD_R = 0.085                         # the mallet's end
LEFT_UNDER = 0.014                     # rice left between the mallet and the stone
STICK = 0.13                           # how far the rice follows the mallet up before it lets go
SPREAD = 0.13                          # how much wider a blow makes it
FOLD = (0.22, 0.60, 0.80)              # shares of a turn: hands under it, laid over, pressed in (hands.TURN_KEYS)


def floor_at(r: float) -> float:
    for (r0, z0), (r1, z1) in zip(FLOOR, FLOOR[1:]):
        if r <= r1:
            return z0 + (z1 - z0) * (r - r0) / (r1 - r0)
    return FLOOR[-1][1]


def smooth(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def mallet_end(at, rot, half: float = 0.16) -> tuple[list[float], list[float]] | None:
    """The middle of the mallet's lower end and the way it faces (down), from its place and turn (degrees, XYZ);
    None when it lies on its side."""
    x, y, z = (math.radians(v) for v in rot)
    axis = [math.cos(z) * math.cos(y), math.sin(z) * math.cos(y), -math.sin(y)]      # the head's own X, turned
    if abs(axis[2]) < 0.5:
        return None
    if axis[2] > 0:
        axis = [-v for v in axis]
    return [at[i] + axis[i] * half for i in range(3)], axis


def contacts(rice_at, mallet: list[dict]) -> list[dict | None]:
    """The mallet's end in the rice's space on each frame of its motion, or None when it is nowhere near."""
    out: list[dict | None] = []
    for m in mallet:
        end = mallet_end(m["at"], m.get("rot", (0, 0, 0)))
        if end is None:
            out.append(None)
            continue
        c = [end[0][i] - rice_at[i] for i in range(3)]
        near = math.hypot(c[0], c[1]) < RADIUS and c[2] < TOP + STICK + 0.12
        out.append({"c": [round(v, 4) for v in c], "n": [round(v, 4) for v in end[1]]} if near else None)
    return out


def _lumps(x: float, y: float, seed: float) -> float:
    """An uneven surface, -1 to 1, its own for each seed (each fold and blow leaves another)."""
    s = seed * 1.7
    return (math.sin(31 * x + 2.1 * s) * math.cos(27 * y - 1.3 * s) + 0.6 * math.sin(52 * x - 44 * y + 3.7 * s)
            + 0.4 * math.cos(71 * y + 23 * x + s)) / 2.0


def states(frames: int, fps: int, touch: list, turns: list) -> list[dict]:
    """The rice's state on each frame, from the contacts and the turns ({"from", "to": seconds, "away": the way to
    who turns it}): its print (where, how deep a mark is left), how far it has spread, what the mallet pulls up, the
    fold, and which surface it has."""
    out: list[dict] = []
    mark: dict | None = None
    keep = spread = pull = 0.0
    hit_at, seed, prev_seed = -1e9, 1.0, 1.0
    away = [1.0, 0.0]
    fresh = -1e9                               # when it was last folded
    clear = True                               # the mallet has been out of the rice since its last blow
    for f in range(frames):
        t = f / fps
        c = touch[f] if f < len(touch) else None
        fold = press = 0.0
        turn = next((a for a in turns if a["from"] <= t <= a["to"]), None)
        x = (t - turn["from"]) / max(1e-6, turn["to"] - turn["from"]) if turn else 0.0
        clear = clear or c is None or c["c"][2] > TOP + 0.02
        under = c is not None and c["c"][2] < TOP - 0.004 and not (turn and FOLD[0] < x < FOLD[2])
        if c is not None and under and (clear or mark is None or c["c"][2] <= mark["c"][2]):   # going in, not out
            clear = False
            if t - hit_at > 0.4:                   # a new blow: another surface
                prev_seed, seed, hit_at = seed, seed + 1.0, t
            mark, keep, pull = c, 1.0, 0.0
            depth = (TOP - c["c"][2]) / (TOP - FLOOR[0][1])
            spread = max(spread, min(1.0, depth * 1.25))
        if mark is not None:
            gap = (c["c"][2] - mark["c"][2]) if c is not None else 9.0
            if keep >= 0.98 and gap <= 0.002:
                pass                           # pressed: held
            elif gap < STICK:                  # it lifts: the rice it touched follows, less and less
                pull = gap * (1.0 - 0.45 * gap / STICK)
                keep = max(0.62, 1.0 - 2.2 * gap)
            else:
                pull *= math.exp(-1.0 / (0.07 * fps))
                keep = 0.40 + (keep - 0.40) * math.exp(-1.0 / (0.9 * fps))
                spread = 0.55 + (spread - 0.55) * math.exp(-1.0 / (1.1 * fps)) if spread > 0.55 else spread
        if turn is not None:
            away = list(turn["away"])
            if FOLD[0] < x <= FOLD[1]:
                fold = smooth((x - FOLD[0]) / (FOLD[1] - FOLD[0]))
            elif FOLD[1] < x < FOLD[2]:
                fold, press = 1.0, smooth((x - FOLD[1]) / (FOLD[2] - FOLD[1]))
            elif x >= FOLD[2] and mark is not None or (x >= FOLD[2] and t - fresh > 0.4):
                mark, keep, spread, pull, fresh = None, 0.0, 0.0, 0.0, t
                prev_seed, seed = seed, seed + 1.0
        out.append({"mark": mark, "keep": round(keep, 3), "spread": round(spread, 3), "pull": round(pull, 4),
                    "fold": round(fold, 3), "press": round(press, 3), "away": away, "seed": seed, "was": prev_seed})
    return out


def _top(x: float, y: float, q: float, wide: float, s: dict, seed: float, plain: bool) -> float:
    """The height of the rice's top over a point (q: 0 its middle to 1 its edge)."""
    base = floor_at(math.hypot(x, y))
    high = (TOP - FLOOR[0][1]) * (RADIUS / wide) ** 2
    thick = high * max(0.0, 1.0 - q ** 2.4) ** 0.62 * (1.0 + 0.10 * _lumps(x, y, seed))
    mark = None if plain else s["mark"]
    if mark is not None:
        cx, cy, cz = mark["c"]
        nx, ny, nz = mark["n"]
        d = math.hypot(x - cx, y - cy)
        inside = 1.0 - smooth((d - HEAD_R + 0.006) / 0.02)
        plane = cz - ((x - cx) * nx + (y - cy) * ny) / nz - base
        cut = min(thick, max(LEFT_UNDER, plane))
        thick += (cut - thick) * inside * s["keep"]
        ring = math.exp(-((d - HEAD_R - 0.028) / 0.026) ** 2)               # pushed up round it
        thick += 0.044 * s["keep"] * ring * (1.0 - q ** 4)
        if s["pull"] > 0.001:                                              # clinging to the mallet as it lifts
            neck = max(0.022, 0.066 - 0.30 * s["pull"])
            thick += s["pull"] * math.exp(-(d / neck) ** 2) * (1.0 + 0.12 * _lumps(3 * x, 3 * y, seed))
    return base + thick


def points(s: dict) -> list[tuple[float, float, float]]:
    """The rice's points for a state: its top's middle, the top's rings from the middle out, then the underside's."""
    wide = RADIUS * (1.0 + SPREAD * s["spread"])
    seed = s["seed"]

    def place(ring: int, j: int, top: bool) -> tuple[float, float, float]:
        q = ring / RINGS
        a = math.tau * j / AROUND
        edge = wide * (1.0 + 0.035 * math.sin(2 * a + seed) + 0.025 * math.sin(5 * a - 1.3 * seed))
        x, y = q * edge * math.cos(a), q * edge * math.sin(a)
        if not top:
            return x, y, floor_at(math.hypot(x, y)) + 0.001
        z = _top(x, y, q, wide, s, seed, False)
        return x, y, z

    pts = [place(0, 0, True)] + [place(i, j, True) for i in range(1, RINGS + 1) for j in range(AROUND)]
    pts += [place(0, 0, False)] + [place(i, j, False) for i in range(1, RINGS) for j in range(AROUND)]
    if s["fold"] <= 0.0:
        return pts
    ax, ay = s["away"]
    turn = math.radians(158.0) * s["fold"]
    hinge, lift = 0.015, floor_at(0.0) + 0.045
    out = []
    for x, y, z in pts:
        u = x * ax + y * ay - hinge
        if u > 0:                              # her side of it: up and over, bending where it folds
            a = turn * smooth(u / 0.06)
            r = z - lift
            u2, z2 = u * math.cos(a) - r * math.sin(a), lift + u * math.sin(a) + r * math.cos(a)
            u2, z2 = u2 * (1 - 0.1 * s["press"]), z2 * (1 - 0.30 * s["press"])
            x, y = x + (u2 - u) * ax, y + (u2 - u) * ay
            z = max(z2, floor_at(math.hypot(x, y)) + 0.002)
        out.append((x, y, z))
    if s["press"] > 0:                         # pressed in: towards the mound it is when the hands have gone
        rest = points({**s, "mark": None, "keep": 0.0, "spread": 0.0, "pull": 0.0, "fold": 0.0, "press": 0.0,
                       "seed": seed + 1.0})
        k = s["press"]
        out = [tuple(p[i] + (q[i] - p[i]) * k for i in range(3)) for p, q in zip(out, rest)]   # type: ignore[misc]
    return out


def faces() -> list[tuple[int, ...]]:
    """The faces over points(): a closed body."""
    under = 1 + RINGS * AROUND
    out: list[tuple[int, ...]] = []

    def at(ring: int, j: int) -> int:
        return 1 + (ring - 1) * AROUND + j % AROUND

    def low(ring: int, j: int) -> int:
        return at(RINGS, j) if ring == RINGS else under + 1 + (ring - 1) * AROUND + j % AROUND

    for j in range(AROUND):
        out.append((0, at(1, j), at(1, j + 1)))
        out.append((under, low(1, j + 1), low(1, j)))
        for i in range(1, RINGS):
            out.append((at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)))
            out.append((low(i, j + 1), low(i + 1, j + 1), low(i + 1, j), low(i, j)))
    return out


def volume(pts: list) -> float:
    """Its volume, litres (the divergence theorem over its faces)."""
    v = 0.0
    for f in faces():
        a = pts[f[0]]
        for k in range(1, len(f) - 1):
            b, c = pts[f[k]], pts[f[k + 1]]
            v += (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2])
                  + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
    return v * 1000.0
