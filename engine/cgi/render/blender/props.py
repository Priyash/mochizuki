"""Props and set pieces, made from code so they are identical in every shot. Runs inside Blender.

Each builder makes one object (its origin where a hand or the floor would hold it) and
returns it. Continuity lives in the arguments: the bowl's gold seams are a number, not a
drawing, so chapter 1's bowl has one seam in every shot and chapter 3's has two.
"""
from __future__ import annotations

import importlib.util
import math
import random
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

from . import toon


def staging(module: str):
    """A module of engine/cgi/staging by its file: Blender's Python has no engine package, and the hands Blender
    builds must be the ones the plan placed (their size, their fingers' length)."""
    path = Path(__file__).resolve().parents[2] / "staging" / f"{module}.py"
    spec = importlib.util.spec_from_file_location(f"cgi_staging_{module}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dough = staging("dough")

COLOURS = {
    "stone": [0.42, 0.42, 0.44], "wood": [0.36, 0.22, 0.12], "dark_wood": [0.16, 0.1, 0.07],
    "rice": [0.95, 0.94, 0.9], "glaze": [0.07, 0.08, 0.14],
    "bowl_cream": [0.66, 0.58, 0.44], "bowl_brown": [0.27, 0.11, 0.05],
    "foam": [0.17, 0.23, 0.33], "sea_deep": [0.012, 0.028, 0.07], "gold": [1.0, 0.74, 0.24],
    "paper": [1.0, 0.62, 0.3], "lacquer": [0.32, 0.05, 0.04], "indigo": [0.16, 0.2, 0.44],
    "tatami": [0.62, 0.6, 0.38], "snow": [0.88, 0.92, 1.0], "ground": [0.3, 0.32, 0.25],
    "sea": [0.02, 0.05, 0.12], "moon": [1.0, 0.95, 0.82], "ash": [0.12, 0.11, 0.1], "ember": [1.0, 0.42, 0.12],
    "grass": [0.85, 0.78, 0.6], "stem": [0.45, 0.42, 0.3], "shoji": [0.86, 0.88, 0.95],
    # the Noto coast (chapter_styles 1): paddies harvested to stubble, their earth levees, rice drying on its
    # racks, glazed black roof tiles, lit windows, black pines, the rock of an islet, far ridges paler with distance
    "paddy": [0.42, 0.33, 0.16], "levee": [0.2, 0.21, 0.11], "sheaf": [0.72, 0.55, 0.24],
    "roof_tile": [0.045, 0.045, 0.06], "plaster": [0.78, 0.76, 0.7], "window": [1.0, 0.66, 0.3],
    "bark": [0.22, 0.16, 0.12], "pine": [0.07, 0.15, 0.09], "rock": [0.2, 0.19, 0.19],
    "ridge_near": [0.06, 0.08, 0.14], "ridge_far": [0.11, 0.14, 0.24],
}


class Kit:
    """Shared materials, so the same thing is the same colour everywhere."""

    def __init__(self, toon_cfg: dict):
        self.toon_cfg = toon_cfg
        self.cache: dict = {}

    def mat(self, key: str, base=None, emission: float = 0.0, texture: str = "", rim: bool = True):
        k = (key, emission, texture, rim)
        if k not in self.cache:
            self.cache[k] = toon.toon(key, base or COLOURS.get(key, [0.5, 0.5, 0.5]), self.toon_cfg, emission,
                                      texture, rim)
        return self.cache[k]


def _obj(name: str, bm: bmesh.types.BMesh, mats: list, smooth: bool = True):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    if smooth:
        for poly in me.polygons:
            poly.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def lathe(name: str, profile: list, mats: list, steps: int = 48):
    """A round thing from its half-profile [(radius, height), ...] spun about Z."""
    bm = bmesh.new()
    verts = [bm.verts.new((r, 0.0, z)) for r, z in profile]
    edges = [bm.edges.new((verts[i], verts[i + 1])) for i in range(len(verts) - 1)]
    bmesh.ops.spin(bm, geom=verts + edges, cent=(0, 0, 0), axis=(0, 0, 1), angle=math.tau, steps=steps,
                   use_merge=True)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return _obj(name, bm, mats)


def cylinder(bm, r: float, depth: float, matrix=None, segments: int = 24):
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments, radius1=r, radius2=r,
                          depth=depth, matrix=matrix or Matrix())


def box(name: str, size, mats, bevel: float = 0.0):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    ob = _obj(name, bm, mats, smooth=False)
    if bevel:
        m = ob.modifiers.new("bevel", "BEVEL")
        m.width = bevel
        m.segments = 2
    return ob


def sphere(name: str, r: float, mats, scale=(1, 1, 1), segments: int = 24):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=segments // 2, radius=r)
    bmesh.ops.scale(bm, vec=Vector(scale), verts=bm.verts)
    return _obj(name, bm, mats)


# ---------------------------------------------------------------- props
def mortar(kit: Kit, **_):
    prof = [(0.0, 0.0), (0.30, 0.0), (0.33, 0.02), (0.36, 0.14), (0.37, 0.32), (0.36, 0.40), (0.35, 0.42),
            (0.29, 0.42), (0.25, 0.385), (0.18, 0.335), (0.09, 0.305), (0.0, 0.295)]
    return lathe("mortar", prof, [kit.mat("stone", texture="stone")])


def mallet(kit: Kit, **_):
    bm = bmesh.new()
    cylinder(bm, 0.085, 0.32, Matrix.Rotation(math.pi / 2, 4, "Y"))           # the head, across
    cylinder(bm, 0.022, 1.0, Matrix.Translation((0, 0, 0.55)), segments=12)  # the handle, up
    return _obj("mallet", bm, [kit.mat("wood", texture="wood")])


def rice(kit: Kit, work: dict | None = None, **_):
    """The rice in the mortar, a soft body (staging/dough.py). With `work` (the mallet on each frame, the hands' turns)
    it has a shape for every frame that differs, each held until the next."""
    work = work or {}
    states = dough.states(work.get("frames", 1), work.get("fps", 24), work.get("touch") or [], work.get("turns") or [])
    me = bpy.data.meshes.new("rice")
    me.from_pydata(dough.points(states[0]), [], dough.faces())
    me.validate()
    me.materials.append(kit.mat("rice"))
    for poly in me.polygons:
        poly.use_smooth = True
    ob = bpy.data.objects.new("rice", me)
    bpy.context.scene.collection.objects.link(ob)
    runs: list[list] = []                                       # [state, its first frame, the frame after its last]
    for f, s in enumerate(states):
        if runs and runs[-1][0] == s:
            runs[-1][2] = f + 1
        else:
            runs.append([s, f, f + 1])
    if len(runs) > 1:
        ob.shape_key_add(name="rest", from_mix=False)
        for s, first, after in runs[1:]:
            key = ob.shape_key_add(name=f"f{first}", from_mix=False)
            for v, co in zip(key.data, dough.points(s)):
                v.co = co
            for f, on in ((first - 1, 0.0), (first, 1.0), (after, 0.0)):
                key.value = on
                key.keyframe_insert("value", frame=f + 1)
    return ob


def mochi(kit: Kit, radius: float = 0.05, **_):
    """A ball of mochi in the making: soft, a little flat, not quite round. Its origin is its middle."""
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=4, radius=radius)
    for v in bm.verts:
        x, y, z = v.co / radius
        v.co *= 1.0 + 0.05 * math.sin(2.3 * x + 1.1) * math.cos(1.9 * y) + 0.03 * math.sin(3.1 * z + x)
        v.co.z *= 0.86
    return _obj("mochi", bm, [kit.mat("rice")])


def bowl(kit: Kit, seams: int = 1, cracks: int = 0, seed: int = 7, rice: float = 0.0, **_):
    """The bowl: `seams` gold seams, `cracks` cracks not mended yet, and `rice`, how full of rice it is (0-1)."""
    out_prof = [(0.0, 0.0), (0.035, 0.0), (0.05, 0.005), (0.068, 0.025), (0.0722, 0.036), (0.077, 0.05),
                (0.0776, 0.0555), (0.078, 0.058)]
    in_prof = [(0.072, 0.058), (0.068, 0.046), (0.05, 0.023), (0.0, 0.016)]
    # its sheet's glaze: cream from the rim down and inside, red-brown at the foot and where the rim is worn
    ob = lathe("bowl", out_prof + in_prof, [kit.mat("bowl_cream"), kit.mat("bowl_brown")], steps=64)
    for face in ob.data.polygons:
        z, r = face.center.z, math.hypot(face.center.x, face.center.y)
        outside = face.normal.x * face.center.x + face.normal.y * face.center.y > 0 or z < 0.003
        face.material_index = int((outside and (z < 0.033 or z > 0.0555)) or (z > 0.0575 and r > 0.07))
    rng = random.Random(seed)

    def outer_r(z):
        for (r0, z0), (r1, z1) in zip(out_prof[1:], out_prof[2:]):
            if z0 <= z <= z1:
                return r0 + (r1 - r0) * (z - z0) / max(1e-6, z1 - z0)
        return out_prof[-1][0]

    def seam(name, theta0, colour, emission):
        pts = []
        for i in range(14):
            z = 0.058 - i * (0.05 / 13)
            th = theta0 + 0.09 * math.sin(i * 0.55 + rng.uniform(-0.15, 0.15)) + rng.uniform(-0.015, 0.015)
            r = outer_r(z) + 0.0009
            pts.append((r * math.cos(th), r * math.sin(th), z))
        cu = bpy.data.curves.new(name, "CURVE")
        cu.dimensions = "3D"
        cu.bevel_depth = 0.0015
        cu.bevel_resolution = 2
        sp = cu.splines.new("POLY")
        sp.points.add(len(pts) - 1)
        for p, c in zip(sp.points, pts):
            p.co = (c[0], c[1], c[2], 1.0)
        cob = bpy.data.objects.new(name, cu)
        cob.data.materials.append(kit.mat(colour, emission=emission))
        bpy.context.scene.collection.objects.link(cob)
        cob.parent = ob
        return cob

    for i in range(seams):
        seam(f"bowl.seam{i + 1}", -math.pi / 2 + i * 2.3, "gold", 1.6)       # gold catches light: it glows a little
    for i in range(cracks):
        seam(f"bowl.crack{i + 1}", -math.pi / 2 + (seams + i) * 2.3, "ash", 0.0)
    if rice > 0:                                           # a mound of cooked rice: grains break its outline
        level = 0.022 + 0.026 * min(1.0, rice)
        width = 0.05 + 0.02 * min(1.0, rice)
        heap = bmesh.new()
        bmesh.ops.create_icosphere(heap, subdivisions=4, radius=1.0)
        for v in heap.verts:
            bump = 1.0 + rng.uniform(-0.035, 0.035)
            v.co = Vector((v.co.x * width * bump, v.co.y * width * bump, v.co.z * 0.024 * bump))
        mound = _obj("bowl.rice", heap, [kit.mat("rice")])
        mound.location.z = level
        mound.parent = ob
    return ob


def lantern(kit: Kit, glow: float = 2.2, **_):
    prof = [(0.0, -0.18), (0.07, -0.172), (0.12, -0.14), (0.15, -0.08), (0.16, 0.0), (0.15, 0.08), (0.12, 0.14),
            (0.07, 0.172), (0.0, 0.18)]
    ob = lathe("lantern", prof, [kit.mat("paper", emission=glow)])
    caps = bmesh.new()
    cylinder(caps, 0.075, 0.03, Matrix.Translation((0, 0, 0.185)))
    cylinder(caps, 0.075, 0.03, Matrix.Translation((0, 0, -0.185)))
    cylinder(caps, 0.004, 0.45, Matrix.Translation((0, 0, 0.42)), segments=6)
    c = _obj("lantern.caps", caps, [kit.mat("dark_wood")], smooth=False)
    c.parent = ob
    for o in (ob, c):                                      # the lamp inside must shine through the paper
        o.visible_shadow = False
    return ob


def cushion(kit: Kit, **_):
    return box("cushion", (0.55, 0.55, 0.08), [kit.mat("indigo")], bevel=0.025)


def tray(kit: Kit, dishes: int = 0, legs: float = 0.0, **_):
    """A lacquer tray, or with `legs` (metres) an ozen, the low legged tray a meal is served on; with `dishes`, a meal
    set on it: rice, grilled fish, soup, pickles (hands.DISHES)."""
    ob = box("tray", (0.38, 0.28, 0.022), [kit.mat("lacquer")], bevel=0.006)
    ob.location.z = 0.011
    for sx in (-1, 1) if legs > 0 else ():
        leg = box("tray.leg", (0.02, 0.24, legs), [kit.mat("lacquer")], bevel=0.004)
        leg.location = (sx * 0.15, 0, -0.011 - legs / 2)
        leg.parent = ob
    cup = [(0.0, 0.0), (0.02, 0.0), (0.024, 0.006), (0.042, 0.026), (0.047, 0.045), (0.043, 0.045), (0.036, 0.024),
           (0.0, 0.012)]
    flat = [(0.0, 0.0), (0.035, 0.0), (0.058, 0.012), (0.056, 0.015), (0.034, 0.006), (0.0, 0.005)]
    fill = {0: ("rice", 0.034, 0.02), 2: ("ash", 0.036, 0.004)}
    for i, (x, y) in enumerate(((-0.11, 0.055), (0.0, -0.055), (0.115, 0.06), (0.11, -0.065))[:max(0, dishes)]):
        dish = lathe(f"tray.dish{i}", flat if i in (1, 3) else cup, [kit.mat("lacquer" if i == 2 else "plaster")],
                     steps=28)
        dish.location = (x, y, 0.011)
        dish.scale = (1.35, 0.8, 1.0) if i == 1 else (0.62, 0.62, 1.0) if i == 3 else (1.0, 1.0, 1.0)
        dish.parent = ob
        if i in fill:
            mat, r, h = fill[i]
            top = sphere(f"tray.food{i}", r, [kit.mat(mat)], scale=(1, 1, h / r), segments=16)
            top.location = (x, y, 0.011 + 0.034)
        elif i == 1:                                      # a small grilled fish
            top = sphere("tray.food1", 0.055, [kit.mat("stem")], scale=(1.0, 0.28, 0.2), segments=16)
            top.location = (x, y, 0.011 + 0.018)
        else:
            top = sphere("tray.food3", 0.014, [kit.mat("lacquer")], segments=12)
            top.location = (x, y, 0.011 + 0.018)
        top.parent = ob
    return ob


def dumplings(kit: Kit, **_):
    bm = bmesh.new()
    cylinder(bm, 0.11, 0.08, Matrix.Translation((0, 0, 0.04)), segments=20)
    stand = _obj("dumplings.stand", bm, [kit.mat("dark_wood")], smooth=False)
    r = 0.024
    layers = [(3, 0.08 + r), (2, 0.08 + r * 2.6), (1, 0.08 + r * 4.2)]
    dumpling_mat = [kit.mat("rice")]
    for n, z in layers:
        for i in range(n):
            for j in range(n):
                s = sphere(f"dango{n}{i}{j}", r, dumpling_mat, segments=12)
                s.location = ((i - (n - 1) / 2) * r * 2.05, (j - (n - 1) / 2) * r * 2.05, z)
                s.parent = stand
    return stand


def pampas(kit: Kit, seed: int = 3, **_):
    rng = random.Random(seed)
    bm = bmesh.new()
    cylinder(bm, 0.06, 0.22, Matrix.Translation((0, 0, 0.11)), segments=16)
    vase = _obj("pampas", bm, [kit.mat("glaze")], smooth=False)
    for i in range(7):
        tilt = Matrix.Rotation(rng.uniform(-0.35, 0.35), 4, "X") @ Matrix.Rotation(rng.uniform(-0.35, 0.35), 4, "Y")
        st = bmesh.new()
        cylinder(st, 0.003, 0.85, Matrix.Translation((0, 0, 0.42)), segments=5)
        stem = _obj(f"pampas.stem{i}", st, [kit.mat("stem")], smooth=False)
        stem.matrix_world = Matrix.Translation((0, 0, 0.2)) @ tilt
        plume = sphere(f"pampas.plume{i}", 0.03, [kit.mat("grass")], scale=(0.6, 0.6, 4.0), segments=10)
        plume.location = (0, 0, 0.88)
        plume.parent = stem
        stem.parent = vase
    return vase


# ---------------------------------------------------------------- set pieces
def floor(kit: Kit, material: str = "wood", size=(5, 3), **_):
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=0.5)
    bmesh.ops.scale(bm, vec=Vector((size[0], size[1], 1)), verts=bm.verts)
    tex = {"wood": "wood", "tatami": "tatami", "ground": "stone"}.get(material, "")
    return _obj("floor", bm, [kit.mat(material, texture=tex, rim=False)], smooth=False)


def sea(kit: Kit, size: float = 400, **_):
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=size / 2)
    return _obj("sea", bm, [kit.mat("sea", rim=False)], smooth=False)


def moon(kit: Kit, radius: float = 3.0, **_):
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, radius=radius, segments=96)
    # its own soft yellow and its grey seas: at three times the brightness it was a hole in the sky, pure white
    ob = _obj("moon", bm, [kit.mat("moon", emission=1.05, texture="moon")], smooth=False)
    ob.visible_shadow = False
    ob.rotation_euler = (math.pi / 2, 0, 0)
    return ob


def eaves(kit: Kit, size=(5, 1), posts: bool = False, **_):
    """The roof's edge over the porch, and the two posts that hold it at the open side: they frame
    every shot that looks out."""
    ob = box("eaves", (size[0], size[1], 0.08), [kit.mat("dark_wood")])
    if posts:
        for i, x in enumerate((-size[0] / 2 + 0.12, size[0] / 2 - 0.12)):
            post = box(f"eaves.post{i}", (0.12, 0.12, 2.3), [kit.mat("dark_wood")])
            post.location = (x, size[1] / 2 - 0.1, -1.15)
            post.parent = ob
        beam = box("eaves.beam", (size[0], 0.14, 0.16), [kit.mat("dark_wood")])
        beam.location = (0, size[1] / 2 - 0.1, -0.1)
        beam.parent = ob
    return ob


def hearth(kit: Kit, size: float = 0.9, **_):
    bm = bmesh.new()
    t = 0.06
    for dx, dy, sx, sy in ((0, size / 2, size, t), (0, -size / 2, size, t), (size / 2, 0, t, size),
                           (-size / 2, 0, t, size)):
        bmesh.ops.create_cube(
            bm, size=1.0, matrix=Matrix.Translation((dx, dy, 0.03)) @ Matrix.Diagonal((sx, sy, 0.06, 1))
        )
    frame = _obj("hearth", bm, [kit.mat("dark_wood")], smooth=False)
    ash = box("hearth.ash", (size - t, size - t, 0.01), [kit.mat("ash")])
    ash.parent = frame
    embers = sphere("hearth.embers", 0.12, [kit.mat("ember", emission=4.0)], scale=(1.4, 1.0, 0.3), segments=12)
    embers.location.z = 0.03
    embers.parent = frame
    return frame


def shoji(kit: Kit, size=(3.6, 2.0), **_):
    w, h = size
    panel = box("shoji", (w, 0.02, h), [kit.mat("shoji", emission=0.55)])
    panel.location.z = h / 2
    bm = bmesh.new()
    step = 0.3
    x = -w / 2
    while x <= w / 2 + 1e-6:
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((x, 0, 0)) @ Matrix.Diagonal((0.025, 0.05, h, 1)))
        x += step
    z = -h / 2
    while z <= h / 2 + 1e-6:
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 0, z)) @ Matrix.Diagonal((w, 0.05, 0.02, 1)))
        z += step * 1.3
    grid = _obj("shoji.grid", bm, [kit.mat("dark_wood")], smooth=False)
    grid.parent = panel
    return panel


# ---------------------------------------------------------------- the land: the Noto coast
# The place is built, not left to the AI finish: held to the 3D on the set, the finish paints what is here, the
# same from every shot, where told only "terraces down to the sea" it would make its own up for each shot (or,
# held firmly, paint an empty sea). Chapter 1 (chapter_styles.json): a farmhouse above rice terraces and the sea
# on the Noto coast, facing the bay, the mountains far across it.
def _between(bm, a, b, r0: float, r1: float, segments: int = 8) -> None:
    """A tapered cylinder from point `a` to point `b` (a trunk or a branch)."""
    va, vb = Vector(a), Vector(b)
    d = vb - va
    rot = Vector((0, 0, 1)).rotation_difference(d.normalized()).to_matrix().to_4x4()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments, radius1=r0, radius2=r1,
                          depth=d.length, matrix=Matrix.Translation((va + vb) / 2) @ rot)


def _quads(bm, rows: list) -> None:
    """Faces between consecutive rows of points, each row the same length."""
    vs = [[bm.verts.new(p) for p in row] for row in rows]
    for a, b in zip(vs, vs[1:]):
        for k in range(len(a) - 1):
            bm.faces.new((a[k], a[k + 1], b[k + 1], b[k]))


def terraces(kit: Kit, steps: int = 13, width: float = 90.0, run: float = 2.4, drop: float = 0.45,
             top: float = -0.7, wobble: float = 0.7, seed: int = 11, snow: bool = False, **_):
    """Tanada: small rice paddies stepping down the hill to the sea, each edge curving as the slope does (the
    Noto coast's senmaida), harvested to stubble, or under snow. The origin is the top step's back edge, at the
    middle; the steps run to +Y, each `run` deep and `drop` lower, the first `top` below it."""
    rng = random.Random(seed)
    n = max(8, int(width))
    xs = [-width / 2 + width * i / n for i in range(n + 1)]
    shape = [(rng.uniform(0, math.tau), rng.uniform(0, math.tau), rng.uniform(0.16, 0.3)) for _ in range(steps + 1)]

    def edge(i: int, x: float) -> float:
        a, b, f = shape[i]
        return i * run + wobble * math.sin(x * f + a) + 0.5 * wobble * math.sin(x * f * 2.3 + b) + 0.0004 * x * x
    paddies, levees = bmesh.new(), bmesh.new()
    lip, bund = 0.35, 0.22                        # the aze: a low earth bank along each paddy's outer edge
    for i in range(steps):
        z = top - i * drop
        _quads(paddies, [[(x, edge(i, x), z) for x in xs], [(x, edge(i + 1, x) - lip, z) for x in xs]])
        _quads(levees, [[(x, edge(i + 1, x) - lip, z) for x in xs], [(x, edge(i + 1, x) - lip, z + bund) for x in xs],
                        [(x, edge(i + 1, x), z + bund) for x in xs], [(x, edge(i + 1, x), z - drop) for x in xs]])
    ob = _obj("terraces", paddies, [kit.mat("snow" if snow else "paddy", rim=False)], smooth=False)
    walls = _obj("terraces.levees", levees, [kit.mat("snow" if snow else "levee", rim=False)], smooth=False)
    walls.parent = ob
    for o in (ob, walls):                         # a hill's worth of ink would be one dark smear
        o["no_ink"] = True
    return ob


def hasa(kit: Kit, length: float = 6.0, height: float = 2.6, tiers: int = 5, seed: int = 1, **_):
    """Hasa-gake: a rack of poles hung with rice sheaves drying after the harvest, as Noto still dries its rice:
    each tier a row of bundles hung over its bar, so the rack reads as straw, not as a fence."""
    rng = random.Random(seed)
    bm = bmesh.new()
    poles = max(2, int(length / 1.8) + 1)
    for i in range(poles):
        cylinder(bm, 0.05, height, Matrix.Translation((-length / 2 + length * i / (poles - 1), 0, height / 2)),
                 segments=8)
    rack = _obj("hasa", bm, [kit.mat("wood")], smooth=False)
    sb = bmesh.new()
    for t in range(tiers):
        bar = 0.55 + t * (height - 0.75) / max(1, tiers - 1)
        x = -length / 2 + 0.1
        while x < length / 2 - 0.1:
            hang = rng.uniform(0.34, 0.5)
            m = (Matrix.Translation((x, rng.uniform(-0.03, 0.03), bar - hang / 2 + 0.04))
                 @ Matrix.Rotation(rng.uniform(-0.12, 0.12), 4, "Y")
                 @ Matrix.Diagonal((0.2, rng.uniform(0.26, 0.36), hang, 1)))
            bmesh.ops.create_cube(sb, size=1.0, matrix=m)
            x += rng.uniform(0.19, 0.24)
    sheaves = _obj("hasa.sheaves", sb, [kit.mat("sheaf")], smooth=False)
    sheaves.parent = rack
    return rack


def farmhouse(kit: Kit, size=(9.0, 6.0, 3.2), lit: int = 1, seed: int = 1, snow: bool = False, **_):
    """A Noto farmhouse down the slope: dark timber walls under a steep hipped roof of glazed black tiles, `lit`
    of its windows warm. Its origin is the middle of its floor; its front faces -Y (the camera)."""
    rng = random.Random(seed)
    w, d, h = size
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 0, h / 2)) @ Matrix.Diagonal((w, d, h, 1)))
    body = _obj("village", bm, [kit.mat("dark_wood", texture="wood")], smooth=False)
    over, rise, ridge = 0.7, h * 0.95, w * 0.22
    x0, x1, y0, y1 = -w / 2 - over, w / 2 + over, -d / 2 - over, d / 2 + over
    rb = bmesh.new()
    v = [rb.verts.new(c) for c in ((x0, y0, h), (x1, y0, h), (x1, y1, h), (x0, y1, h),
                                   (-ridge, 0, h + rise), (ridge, 0, h + rise))]
    for face in ((v[0], v[1], v[5], v[4]), (v[2], v[3], v[4], v[5]), (v[3], v[0], v[4]), (v[1], v[2], v[5]),
                 (v[0], v[3], v[2], v[1])):
        rb.faces.new(face)
    roof = _obj("village.roof", rb, [kit.mat("snow" if snow else "roof_tile")], smooth=False)
    roof.parent = body
    for i in range(max(0, lit)):
        win = box(f"village.window{i}", (0.9, 0.04, 0.7), [kit.mat("window", emission=2.4)])
        win.location = (rng.uniform(-w / 2 + 1, w / 2 - 1), -d / 2 - 0.03, h * 0.45)
        win.parent = body
        win["no_ink"] = True
    return body


def pine(kit: Kit, height: float = 7.0, lean: float = 14.0, pads: int = 7, seed: int = 1, snow: bool = False,
         **_):
    """A Japanese black pine of the coast: a trunk that leans and bends away from the sea wind, and spiky clouds
    of needles, made of small tufts, at the ends of its branches."""
    rng = random.Random(seed)
    side = rng.choice((-1.0, 1.0))
    pts = [Vector((0, 0, 0))]
    for i in range(1, 5):
        a = math.radians(lean) * (0.5 + 0.3 * i)
        pts.append(pts[-1] + Vector((side * math.sin(a), rng.uniform(-0.15, 0.15), math.cos(a))) * height / 4)
    bm = bmesh.new()
    for i, (a, b) in enumerate(zip(pts, pts[1:])):
        _between(bm, a, b, 0.07 * height * (1 - i * 0.2) * 0.25, 0.07 * height * (1 - (i + 1) * 0.2) * 0.25)
    tips = []
    for _ in range(pads):
        tips.append(pts[rng.randint(2, 4)] + Vector((rng.uniform(-1, 1) * height * 0.24, rng.uniform(-0.5, 0.5),
                                                     rng.uniform(-0.1, 0.25) * height * 0.3)))
        _between(bm, pts[min(4, max(2, rng.randint(2, 4)))], tips[-1], 0.007 * height, 0.003 * height, segments=6)
    trunk = _obj("pines", bm, [kit.mat("bark")])
    needles = bmesh.new()                            # each branch ends in a cloud of needles: many small tufts,
    for at in tips:                                  # their spikes upwards. Three smooth discs on a bare branch
        r = height * rng.uniform(0.09, 0.13)         # were straw umbrellas to the finish (1-11, 12 Dec)
        for _ in range(30):
            a, d = rng.uniform(0, math.tau), math.sqrt(rng.random())
            c = at + Vector((math.cos(a) * d * r * 1.7, math.sin(a) * d * r * 1.25,
                             (1 - d * d) * r * 0.55 + rng.uniform(-0.12, 0.12) * r))
            size = r * rng.uniform(0.3, 0.46)
            for _ in range(11):
                b, up = rng.uniform(0, math.tau), rng.uniform(0.15, 1.0)
                out = Vector((math.cos(b) * (1 - 0.6 * up), math.sin(b) * (1 - 0.6 * up), up)).normalized()
                bmesh.ops.create_cone(needles, cap_ends=True, cap_tris=True, segments=4, radius1=size * 0.13,
                                      radius2=0.0, depth=size * 1.5, matrix=Matrix.Translation(c + out * size * 0.6)
                                      @ Vector((0, 0, 1)).rotation_difference(out).to_matrix().to_4x4())
    if snow:
        lying = bmesh.new()                          # snow lying on each cloud of needles
        for at in tips:
            r = height * 0.11
            m = Matrix.Translation(at + Vector((0, 0, r * 0.55))) @ Matrix.Diagonal((r * 1.5, r * 1.1, r * 0.32, 1))
            bmesh.ops.create_icosphere(lying, subdivisions=2, radius=1.0, matrix=m)
        cap = _obj("pines.snow", lying, [kit.mat("snow")])
        cap.parent = trunk
        cap["no_ink"] = True
    crown = _obj("pines.needles", needles, [kit.mat("pine")], smooth=False)
    crown.parent = trunk
    crown["no_ink"] = True                            # an ink line round every needle would be one dark smear
    return trunk


def ridge(kit: Kit, width: float = 600.0, height: float = 14.0, peaks: int = 9, shade: str = "ridge_far",
          seed: int = 9, **_):
    """One layer of the mountains far across the bay: a jagged ridgeline standing across the view (its origin
    the middle of its foot), tapering into the sea at both ends; a farther layer is paler."""
    rng = random.Random(seed)
    p1, p2, p3 = (rng.uniform(0, math.tau) for _ in range(3))
    n = 200
    row_top, row_foot = [], []
    for i in range(n + 1):
        u = i / n
        x = -width / 2 + width * u
        taper = math.sin(math.pi * u) ** 0.6
        z = height * taper * (0.55 + 0.22 * math.sin(u * math.tau * peaks / 3 + p1)
                              + 0.16 * abs(math.sin(u * math.tau * peaks + p2))
                              + 0.07 * math.sin(u * math.tau * peaks * 3.1 + p3))
        row_top.append((x, 0, max(0.0, z)))
        row_foot.append((x, 0, -2.0))
    bm = bmesh.new()
    _quads(bm, [row_foot, row_top])
    ob = _obj("ridges", bm, [kit.mat(shade, rim=False)], smooth=False)
    ob["no_ink"] = True
    return ob


def islet(kit: Kit, size: float = 6.0, seed: int = 4, towards=(0.35, -0.94), **_):
    """A small rock island in the bay, steep-sided and flat-topped (as Mitsukejima stands off the Noto coast),
    a pine on its top. towards: which way the shore it is seen from lies."""
    rng = random.Random(seed)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
    for vert in bm.verts:
        x, y, z = vert.co
        jag = 1.0 + rng.uniform(-0.12, 0.12)
        top = 0.9 if z > 0.55 else 1.0                 # flat-topped
        foot = 1.0 + 0.12 * max(0.0, 1.0 - max(0.0, z) / 0.3)             # a few boulders about its foot
        vert.co = Vector((x * size * 0.45 * jag * foot, y * size * 0.3 * jag * foot, max(-0.2, z) * size * top))
    rock = _obj("islet", bm, [kit.mat("rock", texture="stone")], smooth=False)
    # Where it stands in the water. Seen from a porch a few metres up the sea lies nearly edge on, so its own dark
    # reflection runs far towards the shore, in bands the ripples break, and the surf is a pale line about its foot.
    # Without them it was a grey bell hanging over the sea (1-04, 1-06), and a finish painted it so.
    to = Vector((towards[0], towards[1], 0.0)).normalized()
    across = Vector((-to.y, to.x, 0.0))

    def water(part: str, mat: str, strips: list) -> None:
        flat = bmesh.new()
        for near, far, half, lift in strips:
            edge = ((near, -1), (near, 1), (far, 1), (far, -1))
            flat.faces.new([flat.verts.new(to * d + across * (s * half * rng.uniform(0.94, 1.06))
                                           + Vector((0, 0, lift))) for d, s in edge])
        ob = _obj(part, flat, [kit.mat(mat, rim=False)], smooth=False)
        ob.parent = rock
        ob["no_ink"] = True
    wide = size * 0.5
    bands, d = [], 0.0
    for i in range(9):                                      # bands of it, thinner and wider apart as they go
        deep = size * (1.3 - 0.1 * i)
        bands.append((d, d + deep, wide * (1.0 - 0.07 * i), 0.05))
        d += deep + size * 0.09 * i
    water("islet.shade", "sea_deep", bands)
    water("islet.foam", "foam", [(size * 0.25, size * 0.6, wide * 1.12, 0.1)])
    tree = pine(kit, height=size * 0.55, lean=20.0, pads=3, seed=seed + 1)
    tree.name = "islet.pine"
    tree.location = (0, 0, size * 0.85)
    tree.parent = rock
    return rock


BUILDERS = {"mortar": mortar, "mallet": mallet, "rice": rice, "mochi": mochi, "bowl": bowl, "lantern": lantern,
            "cushion": cushion, "tray": tray, "dumplings": dumplings, "pampas": pampas,
            "floor": floor, "sea": sea, "moon": moon, "eaves": eaves, "hearth": hearth, "shoji": shoji,
            "terraces": terraces, "hasa": hasa, "farmhouse": farmhouse, "pine": pine, "ridge": ridge,
            "islet": islet}


def build(kit: Kit, spec: dict):
    """Build one prop or piece from its plan entry; None (and a note) for a kind not known yet."""
    fn = BUILDERS.get(spec["kind"])
    if fn is None:
        print(f"cgi.blender: no builder for {spec['kind']!r} yet; skipped", flush=True)
        return None
    args = {k: v for k, v in spec.items() if k not in ("kind", "at", "rot", "motion", "_what", "carried_by")}
    ob = fn(kit, **args)
    at, rot = spec.get("at", [0, 0, 0]), spec.get("rot", [0, 0, 0])
    ob.location = (ob.location.x + at[0], ob.location.y + at[1], ob.location.z + at[2])
    ob.rotation_euler = tuple(math.radians(r) + o for r, o in zip(rot, ob.rotation_euler))
    return ob
