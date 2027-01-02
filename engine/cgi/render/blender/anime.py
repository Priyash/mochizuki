"""Procedural anime characters: bodies, faces and hair made from code, no modelling. Runs inside Blender.

The plan gives a skeleton (engine/cgi/staging/figure.py: joints for the character's age and posture)
and a look (age, hair style, colours). This builds, on those joints:

  * a body of clothes from the Skin modifier (a jacket with sleeves, work trousers, a sash, a
    collar), hands, socks, and a neck;
  * an anime head: a sphere with a narrowing jaw and a small chin, the face a little flat;
  * a drawn face on it, the way anime CG does it: flat unlit eyes, brows, mouth, blush and tears
    laid on the surface, never shaded or outlined. One shader draws both eyes: white, an iris
    that darkens towards the lid, a pupil, two catchlights, all clipped to the eye's shape, so
    the gaze moves inside the eye;
  * hair in clumps: a cap, bangs, side locks, and a bob, long hair or a bun.

Everything the face does is keyed from the plan's channels, the same ones a VRoid model plays
(Fcl_EYE_*, Fcl_BRW_*, Fcl_MTH_*, anime.*, head.*, eyes.*), so a character can be swapped for a
modelled one without changing a shot.
"""
from __future__ import annotations

import math

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import props, toon
from .keys import ch, key_curve, mix

_staging = props.staging
hands = _staging("hands")
body = _staging("body")
swing = _staging("swing")

SKIN = {"child": [1.0, 0.84, 0.74], "adult": [1.0, 0.83, 0.73], "old": [0.95, 0.8, 0.71]}
WHITE = [0.97, 0.97, 0.99]
LINE = [0.10, 0.06, 0.07]


def _band(age: float) -> str:
    return "child" if age < 13 else "old" if age >= 60 else "adult"


def look_for(c: dict) -> dict:
    """The character's look, with defaults by age."""
    lk = dict(c.get("look") or {})
    age = float(lk.get("age", c.get("figure", {}).get("age", 30)))
    band = _band(age)
    lk.setdefault("age", age)
    lk.setdefault("hair_style", {"child": "bob", "adult": "long", "old": "bun"}[band])
    lk.setdefault("hair_colour", c.get("hair", [0.08, 0.07, 0.09]))
    lk.setdefault("jacket", c.get("colour", [0.25, 0.3, 0.5]))
    lk.setdefault("trousers", [x * 0.55 for x in lk["jacket"]])
    lk.setdefault("sash", [0.62, 0.24, 0.18])
    lk.setdefault("eyes", [0.30, 0.16, 0.10])
    lk.setdefault("skin", SKIN[band])
    return lk


# ---------------------------------------------------------------- materials
def flat(name: str, colour, strength: float = 1.0) -> bpy.types.Material:
    """Unlit: drawn, never shaded, never outlined (blender/build.py skips emission-only materials)."""
    mat = bpy.data.materials.get(name)
    if mat:
        return mat
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    em = nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*colour[:3], 1.0)
    em.inputs["Strength"].default_value = strength
    links.new(em.outputs[0], out.inputs["Surface"])
    return mat


class _N:
    """Small helper to wire shader math."""

    def __init__(self, mat):
        self.nodes, self.links = mat.node_tree.nodes, mat.node_tree.links

    def _in(self, sock, v):
        if isinstance(v, (int, float)):
            sock.default_value = float(v)
        else:
            self.links.new(v, sock)

    def math(self, op: str, a, b=0.0):
        n = self.nodes.new("ShaderNodeMath")
        n.operation = op
        self._in(n.inputs[0], a)
        self._in(n.inputs[1], b)
        return n.outputs[0]

    def value(self, v: float = 0.0):
        n = self.nodes.new("ShaderNodeValue")
        n.outputs[0].default_value = v
        return n

    def ellipse(self, u, v, cu, cv, ru, rv):
        """1 inside the ellipse, 0 outside."""
        du = self.math("DIVIDE", self.math("SUBTRACT", u, cu), ru)
        dv = self.math("DIVIDE", self.math("SUBTRACT", v, cv), rv)
        d2 = self.math("ADD", self.math("MULTIPLY", du, du), self.math("MULTIPLY", dv, dv))
        return self.math("LESS_THAN", d2, 1.0), d2

    def mix(self, fac, a, b):
        m = self.nodes.new("ShaderNodeMix")
        m.data_type = "RGBA"
        self._in(m.inputs[0], fac)
        sa = next(s for s in m.inputs if s.name == "A" and s.type == "RGBA")
        sb = next(s for s in m.inputs if s.name == "B" and s.type == "RGBA")
        for sock, val in ((sa, a), (sb, b)):
            if isinstance(val, (list, tuple)):
                sock.default_value = (*val[:3], 1.0)
            else:
                self.links.new(val, sock)
        return next(s for s in m.outputs if s.type == "RGBA")


def drawn(kit, key: str, colour) -> bpy.types.Material:
    """A drawn part of the face: lit like the skin around it (its shadow band too), no rim, no ink line."""
    return kit.mat(key, colour, rim=False)


def eye_material(kit, name: str, iris) -> tuple[bpy.types.Material, dict]:
    """Both eyes' shader. Returns the material and its animated values: gaze_u, gaze_v (iris
    offset, in the eye's UV), highlight (catchlight size), pupil (pupil size). The eye is lit
    like the face, so in the shadow band or at night it darkens with the skin."""
    mat = toon.toon(name, [1.0, 1.0, 1.0], kit.toon_cfg, rim=False)
    n = _N(mat)
    rgb = next(nd for nd in n.nodes if nd.type == "RGB")
    target = next(lk.to_socket for lk in n.links if lk.from_node == rgb)
    tc = n.nodes.new("ShaderNodeTexCoord")
    sep = n.nodes.new("ShaderNodeSeparateXYZ")
    n.links.new(tc.outputs["UV"], sep.inputs[0])
    u, v = sep.outputs[0], sep.outputs[1]
    vals = {k: n.value(d) for k, d in (("gaze_u", 0.0), ("gaze_v", 0.0), ("highlight", 0.0), ("pupil", 1.0))}
    cu = n.math("ADD", vals["gaze_u"].outputs[0], 0.5)
    cv = n.math("ADD", vals["gaze_v"].outputs[0], 0.44)
    iris_in, d2 = n.ellipse(u, v, cu, cv, 0.31, 0.43)
    # the iris: dark under the lid, lighter and warmer below, a dark rim
    dark = [x * 0.35 for x in iris]
    light = [min(1.0, x * 1.9 + 0.08) for x in iris]
    grad = n.math("MULTIPLY", n.math("SUBTRACT", v, n.math("SUBTRACT", cv, 0.43)), 1.0 / 0.86)
    col = n.mix(n.math("POWER", n.math("SUBTRACT", 1.0, n.math("MINIMUM", n.math("MAXIMUM", grad, 0.0), 1.0)), 1.6),
                dark, light)
    rim = n.math("GREATER_THAN", d2, 0.72)
    col = n.mix(rim, col, dark)
    pr = n.math("MULTIPLY", vals["pupil"].outputs[0], 0.13)
    pupil_in, _ = n.ellipse(u, v, cu, n.math("ADD", cv, 0.03), pr, n.math("MULTIPLY", pr, 1.45))
    col = n.mix(pupil_in, col, [x * 0.12 for x in iris])
    # the white, with the upper lid's shadow on it
    white = n.mix(n.math("GREATER_THAN", v, 0.76), WHITE, [0.72, 0.74, 0.86])
    col = n.mix(iris_in, white, col)
    # catchlights: one large, one small, both bigger when the eyes shine
    k = n.math("ADD", 0.75, n.math("MULTIPLY", vals["highlight"].outputs[0], 0.7))
    big, _ = n.ellipse(u, v, n.math("SUBTRACT", cu, 0.12), n.math("ADD", cv, 0.17),
                       n.math("MULTIPLY", k, 0.085), n.math("MULTIPLY", k, 0.11))
    small, _ = n.ellipse(u, v, n.math("ADD", cu, 0.12), n.math("SUBTRACT", cv, 0.2),
                         n.math("MULTIPLY", k, 0.04), n.math("MULTIPLY", k, 0.045))
    col = n.mix(n.math("MAXIMUM", big, small), col, [1.0, 1.0, 1.0])
    # wet eyes: light gathers along the foot of the iris (an ellipse less the one just above it), more as they fill
    wet = n.math("MULTIPLY", vals["highlight"].outputs[0], 0.16)
    low, _ = n.ellipse(u, v, cu, n.math("SUBTRACT", cv, 0.02), 0.25, 0.36)
    over, _ = n.ellipse(u, v, cu, n.math("ADD", n.math("SUBTRACT", cv, 0.02), wet), 0.27, 0.37)
    pool = n.math("MULTIPLY", low, n.math("SUBTRACT", 1.0, over))
    col = n.mix(n.math("MULTIPLY", pool, 0.75), col, [0.93, 0.95, 1.0])
    n.links.new(col, target)
    return mat, vals


# ---------------------------------------------------------------- geometry helpers
def _object(name: str, bm, mats, parent=None, smooth: bool = True):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    for poly in me.polygons:
        poly.use_smooth = smooth
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if parent is not None:
        ob.parent = parent
    return ob


def skin_body(name: str, verts: list, edges: list, radii: list, mat, parent, levels: int = 2):
    """A smooth, branching tube along joints (the Skin modifier), e.g. a jacket with sleeves."""
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], edges, [])
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = parent
    skin = ob.modifiers.new("skin", "SKIN")
    skin.use_smooth_shade = True
    for i, r in enumerate(radii):
        sv = me.skin_vertices[0].data[i]
        sv.radius = (float(r[0]), float(r[1]))
        sv.use_root = i == 0
    sub = ob.modifiers.new("smooth", "SUBSURF")
    sub.levels = levels
    sub.render_levels = levels
    return ob


class Head:
    """The skull as a function, so the face can be laid exactly on it."""

    def __init__(self, size, chin: float):
        self.rx, self.ry, self.rz = size[0] / 2, size[1] / 2, size[2] / 2
        self.chin = chin

    def shape(self, x: float, y: float, z: float) -> Vector:
        t = min(1.0, max(0.0, (-z / self.rz - 0.1) / 0.9))     # 0 down to the cheekbones, 1 at the chin
        front = max(0.0, -y / self.ry)
        k = 1.0 - self.chin * t ** 1.5                          # the jaw narrows
        return Vector((x * k, y * (1.0 - 0.1 * t) * (1.0 - 0.07 * front * (1 - t)),
                       z - self.rz * 0.22 * self.chin * t * t * front))

    def front(self, x: float, z: float, lift: float = 0.0, scale: float = 1.0) -> Vector:
        """The point of the face at (x, z) (as on the round skull before the jaw), lifted off the skin."""
        rx, ry, rz = self.rx * scale, self.ry * scale, self.rz * scale
        q = 1.0 - (x / rx) ** 2 - (z / rz) ** 2
        y = -ry * math.sqrt(max(0.0, q))
        p = self.shape(x, y, z)
        nrm = Vector((x / rx ** 2, y / ry ** 2, z / rz ** 2)).normalized()
        return p + nrm * lift

    def light_normal(self, x: float, y: float, z: float) -> Vector:
        """The normal the face is lit with: the round skull's, eased towards facing forward on the face,
        so light falls on it in one clean shape whatever the jaw does (anime CG's edited face normals)."""
        n = Vector((x / self.rx ** 2, y / self.ry ** 2, z / self.rz ** 2)).normalized()
        front = max(0.0, -y / self.ry)
        fwd = Vector((n.x * 0.6, -1.0, n.z * 0.5 + 0.1)).normalized()
        return n.lerp(fwd, 0.45 * front ** 2).normalized()

    def around(self, angle: float, z: float, scale: float = 1.0) -> Vector:
        """A point on the skull at `angle` around it (0 = the front, + towards its left) and height z."""
        rx, ry, rz = self.rx * scale, self.ry * scale, self.rz * scale
        r = math.sqrt(max(0.0, 1.0 - (z / rz) ** 2))
        return self.shape(rx * r * math.sin(angle), -ry * r * math.cos(angle), z)

    def mesh(self, name: str, mat, parent, scale: float = 1.0):
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=28, radius=1.0)
        normals = []
        for vt in bm.verts:
            x, y, z = vt.co.x * self.rx * scale, vt.co.y * self.ry * scale, vt.co.z * self.rz * scale
            normals.append(self.light_normal(x / scale, y / scale, z / scale))
            vt.co = self.shape(x, y, z)
        ob = _object(name, bm, [mat], parent)
        ob.data.normals_split_custom_set_from_vertices([tuple(n) for n in normals])
        return ob


def face_band(name: str, head: Head, upper: list, lower: list, mat, parent, lift: float, anchor=None):
    """A drawn stroke on the face between two edges of equal length (a lid line, a brow, a crease)."""
    return face_shape(name, head, upper + lower[::-1], mat, parent, lift, anchor=anchor, fan=True)


def face_shape(name: str, head: Head, pts: list, mat, parent, lift: float, anchor=None, uv_box=None,
               fan: bool = False):
    """A flat drawn shape on the face: `pts` is its outline (x, z) in head space, laid on the skin.
    `anchor` is the point it scales and turns about. With `fan`, vertex 0 is the shape's centre and
    1.. its outline (for shapes that change, like the mouth); otherwise the outline is triangulated."""
    cx, cz = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
    ax, az = anchor if anchor else (cx, cz)
    origin = head.front(ax, az, lift)
    size = max(max(p[k] for p in pts) - min(p[k] for p in pts) for k in (0, 1))
    bm = bmesh.new()
    coords = {}
    rim = []
    for x, z in pts:
        vt = bm.verts.new(head.front(x, z, lift) - origin)
        coords[vt] = (x, z)
        rim.append(vt)
    if fan:                                                # a "ladder" across the shape: right for any shape
        n = len(rim)                                       # a line across it cuts twice, however it bends
        if n % 2:                                          # (a mouth that smiles, a lid line, an arch)
            raise ValueError(f"{name}: a ladder needs an even outline")
        half = n // 2
        for k in range(half - 1):
            bm.faces.new((rim[k], rim[k + 1], rim[n - k - 2], rim[n - k - 1]))
    else:
        face = bm.faces.new(rim)
        bmesh.ops.triangulate(bm, faces=[face], quad_method="BEAUTY", ngon_method="EAR_CLIP")
        # Flat triangles cut through the round face, and the skin came up through the middle of a close-up's eyes as
        # a pale hole. Cut finer, every point is laid on the face.
        for vt in rim:
            vt.co = Vector((coords[vt][0], 0.0, coords[vt][1]))
        for _ in range(3):
            bmesh.ops.subdivide_edges(bm, edges=[e for e in bm.edges if e.calc_length() > 0.16 * size], cuts=1,
                                      use_grid_fill=True)
            bmesh.ops.triangulate(bm, faces=[g for g in bm.faces if len(g.verts) > 3])
        for vt in bm.verts:
            coords[vt] = (vt.co.x, vt.co.z)
            vt.co = head.front(vt.co.x, vt.co.z, lift) - origin
    if uv_box:
        x0, z0, x1, z1 = uv_box
        uvl = bm.loops.layers.uv.new("UVMap")
        for f in bm.faces:
            for lp in f.loops:
                x, z = coords[lp.vert]
                lp[uvl].uv = ((x - x0) / (x1 - x0), (z - z0) / (z1 - z0))
    for f in bm.faces:
        f.normal_update()
        if f.normal.y > 0:                                 # face outwards, off the skin
            f.normal_flip()
    order = [coords[v] for v in bm.verts]                  # vertex order of the mesh, before bmesh is freed
    ob = _object(name, bm, [mat], parent, smooth=True)
    ob.location = origin
    ob["no_ink"] = True
    nrm = []
    for x, z in order:
        q = 1.0 - (x / head.rx) ** 2 - (z / head.rz) ** 2
        nrm.append(tuple(head.light_normal(x, -head.ry * math.sqrt(max(0.0, q)), z)))
    ob.data.normals_split_custom_set_from_vertices(nrm)
    return ob


def lock(name: str, path: list, widths: list, flat_k: float, centre: Vector, mat, parent, ring: int = 8):
    """A clump of hair: a tube along `path`, wide along the skull and thin away from it, tapering to a point."""
    bm = bmesh.new()
    rings = []
    n = len(path)
    for i, p in enumerate(path):
        t = (path[min(n - 1, i + 1)] - path[max(0, i - 1)]).normalized()
        out = p - centre
        out = (out - t * out.dot(t)).normalized()
        b = t.cross(out).normalized()
        w = widths[i] / 2
        if w < 1e-5:
            rings.append([bm.verts.new(p)])
            continue
        rings.append([bm.verts.new(p + b * (w * math.cos(a)) + out * (w * flat_k * math.sin(a)))
                      for a in (math.tau * k / ring for k in range(ring))])
    for r0, r1 in zip(rings, rings[1:]):
        if len(r1) == 1:
            for k in range(len(r0)):
                bm.faces.new((r0[k], r0[(k + 1) % len(r0)], r1[0]))
        elif len(r0) == len(r1):
            for k in range(len(r0)):
                bm.faces.new((r0[k], r0[(k + 1) % len(r0)], r1[(k + 1) % len(r1)], r1[k]))
    if len(rings[0]) > 2:
        bm.faces.new(rings[0][::-1])
    if len(rings) > 1 and len(rings[-1]) > 2:          # a blunt end is closed too
        bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return _object(name, bm, [mat], parent)


def _taper(n: int, root: float, bulge: float = 0.25) -> list:
    return [root * max(0.0, (1 - (i / (n - 1)) ** 1.4)) * (1 + bulge * math.sin(math.pi * i / (n - 1)))
            for i in range(n)]


def _lerp(a, b, t):
    return a + (b - a) * t


# ---------------------------------------------------------------- the character
FACE = {   # in head heights, from the head's centre; x towards the character's left
    "child": {"eye_x": 0.19, "eye_z": -0.1, "eye_w": 0.18, "eye_h": 0.21, "brow": 0.055, "mouth_z": -0.31,
              "mouth_w": 0.8, "nose_z": -0.2, "chin": 0.2},
    "adult": {"eye_x": 0.175, "eye_z": -0.07, "eye_w": 0.155, "eye_h": 0.15, "brow": 0.055, "mouth_z": -0.33,
              "mouth_w": 1.0, "nose_z": -0.19, "chin": 0.36},
    "old": {"eye_x": 0.175, "eye_z": -0.07, "eye_w": 0.145, "eye_h": 0.09, "brow": 0.05, "mouth_z": -0.32,
            "mouth_w": 1.0, "nose_z": -0.19, "chin": 0.2},
}
MOUTH = {  # half width, top, bottom, corner lift (in head heights)
    "basis": (0.045, 0.004, 0.005, 0.0),
    "Fcl_MTH_A": (0.040, 0.012, 0.056, 0.006),
    "Fcl_MTH_I": (0.055, 0.006, 0.02, 0.004),
    "Fcl_MTH_U": (0.022, 0.016, 0.02, 0.0),
    "Fcl_MTH_E": (0.048, 0.01, 0.032, 0.004),
    "Fcl_MTH_O": (0.03, 0.022, 0.034, 0.0),
    "Fcl_MTH_Joy": (0.056, 0.004, 0.007, 0.02),
    "Fcl_MTH_Sorrow": (0.042, 0.003, 0.004, -0.016),
    "Fcl_MTH_Surprised": (0.026, 0.02, 0.03, 0.0),
    "Fcl_MTH_Angry": (0.046, 0.004, 0.009, -0.009),
}


def _eye_outline(cx: float, cz: float, w: float, h: float, side: int, n: int = 28) -> list:
    pts = []
    for k in range(n):
        a = math.tau * k / n
        c, s = math.cos(a), math.sin(a)
        x = (w / 2) * math.copysign(abs(c) ** 0.78, c)
        z = (h / 2) * math.copysign(abs(s) ** 0.78, s)
        rel = x / (w / 2)                                    # -1 inner .. +1 outer, before mirroring
        if z > 0:
            z = z * 0.92 + 0.07 * h * rel                    # the top rises to the outer corner
        else:
            z = z * 0.82
        pts.append((cx + side * x, cz + z))
    return pts


def _edge(pts: list, top: bool) -> list:
    """The upper (or lower) edge of an outline, sorted along x."""
    cz = sum(p[1] for p in pts) / len(pts)
    e = [p for p in pts if (p[1] >= cz) == top]
    return sorted(e, key=lambda p: p[0])


def figure(kit: props.Kit, c: dict, frames: int):
    fig = c["figure"]
    lk = look_for(c)
    age = lk["age"]
    band = _band(age)
    H = fig["H"]
    j = {k: Vector(v) for k, v in fig["joints"].items()}
    name = c["name"]
    root = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(root)
    skin_m = kit.mat(f"{name}.skin", lk["skin"])
    jacket = kit.mat(f"{name}.jacket", lk["jacket"])
    trousers = kit.mat(f"{name}.trousers", lk["trousers"])
    sash = kit.mat(f"{name}.sash", lk["sash"])
    white = kit.mat("tabi", [0.93, 0.93, 0.9])
    hair_m = kit.mat(f"{name}.hair", lk["hair_colour"])
    kid = band == "child"

    # ---- the skeleton: the skin is made in its bind pose (the arms held away), then weighted to it
    was = body.bind(fig["joints"], H)
    j = {k: Vector(v) for k, v in was.items()}
    rig = Rig(name, was, root)

    # ---- the body: jacket with sleeves, trousers, sash, collar, neck, hands, feet
    def r(a, b=None):
        return a * H, (b if b is not None else a) * H
    hem = j["pelvis"] + Vector((0, 0, -0.28 * H))
    verts = [hem, j["pelvis"], j["waist"], j["chest"], j["neck"],
             j["shoulder_L"], j["elbow_L"], j["wrist_L"], j["shoulder_R"], j["elbow_R"], j["wrist_R"]]
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (3, 5), (5, 6), (6, 7), (3, 8), (8, 9), (9, 10)]
    if kid:
        radii = [r(0.46, 0.36), r(0.4, 0.31), r(0.36, 0.28), r(0.4, 0.3), r(0.18, 0.16),
                 r(0.15), r(0.125), r(0.13), r(0.15), r(0.125), r(0.13)]
    elif band == "old":                                     # rounder, softer: a grandmother's work clothes
        radii = [r(0.6, 0.46), r(0.56, 0.42), r(0.5, 0.38), r(0.52, 0.4), r(0.17, 0.15),
                 r(0.17), r(0.15), r(0.17), r(0.17), r(0.15), r(0.17)]
    else:
        radii = [r(0.5, 0.38), r(0.46, 0.33), r(0.38, 0.28), r(0.47, 0.33), r(0.16, 0.14),
                 r(0.16), r(0.13), r(0.135), r(0.16), r(0.13), r(0.135)]
    # the sleeve ends where the costume's words end it (look.sleeve: shoulder 0, wrist 1): the forearm past its
    # cuff is bare, and a hand follows it. Every sleeve ran to the wrist before, ending in a small stub.
    sleeve = float(lk.get("sleeve", 1.0))
    shares = {sd: _forearm_share(sleeve, (j[f"elbow_{sd}"] - j[f"shoulder_{sd}"]).length,
                                 (j[f"wrist_{sd}"] - j[f"elbow_{sd}"]).length) for sd in ("L", "R")}
    cuffs: dict[str, tuple[float, float]] = {}                # the sleeve's radii where it ends
    for sd, (ei, wi) in (("L", (6, 7)), ("R", (9, 10))):
        t = shares[sd]
        flare = 1.0 if t >= 1.0 else 1.15 if sleeve < 0.7 else 1.08       # a roll of cloth, or a wide cuff
        cuffs[sd] = (flare * (radii[ei][0] + (radii[wi][0] - radii[ei][0]) * t),
                     flare * (radii[ei][1] + (radii[wi][1] - radii[ei][1]) * t))
        if t < 1.0:
            verts[wi] = j[f"elbow_{sd}"] + (j[f"wrist_{sd}"] - j[f"elbow_{sd}"]) * t
            radii[wi] = cuffs[sd]
    sleeves = [b for s in ("L", "R") for b in (f"upper_{s}", f"fore_{s}")]
    girth = {"hips": radii[1][0], "spine": radii[2][0], "chest": radii[3][0], **{b: radii[6][0] for b in sleeves}}
    coat = rig.wear(skin_body(f"{name}.jacket", verts, edges, radii, jacket, root),
                    ["hips", "spine", "chest", *sleeves], girth)
    if lk.get("front"):
        _front(kit, rig, name, lk, coat, j, H, root, girth)
    legs = [
        j["pelvis"] + Vector((0, 0, -0.05 * H)),
        j["hip_L"],
        j["knee_L"],
        j["ankle_L"],
        j["hip_R"],
        j["knee_R"],
        j["ankle_R"],
    ]
    lr = [r(0.22, 0.13), r(0.13), r(0.15), r(0.125), r(0.13), r(0.15), r(0.125)] if kid else \
        [r(0.28, 0.2), r(0.23), r(0.17), r(0.13), r(0.23), r(0.17), r(0.13)]
    if lk.get("robe") and fig["posture"] in ("standing", "walking"):     # a formal kimono: one straight fall of cloth
        floor_z = j["ankle_L"].z + 0.05 * H
        skirt = props.lathe(f"{name}.robe", [(0.0, floor_z), (0.50 * H, floor_z), (0.52 * H, floor_z + 0.1 * H),
                                             (0.56 * H, j["knee_L"].z), (0.58 * H, j["pelvis"].z - 0.1 * H),
                                             (radii[2][0], j["waist"].z)], [trousers], steps=40)
        skirt.scale = (1.0, 0.74, 1.0)
        skirt.location.y = -0.04 * H
        skirt.parent = root
        rig.wear(skirt, ["hips", "thigh_L", "thigh_R", "shin_L", "shin_R"], {"hips": 0.5 * H}, soft=2.0)
    else:
        low = [b for s in ("L", "R") for b in (f"thigh_{s}", f"shin_{s}")]
        rig.wear(skin_body(f"{name}.trousers", legs, [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6)], lr, trousers,
                           root), ["hips", *low], {"hips": lr[0][0], **{b: lr[2][0] for b in low}})
    if lk.get("apron") and fig["posture"] in ("standing", "walking"):   # a work apron, waist to knees
        top_z = j["waist"].z - 0.02 * H
        knee_z = (j["knee_L"].z + j["knee_R"].z) / 2
        drop = max(0.3 * H, top_z - knee_z - 0.1 * H) if fig["posture"] not in ("kneeling", "seiza") else 0.35 * H
        apron = _cloth(f"{name}.apron", radii[2][0] * 2.04, drop, 0.02 * H, kit.mat(f"{name}.apron", lk["apron"]), root,
                       wrap=radii[2][1] * 0.8)
        apron.location = (0, j["waist"].y - radii[2][1] * 1.06, top_z)
        rig.wear(apron, ["spine", "hips", "thigh_L", "thigh_R"], {"spine": radii[2][0], "hips": radii[1][0]}, soft=2.0)
    if lk.get("front") != "open":                           # a jacket worn open has nothing tied over it
        belt = props.lathe(f"{name}.sash", [(radii[2][0] * 1.06, -0.07 * H), (radii[2][0] * 1.08, 0.0),
                                            (radii[2][0] * 1.06, 0.07 * H)], [sash], steps=32)
        belt.location = j["waist"] + Vector((0, 0, -0.04 * H))
        belt.scale = (1.0, radii[2][1] / radii[2][0], 1.0)
        belt.parent = root
        rig.wear(belt, ["hips", "spine"], {})
    if not lk.get("front"):                                 # clothes with a front have their own collar
        collar = props.lathe(f"{name}.collar", [(0.15 * H, -0.03 * H), (0.17 * H, 0.0), (0.15 * H, 0.04 * H)],
                             [kit.mat("collar", WHITE)], steps=28)
        collar.location = j["neck"] + Vector((0, -0.01 * H, -0.02 * H))
        collar.parent = root
        rig.wear(collar, ["chest"], {})
    rig.wear(skin_body(f"{name}.neck", [j["neck"] + Vector((0, 0, -0.05 * H)), j["head_base"]], [(0, 1)],
                       [r(0.12 if kid else 0.095), r(0.11 if kid else 0.09)], skin_m, root, levels=1),
             ["neck", "chest"], {})
    for side in ("L", "R"):
        wr, el = j[f"wrist_{side}"], j[f"elbow_{side}"]
        fore, palm_b = f"fore_{side}", f"hand_{side}"
        if shares[side] < 1.0:
            cuff = el + (wr - el) * shares[side]
            rig.wear(_bare_forearm(name, side, cuff - (wr - el).normalized() * 0.05 * H, wr, skin_m, root, H, band),
                     [f"upper_{side}", fore, palm_b], {b: 0.09 * H for b in (f"upper_{side}", fore, palm_b)})
        work = (c.get("hands") or {}).get(side)
        hand_ob = _hand(name, side, hands.unit(fig), (work or {}).get("pose", "relaxed"), skin_m, root)
        hand_ob.matrix_basis = Matrix.Translation(wr) @ Matrix(body.bind_hand(side)).to_4x4()
        rig.wear(hand_ob, [palm_b], {})
        an, toe = j[f"ankle_{side}"], j[f"toe_{side}"]
        rig.wear(skin_body(f"{name}.foot{side}", [an + Vector((0, 0, 0.03 * H)), toe], [(0, 1)],
                           [r(0.085, 0.07), r(0.075, 0.05)], white, root, levels=2), [f"foot_{side}"], {})

    # ---- the head on its neck
    pivot = bpy.data.objects.new(f"{name}.neckpivot", None)
    bpy.context.scene.collection.objects.link(pivot)
    rig.carry(pivot, "head", j["head_base"])
    hc = Vector(fig["head"]["center"])
    f = FACE[band]
    head = Head(fig["head"]["size"], f["chin"])
    head_ob = head.mesh(f"{name}.head", skin_m, pivot)
    head_ob.location = hc - j["head_base"]
    for side, sx in (("L", 1), ("R", -1)):
        ear = props.sphere(f"{name}.ear{side}", 0.07 * H, [skin_m], scale=(0.45, 0.8, 1.0), segments=12)
        ear.location = (sx * head.rx * 0.97, 0.05 * H, -0.06 * H)
        ear.parent = head_ob
    _face(kit, c, lk, head, head_ob, H, f, frames, band)
    _hair(kit, lk, head, head_ob, hair_m, H, band)
    face = c.get("face", {})
    look = list(zip(*(ch(face, f"head.{k}", frames) for k in ("pitch", "yaw", "roll"))))
    home = {s: hands.at_rest(fig, s) for s in ("L", "R")}
    moves = [body.deltas(was, *_now(c, f, home, look)) for f in range(max(1, frames))]
    rig.play(moves)
    _swing(name, root, head_ob, moves, Vector(hc), j, H, bpy.context.scene.render.fps, radii[2])
    for ob in root.children_recursive:                    # lit and shadowed by the set, but casting no shadow:
        if ob.type == "MESH":                             # a toon face shadowing itself turns to grain
            ob.visible_shadow = False
    return root


def _bends(ob, weights: list[float], lags: list, frame0: int = 1) -> None:
    """Two shape keys that carry `ob`'s points sideways and forward by their weights, keyed by `lags` (metres)."""
    if not ob.data.shape_keys:
        ob.shape_key_add(name="Basis", from_mix=False)
    unit = 0.1
    for i, axis in enumerate(("x", "y")):
        kb = ob.shape_key_add(name=f"swing.{axis}", from_mix=False)
        kb.slider_min, kb.slider_max = -10.0, 10.0
        for v, w in zip(kb.data, weights):
            v.co[i] += w * unit
        key_curve(kb, "value", [x[i] / unit for x in lags], frame0=frame0, step_tol=1e-3)


def _swing(name: str, root, head_ob, moves: list[dict], centre: Vector, j: dict, H: float, fps: int, waist) -> None:
    """What hangs follows late (staging/swing.py): each lock of hair from the head, the apron and the skirt of the
    jacket from the hips."""
    if len(moves) < 3:                                       # a still: everything hangs at rest
        return
    for n, ob in enumerate(sorted((o for o in head_ob.children if o.type == "MESH"), key=lambda o: o.name)):
        part = ob.name.split(".")[-1]
        if not part.startswith(("bang", "side", "back")):
            continue
        zs = [v.co.z for v in ob.data.vertices]
        top, tip = max(zs), min(zs)
        end = [v.co for v in ob.data.vertices if v.co.z < tip + 0.08 * (top - tip)]
        at = sum(end, Vector()) / len(end)
        loose = 0.35 if part.startswith("bang") else 1.0       # a fringe lies on the brow and is short
        out = Vector((at.x, at.y, 0.0)).normalized()
        path = swing.carried(moves, "head", centre + at)
        lags = swing.lag(path, fps, swing.HAIR, H, phase=0.7 * n, quick=1.0 + 0.06 * math.sin(2.4 * n))
        lags = swing.kept_out(swing.within(moves, "head", lags), out)
        _bends(ob, [loose * swing.drop_weight(v.co.z, top - 0.25 * (top - tip), tip) for v in ob.data.vertices], lags)
    for part, kind, loose in (("apron", swing.APRON, 1.0), ("jacket", swing.SKIRT, 1.0), ("inner", swing.SKIRT, 1.0),
                              ("band.L", swing.SKIRT, 1.0), ("band.R", swing.SKIRT, 1.0)):
        ob = bpy.data.objects.get(f"{name}.{part}")
        if ob is None:
            continue
        held = j["waist"].z - 0.06 * H                         # where the sash ties it
        below = [v.co for v in ob.data.vertices if v.co.z < held and abs(v.co.x) < waist[0] * 1.5]
        if not below:
            continue
        low = min(v.z for v in below)
        path = swing.carried(moves, "hips", (0.0, j["waist"].y - waist[1], low))
        lags = swing.within(moves, "hips", swing.lag(path, fps, kind, H, phase=1.9))
        if part == "apron":                                    # it lies against her front
            lags = swing.kept_out(lags, (0.0, -1.0, 0.0))
        _bends(ob, [loose * swing.drop_weight(v.co.z, held, low) if abs(v.co.x) < waist[0] * 1.5 else 0.0
                    for v in ob.data.vertices], lags)


def _forearm_share(sleeve: float, upper: float, fore: float) -> float:
    """The part of the forearm, from the elbow, that a sleeve reaching `sleeve` along the arm (shoulder 0, wrist 1)
    covers: 1 when it runs to the wrist. Never less than a little: a sleeve ends past the elbow."""
    at = upper / (upper + fore) if upper + fore > 0 else 0.53
    share = (sleeve - at) / (1.0 - at)
    return 1.0 if share >= 0.97 else max(0.08, share)


BARE = {"child": (0.095, 0.07), "adult": (0.085, 0.065), "old": (0.09, 0.068)}   # the bare forearm's radii (x H),
                                                                                  # at its cuff end and at the wrist


def _bare_forearm(name: str, side: str, start: Vector, wr: Vector, skin_m, parent, H: float, band: str):
    """The forearm a sleeve leaves bare, from just inside the cuff to the wrist, in `parent`'s space."""
    a, b = BARE[band]
    return skin_body(f"{name}.bare{side}", [start, wr], [(0, 1)], [(a * H, a * H), (b * H, b * H)], skin_m, parent,
                     levels=2)


def _hand(name: str, side: str, k: float, pose: str, skin_m, parent):
    """A hand with a palm, four fingers and a thumb, in one of staging/hands.py's shapes, built in its own space
    (fingers along +Z, the palm facing +Y, the wrist at the origin). `k` is its unit in metres. Its parts are laid
    into one another and made one skin (a voxel remesh, then smoothed), so the depth guide has a hand's outline,
    gaps between the fingers and all: a mitten was painted as a mitten."""
    bm = bmesh.new()

    def bead(at, r: float, scale=(1.0, 1.0, 1.0)):
        m = Matrix.Translation([x * k for x in at]) @ Matrix.Diagonal((*[s * r * k for s in scale], 1.0))
        bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=1.0, matrix=m)

    def chain(pts: list, radii: list):
        for (p, q), (r0, r1) in zip(zip(pts, pts[1:]), zip(radii, radii[1:])):
            n = max(2, math.ceil(math.dist(p, q) / (0.45 * min(r0, r1))))
            for i in range(n + 1):
                t = i / n
                bead([p[j] + (q[j] - p[j]) * t for j in range(3)], r0 + (r1 - r0) * t)
    P = hands.PALM
    chain([[0, 0, -0.03], [0, 0, 0.03]], [0.062, 0.066])                                # into the wrist
    for x in (-0.064, -0.022, 0.022, 0.064):                                            # the palm: thicker at its heel
        chain([[x * 0.72, 0.004, 0.035], [x, 0.0, P * 0.55], [x * 1.04, -0.004, P]], [0.05, 0.047, 0.036])
    sx = 1.0 if side == "L" else -1.0
    chain([[sx * 0.04, 0.02, 0.045], [sx * 0.075, 0.02, 0.1]], [0.05, 0.042])            # the ball of the thumb
    for f in hands.FINGERS:
        r = 0.031 if f != "little" else 0.027
        chain(hands.finger(pose, f, side), [r * 1.08, r, r * 0.93, r * 0.78])
    chain(hands.thumb(pose, side), [0.046, 0.039, 0.035, 0.028])
    ob = _object(f"{name}.hand{side}", bm, [skin_m], parent)
    rm = ob.modifiers.new("skin", "REMESH")
    rm.mode = "VOXEL"
    rm.voxel_size = 0.0125 * k
    rm.use_smooth_shade = True
    sm = ob.modifiers.new("smooth", "SMOOTH")
    sm.factor, sm.iterations = 0.5, 4
    dg = bpy.context.evaluated_depsgraph_get()                    # made once: the shape does not change in a shot
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    ob.modifiers.clear()
    old, ob.data = ob.data, me
    bpy.data.meshes.remove(old)
    return ob


def _now(c: dict, f: int, home: dict, look: list):
    """The arguments body.deltas takes for a frame: the joints, the channels, her head's turn, her palms."""
    now, ch_f, palms = body.at_frame(c, f, home)
    return now, ch_f, look[f], palms


def _front(kit, rig, name: str, lk: dict, coat, j: dict, H: float, root, girth: dict) -> None:
    """The front of her clothes, laid on the jacket and bending with it: look.front "crossed" (a work kimono: her left
    side over her right, as the living wear it, a white under-collar at the throat) or "open" (a jacket hanging open
    over a top with a crossed collar). The jacket was a bare tube, and a finish gave it a shirt's buttons and pockets.
    Colours: look.inner (the top under it), look.band (the collar band)."""
    tree = BVHTree.FromPolygons([v.co for v in coat.data.vertices], [tuple(p.vertices) for p in coat.data.polygons])
    inner = kit.mat(f"{name}.inner", lk.get("inner", WHITE))
    band = kit.mat(f"{name}.band", lk.get("band", [x * 0.72 for x in lk["jacket"]]))
    fold = kit.mat(f"{name}.fold", [x * 0.82 for x in lk.get("inner", WHITE)])
    bones = ["hips", "spine", "chest"]
    near = {b: girth[b] for b in bones}
    top, low = j["neck"].z + 0.02 * H, j["waist"].z

    def panel(part: str, left: list, right: list, mat, lift: float, across: int = 6, along: int = 16) -> None:
        """Cloth between two edges (x, z from the top down, in head heights from the neck's and the waist's level)."""
        def at(edge: list, t: float) -> tuple[float, float]:
            k = t * (len(edge) - 1)
            i = min(int(k), len(edge) - 2)
            (x0, z0), (x1, z1) = edge[i], edge[i + 1]
            return x0 + (x1 - x0) * (k - i), z0 + (z1 - z0) * (k - i)
        bm = bmesh.new()
        grid = []
        for r in range(along + 1):
            (xa, za), (xb, zb) = at(left, r / along), at(right, r / along)
            row = []
            for c in range(across + 1):
                x, z = xa + (xb - xa) * c / across, za + (zb - za) * c / across
                hit, nrm, _, _ = tree.ray_cast(Vector((x, -10.0, z)), Vector((0.0, 1.0, 0.0)))
                if hit is None:                              # above the shoulders' cloth: as far forward as the throat
                    hit, nrm = Vector((x, j["neck"].y - 0.1 * H, z)), Vector((0.0, -1.0, 0.0))
                row.append(bm.verts.new(hit + nrm * lift * H))
            grid.append(row)
        for r in range(along):
            for c in range(across):
                bm.faces.new((grid[r][c], grid[r + 1][c], grid[r + 1][c + 1], grid[r][c + 1]))
        rig.wear(_object(f"{name}.{part}", bm, [mat], root), bones, near)

    def strip(part: str, a: tuple, b: tuple, wide: float, mat, lift: float) -> None:
        (xa, za), (xb, zb) = a, b
        w = wide * H / 2
        panel(part, [(xa - w, za), (xb - w, zb)], [(xa + w, za), (xb + w, zb)], mat, lift, across=3)
    deep = top - 0.30 * H
    if lk["front"] == "open":
        hem = j["pelvis"].z - 0.24 * H
        mid = (top + low) / 2
        panel("inner", [(-0.13 * H, top), (-0.12 * H, mid), (-0.15 * H, low), (-0.19 * H, hem)],
              [(0.13 * H, top), (0.12 * H, mid), (0.15 * H, low), (0.19 * H, hem)], inner, 0.012)
        strip("fold.R", (-0.10 * H, top), (0.10 * H, deep - 0.1 * H), 0.05, fold, 0.018)
        strip("fold.L", (0.10 * H, top), (-0.11 * H, deep - 0.1 * H), 0.05, fold, 0.024)
        for s, sx in (("R", -1.0), ("L", 1.0)):
            x = [sx * k * H for k in (0.15, 0.145, 0.175, 0.215)]
            z = [top, mid, low, hem]
            w = 0.03 * H
            panel(f"band.{s}", [(a - w, b) for a, b in zip(x, z)], [(a + w, b) for a, b in zip(x, z)], band, 0.03, 3)
    else:
        skin = kit.mat(f"{name}.skin", lk["skin"])
        end = low + 0.02 * H
        meet = 0.17 / 0.40                                  # the share of their way down where the two bands cross
        cross = top + (end - top) * meet
        panel("throat", [(-0.13 * H, top), (-0.005 * H, cross)], [(0.13 * H, top), (0.005 * H, cross)], skin, 0.012)
        strip("under.R", (-0.125 * H, top), (0.0, cross), 0.05, inner, 0.018)
        strip("under.L", (0.125 * H, top), (0.0, cross), 0.05, inner, 0.02)
        strip("band.R", (-0.17 * H, top), (0.0, cross), 0.085, band, 0.026)     # her right side goes under
        strip("band.L", (0.17 * H, top), (-0.23 * H, end), 0.085, band, 0.034)   # the left over it, to her side


def _cloth(name: str, wide: float, drop: float, thick: float, mat, parent, wrap: float = 0.0, cols: int = 14,
           rows: int = 14):
    """A hanging panel of cloth with enough points to bend, going round the body (`wrap`: how far back its sides are):
    its origin at the middle of its top edge."""
    bm = bmesh.new()
    grid = [[bm.verts.new((wide * (i / cols - 0.5) * (1 + 0.06 * k / rows),
                          wrap * (1 - math.sqrt(1 - 0.96 * (2 * i / cols - 1) ** 2)), -drop * k / rows))
             for i in range(cols + 1)] for k in range(rows + 1)]
    for k in range(rows):
        for i in range(cols):
            bm.faces.new((grid[k][i], grid[k + 1][i], grid[k + 1][i + 1], grid[k][i + 1]))
    ob = _object(name, bm, [mat], parent)
    solid = ob.modifiers.new("thick", "SOLIDIFY")
    solid.thickness, solid.offset = thick, 0.0
    return ob


class Rig:
    """An armature from staging/body.py's bones, the skins weighted to it, and its keys."""

    def __init__(self, name: str, was: dict, root):
        data = bpy.data.armatures.new(f"{name}.rig")
        self.ob = bpy.data.objects.new(f"{name}.rig", data)
        bpy.context.scene.collection.objects.link(self.ob)
        self.ob.parent = root
        self.was = was
        bpy.context.view_layer.objects.active = self.ob
        bpy.ops.object.mode_set(mode="EDIT")
        for bone, (parent, a, b) in body.BONES.items():
            eb = data.edit_bones.new(bone)
            eb.head, eb.tail = Vector(was[a]), Vector(was[b])
            if parent:
                eb.parent = data.edit_bones[parent]
        bpy.ops.object.mode_set(mode="OBJECT")
        self.ob.hide_render = True
        self.rest = {b.name: b.matrix_local.copy() for b in data.bones}

    def wear(self, ob, bones: list[str], girth: dict[str, float], soft: float = 4.0):
        """Make `ob` one mesh in the bind pose and weight its points to `bones`: to each by how near it is, for the
        bone's girth, so cloth between two bones is shared by them and bends. `soft`: lower shares more widely."""
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), depsgraph=dg)
        ob.modifiers.clear()
        me.transform(ob.matrix_basis)
        ob.matrix_basis = Matrix()
        old, ob.data = ob.data, me
        bpy.data.meshes.remove(old)
        for poly in me.polygons:
            poly.use_smooth = True
        groups = [ob.vertex_groups.new(name=b) for b in bones]
        ends = [(Vector(self.was[body.BONES[b][1]]), Vector(self.was[body.BONES[b][2]])) for b in bones]
        for v in me.vertices:
            near = []
            for b, (p, q) in zip(bones, ends):
                way = q - p
                t = max(0.0, min(1.0, (v.co - p).dot(way) / max(1e-9, way.length_squared)))
                near.append((max(1e-4, (v.co - p - way * t).length) / girth.get(b, 0.1)) ** -soft)
            whole = sum(near)
            for g, w in zip(groups, near):
                if w / whole > 0.01:
                    g.add([v.index], w / whole, "REPLACE")
        mod = ob.modifiers.new("bones", "ARMATURE")
        mod.object = self.ob
        mod.use_deform_preserve_volume = True
        return ob

    def carry(self, ob, bone: str, at) -> None:
        """Hang `ob` on a bone, at a point of the bind pose."""
        b = self.ob.data.bones[bone]
        ob.parent, ob.parent_type, ob.parent_bone = self.ob, "BONE", bone
        ob.matrix_parent_inverse = (b.matrix_local @ Matrix.Translation((0.0, b.length, 0.0))).inverted()
        ob.location = at

    def play(self, moves: list[dict]) -> None:
        """Key every bone from body.deltas, a frame each, where it changes."""
        for name, rest in self.rest.items():
            pb = self.ob.pose.bones[name]
            pb.rotation_mode = "QUATERNION"
            parent = body.BONES[name][0]
            last = before = None
            for f, bones in enumerate(moves):
                def posed(n: str, bones=bones):
                    turn, place = bones[n]
                    return Matrix.Translation(place) @ Matrix(turn).to_4x4() @ self.rest[n]
                basis = posed(name) if not parent else self.rest[parent] @ posed(parent).inverted() @ posed(name)
                loc, rot, _ = (rest.inverted() @ basis).decompose()
                now = tuple(round(x, 5) for x in (*loc, *rot))
                if now == last and f + 1 < len(moves):
                    continue
                if before is not None and before.dot(rot) < 0:
                    rot.negate()                               # the short way round between keys
                last, before = now, rot.copy()
                pb.location, pb.rotation_quaternion = loc, rot
                pb.keyframe_insert("location", frame=f + 1)
                pb.keyframe_insert("rotation_quaternion", frame=f + 1)


def _face(kit, c, lk, head: Head, head_ob, H: float, f: dict, frames: int, band: str):
    name = c["name"]
    face = c.get("face", {})
    fr = frames
    lift = 0.006 * H
    eye_mat, ev = eye_material(kit, f"{name}.eyes", lk["eyes"])
    line = drawn(kit, f"{name}.line", LINE)
    brow_col = [x * 0.6 for x in lk["hair_colour"]] if max(lk["hair_colour"]) < 0.5 else [0.42, 0.4, 0.42]
    brow_m = drawn(kit, f"{name}.brow", brow_col)
    w, h = f["eye_w"] * H, f["eye_h"] * H
    ex, ez = f["eye_x"] * H, f["eye_z"] * H
    close = mix(ch(face, "Fcl_EYE_Close", fr), [(a + b) / 2 for a, b in zip(ch(face, "Fcl_EYE_Close_L", fr),
                                                                          ch(face, "Fcl_EYE_Close_R", fr))])
    joy = ch(face, "Fcl_EYE_Joy", fr)
    wide = mix(ch(face, "Fcl_EYE_Surprised", fr), ch(face, "Fcl_EYE_Spread", fr))
    sad_e = ch(face, "Fcl_EYE_Sorrow", fr)
    ang_e = ch(face, "Fcl_EYE_Angry", fr)
    arch = [max(0.0, min(1.0, (jv - 0.45) / 0.3)) for jv in joy]
    opened = [
        max(0.0, min(1.0, 1.0 - cl - 0.25 * s - 0.15 * a)) * (1.0 - ar)
        for cl, s, a, ar in zip(close, sad_e, ang_e, arch)
    ]
    for side, sx in (("L", 1), ("R", -1)):
        cx = sx * ex
        outline = _eye_outline(cx, ez, w, h, sx)
        x0, x1 = cx - w / 2, cx + w / 2
        anchor_z = ez - 0.18 * h
        white = face_shape(f"{name}.eye{side}", head, outline, eye_mat, head_ob, lift, anchor=(cx, anchor_z),
                           uv_box=(x0, ez - h / 2, x1, ez + h / 2))
        top = _edge(outline, True)
        thick = [(0.016 + 0.018 * max(0.0, sx * (x - cx) / (w / 2))) * H for x, _ in top]
        upper = [(x, z + t) for (x, z), t in zip(top, thick)]
        lower = [(x, z - 0.004 * H) for x, z in top]
        outer = top[-1] if sx > 0 else top[0]
        tip, base = (outer[0] + sx * 0.035 * H, outer[1] + 0.03 * H), (outer[0] + sx * 0.014 * H, outer[1] - 0.002 * H)
        if sx > 0:                                         # the lash flick at the outer corner
            upper, lower = upper + [tip], lower + [base]
        else:
            upper, lower = [tip] + upper, [base] + lower
        lid = face_band(f"{name}.lid{side}", head, upper, lower, line, head_ob, lift * 1.6, anchor=(cx, anchor_z))
        bottom = _edge(outline, False)
        part = [p for p in bottom if sx * (p[0] - cx) > 0.05 * w]
        lash = face_band(
            f"{name}.lash{side}",
            head,
            part,
            [(x, z - 0.01 * H) for x, z in part],
            line,
            head_ob,
            lift * 1.4,
            anchor=(cx, anchor_z),
        )
        arc = sorted([(cx + sx * w * 0.45 * t, ez - 0.05 * h + 0.32 * h * (1 - abs(t) ** 1.7))
                      for t in [i / 10 - 1 for i in range(21)]], key=lambda p: p[0])
        happy = face_band(f"{name}.happy{side}", head, [(x, z + 0.02 * H) for x, z in arc], arc, line, head_ob,
                          lift * 1.6, anchor=(cx, ez))
        # keys: the white opens and closes over its lower lid; the lid line follows the top;
        # joy turns the eye to an arch. What is shut is small every way: shut one way only, it left a hairline
        k_open = [max(0.03, o) * (1 + 0.12 * wd) for o, wd in zip(opened, wide)]
        shut = [ar > 0.35 or o < 0.08 for o, ar in zip(opened, arch)]
        key_curve(white, "scale", [0.001 if s else k for k, s in zip(k_open, shut)], index=2)
        key_curve(white, "scale", [0.001 if s else 1 + 0.1 * wd for wd, s in zip(wide, shut)], index=0)
        rise = (ez + h / 2) - anchor_z
        squash = [0.55 + 0.45 * min(1.0, o / 0.4) for o in k_open]          # the lid's line, flatter as it shuts
        # It is drawn `rise` above the point it scales about, so scaled it is already part of the way down: moved the
        # whole way as well it went past the eye, which showed above its own shut lid in every blink.
        key_curve(lid, "location", [lid.location.z + rise * (o - q) for o, q in zip(k_open, squash)], index=2)
        key_curve(lid, "rotation_euler", [sx * (0.22 * s - 0.2 * a) for s, a in zip(sad_e, ang_e)], index=1)
        key_curve(lid, "scale", [0.001 if ar > 0.35 else 1.0 - ar for ar in arch], index=0)
        key_curve(lid, "scale", [0.001 if ar > 0.35 else q for q, ar in zip(squash, arch)], index=2)
        key_curve(lash, "scale", [0.001 if o < 0.2 else min(1.0, o / 0.5) for o in k_open], index=0)
        key_curve(lash, "scale", [0.001 if o < 0.2 else 1.0 for o in k_open], index=2)
        key_curve(happy, "scale", [max(0.001, ar) for ar in arch], index=0)
        key_curve(happy, "scale", [max(0.001, ar) for ar in arch], index=2)
        # brows
        bz = ez + h / 2 + f["brow"] * H
        bpts = [(cx + sx * w * (t * 0.55 + 0.05), bz + 0.025 * H * (1 - t * t)) for t in [i / 8 - 1 for i in range(17)]]
        bpts = sorted(bpts, key=lambda p: p[0])
        bth = [(0.024 - 0.012 * max(0.0, sx * (x - cx) / w)) * H for x, _ in bpts]
        brow = face_band(f"{name}.brow{side}", head, [(x, z + t / 2) for (x, z), t in zip(bpts, bth)],
                         [(x, z - t / 2) for (x, z), t in zip(bpts, bth)], brow_m, head_ob, lift, anchor=(cx, bz))
        sad = ch(face, "Fcl_BRW_Sorrow", fr)
        angry = ch(face, "Fcl_BRW_Angry", fr)
        up = mix(ch(face, "Fcl_BRW_Surprised", fr), [0.4 * x for x in ch(face, "Fcl_BRW_Joy", fr)])
        key_curve(brow, "rotation_euler", [sx * (0.38 * s - 0.32 * a) for s, a in zip(sad, angry)], index=1)
        key_curve(
            brow,
            "location",
            [brow.location.z + H * (0.045 * u + 0.012 * s - 0.018 * a) for u, s, a in zip(up, sad, angry)],
            index=2,
        )
        # blush and tears
        blush = face_shape(f"{name}.blush{side}", head,
                           [(cx + sx * 0.01 * H + 0.05 * H * math.cos(a), ez - 0.16 * H + 0.022 * H * math.sin(a))
                            for a in (math.tau * k / 16 for k in range(16))],
                           drawn(kit, f"{name}.blushc", [1.0, 0.62, 0.64]), head_ob, lift * 1.3)
        base = 0.3 if band == "child" else 0.0
        key_curve(blush, "scale", [max(0.001, min(1.0, base + 1.2 * b)) for b in ch(face, "anime.blush", fr)], index=0)
        key_curve(blush, "scale", [max(0.001, min(1.0, base + 1.2 * b)) for b in ch(face, "anime.blush", fr)], index=2)
        tx, tz = cx + sx * 0.18 * w, ez - h * 0.48
        tear = face_shape(
            f"{name}.tear{side}",
            head,
            [
                (
                    tx + 0.014 * H * math.sin(a) * (1 - 0.6 * max(0.0, math.cos(a))),
                    tz - 0.03 * H * (0.5 - 0.5 * math.cos(a)),
                )
                for a in (math.tau * k / 14 for k in range(14))
            ],
            drawn(kit, f"{name}.tearc", [0.78, 0.92, 1.0]),
            head_ob,
            lift * 2.0,
            anchor=(tx, tz),
        )
        tears = ch(face, "anime.tear", fr)
        shown = [t if t > 0.2 else 0.0 for t in tears]      # a glint of feeling is in the eyes, not a drop
        key_curve(tear, "scale", [max(0.001, min(1.0, 1.4 * t)) for t in shown], index=0)
        key_curve(tear, "scale", [max(0.001, min(2.6, 3.0 * t)) for t in shown], index=2)
        if band == "old":                                    # the lines a long life leaves at the eyes
            for k, (dz, ang) in enumerate(((0.012, 0.35), (-0.012, -0.35))):
                ox, oz = cx + sx * (w / 2 + 0.02 * H), ez + dz * H
                seg = [
                    (ox + sx * 0.03 * H * math.cos(ang) * t, oz + 0.03 * H * math.sin(ang) * t) for t in (0.0, 0.5, 1.0)
                ]
                face_band(f"{name}.crow{side}{k}", head, seg, [(x, z - 0.006 * H) for x, z in seg],
                          drawn(kit, f"{name}.wrinkle", [x * 0.72 for x in lk["skin"]]), head_ob, lift)
    # gaze: the iris moves inside the eye
    gu = [max(-0.17, min(0.17, 0.42 * y)) for y in ch(face, "eyes.yaw", fr)]
    gv = [max(-0.12, min(0.12, 0.35 * p)) for p in ch(face, "eyes.pitch", fr)]
    hl = mix(ch(face, "anime.highlight", fr), [0.6 * t for t in ch(face, "anime.tear", fr)])
    key_curve(ev["gaze_u"].outputs[0], "default_value", gu)
    key_curve(ev["gaze_v"].outputs[0], "default_value", gv)
    key_curve(ev["highlight"].outputs[0], "default_value", hl)
    key_curve(ev["pupil"].outputs[0], "default_value", [1.0 - 0.35 * x for x in wide])
    # nose: a small tick of shadow
    nz = f["nose_z"] * H
    face_shape(f"{name}.nose", head, [(0.012 * H, nz), (0.0, nz - 0.014 * H), (-0.006 * H, nz - 0.012 * H)],
               drawn(kit, f"{name}.nosec", [x * 0.7 for x in lk["skin"]]), head_ob, lift)
    _mouth(kit, c, lk, head, head_ob, H, f, fr, lift, band)


def _mouth_pts(hw: float, top: float, bot: float, lift_c: float, cz: float, n: int = 13) -> list:
    """The mouth as a band: its upper edge left to right, then its lower edge right to left."""
    xs = [hw * math.cos(math.pi * (1 - k / (n - 1))) for k in range(n)]               # -hw .. hw
    curve = [lift_c * (x / hw) ** 2 if hw > 0 else 0.0 for x in xs]
    opening = [math.sqrt(max(0.0, 1 - (x / hw) ** 2)) if hw > 0 else 0.0 for x in xs]
    upper = [(x, cz + c + top * o) for x, c, o in zip(xs, curve, opening)]
    lower = [(x, cz + c - bot * o) for x, c, o in zip(xs, curve, opening)]
    return upper + lower[::-1]


def _mouth(kit, c, lk, head: Head, head_ob, H: float, f: dict, fr: int, lift: float, band: str):
    name = c["name"]
    face = c.get("face", {})
    cz = f["mouth_z"] * H
    k = f["mouth_w"] * H
    shapes = {key: _mouth_pts(hw * k, t * k, b * k, cl * k, cz) for key, (hw, t, b, cl) in MOUTH.items()}
    mat = drawn(kit, f"{name}.mouth", [0.42, 0.13, 0.14])
    ob = face_shape(f"{name}.mouth", head, shapes["basis"], mat, head_ob, lift, anchor=(0.0, cz), fan=True)
    origin = ob.location.copy()
    ob.shape_key_add(name="Basis", from_mix=False)
    for key, pts in shapes.items():
        if key == "basis":
            continue
        kb = ob.shape_key_add(name=key, from_mix=False)
        for i, (x, z) in enumerate(pts):
            kb.data[i].co = head.front(x, z, lift) - origin
        key_curve(kb, "value", [max(0.0, min(1.0, v)) for v in ch(face, key, fr)])
    if band == "old":                                         # smile lines beside the mouth
        for side, sx in (("L", 1), ("R", -1)):
            ox = sx * (MOUTH["basis"][0] * k + 0.035 * H)
            seg = [(ox + sx * 0.006 * H * t, cz + 0.05 * H - 0.055 * H * t) for t in (0.0, 0.5, 1.0)]
            face_band(f"{name}.smileline{side}", head, seg, [(x + sx * 0.005 * H, z) for x, z in seg],
                      drawn(kit, f"{name}.wrinkle", [x * 0.72 for x in lk["skin"]]), head_ob, lift)


# ---------------------------------------------------------------- hair
def _on_cap(head: Head, d: Vector, cap_s: float) -> Vector:
    """Where direction `d` from the head's centre meets the hair cap."""
    rx, ry, rz = head.rx * cap_s, head.ry * cap_s, head.rz * cap_s
    lam = 1.0 / math.sqrt((d.x / rx) ** 2 + (d.y / ry) ** 2 + (d.z / rz) ** 2)
    p = d * lam
    return head.shape(p.x, p.y, p.z)


def _cap(name: str, head: Head, cap_s: float, hairline, mat, parent, cols: int = 64, rows: int = 18):
    """The hair's shell: from the crown down to the hairline, the edge following it smoothly."""
    bm = bmesh.new()
    top = bm.verts.new(head.shape(0.0, 0.0, head.rz * cap_s))
    grid = []
    for i in range(cols):
        a = math.tau * i / cols - math.pi
        z_end = hairline(a) * head.rz * cap_s
        col = []
        for k in range(1, rows + 1):
            el = _lerp(math.pi / 2, math.asin(max(-0.999, min(0.999, z_end / (head.rz * cap_s)))), k / rows)
            col.append(bm.verts.new(head.around(a, head.rz * cap_s * math.sin(el), scale=cap_s)))
        grid.append(col)
    for i in range(cols):
        a, b = grid[i], grid[(i + 1) % cols]
        bm.faces.new((top, b[0], a[0]))
        for k in range(rows - 1):
            bm.faces.new((a[k], b[k], b[k + 1], a[k + 1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    for f in bm.faces:
        f.normal_update()
        if f.normal.dot(f.calc_center_median()) < 0:
            f.normal_flip()
    return _object(name, bm, [mat], parent)


def _hair(kit, lk: dict, head: Head, head_ob, mat, H: float, band: str):
    style = lk["hair_style"]
    cap_s = 1.07
    front_line = 0.62 if style == "bun" else 0.5
    back_line = {"bob": -0.62, "long": -0.62, "bun": -0.45, "short": -0.5}.get(style, -0.6)

    def hairline(a: float) -> float:                     # height of the hairline (in skull radii) at angle a
        u = abs(a) / math.pi                               # 0 front .. 1 back
        return _lerp(front_line, -0.15, min(1.0, u / 0.5)) if u < 0.5 else _lerp(-0.15, back_line, (u - 0.5) / 0.5)
    _cap(f"{head_ob.name}.haircap", head, cap_s, hairline, mat, head_ob)
    name = head_ob.name.replace(".head", "")
    centre = Vector((0, 0, 0))

    def lifted(points, base: float, bulge: float, ease: int = 0):
        """Points pushed off the cap; with `ease`, the first `ease` points rise from it (a lock that grows
        out of the cap, with no ledge where it starts)."""
        n = len(points)
        return [
            p + (p - centre).normalized() * ((base + bulge * math.sin(math.pi * k / (n - 1)))
                                             * (min(1.0, k / ease) if ease else 1.0))
            for k, p in enumerate(points)
        ]

    brow_z = (FACE[band]["eye_z"] + FACE[band]["eye_h"] / 2 + FACE[band]["brow"]) * H
    if style != "bun":
        # bangs: clumps from under the cap's edge down over the forehead, a curtain shorter at the sides.
        # A bob's fringe is cut straight and soft: blunt clumps side by side, their ends level across the
        # brow; other styles keep anime's pointed, uneven bangs
        n_b = 7 if band == "child" else 9
        blunt = style == "bob"
        root = (0.21 if band == "child" else 0.17) * H
        bang_w = ([root * (0.45 + 0.55 * min(1.0, k / 2)) * (1 - 0.5 * (k / 7) ** 1.5)
                   * (1 + 0.25 * math.sin(math.pi * k / 7)) for k in range(8)]
                  if blunt else _taper(8, root, 0.3))
        for i in range(n_b):
            t = i / (n_b - 1) * 2 - 1
            ang0 = t * 0.85
            tip_ang = t * 0.74 if blunt else t * 0.72 + 0.07 * (1 if i % 2 else -1) * (1 - abs(t))
            z0 = (0.95 if blunt else 0.78) * head.rz            # a bob's fringe is combed from the crown: no root
            z1 = brow_z + ((0.01 + 0.035 * abs(t) ** 1.6) if blunt else   # line shows across her head
                           (0.005 + 0.07 * abs(t) ** 1.6 + (0.0 if i % 2 else 0.025))) * H
            pts = [
                head.around(_lerp(ang0, tip_ang, s), _lerp(z0, z1, s), scale=cap_s) for s in [k / 7 for k in range(8)]
            ]
            lock(f"{name}.bang{i}", lifted(pts, 0.008 * H, 0.02 * H, ease=2 if blunt else 0), bang_w, 0.35, centre,
                 mat, head_ob)
    else:
        # combed back from the forehead over the crown to the bun: narrow strands, so the gaps between
        # them read as combed hair rather than a cap
        for i in range(9):
            x0 = (i / 8 * 2 - 1) * 0.62 * head.rx
            d0 = _on_cap(head, Vector((x0, -head.ry, 0.6 * head.rz)).normalized(), cap_s) - centre
            pts = []
            for s_ in [k / 9 for k in range(10)]:
                b = math.radians(-115 * s_)
                d = Vector((d0.x * (1 - 0.55 * s_), d0.y * math.cos(b) - d0.z * math.sin(b),
                            d0.y * math.sin(b) + d0.z * math.cos(b)))
                pts.append(_on_cap(head, d.normalized(), cap_s))
            lock(
                f"{name}.combed{i}",
                lifted(pts, 0.004 * H, 0.012 * H),
                [0.075 * H * (1 - 0.6 * s_) for s_ in [k / 9 for k in range(10)]],
                0.6,
                centre,
                mat,
                head_ob,
                ring=6,
            )
    # side locks framing the face
    side_tip = {"bob": -0.95, "long": -1.7, "bun": -0.4, "short": -0.45}.get(style, -0.9) * head.rz
    for sx in (1, -1):
        pts = [
            head.around(sx * _lerp(1.22, 1.3, s), _lerp(0.35 * head.rz, side_tip, s), scale=cap_s)
            for s in [k / 7 for k in range(8)]
        ]
        if side_tip < -head.rz * 0.9:
            pts = [p if p.z > -head.rz * 0.85 else Vector((p.x, p.y, p.z)) for p in pts]
        lock(f"{name}.side{'L' if sx > 0 else 'R'}", lifted(pts, 0.006 * H, 0.012 * H),
             _taper(8, (0.13 if style == "bun" else 0.17) * H, 0.2), 0.45, centre, mat, head_ob)
    # the back
    if style in ("bob", "long", "short"):
        tip = {"bob": -1.05, "long": -2.8, "short": -0.7}[style] * head.rz
        # a bob falls all round the head, its sides covering the ears down to the jaw, so the face is framed
        # by one mass of hair (with only the back covered, the bare sides between it and the side locks read
        # as a band round the head, and a finish paints a headband there)
        bob = style == "bob"
        count = {"bob": 11, "long": 9}.get(style, 7)
        lo, hi = {"bob": (62, 298), "long": (100, 260)}.get(style, (112, 248))
        # a bob's clumps fall from the crown, flush with the cap there and fuller lower down, so its outline
        # runs on from the cap's without a ledge where they start
        top = (0.8 if bob else 0.45) * head.rz
        along = [k / 13 for k in range(14)] if bob else [k / 9 for k in range(10)]
        widths = ([0.3 * H * (0.35 + 0.65 * min(1.0, s / 0.45)) * (1 - max(0.0, (s - 0.72) / 0.28) ** 1.6)
                   for s in along] if bob else _taper(10, 0.3 * H, 0.15))
        for i in range(count):
            ang = math.radians(_lerp(lo, hi, i / (count - 1)))
            pts = []
            for s in along:
                zz = _lerp(top, tip, s)
                if zz > -head.rz * 0.85:
                    p = head.around(ang, zz, scale=cap_s)
                else:                                          # below the skull, hair falls straight
                    p = head.around(ang, -head.rz * 0.85, scale=cap_s)
                    p = Vector((p.x, p.y, zz))
                flare = (0.02 if bob else 0.01) * H * s
                p = p + Vector((p.x, p.y, 0)).normalized() * flare
                pts.append(p)
            lock(
                f"{name}.back{i}",
                lifted(pts, (0.002 if bob else 0.006) * H, 0.015 * H, ease=3 if bob else 0),
                widths,
                0.32,
                centre,
                mat,
                head_ob,
            )
    if style == "bun":
        bun = props.sphere(f"{name}.bun", 0.2 * H, [mat], scale=(1.0, 0.9, 0.85), segments=20)
        bun.location = (0, head.ry * 0.95, head.rz * 0.5)
        bun.parent = head_ob
        pin = props.box(f"{name}.pin", (0.4 * H, 0.014 * H, 0.014 * H), [kit.mat("kanzashi", [0.5, 0.12, 0.1])])
        pin.location = (0.0, head.ry * 1.02, head.rz * 0.58)
        pin.rotation_euler = (0, math.radians(-18), 0)
        pin.parent = head_ob
