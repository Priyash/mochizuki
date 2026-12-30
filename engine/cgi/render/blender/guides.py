"""Guide passes for the AI finish, rendered after the shot's own frames, from the same scene:

    depth   every surface by its inverse distance from the camera (disparity, as depth estimators
            give it): the nearest surface the camera sees white, the far end of the shot a dark grey
            that still stands apart from the sky's black, so the horizon and the far set are shown
    lines   the ink lines and the drawn face parts (eyes, brows, mouth), white on black
    people  every part of every figure white, all else black: where the finish may move away from the 3D's
            shapes (hair it only roughs out) and where it must keep to them (the set, the sky)

With any guide, what the camera sees is reported too (guide.seen: each object's share of the frame,
by name before its first dot, and the sky's), so the finish's prompt names only what is in the frame.

All are sharp (no depth of field) on a black world, with the lights off: they are all emission.
What a pass changes (materials, the ink's colour, the world, colour management, focus, lights) is
put back afterwards, and the .blend is saved before any pass runs, so it never holds a guide's state.
Runs inside Blender, like the rest of this folder.
"""
from __future__ import annotations

import os
import time

import bpy
from mathutils import Vector

INK = "ink"                    # toon.outline_material's name (Blender may add .001 ...)
DEPTH_PERCENTILES = (0.02, 0.98)
DEPTH_SAMPLES = 3              # frames sampled (first, middle, last) to fit the depth range
DEPTH_GRID = (48, 27)          # rays across the frame at each sampled frame
DEPTH_FLOOR = 0.06             # the farthest surface's grey: the sky (no surface) alone is black
GUIDE_SAMPLES = 6              # a guide is flat emission: a few samples smooth its edges (the shot's own take 16)


def _emission(name: str, rgb) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    emit = nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (*rgb, 1.0)
    mat.node_tree.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


MOUTH_INDEX = 7         # a drawn mouth's pass index while the depth guide renders
MOUTH_RECESS = 0.10     # and how much deeper it is drawn there: the hollow a mouth is at a close-up's distance


def _depth_material(near: float, far: float) -> bpy.types.Material:
    """Emission by inverse view depth (near / z), stretched so the nearest surface is 1 (white) and
    `far` is DEPTH_FLOOR: the disparity maps the finish model learned from. A straight ramp from near to
    far flattened a close-up face into one grey; in disparity the face keeps its relief. The far end is
    a dark grey, not black: a distant sea or hillside faded into the black sky, and with no horizon in
    its guide the finish painted whatever its prompt named there.

    A drawn mouth (pass index MOUTH_INDEX) is drawn MOUTH_RECESS deeper than it is, as the hollow a mouth is:
    a face in the depth guide was a smooth egg, and the finish never saw a word spoken. Now the mouth's shape
    (open on a vowel, closed, a smile) shows in the guide, as the voices' lip sync and the beats move it."""
    mat = bpy.data.materials.new("guide.depth")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    emit = nodes.new("ShaderNodeEmission")
    cam = nodes.new("ShaderNodeCameraData")
    info = nodes.new("ShaderNodeObjectInfo")
    is_mouth = nodes.new("ShaderNodeMath")
    is_mouth.operation = "COMPARE"
    is_mouth.inputs[1].default_value = MOUTH_INDEX
    is_mouth.inputs[2].default_value = 0.5
    deeper = nodes.new("ShaderNodeMath")
    deeper.operation = "MULTIPLY_ADD"                     # 1 + RECESS where the mouth is
    deeper.inputs[1].default_value = MOUTH_RECESS
    deeper.inputs[2].default_value = 1.0
    z = nodes.new("ShaderNodeMath")
    z.operation = "MULTIPLY"
    links.new(info.outputs["Object Index"], is_mouth.inputs[0])
    links.new(is_mouth.outputs["Value"], deeper.inputs[0])
    links.new(cam.outputs["View Z Depth"], z.inputs[0])
    links.new(deeper.outputs["Value"], z.inputs[1])
    inv = nodes.new("ShaderNodeMath")
    inv.operation = "DIVIDE"
    inv.inputs[0].default_value = near
    rng = nodes.new("ShaderNodeMapRange")
    rng.clamp = True
    rng.inputs["From Min"].default_value = near / far
    rng.inputs["From Max"].default_value = 1.0
    rng.inputs["To Min"].default_value = DEPTH_FLOOR
    rng.inputs["To Max"].default_value = 1.0
    links.new(z.outputs["Value"], inv.inputs[1])
    links.new(inv.outputs["Value"], rng.inputs["Value"])
    links.new(rng.outputs["Result"], emit.inputs["Color"])
    links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def _meshes() -> list:
    return [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render]


def _seen_depths(scene, cam) -> list[float]:
    """View depths of what the camera sees now: rays through a grid over the frame, where they hit."""
    dg = bpy.context.evaluated_depsgraph_get()
    m = cam.matrix_world
    origin = m.translation
    fwd = m.to_quaternion() @ Vector((0.0, 0.0, -1.0))
    tr, _, bl, tl = cam.data.view_frame(scene=scene)      # the frame's corners, in the camera's space
    zs = []
    for i in range(DEPTH_GRID[0]):
        for j in range(DEPTH_GRID[1]):
            u, v = (i + 0.5) / DEPTH_GRID[0], (j + 0.5) / DEPTH_GRID[1]
            ray = (m @ (tl + (tr - tl) * u + (bl - tl) * v) - origin).normalized()
            hit, loc, *_ = scene.ray_cast(dg, origin, ray)
            if hit and (z := (loc - origin).dot(fwd)) > 0:
                zs.append(z)
    return zs


HEADS = {"mallet": 0.09}     # things known by one end, at their origin: half its height along their own Z, metres


def seen(scene, first: int, last: int) -> dict[str, float]:
    """What the camera sees over the shot (its first, middle and last frames): each object's share of the
    frame, by its name before the first dot (tsumugi.back3 is tsumugi), and the sky's (rays that hit
    nothing). Largest first, to three places. Beside them: `heads`, how much of what it sees of a thing is the
    end the thing is known by (a mallet's head: 0 is a bare handle), and `where` it sees each thing, first and last:
    [across, down], 0 to 1."""
    cam = scene.camera
    count: dict[str, int] = {}
    heads: dict[str, int] = {}
    where: dict[str, list] = {}
    hands: dict[str, int] = {}                        # whose hands it sees, by the parts named <who>.hand<side>
    rays = 0
    for f in sorted({first, (first + last) // 2, last})[:DEPTH_SAMPLES]:
        scene.frame_set(f)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        m = cam.matrix_world
        origin = m.translation
        tr, _, bl, tl = cam.data.view_frame(scene=scene)
        spots: dict[str, list] = {}
        for i in range(DEPTH_GRID[0]):
            for j in range(DEPTH_GRID[1]):
                u, v = (i + 0.5) / DEPTH_GRID[0], (j + 0.5) / DEPTH_GRID[1]
                ray = (m @ (tl + (tr - tl) * u + (bl - tl) * v) - origin).normalized()
                hit, loc, _, _, ob, _ = scene.ray_cast(dg, origin, ray)
                name = ob.name.split(".")[0] if hit and ob is not None else "sky"
                count[name] = count.get(name, 0) + 1
                if hit and ob is not None and ob.name.split(".")[1:2] in (["handL"], ["handR"]):
                    hands[name] = hands.get(name, 0) + 1
                if name in HEADS and hit and abs((ob.matrix_world.inverted() @ loc).z) < HEADS[name]:
                    heads[name] = heads.get(name, 0) + 1
                if name != "sky":
                    spots.setdefault(name, []).append((u, v))
                rays += 1
        for name, at in spots.items():
            mid = [round(sum(p[k] for p in at) / len(at), 2) for k in (0, 1)]
            where[name] = [where.get(name, [mid])[0], mid]
    out: dict = {k: round(n / rays, 3) for k, n in sorted(count.items(), key=lambda kv: -kv[1])} if rays else {}
    turned = facing(scene, sorted({first, (first + last) // 2, last}), [k for k in out if k != "sky"])
    if turned:
        out["facing"] = turned
    if hands:
        out["hands"] = {k: round(n / rays, 4) for k, n in hands.items()}
    out["heads"] = {k: round(heads.get(k, 0) / count[k], 2) for k in HEADS if k in count}
    out["where"] = where
    return out


FACING_FRONT, FACING_BACK = 0.5, -0.2   # cosine of the head's turn from the camera: front within 60 degrees,
                                        # back past about 100 (a three-quarter back view shows hair, not a face)


def facing(scene, frames: list[int], names: list[str]) -> dict[str, str]:
    """Which way each person the camera sees is turned from it over `frames`: front, side or back, by their
    head's front (its -Y) against the way to the camera, on average. A bob seen from behind is a round dark
    shape in the depth guide: told nothing, the finish turned her round to face the camera."""
    turns: dict[str, list[float]] = {}
    for f in frames:
        scene.frame_set(f)
        bpy.context.view_layer.update()
        cam_at = scene.camera.matrix_world.translation
        for name in names:
            head = scene.objects.get(f"{name}.head")
            if head is not None:
                m = head.matrix_world
                turns.setdefault(name, []).append(
                    (m.to_3x3() @ Vector((0.0, -1.0, 0.0))).normalized().dot((cam_at - m.translation).normalized()))
    return {n: ("front" if (c := sum(v) / len(v)) > FACING_FRONT else "back" if c < FACING_BACK else "side")
            for n, v in turns.items()}


def depth_range(scene, first: int, last: int) -> tuple[float, float]:
    """Near and far, in metres along the camera's view, of what the camera actually sees in the shot
    (its first, middle and last frames): the nearest surface is the guide's white. Rays that hit
    nothing (the sky) are left out; with no hit at all, the meshes' bounding boxes decide."""
    cam = scene.camera
    zs: list[float] = []
    for f in sorted({first, (first + last) // 2, last})[:DEPTH_SAMPLES]:
        scene.frame_set(f)
        bpy.context.view_layer.update()
        seen = _seen_depths(scene, cam)
        if not seen:
            fwd = cam.matrix_world.to_quaternion() @ Vector((0.0, 0.0, -1.0))
            loc = cam.matrix_world.translation
            seen = [z for ob in _meshes() for c in ob.bound_box
                    if (z := (ob.matrix_world @ Vector(c) - loc).dot(fwd)) > 0]
        zs += seen
    if not zs:
        return 0.1, 10.0
    zs.sort()
    lo = zs[int(DEPTH_PERCENTILES[0] * (len(zs) - 1))]
    hi = zs[int(DEPTH_PERCENTILES[1] * (len(zs) - 1))]
    near = max(0.05, lo * 0.95)
    return near, max(near * 1.5, hi * 1.05)


def lens(scene, first: int, last: int, near: float | None, far: float | None, used: bool) -> dict:
    """The shot's camera as the compositing pass needs it to put back the focus the guides leave out (they
    are sharp everywhere): its lens, f-stop and sensor, whether its depth of field is on (`used`: the guides
    turn it off before this is asked), how far its focus is at the first, middle and last frames, and the
    depth guide's near and far, in metres."""
    cam = scene.camera
    data = cam.data
    focus = []
    for f in sorted({first, (first + last) // 2, last}):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        m = cam.matrix_world
        fwd = m.to_quaternion() @ Vector((0.0, 0.0, -1.0))
        ob = data.dof.focus_object
        z = (ob.matrix_world.translation - m.translation).dot(fwd) if ob is not None else data.dof.focus_distance
        focus.append([f, round(max(float(z), 0.05), 3)])
    out = {"lens_mm": round(float(data.lens), 2), "fstop": round(float(data.dof.aperture_fstop), 2),
           "sensor_mm": round(float(data.sensor_width), 2), "dof": bool(used), "focus_m": focus}
    if near is not None and far is not None:
        out["near_far_m"] = [round(near, 3), round(far, 3)]
    return out


def _render_frames(out: str, first: int, last: int, say, name: str) -> None:
    os.makedirs(out, exist_ok=True)
    sc = bpy.context.scene
    for f in range(first, last + 1):
        t = time.time()
        sc.frame_set(f)
        sc.render.filepath = os.path.join(out, f"{f:04d}.png")
        bpy.ops.render.render(write_still=True)
        say("render.guide", "", guide=name, frame=f, of=last, seconds=round(time.time() - t, 2))


def people_pass(out: str, first: int, last: int, say) -> None:
    """Every mesh of a figure (build marks each part with its "figure") white, every other black, the ink shells
    off (an outline would only thicken a shape): a mask of the people in every frame."""
    white, black = _emission("guide.white", (1.0, 1.0, 1.0)), _emission("guide.black", (0.0, 0.0, 0.0))
    swapped: list[tuple] = []
    bare: list = []                                       # meshes with no material: given one for the pass only
    inks = [m for o in _meshes() for m in o.modifiers if m.type == "SOLIDIFY" and m.name == INK]
    for m in inks:
        m.show_render = False
    for ob in _meshes():
        colour = white if ob.get("figure") else black
        if not ob.material_slots:
            ob.data.materials.append(colour)
            bare.append(ob.data)
        for slot in ob.material_slots:
            swapped.append((slot, slot.material))
            slot.material = colour
    try:
        say("guide.start", "people", guide="people", figures=len({o["figure"] for o in _meshes() if o.get("figure")}))
        _render_frames(out, first, last, say, "people")
    finally:
        for slot, mat in swapped:
            slot.material = mat
        for data in bare:
            data.materials.clear()
        for m in inks:
            m.show_render = True


def render_guides(plan: dict, say) -> None:
    """Render every guide the plan asks for into its folder (plan["output"]["guides"][name])."""
    wanted = plan.get("guides") or []
    if not wanted:
        return
    sc = bpy.context.scene
    first, last = plan["frame_range"]
    folders = plan["output"]["guides"]
    view = sc.view_settings
    kept = {"world": sc.world, "view": view.view_transform, "look": view.look, "exposure": view.exposure,
            "gamma": view.gamma, "percent": sc.render.resolution_percentage,
            "samples": getattr(sc.eevee, "taa_render_samples", None)}
    sc.render.resolution_percentage = 100            # the finish's own size, whatever the shot's frames took
    if kept["samples"] is not None:
        sc.eevee.taa_render_samples = min(int(kept["samples"]), GUIDE_SAMPLES)
    dof = [(cam, cam.dof.use_dof) for cam in bpy.data.cameras]
    lights = [o for o in sc.objects if o.type == "LIGHT" and not o.hide_render]
    black_world = bpy.data.worlds.new("guide.world")
    black_world.color = (0.0, 0.0, 0.0)
    for node in (black_world.node_tree.nodes if black_world.node_tree else []):
        if node.type == "BACKGROUND":                   # Blender 5: a new world's nodes give a grey 0.05 sky
            node.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
            node.inputs["Strength"].default_value = 0.0
    sc.world = black_world
    view.view_transform, view.look, view.exposure, view.gamma = "Standard", "None", 0.0, 1.0
    for cam, _ in dof:                     # a guide is sharp everywhere: the finish paints its own focus
        cam.dof.use_dof = False
    for o in lights:                       # a guide is all emission: lights would only cost shadow maps
        o.hide_render = True
    try:
        near, far = depth_range(sc, first, last) if "depth" in wanted else (None, None)
        looked = seen(sc, first, last)
        if sc.camera is not None and sc.camera.type == "CAMERA":
            used = next((u for c, u in dof if c == sc.camera.data), False)
            looked["camera"] = lens(sc, first, last, near, far, used)
        say("guide.seen", "", seen=looked)
        if "depth" in wanted and near is not None and far is not None:
            inks = [m for o in _meshes() for m in o.modifiers if m.type == "SOLIDIFY" and m.name == INK]
            for m in inks:                                  # the ink shell would only thicken each shape
                m.show_render = False
            bpy.context.view_layer.material_override = _depth_material(near, far)
            view.view_transform = "Raw"                     # a pixel's grey is the disparity itself
            mouths = [(o, o.pass_index) for o in _meshes() if o.name.split(".")[1:2] == ["mouth"] and o.get("no_ink")]
            for o, _ in mouths:
                o.pass_index = MOUTH_INDEX
            try:
                say("guide.start", f"depth {near:.2f}-{far:.2f} m", guide="depth",
                    near=round(near, 3), far=round(far, 3))
                _render_frames(folders["depth"], first, last, say, "depth")
            finally:
                view.view_transform = "Standard"
                bpy.context.view_layer.material_override = None
                for o, was in mouths:
                    o.pass_index = was
                for m in inks:
                    m.show_render = True
        if "lines" in wanted:
            white, black = _emission("guide.white", (1.0, 1.0, 1.0)), _emission("guide.black", (0.0, 0.0, 0.0))
            swapped: list[tuple] = []
            for ob in _meshes():
                drawn = bool(ob.get("no_ink"))              # face parts are drawn, not modelled: they are lines
                for slot in ob.material_slots:
                    if slot.material is not None and slot.material.name.split(".")[0] == INK:
                        continue                            # recoloured below, keeping its back-face culling
                    swapped.append((slot, slot.material))
                    slot.material = white if drawn else black
            inks_m = [m for m in bpy.data.materials if m.name.split(".")[0] == INK and m.node_tree]
            colours = []
            for m in inks_m:
                emit = next(n for n in m.node_tree.nodes if n.type == "EMISSION")
                colours.append((emit, tuple(emit.inputs["Color"].default_value)))
                emit.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
            try:
                say("guide.start", "lines", guide="lines")
                _render_frames(folders["lines"], first, last, say, "lines")
            finally:
                for emit, c in colours:
                    emit.inputs["Color"].default_value = c
                for slot, mat in swapped:
                    slot.material = mat
        if "people" in wanted:
            people_pass(folders["people"], first, last, say)
    finally:
        sc.world = kept["world"]
        sc.render.resolution_percentage = kept["percent"]
        if kept["samples"] is not None:
            sc.eevee.taa_render_samples = kept["samples"]
        view.view_transform, view.look = kept["view"], kept["look"]
        view.exposure, view.gamma = kept["exposure"], kept["gamma"]
        for cam, use in dof:
            cam.dof.use_dof = use
        for o in lights:
            o.hide_render = False
