"""The compositing pass (engine/composite.py): a finished shot photographed with its scene's look, by its 3D."""
import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")

from engine import composite as cp  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")

CAMERA = {"lens_mm": 50.0, "fstop": 2.8, "sensor_mm": 36.0, "dof": True, "focus_m": [[1, 3.0], [9, 3.0]],
          "near_far_m": [2.0, 400.0]}


def grey(z: float, near: float = 2.0, far: float = 400.0) -> float:
    """The depth guide's grey (0-1) for a surface z metres away (guides._depth_material)."""
    k = near / far
    return cp.FLOOR + (near / z - k) * (1 - cp.FLOOR) / (1 - k)


def test_distance_reads_metres_back_from_the_depth_guide():
    for z in (2.0, 3.0, 10.0, 100.0, 400.0):
        assert float(cp.distance(grey(z), 2.0, 400.0)) == pytest.approx(z, rel=1e-3)
    assert math.isinf(float(cp.distance(0.0, 2.0, 400.0)))           # the sky: no surface at all


def test_the_blur_is_the_thin_lens_of_the_3d_camera():
    width = 1280
    at_inf = 0.05 ** 2 / (2.8 * (3.0 - 0.05)) / 0.036 * width          # f^2 / (N (s - f)), on the sensor
    assert float(cp.blur_circle(3.0, 3.0, CAMERA, width)) == pytest.approx(0.0, abs=1e-6)    # in focus
    assert float(cp.blur_circle(np.inf, 3.0, CAMERA, width)) == pytest.approx(at_inf, rel=1e-4)
    assert float(cp.blur_circle(6.0, 3.0, CAMERA, width)) == pytest.approx(at_inf / 2, rel=1e-4)
    assert 10 < at_inf < 11                                            # a 50 mm at f/2.8 on 3 m: the sky ~10 px
    assert cp.focus_at(CAMERA, 9) == [3.0] * 9
    pulled = cp.focus_at({**CAMERA, "focus_m": [[5, 2.0], [9, 4.0]]}, 5)
    assert pulled == pytest.approx([2.0, 2.5, 3.0, 3.5, 4.0])           # a focus pull, followed frame by frame


def test_a_scene_sets_its_own_look_over_the_films():
    cfg = {"composite": {"look": {"glow": 0.3, "grain": 2, "wobble": 9}, "scenes": {"1B": {"glow": 0.1, "air": 300}}}}
    assert cp.look_for(cfg, "1A") == {**cp.LOOK, "glow": 0.3, "grain": 2}       # an unknown step is no step
    assert cp.look_for(cfg, "1B") == {**cp.LOOK, "glow": 0.1, "grain": 2, "air": 300}
    assert cp.look_for({}, None) == cp.LOOK and set(cp.LOOK.values()) == {0.0}   # nothing set: nothing done


def test_the_key_moves_the_colour_cast_all_the_way_and_the_brightness_half():
    shot = ([50.0, 0.0, 0.0], [10.0, 5.0, 5.0])
    key = ([60.0, 10.0, -10.0], [10.0, 5.0, 5.0])
    scale, shift = cp.key_change(shot, key, 1.0)
    moved = [m * s + t for m, s, t in zip(shot[0], scale, shift)]
    assert moved == pytest.approx([55.0, 10.0, -10.0])
    scale, shift = cp.key_change(shot, ([50.0, 0.0, 0.0], [40.0, 1.0, 5.0]), 1.0)
    assert scale[0] == pytest.approx(1 + 0.5 * (cp.KEY_SCALE[1] - 1))    # a spread changed half, within bounds
    px = np.random.default_rng(0).random((50, 3)).astype("float32")
    assert cp.rgb(cp.lab(px)) == pytest.approx(px, abs=2e-3)            # Lab and back


def test_the_air_takes_the_sky_at_the_horizon_and_fades_only_far_surfaces():
    h, w = 40, 20
    f = np.zeros((h, w, 3), dtype="float32")
    g = np.zeros((h, w), dtype="float32")
    f[:10] = [0.0, 0.0, 0.2]                       # the sky's top
    f[10:20] = [0.2, 0.3, 0.5]                     # the sky just above the hills: the air's colour
    f[20:] = [0.5, 0.4, 0.3]                       # the land
    g[20:30] = grey(400.0)                         # far hills
    g[30:] = grey(2.0)                             # the ground at the camera's feet
    colour = cp.horizon_colour([f], [g])
    assert colour == pytest.approx([0.2, 0.3, 0.5], abs=1e-6)
    out = cp.air(f, g, 2.0, 400.0, 100.0, colour)
    assert out[:20] == pytest.approx(f[:20])                         # the sky keeps its own light
    assert out[25, 5] == pytest.approx(f[25, 5] + (1 - 2 ** -4) * (np.array(colour) - f[25, 5]), abs=1e-5)
    assert np.abs(out[35] - f[35]).max() < 0.01                       # 2 m of air is nothing
    assert cp.horizon_colour([f], [np.full((h, w), 0.5, dtype="float32")]) is None   # an interior: no sky


def _clip(path: Path, frames) -> Path:
    h, w = frames[0].shape[:2]
    pix = "rgb24" if frames[0].ndim == 3 else "gray"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{w}x{h}",
                    "-r", "24", "-i", "-", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", str(path)],
                   input=b"".join(np.ascontiguousarray(f).tobytes() for f in frames), check=True)
    return path


def _detail(a) -> float:
    return float(a.astype("float32").std())


@needs_ffmpeg
def test_a_shot_is_steadied_and_its_background_put_out_of_focus_but_not_what_the_finish_brought_near(tmp_path):
    from PIL import Image
    h, w, n = 108, 192, 9
    checks = ((np.indices((h, w)).sum(axis=0) // 2) % 2 * 120 + 60).astype("uint8")   # fine detail everywhere
    g = np.zeros((h, w), dtype="uint8")
    g[54:] = round(grey(60.0) * 255)                                   # the sea, far off; the sky above
    g[30:90, 80:112] = round(grey(3.0) * 255)                          # someone 3 m away, where the lens is focused
    m = np.zeros((h, w), dtype="uint8")
    m[30:90, 80:112] = 255
    fin = [(np.stack([checks] * 3, axis=-1).astype("float32") * (1.03 if k % 2 else 0.97)).astype("uint8")
           for k in range(n)]                                          # it breathes
    seen = []

    def estimate(images):                       # the finish's own depth: the 3D's, and a bowl held up in the sky
        seen.append(len(images))
        lw, lh = cp.LOOK_SIZE
        d = np.asarray(Image.fromarray(g).resize((lw, lh), Image.BILINEAR), dtype="float32") / 255.0
        d[int(8 * lh / h):int(24 * lh / h), int(140 * lw / w):int(170 * lw / w)] = grey(3.0)
        return [d] * len(images)

    look = {**cp.LOOK, "deflicker": 1.0, "focus": 1.0}
    camera = {**CAMERA, "lens_mm": 85.0, "fstop": 1.4}                # wide open: the sea well out of focus
    args = (_clip(tmp_path / "f.mp4", fin), _clip(tmp_path / "g.mp4", [g] * n), tmp_path / "out", look)
    assert cp.composite(*args, people=_clip(tmp_path / "p.mp4", [m] * n), camera=camera)["focus"] == {
        "skipped": "no depth model (torch and transformers) for what the finish painted nearer"}
    r = cp.composite(*args, people=tmp_path / "p.mp4", camera=camera, estimate=estimate)
    assert r["done"] == ["deflicker", "focus"] and r["frames"] == n
    assert seen == [len(range(0, n, cp.LOOK_EVERY))] and r["painted_nearer"]["frames_with_some"] == seen[0]
    assert r["focus"]["widest_px"] == pytest.approx(cp.MAX_BLUR * h / 720)   # the sky's circle, capped
    assert (tmp_path / "out.mp4").exists() and (tmp_path / r["picture"]).exists()
    assert json.loads((tmp_path / "out.json").read_text())["done"] == r["done"]
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(tmp_path / "out.mp4"), "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    out = np.frombuffer(raw, np.uint8).reshape((-1, h, w, 3))
    assert len(out) == n
    before = [float(f.mean()) for f in fin]
    after = [float(f.mean()) for f in out]
    assert np.std(after) < np.std(before) * 0.6                        # the breathing held down
    for (rows, cols), kept in (((slice(40, 80), slice(88, 104)), True),     # the person
                             ((slice(11, 21), slice(146, 164)), True),     # the bowl the finish brought near
                             ((slice(5, 25), slice(10, 60)), False)):      # the sky, far from both
        ratio = _detail(out[4][rows, cols, 1]) / _detail(fin[4][rows, cols, 1])
        assert (ratio > 0.8) if kept else (ratio < 0.5), (rows, cols, ratio)


@needs_ffmpeg
def test_no_camera_means_no_focus_and_no_air(tmp_path):
    h, w = 36, 64
    fin = [np.full((h, w, 3), 128, dtype="uint8")] * 3
    gds = [np.zeros((h, w), dtype="uint8")] * 3
    look = {**cp.LOOK, "focus": 1.0, "air": 500, "vignette": 0.2}
    r = cp.composite(_clip(tmp_path / "f.mp4", fin), _clip(tmp_path / "g.mp4", gds), tmp_path / "o", look)
    assert r["done"] == ["vignette"]


def test_the_camera_comes_from_a_seen_json_a_finish_manifest_or_itself(tmp_path):
    from engine.__main__ import camera_of
    (tmp_path / "seen.json").write_text(json.dumps({"sky": 0.3, "camera": CAMERA}))
    (tmp_path / "manifest.json").write_text(json.dumps({"jobs": [{"kind": "finish", "camera": CAMERA}]}))
    (tmp_path / "old.json").write_text(json.dumps({"jobs": [{"kind": "finish"}]}))
    assert camera_of(tmp_path / "seen.json") == camera_of(tmp_path / "manifest.json") == CAMERA
    assert camera_of(json.dumps(CAMERA)) == CAMERA                     # for a test from before jobs carried it
    assert camera_of(tmp_path / "old.json") is None


def test_what_the_finish_painted_nearer_than_the_3d_takes_its_own_depth():
    g = np.zeros((20, 20), dtype="float32")
    g[10:] = 0.5                                                       # the ground; the sky above
    est = g.copy() * 4 + 1                                             # the model's own scale: no units
    est[2:6, 2:6] = 0.5 * 4 + 1                                        # a bowl held up in the sky
    near = cp.painted_nearer(est, g, None)
    assert near[2:6, 2:6] == pytest.approx(0.5) and near.sum() == pytest.approx(0.5 * 16)
    assert cp.painted_nearer(est, np.full((20, 20), 0.5, dtype="float32"), None) is None   # no open space
