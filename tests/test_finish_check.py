"""A finished shot checked against its 3D (engine/finish_check.py): made-up things where the 3D is open, pop-ins
where it is still, jumps. Clips made here: a still 3D and finishes with something added."""
from __future__ import annotations

import json
import shutil
import subprocess

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")
from engine import finish_check as fc  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
H, W, N = 360, 640, 24


def _guide():
    """The 3D's depth: a near box (a person) on the left, a floor, open sky and far sea elsewhere; still."""
    g = np.zeros((N, H, W), np.uint8)
    g[:, 200:300, :] = np.linspace(15, 28, 100, dtype=np.float32)[None, :, None].astype(np.uint8)   # the far sea
    g[:, 300:, :] = np.linspace(60, 120, 60, dtype=np.float32)[None, :, None].astype(np.uint8)      # the floor
    g[:, 120:320, 60:180] = 220                          # someone near
    return g


def _painted(rng):
    """A clip's painted detail: a fixed texture over the whole frame (a new clip that starts over has another)."""
    t = rng.normal(0, 14, (H // 4, W // 4)).astype("float32")
    return np.kron(t, np.ones((4, 4), "float32"))[None, :, :, None]


def _finish(g, rng, texture=None):
    """A finish that keeps to the guide: its shapes as greys, painted detail, a little noise, and a sea that
    glitters."""
    f = np.repeat((g.astype("float32") * 0.6 + 40)[..., None], 3, axis=-1) + (
        _painted(rng) if texture is None else texture)
    f[:, 200:300, 300:640] += rng.normal(0, 12, (N, 100, 340, 1))      # the sea's glitter, every frame
    return np.clip(f + rng.normal(0, 2, f.shape), 0, 255).astype(np.uint8)


def _write(frames, path):
    rgb = frames if frames.ndim == 4 else np.repeat(frames[..., None], 3, axis=-1)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                    "-r", "24", "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(path)],
                   input=rgb.tobytes(), check=True)
    return path


def _estimate(near_box=None):
    """A stand-in for the depth model: the image's own grey as disparity (as the finish paints the guide), so
    what it adds where the 3D is open comes out as near as it is bright."""
    def estimate(images):
        out = []
        for im in images:
            d = im.astype("float32").mean(axis=-1) / 255.0
            if near_box is not None:
                y0, y1, x0, x1 = near_box
                d[y0:y1, x0:x1] = 0.9
            out.append(d)
        return out
    return estimate


def test_a_finish_that_keeps_to_its_3d_is_ok():
    rng = np.random.default_rng(1)
    g = _guide()
    f = _finish(g, rng)
    grey = f.astype("float32").mean(axis=-1)
    assert fc.seams(grey, g) == []
    pops = fc.pop_ins(grey, g)
    assert pops["share"] <= fc.LIMITS["pop_ins"], pops["frames"]      # the sea glitters every frame: its own way
    made = fc.made_up(f, g, estimate=_estimate())
    assert made["share"] <= fc.LIMITS["made_up"]


def test_a_railing_over_the_open_sea_is_made_up():
    rng = np.random.default_rng(2)
    g = _guide()
    f = _finish(g, rng)
    made = fc.made_up(f, g, estimate=_estimate(near_box=(150, 260, 320, 600)))   # something near, over the sea
    assert made["share"] > 0.15 and made["frames"] == sorted(made["masks"])      # 18% of the open sky and sea
    hit = made["masks"][made["frame"]]
    assert hit[200, 400] and not hit[200, 100] and not hit[50, 200]   # there, not on the person, not in the sky
    people = np.zeros((N, H, W), bool)
    people[:, 150:260, 320:600] = True                                # unless it is someone the 3D has there
    assert fc.made_up(f, g, people, estimate=_estimate(near_box=(150, 260, 320, 600)))["share"] <= fc.LIMITS["made_up"]


def test_steam_that_comes_where_the_3d_is_still_is_a_pop_in_and_a_jump_is_a_seam():
    rng = np.random.default_rng(3)
    g = _guide()
    f = _finish(g, rng).astype("float32")
    f[14:, 40:110, 240:300] += 90                                     # a ghost appears at frame 14, in the sky
    grey = np.clip(f, 0, 255).mean(axis=-1)
    pops = fc.pop_ins(grey, g)
    assert pops["frame"] == 14 and 14 in pops["frames"] and pops["share"] > fc.LIMITS["pop_ins"]
    assert pops["hits"][13][2:5, 12:15].all()                         # its patches, at frame 13 -> 14
    people = np.zeros((N, H, W), bool)
    people[:, 40:110, 240:300] = True                                 # a face acting there is not a pop-in
    assert fc.pop_ins(grey, g, people)["share"] <= fc.LIMITS["pop_ins"]
    jump = _finish(g, rng).astype("float32")
    jump[12:] = _finish(g, rng)[12:]                                  # the second clip paints it all afresh
    assert [s["frame"] for s in fc.seams(jump.mean(axis=-1), g)] == [12]
    moved = g.copy()
    moved[12:] = np.roll(g[12:], 40, axis=1)                          # unless the 3D's camera moves there too
    assert fc.seams(jump.mean(axis=-1), moved) == []


@needs_ffmpeg
def test_the_check_writes_its_report_and_pictures(tmp_path, monkeypatch):
    from engine import __main__ as cli
    rng = np.random.default_rng(4)
    g = _guide()
    guide = _write(g, tmp_path / "1-11.depth.mp4")
    good = _write(_finish(g, rng), tmp_path / "good.mp4")
    bad_frames = _finish(g, rng).astype("float32")
    bad_frames[14:, 40:110, 240:300] += 90
    bad = _write(np.clip(bad_frames, 0, 255).astype(np.uint8), tmp_path / "bad.mp4")
    r = fc.check(good, guide, tmp_path / "good", estimate=_estimate())
    assert r["ok"] and r["pictures"] == [] and fc.summary(r) == "nothing made up, popping in or jumping"
    assert json.loads((tmp_path / "good-check.json").read_text())["ok"] is True
    r = fc.check(bad, guide, tmp_path / "bad", estimate=_estimate(near_box=(150, 260, 320, 600)))
    assert not r["ok"] and r["pop_ins"]["frame"] == 14 and r["made_up"]["share"] > 0.15
    assert set(r["pictures"]) == {"bad-pop-in.png", "bad-made-up.png"}
    assert all((tmp_path / pic).exists() for pic in r["pictures"])
    assert "popping in" in fc.summary(r) and "made-up things" in fc.summary(r)

    def no_torch():
        raise ModuleNotFoundError("no module named torch", name="torch")
    monkeypatch.setattr(fc, "depth_anything", no_torch)
    r = fc.check(good, guide, tmp_path / "plain")                     # without torch: the made-up check is skipped
    assert r["made_up"] == {"skipped": "needs torch and transformers (torch is missing)"} and r["ok"]
    assert "skipped" in fc.summary(r)
    assert cli.main(["finish-check", "--finish", str(good), "--guide", str(guide), "--out",
                     str(tmp_path / "cli"), "--no-depth"]) == 0
    assert cli.main(["finish-check", "--finish", str(bad), "--guide", str(guide), "--out",
                     str(tmp_path / "cli-bad"), "--no-depth"]) == 1
