"""Hair and cloth follow late (engine/cgi/staging/swing.py): they lag, overshoot, settle, and never through a body."""
import math

import pytest

from engine.cgi.staging import body, swing

H, FPS = 0.25, 24


def _slide(frames: int = 96, go: int = 12, stop: int = 24, far: float = 0.3) -> list:
    """Something that starts, moves 0.3 m to +X in half a second and stops."""
    def x(f):
        t = max(0.0, min(1.0, (f - go) / (stop - go)))
        return far * t * t * (3 - 2 * t)
    return [[x(f), 0.0, 1.0] for f in range(frames)]


def test_a_loose_end_starts_late_runs_past_and_settles():
    still = {**swing.HAIR, "breeze": 0.0}
    x = [p[0] for p in swing.lag(_slide(), FPS, still, H)]
    assert min(x[12:20]) < -0.01                                  # its head has gone: it is left behind
    assert max(x[20:36]) > 0.01                                   # its head has stopped: it runs on
    assert max(abs(v) for v in x[80:]) < 0.1 * max(abs(v) for v in x)          # and it comes to rest
    assert max(abs(v) for v in x) < swing.HAIR["most"] * H        # however hard it is pulled


def test_in_a_still_night_air_it_barely_stirs_and_always_the_same():
    path = [[0.0, 0.0, 1.0]] * 96
    a, b = (swing.lag(path, FPS, swing.HAIR, H, phase=p) for p in (0.0, 1.4))
    far = max(abs(p[0]) for p in a)
    assert 0.0005 < far < 0.03 * H and a != b                     # a stir, and two locks do not wave as one
    assert a == swing.lag(path, FPS, swing.HAIR, H, phase=0.0)
    assert swing.lag(path[:1], FPS, swing.HAIR, H) == [[0.0, 0.0, 0.0]]


def test_hair_swings_out_freely_and_hardly_into_the_face():
    got = swing.kept_out([[0.02, 0.01, 0.0], [-0.02, 0.01, 0.0]], (1.0, 0.0, 0.0), share=0.2)
    assert got[0] == [0.02, 0.01, 0.0] and got[1] == pytest.approx([-0.004, 0.01, 0.0])


def test_it_is_held_at_the_top_and_loose_at_the_end():
    w = [swing.drop_weight(z, 1.0, 0.5) for z in (1.2, 1.0, 0.75, 0.5, 0.4)]
    assert w[:2] == [0.0, 0.0] and 0 < w[2] < 0.5 and w[3:] == [1.0, 1.0]


def test_a_lag_is_told_to_the_bind_pose_in_its_own_axes():
    quarter = body.about((0.0, 0.0, 1.0), math.pi / 2)
    moves = [{"head": (quarter, [0.0, 0.0, 0.1])}]
    assert swing.carried(moves, "head", (1.0, 0.0, 0.0))[0] == pytest.approx([0.0, 1.0, 0.1])
    assert swing.within(moves, "head", [[0.0, 0.05, 0.0]])[0] == pytest.approx([0.05, 0.0, 0.0])
