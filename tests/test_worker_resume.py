"""The finish on a CPU, session after session (worker run_resumable, Checkpoint): the real diffusers Wan VACE
pipeline at a toy size. A finish paused after any step, or before its decoding, and carried on by a fresh
pipeline in the next session must make exactly the frames an unbroken run makes. Needs torch and diffusers
(not in CI: there these tests skip; run them where the worker's packages are installed)."""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
import time

import pytest

from engine.providers.base import WORKER  # noqa: I001 - preview.py sits beside it

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

STEPS = 6


def _worker():
    spec = importlib.util.spec_from_file_location("worker_for_resume", WORKER)
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    return w


def _pipe(w=None, dtype=None):
    """A Wan VACE pipeline of toy size, the same weights every time (as a new session loads the same model)."""
    torch.manual_seed(0)
    vae = diffusers.AutoencoderKLWan(base_dim=3, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1,
                                     temperal_downsample=[False, True, True])
    torch.manual_seed(0)
    transformer = diffusers.WanVACETransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=16, out_channels=16,
        text_dim=32, freq_dim=256, ffn_dim=32, num_layers=3, cross_attn_norm=True, qk_norm="rms_norm_across_heads",
        rope_max_seq_len=32, vace_layers=[0, 2], vace_in_channels=96)
    sched = diffusers.UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=3.0)
    pipe = diffusers.WanVACEPipeline(tokenizer=None, text_encoder=None, vae=vae, scheduler=sched,
                                     transformer=transformer)
    pipe.set_progress_bar_config(disable=True)
    if w is not None:
        w.make_resumable(pipe)
    return pipe


def _kwargs(seed=1, frames=9):
    g = torch.Generator("cpu").manual_seed(7)
    video = [Image.fromarray((np.random.default_rng(i).random((32, 32, 3)) * 255).astype("uint8"))
             for i in range(frames)]
    ref = Image.fromarray((np.random.default_rng(99).random((32, 32, 3)) * 255).astype("uint8"))
    return {"video": video, "reference_images": [ref], "prompt_embeds": torch.randn(1, 8, 32, generator=g),
            "negative_prompt_embeds": torch.randn(1, 8, 32, generator=g), "height": 32, "width": 32,
            "num_frames": frames, "num_inference_steps": STEPS, "guidance_scale": 5.0,
            "generator": torch.Generator("cpu").manual_seed(seed), "output_type": "np"}


def _plain():
    with torch.inference_mode():
        return _pipe()(**_kwargs()).frames[0]


def _pause_after(w, monkeypatch, k):
    """The session's time runs out right after step k is saved, as run_resumable's own guard would decide."""
    save = w.Checkpoint.save_steps

    def save_then_stop(self, n, done, latents, sampler, seconds):
        save(self, n, done, latents, sampler, seconds)
        if done == k:
            raise w.Paused({"segment": n, "segments": 1, "steps_done": done, "steps": STEPS})
    monkeypatch.setattr(w.Checkpoint, "save_steps", save_then_stop)


@pytest.mark.parametrize("k", [1, 2, 4, STEPS])
def test_a_finish_paused_after_any_step_carries_on_to_the_same_frames(tmp_path, monkeypatch, k):
    w = _worker()
    w.RESUME_DIR, w.DEADLINE = tmp_path / "resume", None
    want = _plain()
    with monkeypatch.context() as m:                        # session 1: stopped after step k
        _pause_after(w, m, k)
        ck = w.Checkpoint(w.RESUME_DIR, "job", "fp")
        with pytest.raises(w.Paused), torch.inference_mode():
            w.run_resumable(_pipe(w), _kwargs(), ck, 0, 1, STEPS)
    assert ck.steps(0)[0] == k and ck.cond(0) is not None and ck.state()["steps_done"] == k
    ck = w.Checkpoint(w.RESUME_DIR, "job", "fp")           # session 2: a fresh pipeline carries on
    pipe = _pipe(w)
    ran = []
    real_call = type(pipe).__mro__[1].__call__

    def counted(self, *a, **kw):
        step = kw["callback_on_step_end"]

        def note(p, i, t, kws):
            ran.append(i)
            return step(p, i, t, kws)
        return real_call(self, *a, **{**kw, "callback_on_step_end": note})
    monkeypatch.setattr(type(pipe), "__call__", counted)
    with torch.inference_mode():
        got = w.run_resumable(pipe, _kwargs(), ck, 0, 1, STEPS).frames[0]
    assert ran == list(range(k, STEPS))                     # only the steps not done yet
    np.testing.assert_array_equal(got, want)
    assert "set_timesteps" not in vars(pipe.scheduler) and "prepare_video_latents" not in vars(pipe)


def test_an_unbroken_resumable_run_makes_the_plain_runs_frames(tmp_path):
    w = _worker()
    w.RESUME_DIR, w.DEADLINE = tmp_path / "resume", None
    ck = w.Checkpoint(w.RESUME_DIR, "job", "fp")
    with torch.inference_mode():
        got = w.run_resumable(_pipe(w), _kwargs(), ck, 0, 1, STEPS).frames[0]
    np.testing.assert_array_equal(got, _plain())


def test_a_session_pauses_before_a_step_it_could_not_finish(tmp_path):
    w = _worker()
    w.RESUME_DIR = tmp_path / "resume"
    w.DEADLINE = time.time() + 60                           # a step needs its own time plus two minutes' margin
    ck = w.Checkpoint(w.RESUME_DIR, "job", "fp")
    with pytest.raises(w.Paused) as e, torch.inference_mode():
        w.run_resumable(_pipe(w), _kwargs(), ck, 0, 1, STEPS)
    assert e.value.info["steps_done"] == 1 and e.value.info["steps"] == STEPS   # the first step always runs
    with pytest.raises(w.Paused) as e, torch.inference_mode():      # next time there's an estimate: no step at all
        w.run_resumable(_pipe(w), _kwargs(), w.Checkpoint(w.RESUME_DIR, "job", "fp"), 0, 1, STEPS)
    assert e.value.info["steps_done"] == 1


def test_prompt_embeddings_are_kept_for_the_next_session_and_need_every_prompt(tmp_path):
    w = _worker()
    w.RESUME_DIR = None
    assert w.cached_embeds("m", ["a"]) is None                              # not a resumable run: nothing kept
    w.RESUME_DIR = tmp_path / "resume"
    e = {"a": torch.randn(1, 4, 8), "neg": torch.randn(1, 4, 8)}
    w.save_embeds("m", e)
    got = w.cached_embeds("m", ["a", "neg", "a"])
    assert set(got) == {"a", "neg"} and torch.equal(got["a"], e["a"]) and torch.equal(got["neg"], e["neg"])
    assert w.cached_embeds("m", ["a", "another"]) is None                   # one missing: encode them all again
    assert w.cached_embeds("other-model", ["a"]) is None


def _preview():
    spec = importlib.util.spec_from_file_location("preview_for_test", WORKER.with_name("preview.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_preview_decodes_a_checkpoint_as_the_pipeline_would(tmp_path, monkeypatch):
    """Decoded at its last step, a checkpoint's latents are the finished clip's frames: the reference frame cut
    off, un-normalised and decoded as the pipeline does. Mid-way, the preview decodes the sampler's guess."""
    w, pv = _worker(), _preview()
    w.RESUME_DIR, w.DEADLINE = tmp_path / "resume", None
    want = (np.clip(_plain(), 0, 1) * 255).round().astype("uint8")
    for k in (STEPS, 3):
        with monkeypatch.context() as m:
            _pause_after(w, m, k)
            ck = w.Checkpoint(tmp_path / f"r{k}", "job", "fp")
            with pytest.raises(w.Paused), torch.inference_mode():
                w.run_resumable(_pipe(w), _kwargs(), ck, 0, 1, STEPS)
        saved = torch.load(ck.dir / "seg0-steps.pt", weights_only=True)
        vae = _pipe().vae
        if k == STEPS:                                      # all steps made: the latents are the clip
            got = pv.decode(saved["latents"], vae, refs=1, frames=9)
            assert got.shape == want.shape
            assert np.abs(got.astype(int) - want.astype(int)).max() <= 1
            assert pv.decode(saved["latents"], vae, refs=1, frames=5).shape[0] == 5   # 2 latent frames, cut
        lat, what = pv.guess(saved)
        assert "guess" in what and lat.shape == saved["latents"].shape
        # the guess is the clean clip: after the last step the latents have become it, before then they are noisier
        assert torch.equal(lat, saved["latents"]) == (k == STEPS)
    assert [pv.latent_frames(f) for f in (1, 2, 5, 6, 9, 25)] == [1, 2, 2, 3, 3, 7]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_the_preview_script_writes_the_clips_first_frames(tmp_path, monkeypatch):
    w, pv = _worker(), _preview()
    w.RESUME_DIR, w.DEADLINE = tmp_path / "resume", None
    with monkeypatch.context() as m:
        _pause_after(w, m, 2)
        ck = w.Checkpoint(w.RESUME_DIR, "job", "fp")
        with pytest.raises(w.Paused), torch.inference_mode():
            w.run_resumable(_pipe(w), _kwargs(), ck, 0, 1, STEPS)
    _pipe().vae.save_pretrained(tmp_path / "vae")
    out = tmp_path / "preview.mp4"
    assert pv.main(["--steps", str(ck.dir / "seg0-steps.pt"), "--model", "toy", "--vae-dir", str(tmp_path / "vae"),
                    "--refs", "1", "--frames", "5", "--fps", "8", "--out", str(out)]) == 0
    probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                            "stream=nb_read_frames,width,height", "-of", "csv=p=0", str(out)],
                           capture_output=True, text=True, check=True).stdout.strip()
    assert probe == "32,32,5"


def test_a_checkpoint_made_with_other_settings_is_dropped(tmp_path):
    w = _worker()
    ck = w.Checkpoint(tmp_path, "job", "one")
    ck.save_steps(0, 3, torch.zeros(2), {"_step_index": 3}, [5.0])
    assert w.Checkpoint(tmp_path, "job", "one").steps(0)[0] == 3
    assert w.Checkpoint(tmp_path, "job", "two").steps(0) == (0, None, None)


def test_bf16_weights_compute_in_fp32_on_a_cpu(tmp_path):
    """The CPU finish's way to fit a 12 GB machine: weights stored in bf16, each layer cast up while it works."""
    w = _worker()
    want = _plain()
    pipe = _pipe()
    pipe.transformer.enable_layerwise_casting(storage_dtype=torch.bfloat16, compute_dtype=torch.float32)
    assert pipe.transformer.dtype == torch.float32
    assert pipe.transformer.blocks[0].ffn.net[0].proj.weight.dtype == torch.bfloat16
    with torch.inference_mode():
        got = pipe(**_kwargs()).frames[0]
    assert got.dtype == want.dtype and np.abs(got - want).max() < 0.05
    del w


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_a_two_clip_finish_paused_in_its_second_clip_carries_on_to_the_same_frames(tmp_path, monkeypatch):
    """WanFinish.run, chained clips and all: the first clip's frames are kept, the second resumes mid-way."""
    w = _worker()
    guide = tmp_path / "depth.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=8",
                    "-t", "2", "-pix_fmt", "yuv420p", str(guide)], check=True)
    Image.fromarray((np.random.default_rng(5).random((48, 32, 3)) * 255).astype("uint8")).save(tmp_path / "ref.png")
    job = {"key": "ft-job", "seconds": 2, "control": "depth.mp4", "refs": ["ref.png"], "prompt": "p"}
    cfg = {"model": "toy", "width": 32, "height": 32, "fps": 8, "max_frames": 9, "steps": STEPS,
           "guidance_scale": 5.0, "max_refs": 2}
    assert w.wan_segments(job["seconds"], cfg["fps"], cfg["max_frames"]) == [9, 9]
    g = torch.Generator("cpu").manual_seed(3)
    embeds = {"p": torch.randn(1, 8, 32, generator=g), "n": torch.randn(1, 8, 32, generator=g)}

    def engine(resumable):
        e = object.__new__(w.WanFinish)
        e.cfg, e.torch, e.pipe, e.embeds, e.negative, e.resumable = cfg, torch, _pipe(w), embeds, "n", resumable
        return e
    made = {}
    monkeypatch.setattr(w, "write_video", lambda frames, out, fps, crf: made.__setitem__(out.name, frames))
    w.RESUME_DIR, w.DEADLINE = None, None
    engine(False).run(job, tmp_path, tmp_path / "plain.mp4")
    w.RESUME_DIR = tmp_path / "resume"
    save, calls = w.Checkpoint.save_steps, []

    def save_then_stop(self, n, done, latents, sampler, seconds):
        save(self, n, done, latents, sampler, seconds)
        calls.append((n, done))
        if (n, done) == (1, 2):
            raise w.Paused({"segment": n, "segments": 2, "steps_done": done, "steps": STEPS})
    with monkeypatch.context() as m:
        m.setattr(w.Checkpoint, "save_steps", save_then_stop)
        with pytest.raises(w.Paused):
            engine(True).run(job, tmp_path, tmp_path / "resumed.mp4")
    assert calls[-1] == (1, 2) and (w.RESUME_DIR / "ft-job" / "seg0.npy").exists()
    info = engine(True).run(job, tmp_path, tmp_path / "resumed.mp4")
    np.testing.assert_array_equal(made["resumed.mp4"], made["plain.mp4"])
    assert info["frames"] == 17 and info["step_seconds"] is not None
    # each clip after the first goes on from the last one's last frames (FINISH_OVERLAP of them, kept)
    assert info["segments"] == w.wan_segments(job["seconds"], cfg["fps"], cfg["max_frames"],
                                               overlap=w.FINISH_OVERLAP) == [9, 9, 9]
    assert not (w.RESUME_DIR / "ft-job").exists()          # the clip is made: its checkpoint is gone


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_a_shots_first_frame_is_painted_several_ways_and_the_shot_goes_on_from_the_chosen_one(tmp_path, monkeypatch):
    w = _worker()
    w.RESUME_DIR, w.DEADLINE = None, None
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=8",
                    "-t", "2", "-pix_fmt", "yuv420p", str(tmp_path / "depth.mp4")], check=True)
    chosen = Image.fromarray(np.full((48, 96, 3), (200, 40, 90), "uint8"))
    chosen.save(tmp_path / "key.png")
    cfg = {"model": "toy", "width": 32, "height": 32, "fps": 8, "max_frames": 9, "steps": STEPS,
           "guidance_scale": 5.0, "max_refs": 2}
    g = torch.Generator("cpu").manual_seed(3)
    e = object.__new__(w.WanFinish)
    e.cfg, e.torch, e.pipe, e.negative, e.resumable = cfg, torch, _pipe(w), "n", False
    e.embeds = {"p": torch.randn(1, 8, 32, generator=g), "n": torch.randn(1, 8, 32, generator=g)}
    made = {}
    monkeypatch.setattr(w, "write_video", lambda frames, out, fps, crf: made.__setitem__(out.name, (frames, fps)))
    job = {"key": "ft-job", "seconds": 1, "control": "depth.mp4", "refs": [], "prompt": "p"}
    for n in range(3):      # up to three stills: more than one frame has latents
        Image.fromarray(np.full((48, 32, 3), 60 * n, "uint8")).save(tmp_path / f"ref{n}.png")
    cfg["max_refs"] = 3
    info = e.run({**job, "keys": 3, "refs": ["ref0.png", "ref1.png", "ref2.png"]}, tmp_path, tmp_path / "keys.mp4")
    assert info["refs"] == 3 and info["ways"] == ["words", "stills", "words"]
    stills, fps = made["keys.mp4"]
    assert info["frames"] == 3 and stills.shape == (3, 32, 32, 3) and fps == 1
    assert (stills[0] != stills[1]).any() and (stills[1] != stills[2]).any()            # each from its own seed
    given, real = [], type(e.pipe).__call__

    def spy(self, *a, **kw):
        given.append(kw)
        return real(self, *a, **kw)
    monkeypatch.setattr(type(e.pipe), "__call__", spy)
    e.run({**job, "first": "key.png"}, tmp_path, tmp_path / "shot.mp4")
    kw = given[0]
    assert np.asarray(kw["video"][0]).reshape(-1, 3).mean(0) == pytest.approx([200, 40, 90], abs=1)
    assert np.asarray(kw["mask"][0]).max() == 0 and np.asarray(kw["mask"][1]).min() == 255    # it is kept
    assert len(kw["video"]) == len(kw["mask"]) == kw["num_frames"]
    cfg["colour_start"] = 0.9                        # and from the 3D's colours: every clip, and a key frame
    before = made["shot.mp4"][0]
    info = e.run({**job, "first": "key.png", "colours": "depth.mp4", "seconds": 2}, tmp_path, tmp_path / "shot.mp4")
    assert info["colour_start"] == 0.9 and len(info["segments"]) > 1 and info["pre_roll"] == 0    # a key: no need
    assert (made["shot.mp4"][0][: len(before)] != before).any()
    info = e.run({**job, "keys": 1, "colours": "depth.mp4"}, tmp_path, tmp_path / "keys.mp4")
    assert info["colour_start"] == 0.9 and (made["keys.mp4"][0][0] != stills[0]).any()
    given.clear()                                    # with no key the first picture is held before it, and cut off:
    cfg["max_frames"] = 17                           # the first latent, a frame by itself, was painted from the stills
    info = e.run({**job, "colours": "depth.mp4"}, tmp_path, tmp_path / "shot.mp4")
    assert info["pre_roll"] == 8 and info["frames"] == len(made["shot.mp4"][0]) == 9
    held = [np.asarray(f) for f in given[0]["video"]]
    assert len(held) == 17 and all((f == held[0]).all() for f in held[:9]) and (held[9] != held[0]).any()


@pytest.mark.parametrize("stills", [0, 2])
def test_a_finish_can_start_from_the_3ds_own_colours(stills):
    """The first latents are the render's frames under the first kept step's noise; the noisier steps are left out,
    and the pipeline is as it was afterwards."""
    w, pipe = _worker(), _pipe()
    w.pad_masks(pipe)
    kw = _kwargs()
    kw["reference_images"] = kw["reference_images"] * stills or None
    red = [Image.fromarray(np.full((32, 32, 3), (200, 30, 30), "uint8"))] * 9
    seen, step = [], type(pipe.scheduler).step

    def spy(self, out, t, sample, **k):
        seen.append((float(self.sigmas[self.step_index or 0]), sample.clone()))
        return step(self, out, t, sample, **k)
    pipe.scheduler.step = spy.__get__(pipe.scheduler)
    with torch.inference_mode():
        pipe(**kw)
        plain, noise = list(seen), seen[0][1]
        seen.clear()
        again = {**kw, "generator": torch.Generator("cpu").manual_seed(1)}
        with w.colours_first(pipe, red, 0.9):
            pipe(**again)
        first = [s for s, _ in plain if s <= 0.9][0]
        assert len(seen) == len([s for s, _ in plain if s <= 0.9]) < len(plain) and seen[0][0] == pytest.approx(first)
        clean = (seen[0][1] - first * noise) / (1 - first)
        assert clean.shape[2] == 3 + stills
        v = pipe.video_processor.preprocess_video(red, 32, 32).to(torch.float32)
        want = pipe.prepare_video_latents(v, torch.zeros_like(v), [[]], None, torch.device("cpu"))[:, :16]
        assert torch.allclose(clean[:, :, stills:], want, atol=1e-3)
        seen.clear()
        pipe(**{**kw, "generator": torch.Generator("cpu").manual_seed(1)})
    assert len(seen) == len(plain) and torch.equal(seen[0][1], noise)
    with w.colours_first(pipe, None, 0.9), w.colours_first(pipe, red, None):
        assert "prepare_latents" not in vars(pipe) and "set_timesteps" not in vars(pipe.scheduler)


# ---------------------------------------------------------------- the 3D's hold, token by token
def test_one_strength_for_everything_stays_one_number():
    w, pipe = _worker(), _pipe()
    people = [np.zeros((32, 32), bool)] * 9
    assert w.vace_scale(pipe, 9, 1, 32, 32, 0.55) == 0.55
    assert w.vace_scale(pipe, 9, 1, 32, 32, 0.55, sheets=0.55, setting=0.55, people=people) == 0.55
    assert w.vace_scale(pipe, 9, 0, 32, 32, 0.55, sheets=1.0) == 0.55            # no stills to hold apart
    assert w.vace_scale(pipe, 9, 1, 32, 32, 0.55, setting=1.0) == 0.55           # no people pass: no set apart


def test_the_stills_come_first_and_the_set_is_held_apart_from_the_people():
    w, pipe = _worker(), _pipe()
    per = (32 // 8 // 2) ** 2                                  # 2 x 2 patches a latent frame at 32 x 32
    s = w.vace_scale(pipe, 9, 1, 32, 32, 0.55, sheets=1.0)
    assert s.shape == (2, (1 + 3) * per, 1)                    # 2 VACE layers; the still, then 3 latent frames
    assert torch.all(s[:, :per] == 1.0) and torch.all(s[:, per:] == 0.55)
    for frames, latent in ((10, 3), (12, 4), (13, 4)):         # the frames rounded to 4k + 1, as the pipeline does
        assert w.vace_scale(pipe, frames, 2, 32, 32, 0.5, sheets=1.0).shape[1] == (2 + latent) * per
    # a 64 x 64 clip: 4 x 4 tokens; a person in the top left token of frame 5 only (latent frame 2: frames 5-8)
    people = [np.zeros((64, 64), bool) for _ in range(9)]
    people[5][2:6, 3:9] = True
    s = w.vace_scale(pipe, 9, 1, 64, 64, 0.5, sheets=1.0, setting=0.9, people=people)[0, :, 0]
    still, lat = s[:16], s[16:].reshape(3, 4, 4)
    assert torch.all(still == 1.0)
    assert torch.all(lat[0] == 0.9) and torch.all(lat[1] == 0.9)            # frame 0, then frames 1-4: no one
    assert torch.all(lat[2][:2, :2] == 0.5)                    # frames 5-8: her token and the one round it, soft
    assert torch.allclose(lat[2][2, :3], torch.tensor(0.7)) and torch.allclose(lat[2][:3, 2], torch.tensor(0.7))
    assert torch.all(lat[2][3, :] == 0.9) and torch.all(lat[2][:, 3] == 0.9)   # the set beyond: held firmly


def test_each_still_can_have_its_own_strength():
    w, pipe = _worker(), _pipe()
    per = (32 // 8 // 2) ** 2
    s = w.vace_scale(pipe, 9, 2, 32, 32, 0.55, sheets=[0.8, 0.5])     # her sheet strong, the bowl's soft
    assert torch.all(s[:, :per] == 0.8) and torch.all(s[:, per:2 * per] == 0.5) and torch.all(s[:, 2 * per:] == 0.55)
    assert w.vace_scale(pipe, 9, 2, 32, 32, 0.55, sheets=[0.55, 0.55]) == 0.55      # all alike: one number
    assert w.still_scales([0.8], 3, 0.55) == [0.8, 0.55, 0.55]          # a still past the list: as the guide
    assert w.still_scales(None, 2, 0.55) == [0.55, 0.55] and w.still_scales(0.7, 2, 0.55) == [0.7, 0.7]


def test_a_scale_per_token_reaches_the_model_and_one_value_makes_the_plain_frames():
    w = _worker()

    def run(scale):
        with torch.inference_mode():
            return _pipe()(**{**_kwargs(), "conditioning_scale": scale}).frames[0]
    want = run(0.6)
    np.testing.assert_array_equal(run(w.vace_scale_tokens(_pipe(), 9, 1, 32, 32, 0.6, 0.6)), want)
    assert np.abs(run(w.vace_scale_tokens(_pipe(), 9, 1, 32, 32, 0.6, 1.0)) - want).max() > 1e-3   # the still's own
    held = w.vace_scale_tokens(_pipe(), 9, 1, 32, 32, 0.6, 0.6, 1.0, [np.zeros((32, 32), bool)] * 9)   # no one
    assert held.shape == (2, 16, 1) and torch.all(held[:, 4:] == 1.0) and np.abs(run(held) - want).max() > 1e-3


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_a_finish_holds_the_set_by_its_people_pass_in_every_clip(tmp_path, monkeypatch):
    w = _worker()
    for name, src in (("depth.mp4", "testsrc=size=128x128:rate=8"),
                      ("people.mp4", "color=c=black:size=128x128:rate=8")):   # a person: a box in the top left
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", src, "-vf",
                        "drawbox=x=4:y=4:w=10:h=12:c=white:t=fill" if name == "people.mp4" else "null",
                        "-t", "2", "-pix_fmt", "yuv420p", str(tmp_path / name)], check=True)
    Image.fromarray((np.random.default_rng(5).random((48, 32, 3)) * 255).astype("uint8")).save(tmp_path / "ref.png")
    job = {"key": "ft-job", "seconds": 2, "control": "depth.mp4", "people": "people.mp4", "refs": ["ref.png"],
           "prompt": "p"}
    cfg = {"model": "toy", "width": 128, "height": 128, "fps": 8, "max_frames": 9, "steps": 2,
           "guidance_scale": 1.0, "max_refs": 2, "conditioning_scale": 0.55}
    g = torch.Generator("cpu").manual_seed(3)
    embeds = {"p": torch.randn(1, 8, 32, generator=g), "n": torch.randn(1, 8, 32, generator=g)}
    made, scales = {}, []
    call = diffusers.WanVACEPipeline.__call__

    def seen(self, **kw):
        scales.append(kw["conditioning_scale"])
        return call(self, **kw)
    monkeypatch.setattr(diffusers.WanVACEPipeline, "__call__", seen)

    def engine(**more):
        e = object.__new__(w.WanFinish)
        e.cfg, e.torch, e.pipe, e.embeds, e.negative, e.resumable = {**cfg, **more}, torch, _pipe(), embeds, "n", False
        return e
    monkeypatch.setattr(w, "write_video", lambda frames, out, fps, crf: made.__setitem__(out.name, frames))
    w.RESUME_DIR, w.DEADLINE = None, None
    plain = engine().run(job, tmp_path, tmp_path / "plain.mp4")
    assert scales == [0.55] * 3 and "set_conditioning_scale" not in plain
    scales.clear()
    info = engine(set_conditioning_scale=1.0, ref_conditioning_scale=1.0).run(job, tmp_path, tmp_path / "held.mp4")
    assert len(scales) == 3 and all(s.shape == (2, (1 + 3) * 64, 1) for s in scales)      # every clip, chained too
    for s in scales:                                            # 8 x 8 tokens: hers, the ones round her, the set
        lat = s[0, 64:, 0].reshape(3, 8, 8)
        assert torch.all(s[:, :64] == 1.0) and torch.all(lat[:, :2, :2] == 0.55) and torch.all(lat[:, 3:, :] == 1.0)
        assert torch.allclose(lat[:, 2, :3], torch.tensor(0.775))
    assert info["set_conditioning_scale"] == 1.0 and info["ref_conditioning_scale"] == 1.0
    assert 0.005 < info["people_share"] < 0.02                  # a 10 x 12 box in 128 x 128
    assert made["held.mp4"].shape == made["plain.mp4"].shape
    scales.clear()
    info = engine(set_conditioning_scale=1.0).run({**job, "ref_scales": [0.8]}, tmp_path, tmp_path / "own.mp4")
    assert all(torch.all(x[:, :64] == 0.8) for x in scales) and info["ref_conditioning_scale"] == [0.8]
    scales.clear()
    del job["people"]                                           # a render from before the people pass
    engine(set_conditioning_scale=1.0).run(job, tmp_path, tmp_path / "old.mp4")
    assert scales == [0.55] * 3                                 # the set is not held apart without its mask
