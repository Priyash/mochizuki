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
