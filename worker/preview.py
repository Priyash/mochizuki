"""A look at a resumable finish before it is done (finish-test --preview): the denoiser's current guess of the
finished clip, decoded by the model's VAE into the clip's first frames, up to its middle.

The guess is the "x0" the sampler kept at its last step (worker Checkpoint: seg<n>-steps.pt, the sampler's last
model output, which UniPC keeps as its prediction of the clean latents). Early on it is soft and smeared, but the
composition, the colours and the character's look already show; the half-denoised latents themselves would show
mostly noise.

    python worker/preview.py --steps resume/<job>/seg0-steps.pt --model Wan-AI/Wan2.1-VACE-1.3B-diffusers \
        --refs 2 --frames 29 --fps 16 --out preview.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def guess(ck: dict):
    """(latents, what they are): the sampler's last prediction of the clean clip, else the latents themselves."""
    outs = [o for o in (ck.get("sampler") or {}).get("model_outputs") or [] if o is not None]
    if outs:
        return outs[-1], "the model's guess of the finished clip"
    return ck["latents"], "the half-denoised latents (the sampler kept no guess)"


def latent_frames(frames: int) -> int:
    """Latent frames that cover a clip's first `frames` frames: the first frame, then four to each latent frame."""
    return 1 + max(0, (frames - 1 + 3) // 4)


def decode(latents, vae, refs: int, frames: int):
    """uint8 frames (n, h, w, 3): the latents without their reference frames (VACE puts them first), cut to the
    frames wanted, un-normalised as the pipeline does, through the VAE."""
    import torch  # noqa: PLC0415
    lat = latents[:, :, refs:].to(torch.float32)
    lat = lat[:, :, :latent_frames(frames)]
    z = vae.config.z_dim
    mean = torch.tensor(vae.config.latents_mean).view(1, z, 1, 1, 1)
    std = 1.0 / torch.tensor(vae.config.latents_std).view(1, z, 1, 1, 1)
    with torch.inference_mode():
        video = vae.decode(lat / std + mean, return_dict=False)[0]          # (1, 3, f, h, w) in [-1, 1]
    v = ((video[0].clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).numpy()
    return v[:frames]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--steps", required=True, help="the checkpoint's seg<n>-steps.pt")
    ap.add_argument("--model", required=True, help="the finish's model (its VAE decodes)")
    ap.add_argument("--vae-dir", help="a VAE saved locally instead of the model's (tests)")
    ap.add_argument("--refs", type=int, default=0, help="reference frames before the clip's latents")
    ap.add_argument("--frames", type=int, required=True, help="the clip's first frames to decode")
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import torch  # noqa: PLC0415
    from diffusers import AutoencoderKLWan  # noqa: PLC0415
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from worker import write_video  # noqa: PLC0415
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    ck = torch.load(a.steps, map_location="cpu", weights_only=True)
    lat, what = guess(ck)
    vae = (AutoencoderKLWan.from_pretrained(a.vae_dir, torch_dtype=torch.float32) if a.vae_dir else
           AutoencoderKLWan.from_pretrained(a.model, subfolder="vae", torch_dtype=torch.float32))
    frames = decode(lat, vae, a.refs, a.frames)
    write_video(frames, Path(a.out), a.fps, crf=12)
    print(json.dumps({"steps_done": int(ck["steps_done"]), "what": what, "frames": int(frames.shape[0]),
                      "size": f"{frames.shape[2]}x{frames.shape[1]}"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
