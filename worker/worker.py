"""Runs ON Kaggle (or locally with --engine-set stub). One session, one batch.

Reads manifest.json, makes every job it can before the deadline, and writes
results.json after each job, so a session that is cut off still reports what it made.

    python worker.py --manifest manifest.json --inputs DIR --out DIR [--engine-set stub]

Engines
  keyframe / variant : Qwen-Image-Edit-2511 (Apache 2.0), GGUF transformer if available
  take               : Wan 2.2 TI2V-5B or I2V-A14B (Apache 2.0), image-to-video
  upscale            : Real-CUGAN 3x via spandrel, then exact 3840x2160 (cover + centre crop)

This file has not been run on a GPU by its author. The first Kaggle run is the test:
start with the three test shots (see README).
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

KIND_TO_ENGINE = {"ref": "refs", "keyframe": "keyframe", "variant": "keyframe", "upscale": "upscale"}


# ---------------------------------------------------------------- shared helpers
def wan_frames(seconds: float, fps: int, max_frames: int) -> int:
    """Wan needs 4k+1 frames. Smallest such count covering the shot, capped by the model."""
    need = max(1, math.ceil(seconds * fps))
    frames = ((need - 1 + 3) // 4) * 4 + 1
    cap = ((max_frames - 1) // 4) * 4 + 1
    return max(5, min(frames, cap))


def wan_segments(seconds: float, fps: int, max_frames: int, overlap: int = 1) -> list[int]:
    """Frame counts of the clips that cover a shot. Each is 4k+1 frames and at most max_frames.

    Long shots are chained: each next clip starts from the previous clip's last `overlap` frames,
    so it shares them with it. Total new frames >= the shot's length.
    """
    need = max(1, math.ceil(seconds * fps))
    first = wan_frames(seconds, fps, max_frames)
    segs, have = [first], first
    while have < need:
        nxt = wan_frames((need - have + overlap) / fps, fps, max_frames)
        segs.append(nxt)
        have += nxt - overlap
    return segs


def cover_crop_box(src_w: int, src_h: int, dst_w: int, dst_h: int) -> tuple[int, int, int, int]:
    """Scale to cover dst exactly, then centre-crop. Returns (scaled_w, scaled_h, left, top)."""
    scale = max(dst_w / src_w, dst_h / src_h)
    sw, sh = max(dst_w, round(src_w * scale)), max(dst_h, round(src_h * scale))
    return sw, sh, (sw - dst_w) // 2, (sh - dst_h) // 2


def seed_for(key: str) -> int:
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16)


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg  # noqa: PLC0415
    return imageio_ffmpeg.get_ffmpeg_exe()


LOG_FILE = None          # set by run(): <out>/worker.jsonl travels back with the results


def log(msg: str, event: str = "note", level: str = "info", **fields) -> None:
    """Structured log line, same layout as engine/log.py: time, level, component, event, message,
    key=value fields; also one JSON object per line in LOG_FILE."""
    now = time.time()
    kv = "  ".join(f"{k}={v}" for k, v in fields.items() if v is not None)
    print(f"{time.strftime('%H:%M:%S', time.localtime(now))} {level.upper():5} worker {event:16} {msg}"
          + (f"  {kv}" if kv else ""), flush=True)
    if LOG_FILE is not None:
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), "level": level,
                                    "comp": "worker", "event": event, "msg": msg, **fields}, default=str) + "\n")
        except OSError:
            pass


HEARTBEAT_S = 60         # while a model loads or a job runs, results.json is saved this often


@contextlib.contextmanager
def heartbeat(save, every: float | None = None):
    """Calls save() every `every` seconds (HEARTBEAT_S) while the block runs. The block is a model loading or a
    job running, which the machine may kill outright (out of memory): the last save still says how long the run
    went on. Nothing else touches the results meanwhile, and the beat is joined before the caller goes on."""
    stop = threading.Event()
    wait = HEARTBEAT_S if every is None else every

    def beat():
        while not stop.wait(wait):
            save()
    th = threading.Thread(target=beat, daemon=True)
    th.start()
    try:
        yield
    finally:
        stop.set()
        th.join()


# ---------------------------------------------------------------- stub engines (CPU, for tests)
class StubImage:
    """Solid images at the configured size. Tests the contract, not the art."""

    def __init__(self, cfg: dict):
        self.w, self.h = cfg.get("width", 1664), cfg.get("height", 928)

    def run(self, job: dict, inputs: Path, out: Path) -> dict:
        for ref in job.get("refs", []) + ([job["image"]] if job.get("image") else []):
            if not (inputs / ref).exists():
                raise FileNotFoundError(f"input {ref} missing from the batch")
        w, h = job.get("width", self.w), job.get("height", self.h)
        subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        f"color=c=0x4a5568:s={w}x{h}", "-frames:v", "1", str(out)], check=True)
        return {"width": w, "height": h}


class StubVideo:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def run(self, job: dict, inputs: Path, out: Path) -> dict:
        c = self.cfg
        segs = wan_segments(job["seconds"], c["fps"], c["max_frames"])
        frames = sum(segs) - (len(segs) - 1)
        img = inputs / job["image"]
        subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-y", "-loop", "1", "-i", str(img),
                        "-frames:v", str(frames), "-r", str(c["fps"]),
                        "-vf", f"scale={c['width']}:{c['height']},format=yuv420p", str(out)], check=True)
        return {"frames": frames, "segments": segs, "fps": c["fps"], "width": c["width"], "height": c["height"]}


class StubUpscale:
    def __init__(self, cfg: dict):
        self.w, self.h = cfg["target_width"], cfg["target_height"]

    def run(self, job: dict, inputs: Path, out: Path) -> dict:
        src = inputs / job["source"]
        vf = f"scale={self.w}:{self.h}:force_original_aspect_ratio=increase,crop={self.w}:{self.h}"
        if job["media"] == "video":
            args = ["-i", str(src), "-vf", vf + ",format=yuv420p", "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "30"]
        else:
            args = ["-i", str(src), "-vf", vf, "-frames:v", "1"]
        subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-y", *args, str(out)], check=True)
        return {"width": self.w, "height": self.h}


# ---------------------------------------------------------------- GPU engines
def pick_dtype(name: str):
    import torch  # noqa: PLC0415
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    if name == "fp32":
        return torch.float32
    if not torch.cuda.is_available():
        return torch.float32      # a CPU: fp16 there is slow and overflows (a finish may keep its weights in bf16)
    if torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16          # T4 (Turing) has no native bf16


def find_gguf(repo: str, subdir: str, prefer: list[str], max_gb: float | None = None) -> str | None:
    """Download the first GGUF in `prefer` order that the repo has and that fits in `max_gb`
    (the GPU memory it may take). If none of `prefer` fits, the largest GGUF that does.
    None if the repo has none that fits."""
    from huggingface_hub import HfApi, hf_hub_download  # noqa: PLC0415
    try:
        files = {f.path: (f.size or 0) / 2**30 for f in HfApi().list_repo_tree(repo, recursive=True)
                 if getattr(f, "size", None) is not None and f.path.endswith(".gguf")
                 and (not subdir or f.path.startswith(subdir + "/"))}
    except Exception as e:  # noqa: BLE001
        log(f"GGUF repo {repo} not reachable ({e}); falling back")
        return None
    fits = {p: gb for p, gb in files.items() if max_gb is None or gb <= max_gb}
    choice = next((p for q in prefer for p in sorted(fits) if q in p), None)
    if choice is None and fits:
        choice = max(fits, key=fits.get)
    if choice is None:
        log(f"no GGUF in {repo}/{subdir}" + (f" fits {max_gb:.1f} GB" if max_gb is not None else "") + "; sizes: "
            + (", ".join(f"{Path(p).name} {gb:.1f}" for p, gb in sorted(files.items(), key=lambda x: x[1]))
               or "none"))
        return None
    log(f"using {repo}/{choice} ({files[choice]:.1f} GB" + (f", room {max_gb:.1f} GB)" if max_gb else ")"))
    return hf_hub_download(repo, choice)


def gpu_room_gb(headroom: float) -> float | None:
    """GPU memory a model's weights may take on GPU 0, leaving `headroom` GB for activations."""
    import torch  # noqa: PLC0415
    if not torch.cuda.is_available():
        return None
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    log(f"GPU 0: {torch.cuda.get_device_name(0)}, {total:.1f} GB; {torch.cuda.device_count()} GPU(s)")
    return total - headroom


def snapshot(model: str, skip: list[str]) -> str:
    """Download a diffusers repo, leaving out the weights of the `skip` folders (they come from a
    GGUF instead). Their config.json is still needed to build the model around the GGUF."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    ignore = [f"{d}/*{ext}" for d in skip for ext in (".safetensors", ".bin", ".pt", ".pth", ".gguf")]
    return snapshot_download(model, ignore_patterns=ignore)


def check_not_blank(arr, what: str) -> None:
    import numpy as np  # noqa: PLC0415
    a = np.asarray(arr, dtype="float32")
    if not np.isfinite(a).all() or float(a.max()) - float(a.min()) < 0.02:
        raise RuntimeError(f"{what} came out blank or NaN; this GPU may not handle the chosen dtype. "
                           "Try engines.dtype = 'fp32' for this stage, or a smaller quantisation.")


class QwenKeyframes:
    """Qwen-Image-Edit-2511: reference stills in, a new frame out. 1 to 3 references."""

    PIPELINE = "QwenImageEditPlusPipeline"

    def __init__(self, cfg: dict, dtype_name: str):
        import diffusers  # noqa: PLC0415
        import torch  # noqa: PLC0415
        from diffusers import (  # noqa: PLC0415
            GGUFQuantizationConfig,
            PipelineQuantizationConfig,
            QwenImageTransformer2DModel,
        )
        self.cfg, self.torch = cfg, torch
        dtype = pick_dtype(dtype_name)
        g = cfg.get("transformer_gguf") or {}
        gguf = find_gguf(g["repo"], g.get("dir", ""), g.get("prefer", [])) if g else None
        kwargs = {"torch_dtype": dtype}
        quantize = ["text_encoder"]
        if gguf:
            local = snapshot(cfg["model"], skip=["transformer"])
            kwargs["transformer"] = QwenImageTransformer2DModel.from_single_file(
                gguf, quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
                config=local, subfolder="transformer", torch_dtype=dtype)
        else:
            local = snapshot(cfg["model"], skip=[])
            quantize.append("transformer")
        kwargs["quantization_config"] = PipelineQuantizationConfig(
            quant_backend="bitsandbytes_4bit",
            quant_kwargs={"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": dtype},
            components_to_quantize=quantize)
        self.pipe = getattr(diffusers, self.PIPELINE).from_pretrained(local, **kwargs)
        self.pipe.enable_model_cpu_offload()
        self.pipe.set_progress_bar_config(disable=True)

    def run(self, job: dict, inputs: Path, out: Path) -> dict:
        from PIL import Image  # noqa: PLC0415
        c = self.cfg
        if job.get("image"):                                   # a mouth-shape variant edits the keyframe
            images = [Image.open(inputs / job["image"]).convert("RGB")]
        else:
            images = [Image.open(inputs / r).convert("RGB") for r in job.get("refs", [])][: c.get("max_refs", 3)]
        if not images:
            raise RuntimeError("no reference stills for this shot: add them to style_bible/refs (gate 1)")
        with self.torch.inference_mode():
            result = self.pipe(image=images, prompt=job["prompt"], negative_prompt=c.get("negative_prompt", " "),
                               true_cfg_scale=c.get("true_cfg_scale", 4.0), guidance_scale=1.0,
                               num_inference_steps=c.get("steps", 40), width=c["width"], height=c["height"],
                               generator=self.torch.Generator("cpu").manual_seed(seed_for(job["key"])))
        img = result.images[0]
        check_not_blank(img, "keyframe")
        img.save(out)
        return {"width": img.width, "height": img.height, "seed": seed_for(job["key"])}


LIGHTNING_SCHEDULER = {   # from ModelTC/Qwen-Image-Lightning's diffusers example
    "base_image_seq_len": 256, "base_shift": 1.0986122886681098, "invert_sigmas": False,
    "max_image_seq_len": 8192, "max_shift": 1.0986122886681098, "num_train_timesteps": 1000, "shift": 1.0,
    "shift_terminal": None, "stochastic_sampling": False, "time_shift_type": "exponential",
    "use_beta_sigmas": False, "use_dynamic_shifting": True, "use_exponential_sigmas": False,
    "use_karras_sigmas": False}


class QwenStills:
    """Qwen-Image-2512 text-to-image: the candidate reference stills for gate 1.

    Sized for a 15 GB T4: the prompts are encoded first on the CPU (bf16) and the 7B text encoder
    is freed; then only the transformer (the largest GGUF that fits this GPU) and the VAE sit on
    the GPU, with no offloading. An optional few-step LoRA (engines.refs.lora) cuts 50 steps with
    CFG to 4-8 steps without; if it will not load, the base settings are used."""

    def __init__(self, cfg: dict, dtype_name: str, prompts: list[str], negative: str):
        import diffusers  # noqa: PLC0415
        import torch  # noqa: PLC0415
        from diffusers import GGUFQuantizationConfig, QwenImageTransformer2DModel  # noqa: PLC0415
        self.cfg, self.torch = cfg, torch
        dtype = pick_dtype(dtype_name)
        g = cfg.get("transformer_gguf") or {}
        local = snapshot(cfg["model"], skip=["transformer"] if g else [])

        # 1. every prompt of the batch, on the CPU
        tp = diffusers.QwenImagePipeline.from_pretrained(local, transformer=None, vae=None, torch_dtype=torch.bfloat16)
        enc = torch.device("cpu")
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported() and \
                torch.cuda.get_device_properties(0).total_memory / 2**30 >= 30:
            enc = torch.device("cuda")                  # A100 and up: seconds instead of minutes
            tp.to(enc)
        self.embeds = {}
        t0 = time.time()
        for text in dict.fromkeys(prompts + [negative]):
            t1 = time.time()
            with torch.inference_mode():
                e, m = tp.encode_prompt(prompt=text, device=enc)
            self.embeds[text] = (e.cpu(), None if m is None else m.cpu())  # m is None when every token counts
            log(
                f"prompt {len(self.embeds)}/{len(set(prompts + [negative]))} encoded on the {enc.type} "
                f"in {time.time() - t1:.0f} s"
            )
        log(f"encoded {len(self.embeds)} prompts on the {enc.type} in {time.time() - t0:.0f} s")
        del tp
        gc.collect()
        if enc.type == "cuda":
            torch.cuda.empty_cache()

        # 2. the transformer, sized to this GPU, and the VAE: nothing else on the GPU
        room = gpu_room_gb(float(cfg.get("vram_headroom_gb", 2.5)))
        gguf = find_gguf(g["repo"], g.get("dir", ""), g.get("prefer", []), room) if g else None
        kwargs = {"torch_dtype": dtype, "text_encoder": None, "tokenizer": None}
        if gguf:
            kwargs["transformer"] = QwenImageTransformer2DModel.from_single_file(
                gguf, quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
                config=local, subfolder="transformer", torch_dtype=dtype)
        elif g:
            raise RuntimeError(f"no GGUF of {g['repo']} fits this GPU ({room} GB)")
        self.pipe = diffusers.QwenImagePipeline.from_pretrained(local, **kwargs)
        self.steps, self.cfg_scale = cfg.get("steps", 50), cfg.get("true_cfg_scale", 4.0)
        self._lora(cfg.get("lora"))
        if gguf:
            self.pipe.to("cuda")
        else:
            self.pipe.enable_model_cpu_offload()
        if cfg.get("vae_fp32", True):                  # the decoder is the classic fp16 overflow; 0.25 GB in fp32
            self.pipe.vae.to(dtype=torch.float32)
        try:
            self.pipe.vae.enable_tiling()
        except Exception:  # noqa: BLE001
            pass
        log(f"stills engine: transformer {dtype}, VAE {self.pipe.vae.dtype}, {self.steps} steps, "
            f"cfg {self.cfg_scale}; GPU memory in use {torch.cuda.memory_allocated() / 2**30:.1f} GB")
        self.first = True
        self.pipe.set_progress_bar_config(disable=True)
        self.negative = negative

    def _lora(self, lora: dict | None) -> None:
        if not lora or not lora.get("repo"):
            return
        from diffusers import FlowMatchEulerDiscreteScheduler  # noqa: PLC0415
        from huggingface_hub import list_repo_files  # noqa: PLC0415
        name = None
        try:
            files = [f for f in list_repo_files(lora["repo"]) if f.endswith(".safetensors")]
            log(f"LoRA files in {lora['repo']}: {files}")
            name = next((f for q in lora.get("prefer", []) for f in files if q in f), files[0] if files else None)
            self.pipe.load_lora_weights(lora["repo"], weight_name=name)
            self.pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(LIGHTNING_SCHEDULER)
            self.steps, self.cfg_scale = lora.get("steps", 8), lora.get("true_cfg_scale", 1.0)
            log(f"few-step LoRA {lora['repo']}/{name}: {self.steps} steps, cfg {self.cfg_scale}")
        except Exception as e:  # noqa: BLE001 - slower but still works without it
            try:
                self.pipe.unload_lora_weights()
            except Exception:  # noqa: BLE001
                pass
            log(f"LoRA {lora['repo']}/{name} not used; {self.steps} steps, cfg "
                f"{self.cfg_scale}. Error: {e!r}"[:900])
            log(traceback.format_exc()[-1200:])

    def run(self, job: dict, inputs: Path, out: Path) -> dict:
        torch = self.torch
        w, h = job.get("width", 1664), job.get("height", 928)
        dev, dt = "cuda", self.pipe.transformer.dtype
        e, m = self.embeds[job["prompt"]]
        args = dict(prompt_embeds=e.to(dev, dt), prompt_embeds_mask=None if m is None else m.to(dev),
                    num_inference_steps=self.steps, true_cfg_scale=self.cfg_scale, width=w, height=h,
                    generator=torch.Generator("cpu").manual_seed(seed_for(job["key"])))
        if self.cfg_scale > 1:
            ne, nm = self.embeds[self.negative]
            args.update(negative_prompt_embeds=ne.to(dev, dt),
                        negative_prompt_embeds_mask=None if nm is None else nm.to(dev))
        watch, t_step = self.first, [time.time()]
        self.first = False

        def nan_guard(pipe, step, t, kw):              # stop at the first NaN step, not after all of them
            lat = kw.get("latents")
            if lat is not None and not torch.isfinite(lat).all():
                raise RuntimeError(f"reference still came out blank or NaN at step {step + 1} (in the "
                                   f"transformer, before the decoder); latents {lat.dtype}")
            if watch and lat is not None:
                log(f"  step {step + 1}/{self.steps}: {time.time() - t_step[0]:.1f} s, "
                    f"latents max |x| {float(lat.abs().max()):.2f}")
                t_step[0] = time.time()
            return kw

        args.update(callback_on_step_end=nan_guard, callback_on_step_end_tensor_inputs=["latents"])
        t0 = time.time()
        try:
            with torch.inference_mode():
                img = self.pipe(**args).images[0]
        finally:
            torch.cuda.empty_cache()
        check_not_blank(img, "reference still (latents were fine, so in the decoder)")
        img.save(out)
        return {"width": img.width, "height": img.height, "seed": seed_for(job["key"]),
                "steps": self.steps, "seconds": round(time.time() - t0, 1)}


def encode_prompts(local: str, texts: list[str], device: str = "cpu") -> dict:
    """Wan's UMT5 prompt embeddings in bf16 (in fp16 the encoder overflows), returned on the CPU; then
    the encoder is freed, so it never sits in memory beside the video model. On the CPU unless `device`
    is a bf16 GPU with room for it (big_gpu): seconds there instead of minutes. The same as diffusers'
    Wan _get_t5_prompt_embeds."""
    import torch  # noqa: PLC0415
    from diffusers.pipelines.wan.pipeline_wan import prompt_clean  # noqa: PLC0415
    from transformers import AutoTokenizer, UMT5EncoderModel  # noqa: PLC0415
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(local, subfolder="tokenizer")
    enc = UMT5EncoderModel.from_pretrained(local, subfolder="text_encoder", torch_dtype=torch.bfloat16).to(device)
    out = {}
    for text in dict.fromkeys(texts):
        t = tok([prompt_clean(text)], padding="max_length", max_length=512, truncation=True,
                add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
        with torch.inference_mode():
            h = enc(t.input_ids.to(device), t.attention_mask.to(device)).last_hidden_state.cpu()
        n = int(t.attention_mask.gt(0).sum())
        e = torch.zeros_like(h)
        e[:, :n] = h[:, :n]
        out[text] = e
    del enc
    gc.collect()
    if device != "cpu":
        torch.cuda.empty_cache()
    log(f"{len(out)} prompt(s) encoded on the {device} in {time.time() - t0:.0f} s")
    return out


def big_gpu(cfg: dict) -> bool:
    """A bf16 GPU with at least whole_on_gpu_gb (default 30) of memory, A100 and up: the whole pipeline,
    and the text encoder before it, fit on it with no offloading."""
    import torch  # noqa: PLC0415
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        return False
    return torch.cuda.get_device_properties(0).total_memory / 2**30 >= float(cfg.get("whole_on_gpu_gb", 30))


class WanVideo:
    """Wan 2.2 image-to-video. Prompts are encoded first on the CPU, then the encoder is freed,
    so the text encoder and both 14B experts never sit in RAM together."""

    def __init__(self, cfg: dict, dtype_name: str, prompts: list[str], negative: str):
        import torch  # noqa: PLC0415
        from diffusers import (  # noqa: PLC0415
            AutoencoderKLWan,
            GGUFQuantizationConfig,
            WanImageToVideoPipeline,
            WanTransformer3DModel,
        )
        self.cfg, self.torch = cfg, torch
        dtype = pick_dtype(dtype_name)
        g = cfg.get("transformer_gguf")
        skip = ["transformer", "transformer_2"] if g else []
        local = snapshot(cfg["model"], skip=skip)

        # 1. text encoding on the CPU in bf16 (T5-class encoders overflow in fp16)
        self.embeds = encode_prompts(local, prompts + [negative])

        # 2. the video pipeline without a text encoder
        kwargs = {"torch_dtype": dtype, "text_encoder": None, "tokenizer": None,
                  "vae": AutoencoderKLWan.from_pretrained(local, subfolder="vae", torch_dtype=torch.float32)}
        if g:
            q = GGUFQuantizationConfig(compute_dtype=dtype)
            hi = find_gguf(g["repo"], g["high_noise_dir"], g["prefer"])
            lo = find_gguf(g["repo"], g["low_noise_dir"], g["prefer"])
            if not hi or not lo:
                raise RuntimeError(f"GGUF weights not found in {g['repo']}")
            kwargs["transformer"] = WanTransformer3DModel.from_single_file(
                hi, quantization_config=q, config=local, subfolder="transformer", torch_dtype=dtype)
            kwargs["transformer_2"] = WanTransformer3DModel.from_single_file(
                lo, quantization_config=q, config=local, subfolder="transformer_2", torch_dtype=dtype)
        if cfg.get("expand_timesteps"):
            kwargs["expand_timesteps"] = True
        self.pipe = WanImageToVideoPipeline.from_pretrained(local, **kwargs)
        self.pipe.enable_model_cpu_offload()
        try:
            self.pipe.vae.enable_tiling()
        except Exception:  # noqa: BLE001 - tiling is an optimisation only
            pass
        self.pipe.set_progress_bar_config(disable=True)
        self.negative = negative

    def run(self, job: dict, inputs: Path, out: Path) -> dict:
        import numpy as np  # noqa: PLC0415
        from PIL import Image  # noqa: PLC0415
        torch, c = self.torch, self.cfg
        segs = wan_segments(job["seconds"], c["fps"], c["max_frames"])
        img = Image.open(inputs / job["image"]).convert("RGB")
        sw, sh, left, top = cover_crop_box(img.width, img.height, c["width"], c["height"])
        img = img.resize((sw, sh), Image.LANCZOS).crop((left, top, left + c["width"], top + c["height"]))
        clips = []
        for n, frames in enumerate(segs):
            args = dict(image=img, prompt_embeds=self.embeds[job["prompt"]],
                        negative_prompt_embeds=self.embeds[self.negative],
                        height=c["height"], width=c["width"], num_frames=frames,
                        num_inference_steps=c.get("steps", 40), guidance_scale=c.get("guidance_scale", 5.0),
                        generator=torch.Generator("cpu").manual_seed(seed_for(job["key"]) + n),
                        output_type="np")
            if "guidance_scale_2" in c:
                args["guidance_scale_2"] = c["guidance_scale_2"]
            with torch.inference_mode():
                video = self.pipe(**args).frames[0]        # (frames, h, w, 3) floats 0..1
            check_not_blank(video, "video")
            video = (np.clip(video, 0, 1) * 255).round().astype("uint8")
            clips.append(video if n == 0 else video[1:])  # the next clip starts on the last frame
            img = Image.fromarray(video[-1])
        full = np.concatenate(clips, axis=0)
        write_video(full, out, c["fps"], crf=10)
        return {"frames": int(full.shape[0]), "segments": segs, "fps": c["fps"], "width": c["width"],
                "height": c["height"], "seed": seed_for(job["key"])}


def make_scheduler(base: dict, cfg: dict):
    """The sampler a Wan engine asks for: UniPC (Wan's own) with its flow_shift (Wan: 3.0 at 480p, 5.0 at
    720p) and any scheduler_args, or Euler ("scheduler": "euler"). A step-distilled model is sampled as it
    was trained: UniPC at 4 steps and flow_shift 5 visits the distillation's own steps (1000, 750, 500,
    250), and solver_order 1 without the corrector makes each step a plain Euler step. None: keep the model's."""
    from diffusers import FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler  # noqa: PLC0415
    args = dict(cfg.get("scheduler_args") or {})
    if cfg.get("scheduler") == "euler":
        return FlowMatchEulerDiscreteScheduler.from_config(base, shift=float(cfg.get("flow_shift", 5.0)), **args)
    if cfg.get("flow_shift") or args:
        if cfg.get("flow_shift"):
            args["flow_shift"] = float(cfg["flow_shift"])
        return UniPCMultistepScheduler.from_config(base, **args)
    return None


def vace_gguf(g: dict, local: str, dtype, room: float | None):
    """A Wan VACE transformer from a GGUF: the first repo of `repo` and `fallback_repos` that has one
    that fits in `room` GB (None: any), built around the diffusers repo's transformer config."""
    from diffusers import GGUFQuantizationConfig, WanVACETransformer3DModel  # noqa: PLC0415
    repos = [g["repo"], *g.get("fallback_repos", [])]
    path = next((f for r in repos if (f := find_gguf(r, g.get("subdir", ""), g.get("prefer", []), room))), None)
    if not path:
        raise RuntimeError(f"no GGUF in {', '.join(repos)}" + (f" fits {room:.1f} GB" if room else ""))
    return WanVACETransformer3DModel.from_single_file(
        path, quantization_config=GGUFQuantizationConfig(compute_dtype=dtype), config=local,
        subfolder="transformer", torch_dtype=dtype)


# ---------------------------------------------------------------- resumable jobs (a CPU, session after session)
# On a CPU one finish takes far longer than a VM lives, so it runs in sessions: after each denoising step the job
# saves a checkpoint in <out>/resume (seeded from <inputs>/resume, the last session's), and before a step (or the
# decoding after the last) that would not end before this session's deadline it stops, Paused. The runner carries
# <out>/resume to the next session's inputs.
RESUME_DIR: Path | None = None   # set by run(): <out>/resume
DEADLINE: float | None = None    # set by run(): when this session's worker must have stopped
PACK = "MOCHI-PACK"              # in a log line: the Colab job packs <out> now, a checkpoint was just saved


class Paused(Exception):  # noqa: N818 - not an error: the job carries on in the next session
    """A resumable job stopped before this session's deadline; its checkpoint carries it on in the next one."""

    def __init__(self, info: dict):
        super().__init__(f"paused after step {info.get('steps_done')}/{info.get('steps')} of clip "
                         f"{int(info.get('segment', 0)) + 1}/{info.get('segments', 1)}")
        self.info = info


def ram_gb() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        return 0.0


def _write_aside(path: Path, write) -> None:
    """Write `path` whole or not at all: to path.part, then swapped in."""
    part = path.with_name(path.name + ".part")
    write(part)
    os.replace(part, path)


_SKIP = object()


def sampler_state(s) -> dict:
    """What a sampler carries from one step to the next (UniPC: its last model outputs, the last sample, the step
    index), on the CPU. Its settings (the config) stay out: each session sets the sampler up the same way."""
    import torch  # noqa: PLC0415

    def keep(v):
        if v is None or isinstance(v, (bool, int, float, str)):
            return v
        if isinstance(v, torch.Tensor):
            return v.detach().to("cpu").clone()
        if isinstance(v, (list, tuple)):
            items = [keep(x) for x in v]
            if any(x is _SKIP for x in items):
                return _SKIP
            return tuple(items) if isinstance(v, tuple) else items
        return _SKIP

    out = {}
    for k, v in vars(s).items():
        if k in ("_internal_dict", "config"):
            continue
        c = keep(v)
        if c is not _SKIP:
            out[k] = c
    return out


def restore_sampler(s, state: dict, device) -> None:
    """Put a checkpoint's sampler state back, after the call has set its timesteps (which resets it). A tensor goes
    where the fresh one of the same name is, else to `device`."""
    import torch  # noqa: PLC0415

    def put(v, like=None):
        if isinstance(v, torch.Tensor):
            return v.to(like.device if isinstance(like, torch.Tensor) else device)
        if isinstance(v, list):
            return [put(x) for x in v]
        if isinstance(v, tuple):
            return tuple(put(x) for x in v)
        return v

    for k, v in state.items():
        s.__dict__[k] = put(v, s.__dict__.get(k))


def make_resumable(pipe) -> None:
    """Turns `pipe` (a diffusers Wan pipeline) into one whose next call skips its first `_mochi_skip` denoising steps,
    whose result comes from a checkpoint, and notes when each step it runs starts (`_mochi_t0`). The Wan pipelines'
    loop reads `self.interrupt` once at the top of each step and skips the step when it is true."""
    base = type(pipe)
    if getattr(base, "_mochi_resumable", False):
        return

    class Resumable(base):  # type: ignore[valid-type, misc]
        _mochi_resumable = True

        @property
        def interrupt(self):
            d = self.__dict__
            if d.get("_mochi_skip", 0) > 0:
                d["_mochi_skip"] -= 1
                return True
            d["_mochi_t0"] = time.time()
            return self._interrupt

    Resumable.__name__ = Resumable.__qualname__ = f"Resumable{base.__name__}"
    pipe.__class__ = Resumable


class Checkpoint:
    """A resumable job's progress in RESUME_DIR/<job>: the clips (segments) it has finished, as frames, and for the
    one under way its denoising steps done, the latents after the last of them and the sampler's state (one file,
    so they always agree), and the guide's VACE latents (a VAE pass a CPU takes minutes over). Every file is written
    aside and swapped in whole: a session cut off mid-write keeps the last whole checkpoint. A checkpoint made with
    other settings (model, steps, size, seed) is dropped: its steps would not fit this run's."""

    def __init__(self, root: Path, key: str, fingerprint: str):
        self.key, self.fingerprint = key, fingerprint
        self.dir = root / re.sub(r"[^\w.-]", "_", key)
        self.dir.mkdir(parents=True, exist_ok=True)
        st = self.state()
        if st and st.get("fingerprint") != fingerprint:
            log(f"{key}: its checkpoint was made with other settings; it starts afresh", event="resume.dropped",
                level="warn")
            self.clear()
            st = {}
        if not st:
            self._put_state({"fingerprint": fingerprint, "segment": 0, "steps_done": 0, "step_seconds": []})

    def state(self) -> dict:
        try:
            return json.loads((self.dir / "state.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _put_state(self, st: dict) -> None:
        _write_aside(self.dir / "state.json", lambda p: p.write_text(json.dumps(st), encoding="utf-8"))

    def _update(self, **kw) -> None:
        st = self.state()
        st.update(kw)
        self._put_state(st)

    def clear(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _save(self, obj, name: str) -> None:
        import torch  # noqa: PLC0415
        _write_aside(self.dir / name, lambda p: torch.save(obj, p))

    def _load(self, name: str):
        import torch  # noqa: PLC0415
        f = self.dir / name
        return torch.load(f, map_location="cpu", weights_only=True) if f.exists() else None

    def segment(self, n: int):
        """Clip n's frames (uint8), if an earlier session finished it."""
        import numpy as np  # noqa: PLC0415
        f = self.dir / f"seg{n}.npy"
        return np.load(f) if f.exists() else None

    def save_segment(self, n: int, frames) -> None:
        import numpy as np  # noqa: PLC0415

        def write(p):
            with open(p, "wb") as fh:
                np.save(fh, frames)
        _write_aside(self.dir / f"seg{n}.npy", write)
        for name in (f"seg{n}-steps.pt", f"seg{n}-cond.pt"):
            (self.dir / name).unlink(missing_ok=True)
        self._update(segment=n + 1, steps_done=0)

    def steps(self, n: int) -> tuple[int, object, dict | None]:
        """(steps done, the latents after them, the sampler's state) of clip n; (0, None, None) to start it."""
        c = self._load(f"seg{n}-steps.pt")
        if not c:
            return 0, None, None
        return int(c["steps_done"]), c["latents"], c["sampler"]

    def save_steps(self, n: int, k: int, latents, sampler: dict, seconds: list[float]) -> None:
        self._save({"steps_done": k, "latents": latents.detach().to("cpu").clone(), "sampler": sampler},
                   f"seg{n}-steps.pt")
        self._update(segment=n, steps_done=k, step_seconds=[round(s, 1) for s in seconds[-20:]])

    def note(self, **kw) -> None:
        """Facts for whoever reads the checkpoint (the runner's progress report): the clip's steps and segments."""
        self._update(**kw)

    def cond(self, n: int):
        return self._load(f"seg{n}-cond.pt")

    def save_cond(self, n: int, latents) -> None:
        self._save(latents.detach().to("cpu").clone(), f"seg{n}-cond.pt")


def run_resumable(pipe, kwargs: dict, ck: Checkpoint, n: int, segments: int, steps: int):
    """One clip of a resumable job: its denoising steps from the checkpoint on, a checkpoint after each, and Paused
    when the next step, or the decoding after the last, would not end before this session's DEADLINE. The steps the
    checkpoint holds are skipped: their latents go in as the call's starting latents, and the sampler's state is put
    back once the call has set its timesteps. The guide's VACE latents come from the checkpoint too once made."""
    done, latents, sampler = ck.steps(n)
    times = [float(x) for x in ck.state().get("step_seconds") or []]   # earlier sessions' steps: the first estimate
    ran: list[float] = []
    ck.note(steps=steps, segments=segments)

    def info(k: int) -> dict:
        own = ran or times
        return {"segment": n, "segments": segments, "steps_done": k, "steps": steps,
                "step_seconds": round(sum(own) / len(own), 1) if own else None}

    def guard(k: int) -> None:
        """Stop here if the next step (or the decoding, after the last) would not end in this session."""
        if DEADLINE is None or not times:
            return
        est = max(times[-3:])
        need = (est if k >= steps else est * 1.25) + 120      # the decoding is about a step's time on a CPU
        if time.time() + need > DEADLINE:
            raise Paused(info(k))

    def on_step(p, i, t, kw):
        k = i + 1
        took = time.time() - p.__dict__.get("_mochi_t0", time.time())
        times.append(took)
        ran.append(took)
        ck.save_steps(n, k, kw["latents"], sampler_state(p.scheduler), times)
        log(f"{ck.key}: step {k}/{steps} of clip {n + 1}/{segments} in {took:.0f} s, checkpoint saved {PACK}",
            event="step.done", step=k, steps=steps, seconds=round(took))
        guard(k)
        return {}

    guard(done)
    sched = pipe.scheduler
    if done:
        log(f"{ck.key}: clip {n + 1}/{segments} resumes after step {done}/{steps}", event="resume.steps", step=done)
        pipe.__dict__["_mochi_skip"] = done
        kwargs = {**kwargs, "latents": latents}
        set_timesteps = sched.set_timesteps

        def resumed_timesteps(*a, **k):
            set_timesteps(*a, **k)
            restore_sampler(sched, sampler or {}, pipe._execution_device)
        sched.set_timesteps = resumed_timesteps
    cond = ck.cond(n)
    prepare = pipe.prepare_video_latents

    def cached_prepare(*a, **k):
        if cond is not None:
            return cond.to(pipe._execution_device)
        t0 = time.time()
        out = prepare(*a, **k)
        ck.save_cond(n, out)
        log(f"{ck.key}: the guide's VACE latents made in {time.time() - t0:.0f} s and kept {PACK}",
            event="resume.cond", seconds=round(time.time() - t0))
        return out
    pipe.prepare_video_latents = cached_prepare
    try:
        return pipe(**kwargs, callback_on_step_end=on_step, callback_on_step_end_tensor_inputs=["latents"])
    finally:
        pipe.__dict__.pop("_mochi_skip", None)
        pipe.__dict__.pop("prepare_video_latents", None)
        sched.__dict__.pop("set_timesteps", None)


def cached_embeds(model: str, texts: list[str]) -> dict | None:
    """Prompt embeddings an earlier session of a resumable run saved (RESUME_DIR/embeds), if it has all of them:
    then the text encoder is neither downloaded nor loaded again."""
    import torch  # noqa: PLC0415
    if RESUME_DIR is None:
        return None
    out = {}
    for text in dict.fromkeys(texts):
        f = RESUME_DIR / "embeds" / (hashlib.sha1(f"{model}\n{text}".encode()).hexdigest()[:20] + ".pt")
        if not f.exists():
            return None
        out[text] = torch.load(f, map_location="cpu", weights_only=True)
    return out


def save_embeds(model: str, embeds: dict) -> None:
    import torch  # noqa: PLC0415
    if RESUME_DIR is None:
        return
    d = RESUME_DIR / "embeds"
    d.mkdir(parents=True, exist_ok=True)
    for text, e in embeds.items():
        _write_aside(d / (hashlib.sha1(f"{model}\n{text}".encode()).hexdigest()[:20] + ".pt"),
                     lambda p, e=e: torch.save(e, p))


PRE_ROLL = 8         # frames of the first picture held before a finish begins, and cut off: two latent frames (after
#                      one Sayo's face was still settling for five frames of 1-11; twelve would not fit three seconds)
KEY_CLIP = 17        # frames painted for a key frame made from stills: five latent frames to their three
FINISH_OVERLAP = 5   # frames a chained finish clip takes from the one before: a latent frame of 1, then one of 4


class WanFinish:
    """The AI finish: repaints a shot's 3D render in the look of its reference stills, guided by the
    render's depth or lines (Wan VACE, video-to-video). The guide keeps the camera, staging and timing (not the
    lips: neither guide carries the mouth's shapes); the reference stills give faces, costumes and painting.
    With the people pass, the guide holds the set at set_conditioning_scale and the people at
    conditioning_scale, and the stills have ref_conditioning_scale (vace_scale).

    A model too big for the GPU (the 14B on a 16 GB T4) comes as a GGUF (transformer_gguf), the first of
    `repo` and `fallback_repos` that has one. Where it goes:
      - a bf16 GPU of 30 GB and more (A100 and up; big_gpu): the whole pipeline on the GPU, no offloading,
        and the prompts encoded there first: the stills engine's way, proven on Colab's A100s;
      - offload "group" (the 14B on a T4 or an L4): the model waits in the machine's memory and goes to
        the GPU a block at a time: at 720p the activations alone fill most of a T4;
      - no GPU at all (a Colab CPU VM): everything on the CPU in fp32 maths, the weights kept in bf16 when the
        machine has under 20 GB of memory (cpu_storage: "bf16" or "fp32" sets it), every core working. A CPU
        takes many hours over one clip, so the job is resumable (run_resumable): a checkpoint after each step,
        and it pauses before this session's time is up; the prompts' embeddings are kept for the next session;
      - else: each model to the GPU while it works (model CPU offload).

    Not yet run on a GPU: the first Kaggle or Colab run is its test (AGENTS.md: one shot first)."""

    def __init__(self, cfg: dict, dtype_name: str, prompts: list[str], negative: str):
        import torch  # noqa: PLC0415
        from diffusers import AutoencoderKLWan, WanVACEPipeline  # noqa: PLC0415
        self.cfg, self.torch = cfg, torch
        dtype = pick_dtype(dtype_name)
        g = cfg.get("transformer_gguf")
        cpu = not torch.cuda.is_available()
        self.resumable = bool(cpu or cfg.get("resumable"))
        whole = big_gpu(cfg)
        group = not whole and cfg.get("offload") == "group" and torch.cuda.is_available()
        if cpu:
            torch.set_num_threads(max(1, os.cpu_count() or 1))
        texts = prompts + [negative]
        self.embeds = cached_embeds(cfg["model"], texts) if self.resumable else None
        local = snapshot(cfg["model"], skip=(["transformer"] if g else []) + (["text_encoder"] if self.embeds else []))
        if self.embeds is None:
            self.embeds = encode_prompts(local, texts, "cuda" if whole else "cpu")
            if self.resumable:
                save_embeds(cfg["model"], self.embeds)
                log(f"the prompt embeddings kept for the next session {PACK}", event="resume.embeds")
        else:
            log(f"{len(self.embeds)} prompt embedding(s) from the last session")
        kwargs = {"vae": AutoencoderKLWan.from_pretrained(local, subfolder="vae", torch_dtype=torch.float32),
                  "text_encoder": None, "tokenizer": None, "torch_dtype": dtype}
        if g:
            room = g.get("max_gb") if group or whole else gpu_room_gb(float(cfg.get("vram_headroom_gb", 6.0)))
            kwargs["transformer"] = vace_gguf(g, local, dtype, room)
        self.pipe = WanVACEPipeline.from_pretrained(local, **kwargs)
        sched = make_scheduler(self.pipe.scheduler.config, cfg)
        if sched is not None:
            self.pipe.scheduler = sched
        if whole:
            self.pipe.to("cuda")
            placed = "whole on the GPU"
        elif group:
            gpu = torch.device("cuda")
            self.pipe.transformer.enable_group_offload(onload_device=gpu, offload_device=torch.device("cpu"),
                                                       offload_type="block_level",
                                                       num_blocks_per_group=int(cfg.get("blocks_per_group", 1)))
            self.pipe.vae.to(gpu)
            placed = f"offloaded by groups of {cfg.get('blocks_per_group', 1)} block(s)"
        elif cpu:
            ram = ram_gb()
            storage = cfg.get("cpu_storage") or ("bf16" if ram < 20 else "fp32")
            if storage == "bf16" and not g and dtype == torch.float32:   # each layer cast up only while it works
                self.pipe.transformer.enable_layerwise_casting(storage_dtype=torch.bfloat16,
                                                               compute_dtype=torch.float32)
            placed = (f"on the CPU ({torch.get_num_threads()} threads, {ram:.0f} GB), weights "
                      f"{'GGUF' if g else storage}, maths {str(dtype).replace('torch.', '')}")
        else:
            self.pipe.enable_model_cpu_offload()
            placed = "offloaded model by model"
        try:
            self.pipe.vae.enable_tiling()
        except Exception:  # noqa: BLE001 - tiling is an optimisation only
            pass
        self.pipe.set_progress_bar_config(disable=True)
        if self.resumable:
            make_resumable(self.pipe)
        self.negative = negative
        used = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        log(f"finish engine: {cfg['model']} {dtype}, {placed}, {cfg.get('steps', 30)} steps, "
            f"{cfg['width']}x{cfg['height']}; GPU memory in use {used:.1f} GB")

    def keys(self, job: dict, inputs: Path, out: Path) -> dict:
        """The shot's first frame painted job["keys"] times, each from a seed of its own: a clip of stills, one a
        second. The guide is grey: it does not say which figure is the grandmother, so who she becomes is a throw of
        the dice, and a frame costs a thirtieth of the shot. The right one is chosen, and the shot starts from it."""
        import numpy as np  # noqa: PLC0415
        torch, c = self.torch, self.cfg
        w, h, fps = c["width"], c["height"], c["fps"]
        stills = [letterbox(inputs / r, w, h) for r in job.get("refs", [])[: int(c.get("max_refs", 2))]]
        setting = c.get("set_conditioning_scale")
        dev, made, ways = self.pipe._execution_device, [], []
        pad_masks(self.pipe)
        for k in range(int(job["keys"])):
            t0 = time.time()
            # Three stills beside one frame are three quarters of what the model sees: it pasted the sheets' figures
            # over the 3D (1-12: a whole girl in the bowl). So by turns from the words alone, one frame, and from
            # the stills with a short clip to outweigh them, of which the first frame is kept.
            refs = stills if k % 2 and c.get("key_stills", 1) else []       # key_stills=0: words alone (short of time)
            n = KEY_CLIP if refs else 1
            guide = guide_frames(inputs / job["control"], n, w, h, fps)
            colours = guide_frames(inputs / job["colours"], n, w, h, fps) if job.get("colours") else None
            people = None
            if setting is not None and job.get("people"):
                people = people_masks(inputs / job["people"], n, w, h, fps)
            kwargs = {"video": guide, "mask": None, "reference_images": refs or None,
                      "prompt_embeds": self.embeds[clip_prompt(job, 0)].to(dev),
                      "negative_prompt_embeds": self.embeds[self.negative].to(dev),
                      "height": h, "width": w, "num_frames": n, "num_inference_steps": int(c.get("steps", 30)),
                      "guidance_scale": c.get("guidance_scale", 5.0),
                      "conditioning_scale": vace_scale(self.pipe, n, len(refs), w, h, c.get("conditioning_scale", 1.0),
                                                       job.get("ref_scales") or c.get("ref_conditioning_scale"),
                                                       setting, people),
                      "generator": torch.Generator("cpu").manual_seed(seed_for(job["key"]) + k), "output_type": "np"}
            with torch.inference_mode(), colours_first(self.pipe, colours, c.get("colour_start")):
                video = self.pipe(**kwargs).frames[0]
            check_not_blank(video, "key frame")
            made.append((np.clip(video[:1], 0, 1) * 255).round().astype("uint8"))
            ways.append("stills" if refs else "words")
            log(f"{job['key']}: key frame {k + 1}/{job['keys']} from {ways[-1]} in {time.time() - t0:.0f} s")
        write_video(np.concatenate(made, axis=0), out, 1, crf=4)
        return {"frames": len(made), "fps": 1, "width": w, "height": h, "seed": seed_for(job["key"]),
                "refs": len(stills), "ways": ways, **({"colour_start": c.get("colour_start")} if colours else {})}

    def run(self, job: dict, inputs: Path, out: Path) -> dict:
        import numpy as np  # noqa: PLC0415
        if job.get("keys"):
            return self.keys(job, inputs, out)
        torch, c = self.torch, self.cfg
        w, h, fps = c["width"], c["height"], c["fps"]
        ov = FINISH_OVERLAP
        segs = wan_segments(job["seconds"], fps, c["max_frames"], overlap=ov)
        want = total = sum(segs) - (len(segs) - 1) * ov
        # The first latent is one frame by itself beside the stills, and it was painted from them: a red hat for one
        # frame, a flash at every cut (2 Jan). So the camera rolls before the action: the first frame held, then cut.
        lead = 0 if job.get("first") else PRE_ROLL
        longer = wan_segments(job["seconds"] + lead / fps, fps, c["max_frames"], overlap=ov)
        if lead and len(longer) == len(segs):               # the words are written for so many clips
            segs, total = longer, sum(longer) - (len(longer) - 1) * ov
        elif lead:
            lead = 0
            log(f"{job['key']}: no room to roll before the action; its first frame may flash")

        def rolled(frames: list) -> list:
            return [frames[0]] * lead + frames[: total - lead]
        guide = rolled(guide_frames(inputs / job["control"], total, w, h, fps))
        refs = [letterbox(inputs / r, w, h) for r in job.get("refs", [])[: int(c.get("max_refs", 2))]]
        steps = int(c.get("steps", 30))
        held = {"guide": c.get("conditioning_scale", 1.0),         # a job's own strength per still comes first
                "sheets": job.get("ref_scales") or c.get("ref_conditioning_scale"),
                "setting": c.get("set_conditioning_scale")}
        people = None
        if held["setting"] is not None and job.get("people"):     # the set held apart from the people: their masks
            people = rolled(list(people_masks(inputs / job["people"], total, w, h, fps)))
        elif held["setting"] is not None:
            log(f"{job['key']}: no people pass with this render, so the 3D holds the set as it holds the people "
                f"({held['guide']}); render it again with its guides for set_conditioning_scale to tell them apart")
        ck = None
        if self.resumable and RESUME_DIR is not None:
            fingerprint = hashlib.sha1(json.dumps([c["model"], steps, w, h, fps, segs, c.get("guidance_scale", 5.0),
                                                   c.get("flow_shift"), c.get("scheduler"), seed_for(job["key"]),
                                                   held, bool(people), job.get("first")],
                                                  sort_keys=True).encode()).hexdigest()[:16]
            ck = Checkpoint(RESUME_DIR, job["key"], fingerprint)
        colours = None
        if job.get("colours") and c.get("colour_start") is not None:
            if ck is None:
                colours = rolled(guide_frames(inputs / job["colours"], total, w, h, fps))
            else:
                log(f"{job['key']}: a resumable finish starts from noise alone, not from the 3D's colours")
        clips, start, prev, heads = [], 0, None, []
        keep, paint = _plain(w, h, 0), _plain(w, h, 255)           # VACE's mask: black is kept, white painted
        for n, frames in enumerate(segs):
            video = ck.segment(n) if ck is not None else None     # a clip an earlier session finished
            if video is None:
                frames_in, mask = guide[start:start + frames], None
                if prev is not None:     # a chained clip goes on from the last one's last frames, kept as they are:
                    frames_in = [_image(f) for f in prev[-ov:]] + frames_in[ov:]   # given only as a still to look
                    mask = [keep] * ov + [paint] * (frames - ov)     # at, it painted the shot afresh (a jump)
                elif job.get("first"):   # the chosen key frame: the shot goes on from it, as a clip from the last
                    frames_in = [cover(inputs / job["first"], w, h), *frames_in[1:]]
                    mask = [keep] + [paint] * (frames - 1)
                dev = self.pipe._execution_device          # the pipeline moves given embeddings in dtype only
                said = clip_prompt(job, n)
                kwargs = {"video": frames_in, "mask": mask, "reference_images": refs or None,
                          "prompt_embeds": self.embeds[said].to(dev),
                          "negative_prompt_embeds": self.embeds[self.negative].to(dev),
                          "height": h, "width": w, "num_frames": frames, "num_inference_steps": steps,
                          "guidance_scale": c.get("guidance_scale", 5.0),
                          "conditioning_scale": vace_scale(self.pipe, frames, len(refs), w, h, held["guide"],
                                                           held["sheets"], held["setting"],
                                                           people[start:start + frames] if people else None),
                          "generator": torch.Generator("cpu").manual_seed(seed_for(job["key"]) + n),
                          "output_type": "np"}
                under = None
                if colours is not None:          # the frames kept as they are, then the 3D's
                    kept = 0 if mask is None else sum(m is keep for m in mask)
                    under = frames_in[:kept] + colours[start + kept:start + frames]
                with torch.inference_mode(), colours_first(self.pipe, under, c.get("colour_start")):
                    res = run_resumable(self.pipe, kwargs, ck, n, len(segs), steps) if ck else self.pipe(**kwargs)
                video = res.frames[0]
                check_not_blank(video, "finish")
                video = (np.clip(video, 0, 1) * 255).round().astype("uint8")
                if prev is not None:     # the frames it was given back as painted, against what it was given:
                    video = match_colour(video, video[:ov], prev[-ov:])   # a chained clip drifts a little warmer
                if ck is not None:
                    ck.save_segment(n, video)
            if prev is not None:         # the frames it kept, as it painted them, and where they are in the shot
                heads.append((start, video[:ov]))
            clips.append(video if n == 0 else video[ov:])
            prev = video
            start += frames - ov
        full = np.concatenate(clips, axis=0)
        for at, painted in heads:        # kept frames come back near what they were given, not equal: a cut on one
            full[at:at + ov] = crossfade(full[at:at + ov], painted)   # frame still showed (20x a frame's change)
        full = full[lead:lead + want]
        write_video(full, out, fps, crf=c.get("crf", 10))
        info = {"frames": int(full.shape[0]), "pre_roll": lead, "segments": segs, "fps": fps, "width": w, "height": h,
                "seed": seed_for(job["key"]), "refs": len(refs)}
        if refs and held["sheets"] is not None:
            info["ref_conditioning_scale"] = still_scales(held["sheets"], len(refs), float(held["guide"])) \
                if isinstance(held["sheets"], (list, tuple)) else float(held["sheets"])
        if colours is not None:
            info["colour_start"] = float(c["colour_start"])
        if people:
            info["set_conditioning_scale"] = float(held["setting"])
            info["people_share"] = round(float(np.mean([m.mean() for m in people])), 3)
        if ck is not None:
            secs = [float(x) for x in ck.state().get("step_seconds") or []]
            info["step_seconds"] = round(sum(secs) / len(secs), 1) if secs else None
            shutil.rmtree(ck.dir, ignore_errors=True)       # the clip is made: its checkpoint has done its work
        return info


def pad_masks(pipe) -> None:
    """Make the pipeline's mask as long as its latents when a clip has fewer latent frames than stills: diffusers takes
    the stills' blank mask out of the clip's own, so one frame painted from three stills had a mask for one ("Expected
    size 4 but got size 2")."""
    import torch  # noqa: PLC0415
    if getattr(pipe, "_masks_padded", False):
        return
    real = pipe.prepare_masks

    def prepare_masks(mask, reference_images=None, generator=None):
        out = real(mask, reference_images, generator)
        t = pipe.vae_scale_factor_temporal
        want = (mask.shape[2] + t - 1) // t + (len(reference_images[0]) if reference_images else 0)
        short = want - out.shape[2]
        return out if short <= 0 else torch.cat([torch.zeros_like(out[:, :, :1]).repeat(1, 1, short, 1, 1), out], dim=2)
    pipe.prepare_masks, pipe._masks_padded = prepare_masks, True


@contextlib.contextmanager
def colours_first(pipe, frames: list | None, start: float | None):
    """Paint from the 3D's own colours instead of from noise alone: the call's first latents are the render's frames
    with noise over them at `start` (0 to 1, the share of noise; the steps noisier than it are left out).

    The guide is depth: grey. It says where a figure stands, not that she is the one in indigo with silver hair, nor
    that the pale shape is a lit lantern, so each painting was a throw of the dice (1-04: the girl swung the mallet;
    the lantern became corn cobs). A colour script goes to a studio's painters with the layout; this is ours. At
    about 0.94 only the broad colours are left, so the 3D's flat shading and outlines are painted over.
    frames None or start None: as before. The stills' latents, before the clip's, start from the stills."""
    if not frames or start is None:
        yield
        return
    import torch  # noqa: PLC0415
    sched, begin, told = pipe.scheduler, {}, {}
    set_timesteps, video_latents, first_latents = sched.set_timesteps, pipe.prepare_video_latents, pipe.prepare_latents

    def timesteps(*a, **k):
        set_timesteps(*a, **k)
        n = len(sched.timesteps)
        i = next((i for i, s in enumerate(sched.sigmas[:n]) if float(s) <= float(start) + 1e-4), n - 1)
        sched.timesteps, sched.sigmas = sched.timesteps[i:], sched.sigmas[i:]
        sched.num_inference_steps = n - i
        begin["sigma"] = float(sched.sigmas[0])

    def conditioning(video, mask, reference_images=None, generator=None, device=None):
        told.update(stills=reference_images, device=device)
        return video_latents(video, mask, reference_images, generator, device)

    def latents(*a, **k):
        noise = first_latents(*a, **k)
        h, w = noise.shape[-2] * pipe.vae_scale_factor_spatial, noise.shape[-1] * pipe.vae_scale_factor_spatial
        video = pipe.video_processor.preprocess_video(frames, h, w).to(told["device"], torch.float32)
        clean = video_latents(video, torch.zeros_like(video), told["stills"], None, told["device"])
        clean = clean[:, : noise.shape[1]].to(noise)       # nothing masked: the first half is the pictures as they are
        if clean.shape != noise.shape:
            raise ValueError(f"the render's colours are {tuple(clean.shape)}, the clip's latents {tuple(noise.shape)}")
        s = begin["sigma"]
        return s * noise + (1.0 - s) * clean
    sched.set_timesteps, pipe.prepare_video_latents, pipe.prepare_latents = timesteps, conditioning, latents
    try:
        yield
    finally:
        sched.__dict__.pop("set_timesteps", None)
        for name in ("prepare_video_latents", "prepare_latents"):
            pipe.__dict__.pop(name, None)


def clip_prompt(job: dict, n: int) -> str:
    """The prompt of clip `n` of a finish: its own (clip_prompts: the acting of its seconds), else the shot's."""
    own = job.get("clip_prompts") or []
    return own[n] if n < len(own) else job["prompt"]


def _image(arr):
    from PIL import Image  # noqa: PLC0415
    return Image.fromarray(arr)


def vace_scale(pipe, frames: int, refs: int, w: int, h: int, guide: float, sheets=None,
               setting: float | None = None, people: list | None = None):
    """VACE's conditioning scale for one clip of `frames` frames with `refs` reference stills.

        guide    the 3D's hold on the people (and on everything, while `setting` is None or there is no mask)
        setting  its hold on everything else the camera sees: the set, the props, the sky
        sheets   the reference stills' strength: one number for all, or one per still (a character's sheet
                 strong for her face, a prop's weaker: at a character's strength the bowl was pasted at its
                 still's own size, as big as the grandmother, floating beside her); None: as `guide`
        people   the clip's frames' masks of the people, h x w booleans (the guides' people pass)

    One number while they are all the same. Else a tensor, one scale per token: a soft guide on the people leaves
    room for hair the 3D only roughs out (at 1.0 a bob's smooth shell came out a white cap), a firm one on the set
    keeps the finish to what the 3D built (held at 0.55 everywhere, it put a railing, blinds and a house where the
    3D has open sky and sea), and the sheets keep their faces and clothes. The pipeline takes a tensor whose first
    size is the VACE layers; the transformer multiplies each layer's hints, [batch, tokens, dim], by [tokens, 1]."""
    g = float(guide)
    s = still_scales(sheets, refs, g)
    st = g if setting is None or people is None else float(setting)
    if all(x == g for x in s) and st == g:
        return guide
    return vace_scale_tokens(pipe, frames, refs, w, h, g, s, st, people if st != g else None)


def still_scales(sheets, refs: int, guide: float) -> list[float]:
    """Each of `refs` stills' strength: `sheets` one number for all, or a list (one per still; a still past its
    end takes `guide`), or None (all `guide`)."""
    if sheets is None:
        return [guide] * refs
    if isinstance(sheets, (list, tuple)):
        return [float(sheets[i]) if i < len(sheets) and sheets[i] is not None else guide for i in range(refs)]
    return [float(sheets)] * refs


def vace_scale_tokens(pipe, frames: int, refs: int, w: int, h: int, guide: float, sheets,
                      setting: float | None = None, people: list | None = None):
    """vace_scale's tensor, [VACE layers, tokens, 1]. The sequence follows the pipeline: the stills first, a latent
    frame each, then the clip's frames (rounded to 4k + 1 as it rounds them) a latent frame per 4 after the first,
    each (h / 8 / 2) x (w / 8 / 2) patches, row by row. With `people`, a token of the clip is the people's when
    any of its pixels is theirs in any of its frames, and the next token round it too (the model mixes a few
    pixels across a token's edge); `setting` from the token after that, and halfway between in it."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    tc = pipe.transformer.config
    pt, ph, pw = tc.patch_size
    if pt != 1:
        raise ValueError(f"a scale per token needs a patch of one frame in time, not {pt}")
    tf, sp = pipe.vae_scale_factor_temporal, pipe.vae_scale_factor_spatial
    n = frames if frames % tf == 1 else frames // tf * tf + 1
    lat, gh, gw = (n - 1) // tf + 1, h // sp // ph, w // sp // pw
    clip = np.full((lat, gh, gw), guide, dtype="float32")
    if people is not None and setting is not None:
        theirs = people_tokens(people, n, tf, gh, gw)
        near, edge = _grown(theirs, 1), _grown(theirs, 2)
        clip = np.where(near, guide, np.where(edge, (guide + setting) / 2, setting)).astype("float32")
    per = np.repeat(np.asarray(still_scales(sheets, refs, guide), dtype="float32"), gh * gw)   # a still's tokens
    seq = np.concatenate([per, clip.reshape(-1)])
    return torch.from_numpy(np.ascontiguousarray(np.broadcast_to(seq, (len(tc.vace_layers), seq.size)))).unsqueeze(-1)


def people_tokens(masks: list, n: int, tf: int, gh: int, gw: int):
    """The latent tokens the people are in: [latent frames, gh, gw] booleans from `n` frames' h x w masks (the
    last repeated if there are fewer). The first frame is a latent frame alone, then every `tf` frames are one."""
    import numpy as np  # noqa: PLC0415
    m = np.stack([np.asarray(x, dtype=bool) for x in (list(masks) + [masks[-1]] * n)[:n]])
    bh, bw = m.shape[1] // gh, m.shape[2] // gw
    cells = m[:, : gh * bh, : gw * bw].reshape(n, gh, bh, gw, bw).any(axis=(2, 4))
    groups = [cells[:1]] + [cells[1 + k * tf: 1 + (k + 1) * tf] for k in range((n - 1) // tf)]
    return np.stack([gr.any(axis=0) for gr in groups])


def _grown(cells, r: int):
    """`cells` ([frames, rows, cols] booleans) with each true cell's neighbours within `r` cells made true too."""
    import numpy as np  # noqa: PLC0415
    _, rows, cols = cells.shape
    pad = np.pad(cells, ((0, 0), (r, r), (r, r)))
    out = np.zeros_like(cells)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out |= pad[:, dy: dy + rows, dx: dx + cols]
    return out


def people_masks(clip: Path, count: int, w: int, h: int, fps: int) -> list:
    """The people pass (white where a person is) as `count` w x h masks, framed as the guide is (guide_frames)."""
    import numpy as np  # noqa: PLC0415
    return [np.asarray(f.convert("L")) > 127 for f in guide_frames(clip, count, w, h, fps)]


def crossfade(old, new):
    """The frames two chained clips share, from the first's (`old`) to the second's (`new`): each frame a little
    more of the second, so the shot passes from one clip to the next over the overlap instead of on one frame."""
    import numpy as np  # noqa: PLC0415
    k = len(old)
    w = np.linspace(0.0, 1.0, k + 2, dtype="float32")[1:-1].reshape(k, 1, 1, 1)
    return np.clip(old.astype("float32") * (1 - w) + new.astype("float32") * w, 0, 255).round().astype("uint8")


def match_colour(video, painted, given):
    """`video` with each colour channel moved so that `painted` (its first frames, painted from the frames it
    was given to keep) matches `given` (those frames) in mean and spread. A chained clip comes back a little
    warmer or cooler than the one before, and the shot would change colour where they meet."""
    import numpy as np  # noqa: PLC0415
    v = video.astype("float32")
    p, g = painted.reshape(-1, 3).astype("float32"), given.reshape(-1, 3).astype("float32")
    gain = g.std(0) / np.maximum(p.std(0), 1.0)
    return np.clip((v - p.mean(0)) * gain + g.mean(0), 0, 255).round().astype("uint8")


def _plain(w: int, h: int, grey: int):
    """A one-grey w x h image: a frame of VACE's mask (0 keeps the frame given, 255 paints it)."""
    from PIL import Image  # noqa: PLC0415
    return Image.new("L", (w, h), grey)


def guide_frames(clip: Path, count: int, w: int, h: int, fps: int) -> list:
    """A guide clip as `count` frames of w x h at `fps` (resampled and cover-cropped by ffmpeg); the
    last frame repeats if the clip is short."""
    import tempfile  # noqa: PLC0415

    from PIL import Image  # noqa: PLC0415
    with tempfile.TemporaryDirectory(prefix="guide-") as tmp:
        subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-y", "-i", str(clip), "-vf",
                        f"fps={fps},scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}",
                        "-frames:v", str(count), str(Path(tmp) / "%04d.png")], check=True)
        frames = [Image.open(f).convert("RGB") for f in sorted(Path(tmp).glob("*.png"))]
    if not frames:
        raise RuntimeError(f"no frames in the guide clip {clip.name}")
    return frames + [frames[-1]] * (count - len(frames))


def cover(path: Path, w: int, h: int):
    """A picture as a frame of w x h, cropped as guide_frames crops the guide it was painted from."""
    from PIL import Image  # noqa: PLC0415
    img = Image.open(path).convert("RGB")
    k = max(w / img.width, h / img.height)
    big = img.resize((max(w, round(img.width * k)), max(h, round(img.height * k))), Image.LANCZOS)
    x, y = (big.width - w) // 2, (big.height - h) // 2
    return big.crop((x, y, x + w, y + h))


def letterbox(path: Path, w: int, h: int):
    """A reference still fitted into w x h on white, whole (a crop could cut a face in half)."""
    from PIL import Image  # noqa: PLC0415
    img = Image.open(path).convert("RGB")
    scale = min(w / img.width, h / img.height)
    img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.LANCZOS)
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    canvas.paste(img, ((w - img.width) // 2, (h - img.height) // 2))
    return canvas


class StubFinish:
    """The finish's stand-in: the guide clip itself, at the finish's size, length and frame rate."""

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def run(self, job: dict, inputs: Path, out: Path) -> dict:
        c = self.cfg
        if job.get("keys"):
            n = int(job["keys"])
            subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-y", "-i", str(inputs / job["control"]), "-vf",
                            f"scale={c['width']}:{c['height']},format=yuv420p,setpts=N/TB", "-r", "1",
                            "-frames:v", str(n), str(out)], check=True)
            return {"frames": n, "fps": 1, "width": c["width"], "height": c["height"]}
        segs = wan_segments(job["seconds"], c["fps"], c["max_frames"], overlap=FINISH_OVERLAP)
        frames = sum(segs) - (len(segs) - 1) * FINISH_OVERLAP
        subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-y", "-i", str(inputs / job["control"]),
                        "-vf", f"fps={c['fps']},scale={c['width']}:{c['height']},format=yuv420p",
                        "-frames:v", str(frames), str(out)], check=True)
        return {"frames": frames, "segments": segs, "fps": c["fps"], "width": c["width"], "height": c["height"]}


def write_video(frames, out: Path, fps: int, crf: int) -> None:
    """uint8 frames (n, h, w, 3) to H.264 at high quality."""
    h, w = frames.shape[1:3]
    p = subprocess.Popen([ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                          "-crf", str(crf), "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg failed to write the video")


class Upscale4K:
    """Upscale, then an exact cover-resize and centre crop to 3840x2160.

    Takes use a video-stable model so frames do not flicker; stills use a sharper
    still-image model. The batch's models (`media`) load with the engine: weights that won't
    download, or spandrel missing, are the engine's failure, which does not count against the
    shots, and not a failure of every job in turn.
    """

    def __init__(self, cfg: dict, dtype_name: str, media: tuple[str, ...] = ()):
        import torch  # noqa: PLC0415
        self.cfg, self.torch, self.dtype_name = cfg, torch, dtype_name
        self.models: dict[str, tuple] = {}
        self.model, self.half = None, False
        for kind in media:
            self._load(kind)
        if media:                                          # what run() needs, so a missing one fails here too
            import numpy  # noqa: F401, PLC0415
            from PIL import Image  # noqa: F401, PLC0415
            if "video" in media:
                import imageio_ffmpeg  # noqa: F401, PLC0415

    def _load(self, media: str):
        if media in self.models:
            self.model, self.half = self.models[media]
            return
        torch = self.torch
        from spandrel import ImageModelDescriptor, ModelLoader  # noqa: PLC0415
        w = self.cfg[f"{media}_weights"]
        model = ModelLoader().load_from_file(self._weights(w))
        if not isinstance(model, ImageModelDescriptor):
            raise RuntimeError("upscale weights are not an image-to-image model")
        half = bool(model.supports_half) and pick_dtype(self.dtype_name) == torch.float16
        model.cuda().eval()
        if half:
            model.half()
        log(f"{media} upscaler {model.architecture} x{model.scale}, half={half}")
        self.models[media] = (model, half)
        self.model, self.half = model, half

    @staticmethod
    def _weights(w: dict) -> str:
        import urllib.request  # noqa: PLC0415

        def fetch(url: str) -> str:
            dest = Path("/tmp") / Path(url).name
            if not dest.exists():
                urllib.request.urlretrieve(url, dest)
            return str(dest)

        if w.get("repo"):
            try:
                from huggingface_hub import hf_hub_download  # noqa: PLC0415
                return hf_hub_download(w["repo"], w["file"], repo_type=w.get("repo_type", "model"))
            except Exception as e:  # noqa: BLE001
                if not w.get("fallback_url"):
                    raise
                log(f"weights {w['repo']} unavailable ({e}); using {w['fallback_url']}")
                return fetch(w["fallback_url"])
        return fetch(w["url"])

    def _frame(self, rgb):
        """uint8 HxWx3 -> uint8 3840x2160x3."""
        torch = self.torch
        import torch.nn.functional as F  # noqa: PLC0415
        tw, th = self.cfg["target_width"], self.cfg["target_height"]
        x = torch.from_numpy(rgb).cuda().permute(2, 0, 1)[None].float() / 255.0
        if self.half:
            x = x.half()
        with torch.inference_mode():
            y = self.model(x).float().clamp(0, 1)
            sw, sh, left, top = cover_crop_box(y.shape[3], y.shape[2], tw, th)
            if (sw, sh) != (y.shape[3], y.shape[2]):
                y = F.interpolate(y, size=(sh, sw), mode="bicubic", align_corners=False, antialias=True)
            y = y[:, :, top:top + th, left:left + tw].clamp(0, 1)
        return (y[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy()

    def run(self, job: dict, inputs: Path, out: Path) -> dict:
        import numpy as np  # noqa: PLC0415
        from PIL import Image  # noqa: PLC0415
        src = inputs / job["source"]
        tw, th = self.cfg["target_width"], self.cfg["target_height"]
        self._load(job["media"])
        if job["media"] == "image":
            Image.fromarray(self._frame(np.asarray(Image.open(src).convert("RGB")))).save(out)
            return {"width": tw, "height": th}
        import imageio_ffmpeg  # noqa: PLC0415
        reader = imageio_ffmpeg.read_frames(str(src), pix_fmt="rgb24")
        meta = next(reader)
        w, h = meta["size"]
        fps = meta.get("fps") or 24
        writer = subprocess.Popen([ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo",
                                   "-pix_fmt", "rgb24", "-s", f"{tw}x{th}", "-r", str(fps), "-i", "-",
                                   "-c:v", "libx264", "-preset", "veryfast", "-crf", str(self.cfg.get("crf", 12)),
                                   "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
        n = 0
        for raw in reader:
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
            writer.stdin.write(self._frame(frame).tobytes())
            n += 1
        writer.stdin.close()
        if writer.wait() != 0:
            raise RuntimeError("ffmpeg failed to write the 4K video")
        return {"width": tw, "height": th, "frames": n, "fps": fps}


# ---------------------------------------------------------------- generators
# What makes each group of jobs. A group is named after its engine in the manifest ("refs",
# "keyframe", "upscale") or, for takes, after the shot's video model ("Wan 2.2 14B"). Each generator
# is (the real one, its stand-in with no model).
def _refs(cfg: dict, dtype: str, jobs: list[dict], engines: dict):
    return QwenStills(cfg, dtype, [j["prompt"] for j in jobs], cfg.get("negative_prompt", " "))


def _keyframe(cfg: dict, dtype: str, jobs: list[dict], engines: dict):
    return QwenKeyframes(cfg, dtype)


def _video(cfg: dict, dtype: str, jobs: list[dict], engines: dict):
    return WanVideo(cfg, dtype, [j["prompt"] for j in jobs], engines.get("negative_prompt", ""))


def _upscale(cfg: dict, dtype: str, jobs: list[dict], engines: dict):
    return Upscale4K(cfg, dtype, tuple(sorted({j["media"] for j in jobs})))


def _finish(cfg: dict, dtype: str, jobs: list[dict], engines: dict):
    negative = cfg.get("negative_prompt") or engines.get("negative_prompt", "")
    said = [x for j in jobs for x in (j["prompt"], *(j.get("clip_prompts") or []))]
    return WanFinish(cfg, dtype, list(dict.fromkeys(said)), negative)


GENERATORS = {"refs": (_refs, StubImage), "keyframe": (_keyframe, StubImage), "video": (_video, StubVideo),
              "upscale": (_upscale, StubUpscale), "ai_finish": (_finish, StubFinish)}


VARIANT_BASES = ("refs", "ai_finish")      # engines with variants: refs_fp16, ai_finish_720 (as engine/generators.py)


def engine_settings(engines: dict, name: str) -> dict:
    """An engine's settings. A variant (ai_finish_720) lists only what it changes from its base
    (ai_finish): the base's settings with the variant's on top. The same as engine/generators.py."""
    base = next((b for b in VARIANT_BASES if name.startswith(b + "_")), None)
    own = dict(engines.get(name) or {})
    return {**engines[base], **own} if base and isinstance(engines.get(base), dict) else own


def generator_for(name: str, jobs: list[dict]) -> str:
    """Which generator makes a group: by its name (or its base's, for a variant), or "video" for a group
    of takes. Anything else is an error, never a guess: a wrong generator would spend GPU time on the
    wrong model."""
    for base in VARIANT_BASES:
        if name == base or name.startswith(base + "_"):
            return base
    if name in ("keyframe", "upscale"):
        return name
    if jobs and all(j["kind"] == "take" for j in jobs):
        return "video"
    raise ValueError(f"no generator makes the {name!r} group ({', '.join(sorted({j['kind'] for j in jobs}))} jobs)")


# ---------------------------------------------------------------- the run
def build_engine(name: str, jobs: list[dict], engines: dict, engine_set: str):
    if name not in engines:
        raise KeyError(f"the manifest has no settings for the engine {name!r}")
    cfg = engine_settings(engines, name)
    dtype = cfg.get("dtype") or engines.get("dtype", "auto")
    real, stand_in = GENERATORS[generator_for(name, jobs)]
    return stand_in(cfg) if engine_set == "stub" else real(cfg, dtype, jobs, engines)


def free_engine(engine) -> None:
    del engine
    gc.collect()
    try:
        import torch  # noqa: PLC0415
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def run(manifest: Path, inputs: Path, out: Path, engine_set: str, expect_batch: str | None = None) -> dict:
    global LOG_FILE, RESUME_DIR, DEADLINE
    t0 = time.time()
    m = json.loads(manifest.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    LOG_FILE = out / "worker.jsonl"
    log(f"batch {m['batch_id']}: {len(m['jobs'])} job(s)", event="batch.start", batch=m["batch_id"],
        jobs=len(m["jobs"]), stage=m.get("stage"), engines=engine_set)
    RESUME_DIR = out / "resume"                            # a resumable job's checkpoint (run_resumable) ...
    if (inputs / "resume").is_dir():                       # ... carried on from the last session's
        shutil.copytree(inputs / "resume", RESUME_DIR, dirs_exist_ok=True)
        log("carrying on from the last session's checkpoint", event="resume.found")
    # finished: False until the last save, so a run the machine killed (out of memory, say) is told apart from
    # one that stopped on its own; loading and running name what it was doing when it was killed.
    results = {"batch_id": m["batch_id"], "engine_set": engine_set, "started": t0, "jobs": {},
               "groups": {}, "error": None, "finished": False}

    def save():
        results["elapsed"] = time.time() - t0
        part = out / "results.json.part"
        part.write_text(json.dumps(results, indent=1), encoding="utf-8")
        os.replace(part, out / "results.json")             # whole or not at all, if the machine kills it mid-write

    if expect_batch and m["batch_id"] != expect_batch:
        results["error"] = f"stale inputs: kernel expected {expect_batch}, dataset has {m['batch_id']}"
        results["finished"] = True
        save()
        return results
    save()                                                 # from the start: a run killed before any job says so
    deadline = t0 + float(m.get("deadline_seconds", 10 * 3600))
    DEADLINE = deadline
    paused = False
    groups: dict[str, list[dict]] = {}
    for job in m["jobs"]:
        name = job.get("engine") or ("keyframe" if job["kind"] == "ref" and job.get("refs")
                                     else KIND_TO_ENGINE.get(job["kind"]) or job.get("model"))
        groups.setdefault(name, []).append(job)
    for name, jobs in groups.items():
        if paused or time.time() + 600 > deadline:
            break
        g0 = time.time()
        results["loading"] = {"engine": name, "jobs": [j["key"] for j in jobs]}
        save()
        try:
            log(f"loading engine {name} for {len(jobs)} jobs", event="engine.load", engine=name, jobs=len(jobs))
            with heartbeat(save):
                engine = build_engine(name, jobs, m["engines"], engine_set)
        except Exception as e:  # noqa: BLE001
            log(f"engine {name} failed to load: {e!r}"[:600], event="engine.failed", level="error", engine=name)
            log(traceback.format_exc()[-1500:])
            for job in jobs:
                results["jobs"][job["key"]] = {"ok": False, "error": f"engine {name} failed to load: {e!r}"[:800]}
            results["groups"][name] = {"load_error": traceback.format_exc()[-2000:]}
            results.pop("loading", None)
            save()
            continue
        results.pop("loading", None)
        results["groups"][name] = {"load_seconds": time.time() - g0}
        log(f"engine {name} ready in {time.time() - g0:.0f} s")
        slow = 0
        broken = 0                                         # machine failures in a row (blank, NaN, CUDA)
        last_err = ""
        factor = float(m.get("slow_factor", 3))
        pace = None                                        # a finish's own pace here: time taken / time estimated
        for n, job in enumerate(jobs):
            est = float(job.get("est_seconds", 0))
            # A finish's estimate is a T4's, ten times an A100's: a reel's first is always tried, and what is left
            # is judged by how long the ones before took here (its 6 s shots were all skipped by the estimate).
            need = est if job["kind"] != "finish" else est * pace * 1.1 if pace is not None else 0.0
            if time.time() + need > deadline:
                continue                                   # left for the next session
            if broken >= 2:
                log(f"stopping {name}: 2 jobs in a row failed the same machine way ({last_err[:120]}); "
                    f"{len(jobs) - n} left for after a fix, so no more GPU time goes on it",
                    event="group.stopped_broken", level="error", engine=name, left=len(jobs) - n)
                results["groups"][name]["stopped_broken"] = len(jobs) - n
                break
            if slow >= 2:
                log(f"stopping {name}: 2 jobs took over {factor:g}x their estimate; "
                    f"{len(jobs) - n} left for the next batch", event="group.stopped_slow", level="warn",
                    engine=name, left=len(jobs) - n)
                results["groups"][name]["stopped_slow"] = len(jobs) - n
                break
            j0 = time.time()
            ext = ".mp4" if job["kind"] == "take" or job.get("media") == "video" else ".png"
            target = out / f"{job['key']}{ext}"
            results["running"] = job["key"]
            save()
            try:
                with heartbeat(save):
                    info = engine.run(job, inputs, target)
                took = time.time() - j0
                results["jobs"][job["key"]] = {"ok": True, "file": target.name,
                                               "gpu_seconds": took, **(info or {})}
                log(f"{job['key']} ok in {took:.0f} s (estimate {est:.0f} s) [{n + 1}/{len(jobs)}]", event="job.ok",
                    key=job["key"], seconds=round(took), estimate=round(est), step=f"{n + 1}/{len(jobs)}")
                broken = 0
                if est > 0:
                    pace = max(pace or 0.0, took / est)
                if est > 0 and took > factor * est:
                    slow += 1
            except Paused as e:                            # a resumable job: the next session carries it on
                results["jobs"][job["key"]] = {"ok": False, "paused": True, "gpu_seconds": time.time() - j0,
                                               **e.info}
                log(f"{job['key']} {e}: this session's time is nearly up, the next one carries it on",
                    event="job.paused", key=job["key"], steps_done=e.info.get("steps_done"))
                paused = True
            except Exception as e:  # noqa: BLE001
                oom = "out of memory" in str(e).lower()
                results["jobs"][job["key"]] = {"ok": False, "error": repr(e)[:800], "oom": oom,
                                               "gpu_seconds": time.time() - j0}
                log(f"{job['key']} failed: {e!r}", event="job.failed", level="error", key=job["key"],
                    oom=oom, seconds=round(time.time() - j0))
                last_err = str(e)
                if oom or any(k in last_err for k in ("blank or NaN", "CUDA", "same device")):
                    broken += 1
                else:
                    broken = 0
                if oom:
                    free_engine(None)
            results.pop("running", None)
            save()
            if paused:                                     # no time left in this session for anything else
                break
        free_engine(engine)
        engine = None
    results["finished"] = True
    save()
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--inputs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--engine-set", default="gpu", choices=["gpu", "stub"])
    ap.add_argument("--expect-batch")
    a = ap.parse_args(argv)
    r = run(a.manifest, a.inputs, a.out, a.engine_set, a.expect_batch)
    ok = sum(1 for v in r["jobs"].values() if v.get("ok"))
    log(f"done: {ok}/{len(r['jobs'])} jobs ok in {r['elapsed'] / 60:.1f} min", event="batch.done",
        ok=ok, jobs=len(r["jobs"]), minutes=round(r["elapsed"] / 60, 1))
    return 0 if r.get("error") is None else 3


if __name__ == "__main__":
    sys.exit(main())
