# src/pipelines/txt2img.py
from __future__ import annotations
from typing import List, Optional
import os, torch
from PIL import Image
from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

_DEFAULT_MODEL = os.environ.get("TXT2IMG_MODEL_ID", "runwayml/stable-diffusion-v1-5")
_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32
_PIPE_CACHE = {}

def _is_sdxl(model_id: str) -> bool:
    mid = model_id.lower()
    return "sdxl" in mid or "xl" in mid

def _disable_safety(pipe):
    # Some pipelines expose .safety_checker; set it to a no-op
    if hasattr(pipe, "safety_checker"):
        try:
            def dummy(images, **kwargs):
                # return images and "no NSFW flags"
                return images, [False] * len(images)
            pipe.safety_checker = dummy
        except Exception:
            pipe.safety_checker = None
    # SDXL has watermarking; you can disable if present (optional)
    if hasattr(pipe, "watermark"):
        try:
            pipe.watermark = None
        except Exception:
            pass

def _get_pipe(model_id: str, cache_dir: Optional[str], allow_nsfw: bool):
    key = (model_id, cache_dir, _DTYPE, bool(allow_nsfw))
    if key in _PIPE_CACHE:
        return _PIPE_CACHE[key]

    if _is_sdxl(model_id):
        pipe = StableDiffusionXLPipeline.from_pretrained(
            model_id, torch_dtype=_DTYPE, cache_dir=cache_dir
        )
    else:
        # For SD 1.x, disable safety checker if requested
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id, torch_dtype=_DTYPE, cache_dir=cache_dir
        )

    if allow_nsfw:
        _disable_safety(pipe)

    if torch.cuda.is_available():
        pipe.to("cuda")
        try: pipe.enable_xformers_memory_efficient_attention()
        except Exception: pass
        pipe.enable_attention_slicing()
    else:
        try: pipe.enable_model_cpu_offload()
        except Exception: pass
        pipe.enable_attention_slicing()

    _PIPE_CACHE[key] = pipe
    return pipe

def generate_images(
    prompts: List[str],
    negative_prompt: str = "",
    width: int = 768,
    height: int = 432,
    steps: int = 30,
    guidance_scale: float = 7.5,
    seed: Optional[int] = 42,
    cache_dir: Optional[str] = None,
    model_id: Optional[str] = None,
    allow_nsfw: bool = False,
) -> List[Image.Image]:
    """
    Generate one image per prompt. Set allow_nsfw=True to disable the safety checker.
    Select the model via TXT2IMG_MODEL_ID or model_id argument.
    """
    model_id = model_id or _DEFAULT_MODEL
    pipe = _get_pipe(model_id, cache_dir, allow_nsfw)
    gen = None
    if seed is not None:
        gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(int(seed))

    images: List[Image.Image] = []
    for p in prompts:
        out = pipe(
            prompt=p,
            negative_prompt=negative_prompt,
            width=int(width),
            height=int(height),
            num_inference_steps=int(steps),
            guidance_scale=float(guidance_scale),
            generator=gen,
        )
        images.append(out.images[0].convert("RGB"))
    return images
