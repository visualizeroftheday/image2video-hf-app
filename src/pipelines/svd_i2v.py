import os
from functools import lru_cache
from typing import List, Optional, Tuple, Union

import torch
from PIL import Image
from diffusers import StableVideoDiffusionPipeline

DEFAULT_MODEL_ID = os.environ.get("SVD_MODEL_ID", "stabilityai/stable-video-diffusion-img2vid-xt")
DEFAULT_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

def _configure_sdpa(mode: str = "flash"):
    """flash | mem | math"""
    try:
        if mode == "flash":
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            torch.backends.cuda.enable_math_sdp(False)
        elif mode == "mem":
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            torch.backends.cuda.enable_math_sdp(False)
        else:  # math
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
    except Exception:
        pass

@lru_cache(maxsize=1)
def _load_pipe(
    model_id: str = DEFAULT_MODEL_ID,
    device: str = "auto",
    dtype: torch.dtype = DEFAULT_DTYPE,
    cache_dir: Optional[str] = None,
    compile_unet: bool = False,
) -> StableVideoDiffusionPipeline:
    pipe = StableVideoDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        variant="fp16" if dtype == torch.float16 else None,
        cache_dir=cache_dir,
    )

    # Memory knobs
    try: pipe.unet.enable_forward_chunking()
    except Exception: pass
    for fn in ("enable_vae_slicing",):
        try: getattr(pipe, fn)()
        except Exception: pass
    try: pipe.vae.enable_slicing()
    except Exception: pass
    try: pipe.vae.enable_tiling()
    except Exception: pass

    # Attention backend
    _configure_sdpa(os.environ.get("I2V_SDPA", "flash"))

    # Offload by default (massive VRAM savings, slower)
    offload = os.environ.get("I2V_OFFLOAD", "1") == "1"

    if device == "cuda":
        if offload:
            pipe.enable_sequential_cpu_offload()
        else:
            pipe.to("cuda")
            if compile_unet:
                try:
                    pipe.unet = torch.compile(pipe.unet, mode="reduce-overhead", fullgraph=True)
                except Exception:
                    pass
    else:
        pipe.enable_model_cpu_offload()

    return pipe
def _prepare_image(image: Union[str, Image.Image], target_size: Tuple[int, int]) -> Image.Image:
    if isinstance(image, str):
        img = Image.open(image).convert("RGB")
    else:
        img = image.convert("RGB")
    if target_size is not None:
        img = img.resize(target_size, Image.Resampling.LANCZOS)
    return img
def generate_frames(
    image: Union[str, Image.Image],
    num_frames: int = 25,
    fps: int = 6,
    motion_bucket_id: int = 127,
    noise_aug_strength: float = 0.02,
    seed: Optional[int] = None,
    decode_chunk_size: int = 2,
    target_size: Tuple[int, int] = (1024, 576),
    cache_dir: Optional[str] = None,
    compile_unet: bool = False,
    device: Optional[str] = None,
) -> List[Image.Image]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    pipe = _load_pipe(
        model_id=DEFAULT_MODEL_ID,
        device=device,
        dtype=DEFAULT_DTYPE,
        cache_dir=cache_dir,
        compile_unet=compile_unet,
    )

    img = _prepare_image(image, target_size=target_size)
    generator = torch.manual_seed(seed) if seed is not None else None

    out = pipe(
        img,
        num_frames=num_frames,
        decode_chunk_size=decode_chunk_size,
        generator=generator,
        motion_bucket_id=motion_bucket_id,
        noise_aug_strength=noise_aug_strength
    )
    return out.frames[0]
