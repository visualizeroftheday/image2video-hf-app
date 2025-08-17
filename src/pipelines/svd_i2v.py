import os
from functools import lru_cache
from typing import List, Optional, Tuple, Union

import torch
from PIL import Image
from diffusers import StableVideoDiffusionPipeline

DEFAULT_MODEL_ID = os.environ.get("SVD_MODEL_ID", "stabilityai/stable-video-diffusion-img2vid-xt")
DEFAULT_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

@lru_cache(maxsize=1)
def _load_pipe(
    model_id: str = DEFAULT_MODEL_ID,
    device: str = "auto",
    dtype: torch.dtype = DEFAULT_DTYPE,
    cache_dir: Optional[str] = None,
    compile_unet: bool = False,
) -> StableVideoDiffusionPipeline:
    """Load and cache the SVD pipeline. Uses CPU-offload by default for memory friendliness."""
    pipe = StableVideoDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        variant="fp16" if dtype == torch.float16 else None,
        cache_dir=cache_dir,
    )
    if device == "cuda":
        pipe.to("cuda")
        if compile_unet:
            try:
                pipe.unet = torch.compile(pipe.unet, mode="reduce-overhead", fullgraph=True)
            except Exception:
                pass
    else:
        pipe.enable_model_cpu_offload()

    try:
        pipe.unet.enable_forward_chunking()
    except Exception:
        pass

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
    """Generate a short animated clip as a list of PIL frames using SVD."""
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
        noise_aug_strength=noise_aug_strength,
    )
    frames = out.frames[0]
    return frames
