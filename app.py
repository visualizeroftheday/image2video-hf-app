import math
import os
import time
from typing import List

import streamlit as st
from PIL import Image

from src.pipelines.svd_i2v import generate_frames
from src.video.assembly import pingpong_frames, frames_to_mp4, concat_videos

st.set_page_config(page_title="Image → Video (🤗 Diffusers SVD)", page_icon="🎬", layout="wide")
st.title("🎬 Image → Video with Stable Video Diffusion (🤗 Diffusers)")
st.caption("Generate short clips from images and assemble long videos (30s+) via looping & concatenation.")

with st.sidebar:
    st.header("Settings")
    cache_dir = st.text_input("HF cache dir", value=os.environ.get("HUGGINGFACE_HUB_CACHE", ""))
    target_w = st.number_input("Width", min_value=256, max_value=1536, value=1024, step=64)
    target_h = st.number_input("Height", min_value=144, max_value=1024, value=576, step=32)
    num_frames = st.slider("Frames per clip (SVD-XT=25, SVD=14)", 8, 32, 25, 1)
    fps = st.slider("FPS", 3, 24, 6, 1)
    motion_bucket_id = st.slider("Motion bucket id (higher = more motion)", 1, 255, 127, 1)
    noise_aug_strength = st.slider("Noise aug strength (higher = less similar to source)", 0.0, 0.5, 0.02, 0.01)
    decode_chunk_size = st.select_slider("Decode chunk size (lower = less VRAM, slower)", options=[1, 2, 4, 8], value=2)
    seed = st.number_input("Seed (-1 for random)", value=42, step=1)
    compile_unet = st.checkbox("Speedup with torch.compile (CUDA only)", value=False)
    st.divider()
    total_duration = st.number_input("Target total duration (seconds)", min_value=2, max_value=600, value=30, step=1)
    out_basename = st.text_input("Output base filename", value="image2video")
    out_dir = st.text_input("Output directory", value="outputs")
    generate_btn = st.button("🚀 Generate Video", type="primary")

col1, col2 = st.columns([1.1, 1])
with col1:
    uploaded_images = st.file_uploader(
        "Upload 1–10 images (JPG/PNG) — they become scenes in order",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )
    if uploaded_images:
        st.success(f"{len(uploaded_images)} image(s) loaded.")

with col2:
    st.info(
        "Tip: SVD generates short clips. This app reaches your target duration by looping each scene "
        "in a forward/backward ping-pong and concatenating them. Use multiple images for more variety."
    )

def save_upload_to_disk(upload, folder: str) -> str:
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, upload.name)
    with open(path, "wb") as f:
        f.write(upload.read())
    return path

def estimate_loops(target_seconds: float, frames_per_clip: int, fps: int) -> int:
    base = (frames_per_clip * 2 - 2) / max(fps, 1)
    loops = max(1, math.ceil(target_seconds / max(base, 0.1)))
    return loops

if generate_btn:
    if not uploaded_images:
        st.error("Please upload at least one image.")
        st.stop()

    t0 = time.time()
    scene_paths: List[str] = []
    work_dir = out_dir
    os.makedirs(work_dir, exist_ok=True)

    per_scene_seconds = max(1.0, total_duration / len(uploaded_images))

    for idx, upload in enumerate(uploaded_images, start=1):
        st.subheader(f"Scene {idx}")
        img_path = save_upload_to_disk(upload, folder=os.path.join(work_dir, "inputs"))
        st.image(img_path, caption=f"Source image — Scene {idx}", use_column_width=True)

        with st.spinner(f"Generating clip for Scene {idx} ..."):
            frames = generate_frames(
                image=Image.open(img_path),
                num_frames=int(num_frames),
                fps=int(fps),
                motion_bucket_id=int(motion_bucket_id),
                noise_aug_strength=float(noise_aug_strength),
                seed=None if seed == -1 else int(seed),
                decode_chunk_size=int(decode_chunk_size),
                target_size=(int(target_w), int(target_h)),
                cache_dir=cache_dir or None,
                compile_unet=bool(compile_unet),
            )
        st.success(f"Generated {len(frames)} frames")

        loops = estimate_loops(per_scene_seconds, len(frames), fps)
        long_frames = pingpong_frames(frames, loops=loops)

        scene_mp4 = os.path.join(work_dir, f"{out_basename}_scene{idx:02d}.mp4}")
        # Fix potential typo in path brace
        if scene_mp4.endswith('}'):
            scene_mp4 = scene_mp4[:-1]
        frames_to_mp4(long_frames, scene_mp4, fps=fps)
        st.video(scene_mp4)
        scene_paths.append(scene_mp4)

    final_path = os.path.join(work_dir, f"{out_basename}_final.mp4")
    concat_videos(scene_paths, final_path)
    st.success(f"Done in {time.time()-t0:.1f}s — saved to {final_path}")
    st.video(final_path)
    st.write(f"Saved: `{final_path}`")

st.markdown("---")
st.caption("Built with 🤗 Diffusers Stable Video Diffusion. Add more images as scenes for variety and longer videos.")
