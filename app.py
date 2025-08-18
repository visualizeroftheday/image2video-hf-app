# app.py
from __future__ import annotations

import glob
import math
import os
import time
from typing import List

import streamlit as st
from PIL import Image

# SVD image->video
from src.pipelines.svd_i2v import generate_frames
# Video helpers (no MoviePy)
from src.video.assembly import pingpong_frames, frames_to_mp4, concat_videos

# Optional: prompt -> image (graceful fallback if file not present)
try:
    from src.pipelines.txt2img import generate_images as txt2img_generate
    HAS_TXT2IMG = True
except Exception:
    HAS_TXT2IMG = False


# ------------------------------- UI SETUP ------------------------------------
st.set_page_config(page_title="Image → Video (🤗 Diffusers SVD)", page_icon="🎬", layout="wide")
st.title("🎬 Image → Video with Stable Video Diffusion")
st.caption("Generate short clips from images and assemble long videos (30s+) via looping & concatenation.")

with st.sidebar:
    st.header("Settings")
    cache_dir = st.text_input("HF cache dir", value=os.environ.get("HUGGINGFACE_HUB_CACHE", ""))

    st.subheader("Frame / Size")
    target_w = st.number_input("Width", min_value=256, max_value=1536, value=1024, step=64)
    target_h = st.number_input("Height", min_value=144, max_value=1024, value=576, step=32)
    num_frames = st.slider("Frames per clip (SVD-XT=25, SVD=14)", 8, 32, 25, 1)
    fps = st.slider("FPS", 3, 24, 6, 1)

    st.subheader("Motion / Variance")
    motion_bucket_id = st.slider("Motion bucket id (↑ = more motion)", 1, 255, 127, 1)
    noise_aug_strength = st.slider("Noise aug strength (↑ = less similar to source)", 0.0, 0.5, 0.02, 0.01)

    st.subheader("Memory")
    decode_chunk_size = st.select_slider("Decode chunk size (lower VRAM, slower)", options=[1, 2, 4, 8], value=2)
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
        "Upload 1–10 images (JPG/PNG) — each becomes a scene in order",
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

# ------------------------ PROMPT -> IMAGE (optional) -------------------------
with st.expander("📝 Prompt → Images (optional)", expanded=False):
    if not HAS_TXT2IMG:
        st.warning("`src/pipelines/txt2img.py` not found. Create it to enable prompt-to-image.")
    else:
        st.write("Enter one prompt per line. The generated images will be saved and can be used as scenes.")
        prompts_text = st.text_area("Prompts (one per line)", value="", height=120,
                                    placeholder="A cinematic mountain sunrise\nA neon-lit cyberpunk alley\n...")
        neg = st.text_input("Negative prompt (optional)", value="")
        p_steps = st.slider("Text→Image steps", 5, 50, 30, 1)
        p_guidance = st.slider("Guidance scale", 1.0, 12.0, 7.5, 0.5)
        p_seed = st.number_input("Seed (-1 for random)", value=42, step=1)
        gen_img_btn = st.button("Generate still images from prompts")

        if gen_img_btn:
            lines = [ln.strip() for ln in prompts_text.splitlines() if ln.strip()]
            if not lines:
                st.warning("Please enter at least one prompt line.")
            else:
                work_dir = out_dir
                inputs_dir = os.path.join(work_dir, "inputs")
                os.makedirs(inputs_dir, exist_ok=True)
                seed_val = None if p_seed == -1 else int(p_seed)
                with st.spinner(f"Generating {len(lines)} image(s) from prompts..."):
                    imgs = txt2img_generate(
                        prompts=lines,
                        negative_prompt=neg,
                        width=int(target_w),
                        height=int(target_h),
                        steps=int(p_steps),
                        guidance_scale=float(p_guidance),
                        seed=seed_val,
                        cache_dir=cache_dir or None,
                    )
                for i, (pmt, im) in enumerate(zip(lines, imgs), start=1):
                    safe = pmt[:60].replace("/", "_").replace("\\", "_").replace(" ", "_")
                    out_path = os.path.join(inputs_dir, f"prompt_{i:02d}_{safe}.png")
                    im.save(out_path)
                    st.image(out_path, caption=f"Saved: {os.path.basename(out_path)}", use_column_width=True)
                st.success(f"Saved {len(imgs)} image(s) to {inputs_dir}")

# ----------------------------- HELPERS ---------------------------------------
def save_upload_to_disk(upload, folder: str) -> str:
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, upload.name)
    with open(path, "wb") as f:
        f.write(upload.read())
    return path

def estimate_loops(target_seconds: float, frames_per_clip: int, fps: int) -> int:
    # One ping-pong loop yields (2*frames - 2)/fps seconds
    base = (frames_per_clip * 2 - 2) / max(fps, 1)
    return max(1, math.ceil(target_seconds / max(base, 0.1)))

def _disk_prompt_images(folder: str) -> List[str]:
    inputs_dir = os.path.join(folder, "inputs")
    return sorted(
        glob.glob(os.path.join(inputs_dir, "*.png"))
        + glob.glob(os.path.join(inputs_dir, "*.jpg"))
        + glob.glob(os.path.join(inputs_dir, "*.jpeg"))
    )

# -------------------------------- RUN ----------------------------------------
if generate_btn:
    # Source images: uploads or prompt-generated files
    sources = uploaded_images
    if not sources:
        disk_imgs = _disk_prompt_images(out_dir)
        if disk_imgs:
            class _DiskFile:
                def __init__(self, path): self.path = path; self.name = os.path.basename(path)
                def read(self): return open(self.path, "rb").read()
            sources = [_DiskFile(p) for p in disk_imgs]

    if not sources:
        st.error("Please upload at least one image OR generate images from prompts (see expander above).")
        st.stop()

    t0 = time.time()
    scene_paths: List[str] = []
    work_dir = out_dir
    os.makedirs(work_dir, exist_ok=True)
    per_scene_seconds = max(1.0, total_duration / len(sources))

    for idx, upload in enumerate(sources, start=1):
        st.subheader(f"Scene {idx}")
        img_path = save_upload_to_disk(upload, folder=os.path.join(work_dir, "inputs"))
        st.image(img_path, caption=f"Source image — Scene {idx}", use_column_width=True)

        try:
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
        except RuntimeError as e:
            st.error(f"Generation failed: {e}")
            st.info("Try: lower width/height, set decode_chunk_size=1, turn OFF torch.compile, or enable CPU offload.")
            st.stop()

        st.success(f"Generated {len(frames)} frames")
        loops = estimate_loops(per_scene_seconds, len(frames), fps)
        long_frames = pingpong_frames(frames, loops=loops)

        scene_mp4 = os.path.join(work_dir, f"{out_basename}_scene{idx:02d}.mp4")
        frames_to_mp4(long_frames, scene_mp4, fps=fps)
        st.video(scene_mp4)
        with open(scene_mp4, "rb") as f:
            st.download_button(
                f"⬇️ Download Scene {idx} MP4",
                f,
                file_name=os.path.basename(scene_mp4),
                mime="video/mp4",
                key=f"dl_scene_{idx}",
            )
        scene_paths.append(scene_mp4)

    final_path = os.path.join(work_dir, f"{out_basename}_final.mp4")
    concat_videos(scene_paths, final_path)
    st.success(f"Done in {time.time()-t0:.1f}s — saved to {final_path}")
    st.video(final_path)
    with open(final_path, "rb") as f:
        st.download_button(
            "⬇️ Download Final MP4",
            f,
            file_name=os.path.basename(final_path),
            mime="video/mp4",
            key="dl_final",
        )

st.markdown("---")

# ----------------------------- VIDEO LIBRARY ---------------------------------
st.markdown("## 📚 Video Library")
st.caption("Latest videos in your output folder. Click refresh right after rendering.")
lib_col1, lib_col2 = st.columns([1, 3])
with lib_col1:
    if st.button("🔁 Refresh library"):
        st.rerun()
with lib_col2:
    st.write(f"Folder: `{out_dir}`")

def _mb(n): return f"{n / (1024*1024):.1f} MB"

mp4s = sorted(glob.glob(os.path.join(out_dir, "*.mp4")), key=os.path.getmtime, reverse=True)
if not mp4s:
    st.info("No MP4s yet. Generate a video and it will appear here.")
else:
    for p in mp4s[:50]:
        name = os.path.basename(p)
        size = _mb(os.path.getsize(p))
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(p)))
        st.write(f"**{name}** · {size} · {when}")
        st.video(p)
        with open(p, "rb") as f:
            st.download_button("⬇️ Download", f, file_name=name, mime="video/mp4", key=f"lib_{name}")
        st.divider()

st.caption("Built with 🤗 Diffusers Stable Video Diffusion. Use multiple images/prompts for variety and longer videos.")
