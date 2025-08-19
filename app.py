# app.py
from __future__ import annotations

import base64
import glob
import math
import os
import time
from pathlib import Path
from typing import List

import streamlit as st
from PIL import Image

# --- Pipelines from this repo ---
from src.pipelines.svd_i2v import generate_frames
from src.video.assembly import pingpong_frames, frames_to_mp4, concat_videos


# Presets for quick switching
IMG_PRESETS = {
    "SD 1.5 (vanilla)": "runwayml/stable-diffusion-v1-5",
    "DreamShaper 8 (SD1.5)": "Lykon/dreamshaper-8",
    "SDXL Base 1.0": "stabilityai/stable-diffusion-xl-base-1.0",
    "SDXL Turbo": "stabilityai/sdxl-turbo",
    "Custom…": None,
}

VIDEO_PRESETS = {
    "SVD-XT 1.1 (25 frames)": "stabilityai/stable-video-diffusion-img2vid-xt-1-1",
    "SVD 1.1 (14 frames)": "stabilityai/stable-video-diffusion-img2vid-1-1",
    "Custom…": None,
}

# --- Dual progress (UI + terminal). If helper missing, fall back to a spinner. ---
try:
    from src.utils.progress import step  # uses rich + st.status under the hood
except Exception:
    from contextlib import contextmanager
    @contextmanager
    def step(label: str, ui: bool = True, terminal: bool = True, expanded: bool = True):
        with st.spinner(label):
            yield

# --- Optional: Prompt -> Image helper (txt2img) ---
try:
    from src.pipelines.txt2img import generate_images as txt2img_generate
    HAS_TXT2IMG = True
except Exception:
    HAS_TXT2IMG = False

# --- Optional: Unmoderated AI Director (any HF model) ---
try:
    from src.director.model import build_director, draft_storyboard
    HAS_DIRECTOR = True
except Exception:
    HAS_DIRECTOR = False


@st.cache_resource
def get_director(model_id: str, cache_dir: str | None):
    """Cache the loaded director pipeline per (model_id, cache_dir)."""
    if not HAS_DIRECTOR:
        raise RuntimeError("src/director/model.py not found. Please add it.")
    return build_director(model_id, cache_dir=cache_dir, device_map="auto")


APP_ROOT = Path(__file__).resolve().parent  # anchor outputs to repo root


# ---------------------------- Helpers ----------------------------

def autoplay_video(path: str, *, loop: bool = True, muted: bool = True,
                   controls: bool = True, width: str = "100%"):
    """Embed an MP4 so it autoplays inline (base64 data URL). Best for short clips."""
    with open(path, "rb") as f:
        data = f.read()
    b64 = base64.b64encode(data).decode("utf-8")
    attrs = []
    if loop: attrs.append("loop")
    if muted: attrs.append("muted")
    if controls: attrs.append("controls")
    attrs += ["autoplay", "playsinline"]
    st.markdown(
        f"""
        <video {' '.join(attrs)} style="width:{width};border-radius:12px;box-shadow:0 4px 14px rgba(0,0,0,.08);">
          <source src="data:video/mp4;base64,{b64}" type="video/mp4" />
        </video>
        """,
        unsafe_allow_html=True,
    )


def save_upload_to_disk(upload, folder: str) -> str:
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, upload.name)
    with open(path, "wb") as f:
        f.write(upload.read())
    return path


def estimate_loops(target_seconds: float, frames_per_clip: int, fps: int) -> int:
    # One ping-pong yields (2*frames - 2)/fps seconds
    base = (frames_per_clip * 2 - 2) / max(fps, 1)
    return max(1, math.ceil(target_seconds / max(base, 0.1)))


def disk_prompt_images(folder: str) -> List[str]:
    inputs_dir = os.path.join(folder, "inputs")
    return sorted(
        glob.glob(os.path.join(inputs_dir, "*.png"))
        + glob.glob(os.path.join(inputs_dir, "*.jpg"))
        + glob.glob(os.path.join(inputs_dir, "*.jpeg"))
    )


def mb(n: int) -> str:
    return f"{n / (1024 * 1024):.1f} MB"


# ---------------------------- Page/UI ----------------------------

st.set_page_config(page_title="Image → Video (🤗 Diffusers SVD)", page_icon="🎬", layout="wide")
st.title("🎬 Image → Video with Stable Video Diffusion")
st.caption("Describe the video → AI Director drafts scene prompts → generate stills → animate each with SVD.")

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
    out_dir_in = st.text_input("Output directory (relative to repo)", value="outputs")

    # Adult mode (18+)
    adult_mode = st.checkbox(
        "🔞 Adult mode (18+)",
        value=False,
        help="Disables the Diffusers safety checker for text→image. You must comply with laws/platform rules and never involve minors.",
    )
    confirm_18 = st.checkbox("I confirm I am 18+ and content will not depict minors.", value=False)

    # Anchor output dir to repo root even if Streamlit is launched elsewhere
    out_dir = (
        str((APP_ROOT / (out_dir_in.strip() or "outputs")).resolve())
        if not os.path.isabs(out_dir_in)
        else out_dir_in
    )
    st.write(f"📁 Saving to: `{out_dir}`")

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
        "SVD generates short clips. This app reaches your target duration by ping-pong looping "
        "each scene and concatenating the clips. Use multiple images for more variety."
    )

# --------------------- AI Director (unmoderated) + Prompt → Image ---------------------

with st.expander("🎬 AI Director — Prompt → Images (unmoderated)", expanded=False):
    st.write("Use any Hugging Face text model (no moderation) to draft *scene prompts*. Edit them, generate images, then animate.")

    d_col1, d_col2 = st.columns([2, 1])
    with d_col1:
        director_brief = st.text_area(
            "Director prompt",
            value="A warm lifestyle reel about a photographer in a cozy studio, soft bokeh and natural light.",
            height=100,
            placeholder="Describe the vibe, subject, setting…",
        )
    with d_col2:
        num_scenes = st.slider("Scenes", 2, 10, 4)
        style = st.selectbox("Style", ["cinematic", "documentary", "dreamy", "cyberpunk", "vintage", "natural"], 0)

    model_id = st.text_input(
        "Director model (HF id or path)",
        value=os.environ.get("DIRECTOR_MODEL", "google/flan-t5-small"),
        help="Examples: mistralai/Mistral-7B-Instruct-v0.3, meta-llama/Llama-3.1-8B-Instruct, Qwen/Qwen2.5-7B-Instruct",
    )
    d_col3, d_col4, d_col5 = st.columns(3)
    with d_col3:
        temperature = st.slider("Temperature", 0.0, 1.5, 0.9, 0.05)
    with d_col4:
        top_p = st.slider("Top-p", 0.1, 1.0, 0.9, 0.05)
    with d_col5:
        max_new = st.slider("Max new tokens", 32, 512, 160, 16)

    draft_btn = st.button("✨ Draft storyboard with AI", use_container_width=True)

    if "prompts_text" not in st.session_state:
        st.session_state["prompts_text"] = ""

    if draft_btn:
        if not director_brief.strip():
            st.warning("Please enter a director prompt.")
        elif not HAS_DIRECTOR:
            st.error("Director module not found. Add src/director/model.py and install transformers/accelerate.")
        else:
            with step("Loading model & drafting…"):
                director = get_director(model_id, cache_dir=cache_dir or None)
                lines = draft_storyboard(
                    director,
                    brief=director_brief,
                    num_scenes=num_scenes,
                    style=style,
                    max_new_tokens=max_new,
                    temperature=temperature,
                    top_p=top_p,
                )
            st.session_state["prompts_text"] = "\n".join(lines)
            st.success("Storyboard drafted. You can edit it before generating images.")

    st.markdown("### Prompt → Images")
    txt2img_model = st.text_input(
        "txt2img model id",
        value=os.environ.get("TXT2IMG_MODEL_ID", "runwayml/stable-diffusion-v1-5"),
        help="Use an unfiltered model for Adult mode if your license allows it.",
    )

    prompts_text = st.text_area(
        "Scene prompts (one per line)",
        value=st.session_state.get("prompts_text", ""),
        height=160,
        help="Each line becomes a still that SVD animates.",
    )

    neg = st.text_input("Negative prompt (optional)", value="")
    p_steps = st.slider("Text→Image steps", 5, 50, 30, 1)
    p_guidance = st.slider("Guidance scale", 1.0, 12.0, 7.5, 0.5)
    p_seed = st.number_input("Seed (-1 for random)", value=42, step=1)
    gen_img_btn = st.button("🖼️ Generate still images from prompts")

    if gen_img_btn:
        if not HAS_TXT2IMG:
            st.error("`src/pipelines/txt2img.py` not found. Create it to enable text→image generation.")
        else:
            lines = [ln.strip() for ln in prompts_text.splitlines() if ln.strip()]
            if not lines:
                st.warning("Please enter at least one scene prompt line.")
            elif adult_mode and not confirm_18:
                st.warning("Adult mode requires confirmation that you are 18+ and content will not depict minors.")
            else:
                inputs_dir = os.path.join(out_dir, "inputs")
                os.makedirs(inputs_dir, exist_ok=True)
                seed_val = None if p_seed == -1 else int(p_seed)
                with step(f"Generating {len(lines)} image(s)…"):
                    imgs = txt2img_generate(
                        prompts=lines,
                        negative_prompt=neg,
                        width=int(target_w),
                        height=int(target_h),
                        steps=int(p_steps),
                        guidance_scale=float(p_guidance),
                        seed=seed_val,
                        cache_dir=cache_dir or None,
                        model_id=txt2img_model,
                        allow_nsfw=bool(adult_mode),
                    )
                for i, (pmt, im) in enumerate(zip(lines, imgs), start=1):
                    safe = pmt[:60].replace("/", "_").replace("\\", "_").replace(" ", "_")
                    out_path = os.path.join(inputs_dir, f"prompt_{i:02d}_{safe}.png")
                    im.save(out_path)
                    st.image(out_path, caption=f"Saved: {os.path.basename(out_path)}", use_container_width=True)
                st.success(f"Saved {len(imgs)} image(s) to {inputs_dir}")

# ----------------------------- Run ----------------------------------

if generate_btn:
    # Source images: uploads first; otherwise use prompt-generated files from disk.
    sources = uploaded_images
    if not sources:
        disk_imgs = disk_prompt_images(out_dir)
        if disk_imgs:
            class _DiskFile:
                def __init__(self, path):
                    self.path = path
                    self.name = os.path.basename(path)
                def read(self):
                    return open(self.path, "rb").read()
            sources = [_DiskFile(p) for p in disk_imgs]

    if not sources:
        st.error("Please upload at least one image OR generate images from prompts (see expander above).")
        st.stop()

    t0 = time.time()
    scene_paths: List[str] = []
    os.makedirs(out_dir, exist_ok=True)
    per_scene_seconds = max(1.0, total_duration / len(sources))

    for idx, upload in enumerate(sources, start=1):
        st.subheader(f"Scene {idx}")

        # Save & show source image
        img_path = save_upload_to_disk(upload, folder=os.path.join(out_dir, "inputs"))
        st.image(img_path, caption=f"Source image — Scene {idx}", use_container_width=True)

        # Generate clip frames
        with step(f"Generating frames for Scene {idx} …"):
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

        # Extend via ping-pong to reach duration
        loops = estimate_loops(per_scene_seconds, len(frames), fps)
        with step(f"Extending Scene {idx} to ~{per_scene_seconds:.1f}s (ping-pong ×{loops})"):
            long_frames = pingpong_frames(frames, loops=loops)

        # Encode MP4 (quality tuned in assembly.py)
        scene_mp4 = os.path.join(out_dir, f"{out_basename}_scene{idx:02d}.mp4")
        with step(f"Encoding Scene {idx} to MP4 …"):
            frames_to_mp4(long_frames, scene_mp4, fps=fps)

        # Autoplay the rendered clip right under its source image
        autoplay_video(scene_mp4, loop=True, muted=True, controls=True)
        with open(scene_mp4, "rb") as f:
            st.download_button(
                f"⬇️ Download Scene {idx} MP4",
                f,
                file_name=os.path.basename(scene_mp4),
                mime="video/mp4",
                key=f"dl_scene_{idx}",
            )

        scene_paths.append(scene_mp4)
        st.divider()

    # Concatenate scenes and show final
    final_path = os.path.join(out_dir, f"{out_basename}_final.mp4")
    with step("Concatenating scenes into final video …"):
        concat_videos(scene_paths, final_path)

    st.success(f"✅ Done in {time.time()-t0:.1f}s — saved to {final_path}")
    # Autoplay final (for very long videos, consider st.video to avoid large HTML)
    autoplay_video(final_path, loop=True, muted=True, controls=True)
    with open(final_path, "rb") as f:
        st.download_button("⬇️ Download Final MP4", f, file_name=os.path.basename(final_path),
                           mime="video/mp4", key="dl_final")

# ----------------------- Library / Player Tabs -----------------------

st.markdown("---")
tab_lib, tab_player = st.tabs(["📚 Library", "🎞 Player"])

# ---- Library (browse & download list) ----
with tab_lib:
    st.caption("Latest videos in your output folder. Click refresh after rendering.")
    colA, colB = st.columns([1, 3])
    with colA:
        if st.button("🔁 Refresh", key="lib_refresh"):
            st.rerun()
    with colB:
        st.write(f"Folder: `{out_dir}`")

    mp4s = sorted(glob.glob(os.path.join(out_dir, "*.mp4")), key=os.path.getmtime, reverse=True)
    if not mp4s:
        st.info("No MP4s yet. Generate a video and it will appear here.")
    else:
        for p in mp4s[:50]:
            name = os.path.basename(p)
            size = mb(os.path.getsize(p))
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(p)))
            st.write(f"**{name}** · {size} · {when}")
            st.video(p)  # regular player to avoid huge base64 for many items
            with open(p, "rb") as f:
                st.download_button("⬇️ Download", f, file_name=name, mime="video/mp4", key=f"lib_{name}")
            st.divider()

# ---- Player (dropdown + autoplay) ----
with tab_player:
    st.caption("Pick any saved MP4 and play it here.")
    if st.button("🔁 Refresh list", key="player_refresh"):
        st.rerun()

    mp4s = sorted(glob.glob(os.path.join(out_dir, "*.mp4")), key=os.path.getmtime, reverse=True)
    if not mp4s:
        st.info("No MP4s found.")
    else:
        options = [
            {
                "name": os.path.basename(p),
                "path": p,
                "size": os.path.getsize(p),
                "when": time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(p))),
            }
            for p in mp4s
        ]
        choice = st.selectbox(
            "Select a video",
            options,
            format_func=lambda o: f'{o["name"]} — {o["when"]} ({o["size"]/(1024*1024):.1f} MB)',
            index=0,
            key="player_select",
        )
        try:
            autoplay_video(choice["path"], loop=True, muted=True, controls=True)
        except Exception:
            st.video(choice["path"])
        with open(choice["path"], "rb") as f:
            st.download_button("⬇️ Download", f, file_name=choice["name"],
                               mime="video/mp4", key="player_dl")
        st.caption(f'Path: `{choice["path"]}`')

st.caption("Built with 🤗 Diffusers Stable Video Diffusion + an unmoderated AI Director for storyboarding.")
