# Image-to-Video AI App (Hugging Face Diffusers)

This is a **Streamlit** web app that turns one or more **images** into a **longer video** by generating short animated clips with **Stable Video Diffusion (SVD)** and then assembling them into a final movie.

- Uses 🤗 **Diffusers** `StableVideoDiffusionPipeline` with the `stabilityai/stable-video-diffusion-img2vid-xt` checkpoint.
- Designed to run on a **GPU RunPod** instance.
- Supports producing **30s+ videos** by **looping/ping-ponging** each generated short clip and concatenating multiple scenes.
- Exposes a simple web UI to upload images, tweak motion parameters, and export an MP4.

> ⚠️ **Reality check:** open-source SVD produces short clips (around 2–4s; 14–25 frames) from a single image. This app **stretches** duration by looping (forward/backward “ping-pong”) and concatenating multiple clips.

## Quick Start (RunPod)

1) **Launch a GPU pod** (e.g., A10, A100, L40S) with a PyTorch/CUDA image. Expose **port 8501**.
2) **Install Torch first** (example CUDA 12.1):
```bash
pip install --upgrade pip wheel
pip install torch --index-url https://download.pytorch.org/whl/cu121
```
3) **Install deps**:
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
4) **Login to Hugging Face** (and accept model license):
```bash
huggingface-cli login
```
5) **(Optional) Cache dir**:
```bash
export HF_HOME=/workspace/hf_cache
export HUGGINGFACE_HUB_CACHE=$HF_HOME
mkdir -p "$HF_HOME"
```
6) **Run the app**:
```bash
export HF_HUB_ENABLE_HF_TRANSFER=1
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Outputs are saved to `outputs/`.
# image2video-hf-app
