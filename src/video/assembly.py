# src/video/assembly.py
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import tempfile
from typing import List, Sequence

import numpy as np
from PIL import Image
from imageio import v3 as iio          # imageio v3 API (pyav / modern backends)
import imageio as iio_v2               # imageio v2 API (legacy/ffmpeg)

# Prefer imageio-ffmpeg's bundled ffmpeg; fall back to system ffmpeg.
try:
    import imageio_ffmpeg  # type: ignore
    FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:  # pragma: no cover
    FFMPEG_EXE = shutil.which("ffmpeg")


# --------------------------- helpers ---------------------------

def _to_rgb_array(img: Image.Image) -> np.ndarray:
    """PIL.Image -> contiguous uint8 RGB array (H, W, 3)."""
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _ensure_even_hw(arr: np.ndarray) -> np.ndarray:
    """Crop 1px if needed so H & W are even (required by yuv420p)."""
    h, w = arr.shape[:2]
    if (h % 2) or (w % 2):
        arr = arr[: h - (h % 2), : w - (w % 2)]
    return arr


def pingpong_frames(frames: Sequence[Image.Image], loops: int = 1) -> List[Image.Image]:
    """
    Repeat frames in a forward/backward ping-pong pattern.
    Each loop appends: frames + reversed(frames[1:-1]).
    """
    if not frames:
        return []
    forward = list(frames)
    backward = list(frames[-2:0:-1]) if len(frames) > 1 else []
    out: List[Image.Image] = []
    for _ in range(max(1, int(loops))):
        out.extend(forward)
        out.extend(backward)
    return out


# --------------------------- writing ---------------------------

def frames_to_mp4(
    frames: Sequence[Image.Image],
    out_path: str,
    fps: int = 6,
    codec: str = "libx264",
    pixelformat: str = "yuv420p",
) -> str:
    """
    Stream frames to an MP4. Tries imageio v3 (pyav) first; if the returned
    handle is legacy (no init_video_stream) or fails, falls back to imageio v2.
    """
    if not frames:
        raise ValueError("frames_to_mp4: no frames provided")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    # ---- Try imageio v3 (pyav / modern writer) ----
    try:
        with iio.imopen(out_path, "w", plugin="pyav") as w:  # may raise AttributeError on legacy
            w.init_video_stream(fps=int(fps), codec=codec, pixelformat=pixelformat)
            for f in frames:
                w.write_frame(_ensure_even_hw(_to_rgb_array(f)))
        return out_path
    except AttributeError:
        # Legacy plugin (no init_video_stream) – fall back to v2 below.
        pass
    except Exception:
        # Any other error – fall back to v2 as well.
        pass

    # ---- Fallback: imageio v2 (ffmpeg writer) ----
    ffmpeg_params = ["-pix_fmt", pixelformat]
    with iio_v2.get_writer(out_path, fps=int(fps), codec=codec, ffmpeg_params=ffmpeg_params) as w:
        for f in frames:
            w.append_data(_ensure_even_hw(_to_rgb_array(f)))

    return out_path


# --------------------------- concatenation ---------------------------

def _write_concat_file(paths: Sequence[str]) -> str:
    """
    Create a temporary ffmpeg concat list file, escaping single quotes so
    absolute paths with spaces/specials are safe.
    """
    tmp = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
    for p in paths:
        esc = p.replace("'", r"'\''")
        tmp.write(f"file '{esc}'\n")
    tmp.flush()
    tmp.close()
    return tmp.name


def concat_videos(inputs: Sequence[str], out_path: str, fps: int | None = None) -> str:
    """
    Concatenate MP4 clips with ffmpeg concat demuxer (re-encodes to ensure
    compatible parameters). Requires imageio-ffmpeg or system ffmpeg.
    """
    inputs = [p for p in inputs if p and os.path.isfile(p)]
    if not inputs:
        raise ValueError("concat_videos: no input files found")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    if not FFMPEG_EXE:
        raise RuntimeError(
            "ffmpeg not found. Install imageio-ffmpeg (`pip install imageio-ffmpeg`) "
            "or add ffmpeg to PATH."
        )

    list_file = _write_concat_file(inputs)
    cmd = [
        FFMPEG_EXE,
        "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", list_file,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "veryfast",
        "-movflags", "+faststart",
    ]
    if fps is not None:
        cmd += ["-r", str(int(fps))]
    cmd.append(out_path)

    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg concat failed (code {proc.returncode}).\n"
                f"Cmd: {' '.join(shlex.quote(x) for x in cmd)}\n"
                f"stderr:\n{proc.stderr.decode('utf-8', errors='ignore')}"
            )
    finally:
        try:
            os.unlink(list_file)
        except Exception:
            pass

    return out_path


__all__ = ["pingpong_frames", "frames_to_mp4", "concat_videos"]
