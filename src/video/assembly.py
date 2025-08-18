# src/video/assembly.py
from __future__ import annotations

import os
import subprocess
import tempfile
from typing import List, Sequence

from PIL import Image
import imageio.v3 as iio
import imageio_ffmpeg as iiff


def pingpong_frames(frames: Sequence[Image.Image], loops: int = 1) -> List[Image.Image]:
    """
    Repeat frames forward then backward (excluding endpoints) for smooth looping.
    """
    if loops <= 1:
        return list(frames)

    fwd = list(frames)
    bwd = list(frames[-2:0:-1]) if len(frames) > 2 else list(reversed(frames))
    unit = fwd + bwd

    out: List[Image.Image] = []
    for _ in range(int(loops)):
        out.extend(unit)
    return out


def frames_to_mp4(
    frames: Sequence[Image.Image],
    out_path: str,
    fps: int = 6,
    quality: int = 8,
) -> str:
    """
    Encode PIL frames to an MP4 (H.264, yuv420p) using imageio-ffmpeg.
    """
    if not frames:
        raise ValueError("frames_to_mp4: no frames provided")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    arrs = [iio.asarray(f.convert("RGB")) for f in frames]

    iio.imwrite(
        out_path,
        arrs,
        fps=int(fps),
        codec="libx264",
        quality=int(quality),
        pixelformat="yuv420p",
    )
    return out_path


def _ff_esc(path: str) -> str:
    """Escape single quotes for ffmpeg concat list files."""
    return path.replace("'", r"'\''")


def concat_videos(video_paths: Sequence[str], out_path: str) -> str:
    """
    Concatenate MP4 segments using ffmpeg's concat demuxer.
    Assumes inputs share resolution/fps/codec (true if made by frames_to_mp4).
    Falls back to re-encode if stream-copy fails.
    """
    if not video_paths:
        raise ValueError("concat_videos: no input videos provided")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    # Fast path for a single input: just copy
    if len(video_paths) == 1:
        import shutil
        shutil.copyfile(video_paths[0], out_path)
        return out_path

    # Build concat list file
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt") as f:
        for p in video_paths:
            f.write(f"file '{_ff_esc(os.path.abspath(p))}'\n")
        list_file = f.name

    ffmpeg = iiff.get_ffmpeg_exe()

    # Try stream-copy (no re-encode)
    cmd_copy = [
        ffmpeg, "-y",
        "-f", "concat", "-safe", "0", "-i", list_file,
        "-c", "copy",
        out_path,
    ]
    try:
        subprocess.run(cmd_copy, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError:
        # Fallback: re-encode to a single H.264 stream
        cmd_re = [
            ffmpeg, "-y",
            "-f", "concat", "-safe", "0", "-i", list_file,
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-an",
            out_path,
        ]
        subprocess.run(cmd_re, check=True)
    finally:
        try:
            os.remove(list_file)
        except OSError:
            pass

    return out_path
