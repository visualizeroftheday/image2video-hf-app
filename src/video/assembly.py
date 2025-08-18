# src/video/assembly.py
from __future__ import annotations

from typing import List, Sequence
import os
import tempfile
import subprocess

from PIL import Image
import imageio.v3 as iio
import imageio_ffmpeg as iiff


def pingpong_frames(frames: Sequence[Image.Image], loops: int = 1) -> List[Image.Image]:
    """
    Repeat frames in a forward-backward (ping-pong) pattern for smoother looping.

    Parameters
    ----------
    frames : sequence of PIL.Image
    loops  : number of ping–pong repetitions

    Returns
    -------
    list[PIL.Image.Image]
    """
    if loops <= 1:
        return list(frames)

    fwd = list(frames)
    # reverse excluding endpoints to avoid a hard stutter at the turn-around
    bwd = list(frames[-2:0:-1])
    unit = fwd + bwd

    out: List[Image.Image] = []
    for _ in range(loops):
        out.extend(unit)
    return out


def frames_to_mp4(
    frames: Sequence[Image.Image],
    out_path: str,
    fps: int = 6,
    quality: int = 8,
) -> str:
    """
    Encode a list of PIL frames to H.264 MP4 using imageio-ffmpeg.

    Notes
    -----
    - Uses libx264 and yuv420p for broad compatibility.
    - All scenes produced by this function will share codec/fps/pix_fmt,
      allowing concat without re-encoding.

    Returns
    -------
    str : path to the written mp4
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # Convert frames to numpy arrays lazily to save memory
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
    # escape single quotes for ffmpeg concat list file
    return path.replace("'", r"'\''")


def concat_videos(video_paths: Sequence[str], out_path: str) -> str:
    """
    Concatenate MP4 segments into a single MP4 using ffmpeg's concat demuxer.

    Assumes inputs share codec, resolution, fps (true if they all came from frames_to_mp4).
    Falls back to a safe re-encode if stream-copy fails.

    Parameters
    ----------
    video_paths : list of mp4 paths (ordered)
    out_path    : destination mp4 path

    Returns
    -------
    str : path to concatenated mp4
    """
    if not video_paths:
        raise ValueError("concat_videos: no input videos provided")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # Build concat list file
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt") as f:
        for p in video_paths:
            f.write(f"file '{_ff_esc(os.path.abspath(p))}'\n")
        list_file = f.name

    ffmpeg = iiff.get_ffmpeg_exe()

    # First try steam-copy (fast, no re-encode)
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
        cmd_reencode = [
            ffmpeg, "-y",
            "-f", "concat", "-safe", "0", "-i", list_file,
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-an",  # no audio
            out_path,
        ]
        subprocess.run(cmd_reencode, check=True)

    # Clean up
    try:
        os.remove(list_file)
    except OSError:
        pass

    return out_path
