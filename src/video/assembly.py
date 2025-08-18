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
from imageio import v3 as iio

# Try to locate ffmpeg (prefer imageio-ffmpeg, else system ffmpeg)
try:
    import imageio_ffmpeg  # type: ignore

    FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:  # pragma: no cover
    FFMPEG_EXE = shutil.which("ffmpeg")


def _to_rgb_array(img: Image.Image) -> np.ndarray:
    """PIL.Image -> contiguous uint8 RGB numpy array (H, W, 3)."""
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def pingpong_frames(frames: Sequence[Image.Image], loops: int = 1) -> List[Image.Image]:
    """
    Repeat frames in a forward-backward "ping-pong" pattern.
    Each loop appends: frames + reversed(frames[1:-1]).
    """
    if not frames:
        return []
    forward = list(frames)
    # exclude first and last to avoid duplicates at the turn-around
    backward = list(frames[-2:0:-1]) if len(frames) > 1 else []
    out: List[Image.Image] = []
    for _ in range(max(1, int(loops))):
        out.extend(forward)
        out.extend(backward)
    return out


def frames_to_mp4(
    frames: Sequence[Image.Image],
    out_path: str,
    fps: int = 6,
    codec: str = "libx264",
    pixelformat: str = "yuv420p",
) -> str:
    """
    Stream frames to an MP4 file using imageio.v3 (pyav/ffmpeg backend).
    - frames: sequence of PIL Images
    - out_path: output .mp4
    """
    if not frames:
        raise ValueError("frames_to_mp4: no frames provided")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    # Prefer the pyav plugin; fall back to auto selection if unavailable.
    tried_pyav = False
    try:
        with iio.imopen(out_path, "w", plugin="pyav") as w:
            tried_pyav = True
            w.init_video_stream(fps=int(fps), codec=codec, pixelformat=pixelformat)
            for f in frames:
                w.write_frame(_to_rgb_array(f))
    except Exception:
        # Retry with auto plugin (imageio-ffmpeg)
        with iio.imopen(out_path, "w") as w:
            if tried_pyav:
                # If pyav failed, still pass fps; plugin will choose codec/pixfmt
                w.init_video_stream(fps=int(fps))
            else:
                w.init_video_stream(fps=int(fps), codec=codec, pixelformat=pixelformat)
            for f in frames:
                w.write_frame(_to_rgb_array(f))

    return out_path


def _write_concat_file(paths: Sequence[str]) -> str:
    """
    Create a temporary concat list file for ffmpeg with -safe 0,
    escaping single quotes so absolute paths work.
    """
    tmp = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
    for p in paths:
        # ffmpeg concat demuxer expects: file 'path'
        # escape single quotes: ' -> '\''
        esc = p.replace("'", r"'\''")
        tmp.write(f"file '{esc}'\n")
    tmp.flush()
    tmp.close()
    return tmp.name


def concat_videos(inputs: Sequence[str], out_path: str, fps: int | None = None) -> str:
    """
    Concatenate MP4 clips using ffmpeg concat demuxer.
    Re-encodes to ensure compatible parameters across inputs.

    Requires imageio-ffmpeg or a system ffmpeg in PATH.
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
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        list_file,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-movflags",
        "+faststart",
    ]
    if fps is not None:
        cmd += ["-r", str(int(fps))]
    cmd.append(out_path)

    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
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
