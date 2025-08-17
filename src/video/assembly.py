from typing import List, Sequence
import os
from PIL import Image
import imageio.v3 as iio
from moviepy.editor import VideoFileClip, concatenate_videoclips

def pingpong_frames(frames: Sequence[Image.Image], loops: int = 1) -> List[Image.Image]:
    if loops <= 1:
        return list(frames)
    fwd = list(frames)
    bwd = list(frames[-2:0:-1])  # reverse excluding endpoints
    one_loop = fwd + bwd
    out: List[Image.Image] = []
    for _ in range(max(1, loops)):
        out.extend(one_loop)
    return out

def frames_to_mp4(frames: Sequence[Image.Image], out_path: str, fps: int = 6) -> str:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    arrs = [iio.asarray(f.convert("RGB")) for f in frames]
    iio.imwrite(out_path, arrs, fps=fps, codec="libx264", quality=8, pixelformat="yuv420p")
    return out_path

def concat_videos(video_paths: Sequence[str], out_path: str) -> str:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    clips = [VideoFileClip(p) for p in video_paths]
    final = concatenate_videoclips(clips, method="compose")
    final.write_videofile(out_path, fps=clips[0].fps if clips else 6, codec="libx264", audio=False)
    for c in clips:
        c.close()
    return out_path
