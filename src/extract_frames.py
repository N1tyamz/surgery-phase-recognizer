"""Extract 1 fps frames from Cholec80 laparoscopic videos.

Supports both OpenCV (default, zero external binaries) and FFmpeg (faster on Colab/Linux
for extracting all 80 videos). Output layout matches Cholec80Dataset:
    <out_dir>/video01/frame_000000.jpg
    <out_dir>/video01/frame_000001.jpg
    ...
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional, Set

import cv2
from tqdm import tqdm


def _resize_short_side(frame, short_side: int):
    if short_side <= 0:
        return frame
    h, w = frame.shape[:2]
    if min(h, w) <= short_side:
        return frame
    scale = short_side / float(min(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def extract_video_frames_opencv(
    video_path: str | Path,
    out_dir: str | Path,
    target_fps: int = 1,
    jpeg_quality: int = 95,
    resize_short_side: int = 0,
) -> int:
    """Extract frames at ``target_fps`` using OpenCV."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_interval = max(int(round(video_fps / target_fps)), 1)
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]

    frame_idx = 0
    saved_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % frame_interval == 0:
                if resize_short_side > 0:
                    frame = _resize_short_side(frame, resize_short_side)
                out_path = out_dir / f"frame_{saved_idx:06d}.jpg"
                cv2.imwrite(str(out_path), frame, encode_params)
                saved_idx += 1
            frame_idx += 1
    finally:
        cap.release()

    return saved_idx


def extract_video_frames_ffmpeg(
    video_path: str | Path,
    out_dir: str | Path,
    target_fps: int = 1,
    jpeg_quality: int = 95,
    resize_short_side: int = 0,
) -> int:
    """Extract frames at ``target_fps`` using FFmpeg (faster for large batches)."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg binary not found on PATH. Install ffmpeg or use --backend opencv.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Map JPEG quality 1..100 to FFmpeg q:v 31..2 (lower is higher quality)
    qscale = max(2, min(31, int(round(31 - (jpeg_quality / 100.0) * 29))))
    vf_parts = [f"fps={target_fps}"]
    if resize_short_side > 0:
        vf_parts.append(f"scale='if(lt(iw,ih),{resize_short_side},-2)':'if(lt(iw,ih),-2,{resize_short_side})'")

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-vf",
        ",".join(vf_parts),
        "-start_number",
        "0",
        "-q:v",
        str(qscale),
        str(out_dir / "frame_%06d.jpg"),
    ]
    subprocess.run(cmd, check=True)
    return len(list(out_dir.glob("frame_*.jpg")))


def extract_video_frames(
    video_path: str | Path,
    out_dir: str | Path,
    target_fps: int = 1,
    backend: str = "opencv",
    jpeg_quality: int = 95,
    resize_short_side: int = 0,
) -> int:
    """Extract frames from a single video using the selected backend."""
    backend = backend.lower()
    if backend == "opencv":
        return extract_video_frames_opencv(video_path, out_dir, target_fps, jpeg_quality, resize_short_side)
    if backend == "ffmpeg":
        return extract_video_frames_ffmpeg(video_path, out_dir, target_fps, jpeg_quality, resize_short_side)
    raise ValueError(f"Unsupported backend: {backend}. Choose 'opencv' or 'ffmpeg'.")


def _parse_video_id(filename: str) -> Optional[int]:
    match = re.search(r"video(\d+)", filename, re.IGNORECASE)
    return int(match.group(1)) if match else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 1 fps frames from Cholec80 videos.")
    parser.add_argument("--video_dir", type=str, required=True, help="Directory with videoXX.mp4 files")
    parser.add_argument("--out_dir", type=str, required=True, help="Output root directory for extracted frames")
    parser.add_argument("--fps", type=int, default=1, help="Target extraction FPS (default: 1)")
    parser.add_argument(
        "--backend",
        type=str,
        default="opencv",
        choices=["opencv", "ffmpeg"],
        help="Decoding backend (default: opencv; ffmpeg is faster on Colab/Linux)",
    )
    parser.add_argument("--jpeg_quality", type=int, default=95, help="JPEG quality 1-100 (default: 95)")
    parser.add_argument(
        "--resize_short_side",
        type=int,
        default=0,
        help="Optional resize shorter image side (e.g. 256) to save disk space; 0 keeps original resolution",
    )
    parser.add_argument("--skip_existing", action="store_true", help="Skip videos whose output folder already has frames")
    parser.add_argument(
        "--video_ids",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of specific video IDs to extract (e.g. --video_ids 1 2 3)",
    )
    args = parser.parse_args()

    video_dir = Path(args.video_dir)
    if not video_dir.is_dir():
        raise FileNotFoundError(f"Video directory not found: {video_dir}")

    allowed_ids: Optional[Set[int]] = set(args.video_ids) if args.video_ids else None
    videos: List[Path] = sorted(p for p in video_dir.iterdir() if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"})
    if allowed_ids is not None:
        videos = [p for p in videos if _parse_video_id(p.stem) in allowed_ids]

    if not videos:
        print(f"No matching videos found in {video_dir}")
        return

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    total_frames = 0
    skipped = 0
    for video_path in tqdm(videos, desc=f"Extracting videos ({args.backend}, {args.fps} fps)"):
        video_out_dir = out_root / video_path.stem
        if args.skip_existing and video_out_dir.is_dir() and any(video_out_dir.glob("frame_*.jpg")):
            skipped += 1
            continue
        count = extract_video_frames(
            video_path=video_path,
            out_dir=video_out_dir,
            target_fps=args.fps,
            backend=args.backend,
            jpeg_quality=args.jpeg_quality,
            resize_short_side=args.resize_short_side,
        )
        total_frames += count

    print(f"Done. Extracted {total_frames} frames from {len(videos) - skipped} videos ({skipped} skipped) into {out_root}")


if __name__ == "__main__":
    main()
