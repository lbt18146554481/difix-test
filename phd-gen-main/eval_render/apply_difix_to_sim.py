#!/usr/bin/env python3
"""Apply Difix post-processing to closed_loop simulation frames and rebuild videos."""

from __future__ import annotations

import argparse
import os
import sys
from glob import glob
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


DEFAULT_CAMERAS = [
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Difix post-process for HUGSIM sim frames")
    parser.add_argument(
        "--frames_dir",
        type=str,
        required=True,
        help="Directory with per-camera folders produced by closed_loop.to_video",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Where to write difix frames/videos (default: sibling of frames_dir)",
    )
    parser.add_argument(
        "--cameras",
        type=str,
        default="CAM_FRONT",
        help="Comma-separated camera names, or 'all'",
    )
    parser.add_argument("--prompt", type=str, default="remove degradation")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--model_id", type=str, default="nvidia/difix")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--max_frames", type=int, default=0, help="0 = all frames")
    return parser.parse_args()


def resolve_cameras(frames_dir: Path, cameras_arg: str):
    if cameras_arg.strip().lower() == "all":
        cams = [c for c in DEFAULT_CAMERAS if (frames_dir / c).is_dir()]
        if not cams:
            cams = sorted([p.name for p in frames_dir.iterdir() if p.is_dir()])
        return cams
    return [c.strip() for c in cameras_arg.split(",") if c.strip()]


def load_frame_lists(frames_dir: Path, cameras: list[str]):
    lists = {}
    for cam in cameras:
        paths = sorted(glob(str(frames_dir / cam / "*.png"))) + sorted(
            glob(str(frames_dir / cam / "*.jpg"))
        )
        if not paths:
            raise FileNotFoundError(f"No frames found under {frames_dir / cam}")
        lists[cam] = paths
    lengths = {cam: len(paths) for cam, paths in lists.items()}
    n = min(lengths.values())
    if len(set(lengths.values())) > 1:
        print(f"[warn] camera frame counts differ {lengths}, truncating to {n}")
    for cam in cameras:
        lists[cam] = lists[cam][:n]
    return lists, n


def build_grid(obs: dict) -> np.ndarray:
    row1 = np.concatenate(
        [obs["CAM_FRONT_LEFT"], obs["CAM_FRONT"], obs["CAM_FRONT_RIGHT"]], axis=1
    )
    row2 = np.concatenate(
        [obs["CAM_BACK_RIGHT"], obs["CAM_BACK"], obs["CAM_BACK_LEFT"]], axis=1
    )
    return np.concatenate([row1, row2], axis=0)


def write_video(frames: list[np.ndarray], path: Path, fps: int):
    from moviepy import ImageSequenceClip

    path.parent.mkdir(parents=True, exist_ok=True)
    clip = ImageSequenceClip(frames, fps=fps)
    clip.write_videofile(str(path), logger=None)
    print(f"[ok] wrote {path}")


def main():
    args = parse_args()
    frames_dir = Path(args.frames_dir).resolve()
    if not frames_dir.is_dir():
        raise FileNotFoundError(frames_dir)

    video_stem = frames_dir.name.replace("_frames", "")
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else frames_dir.parent
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    difix_frames_dir = output_dir / f"{video_stem}_frames_difix"

    cameras_to_fix = resolve_cameras(frames_dir, args.cameras)
    all_present = [c for c in DEFAULT_CAMERAS if (frames_dir / c).is_dir()]
    if not all_present:
        # allow single-camera folders that aren't the default 6-cam layout
        all_present = sorted([p.name for p in frames_dir.iterdir() if p.is_dir()])

    frame_lists, n = load_frame_lists(frames_dir, all_present)
    if args.max_frames > 0:
        n = min(n, args.max_frames)
        for cam in all_present:
            frame_lists[cam] = frame_lists[cam][:n]

    print(f"[info] fixing cameras={cameras_to_fix}, frames={n}, device={args.device}")
    print(f"[info] loading Difix model {args.model_id} ...")

    # Prefer local pipeline in sibling Difix3D src/, else HF trust_remote_code
    repo_root = Path(__file__).resolve().parents[2]  # .../difix
    local_src = repo_root / "src"
    if (local_src / "pipeline_difix.py").exists():
        sys.path.insert(0, str(local_src))
    from pipeline_difix import DifixPipeline  # type: ignore

    pipe = DifixPipeline.from_pretrained(args.model_id, trust_remote_code=True)
    pipe.to(args.device)
    pipe.set_progress_bar_config(disable=True)

    for cam in cameras_to_fix:
        (difix_frames_dir / cam).mkdir(parents=True, exist_ok=True)

    # Copy untouched cameras as-is so grid video still works
    for cam in all_present:
        if cam in cameras_to_fix:
            continue
        out_cam = difix_frames_dir / cam
        out_cam.mkdir(parents=True, exist_ok=True)
        for src in frame_lists[cam]:
            dst = out_cam / Path(src).name
            if not dst.exists():
                Image.open(src).convert("RGB").save(dst)

    for i in tqdm(range(n), desc="Difix"):
        for cam in cameras_to_fix:
            src = frame_lists[cam][i]
            dst = difix_frames_dir / cam / Path(src).name
            if dst.exists():
                continue
            image = Image.open(src).convert("RGB")
            out = pipe(
                args.prompt,
                image=image,
                num_inference_steps=1,
                timesteps=[199],
                guidance_scale=0.0,
            ).images[0]
            out = out.resize(image.size, Image.LANCZOS)
            out.save(dst)

    # Rebuild 6-cam video when possible; else stitch fixed cams horizontally
    orig_video_frames = []
    difix_video_frames = []
    compare_frames = []

    use_grid = set(DEFAULT_CAMERAS).issubset(set(all_present))
    for i in range(n):
        if use_grid:
            obs_o, obs_d = {}, {}
            for cam in DEFAULT_CAMERAS:
                obs_o[cam] = np.array(Image.open(frame_lists[cam][i]).convert("RGB"))
                dpath = difix_frames_dir / cam / Path(frame_lists[cam][i]).name
                obs_d[cam] = np.array(Image.open(dpath).convert("RGB"))
            g_o = build_grid(obs_o)
            g_d = build_grid(obs_d)
            orig_video_frames.append(g_o)
            difix_video_frames.append(g_d)
            # side-by-side on FRONT for easy visual compare
            front_o = obs_o["CAM_FRONT"]
            front_d = obs_d["CAM_FRONT"]
            compare_frames.append(np.concatenate([front_o, front_d], axis=1))
        else:
            cam = cameras_to_fix[0]
            o = np.array(Image.open(frame_lists[cam][i]).convert("RGB"))
            d = np.array(
                Image.open(difix_frames_dir / cam / Path(frame_lists[cam][i]).name).convert(
                    "RGB"
                )
            )
            orig_video_frames.append(o)
            difix_video_frames.append(d)
            compare_frames.append(np.concatenate([o, d], axis=1))

    orig_out = output_dir / f"{video_stem}_original.mp4"
    difix_out = output_dir / f"{video_stem}_difix.mp4"
    compare_out = output_dir / f"{video_stem}_compare.mp4"
    write_video(orig_video_frames, orig_out, args.fps)
    write_video(difix_video_frames, difix_out, args.fps)
    write_video(compare_frames, compare_out, args.fps)

    # Convenience copies with stable names
    import shutil

    for src, name in [
        (orig_out, "original_sim.mp4"),
        (difix_out, "difix_sim.mp4"),
        (compare_out, "compare_sim.mp4"),
    ]:
        dst = output_dir / name
        shutil.copy2(src, dst)
        print(f"[ok] {dst}")

    print("[done] Difix post-process finished")
    print(f"  original: {orig_out}")
    print(f"  difix:    {difix_out}")
    print(f"  compare:  {compare_out}")


if __name__ == "__main__":
    main()
