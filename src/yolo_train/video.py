"""Render a detection video using configured weights."""

import logging
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ultralytics import YOLO

LOGGER = logging.getLogger("video")
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpeg", ".mpg", ".wmv", ".webm", ".ts"}


def render_video(weights: Path, input_video: Path, output_video_folder: Path) -> None:
    """Apply the selected checkpoint to the configured video."""
    if input_video.is_file():
        jobs = [(input_video, output_video_folder / f"{input_video.stem}_detected.mp4")]
    elif input_video.is_dir():
        root = input_video.resolve()
        output_root = output_video_folder.resolve()
        if output_root == root:
            raise ValueError("批量处理时，输出目录不能与输入目录相同")
        jobs = []
        for video in sorted(root.rglob("*")):
            if output_root.is_relative_to(root) and video.is_relative_to(output_root):
                continue
            if video.suffix.lower() in VIDEO_SUFFIXES and video.is_file():
                relative = video.relative_to(root)
                jobs.append((video, output_root / relative.parent / f"{video.name}_detected.mp4"))
        if not jobs:
            raise ValueError(f"目录中没有支持的视频：{input_video}")
    else:
        raise FileNotFoundError(f"请检查 video.input_video：{input_video}")
    if not weights.is_file():
        raise FileNotFoundError(f"请检查 video.model：{weights}")

    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights))
    LOGGER.info("待处理视频=%d model=%s device=%s", len(jobs), weights, device)
    for video, output in jobs:
        LOGGER.info("开始识别 video=%s", video)
        render_checkpoint(video, model, output, device)
        LOGGER.info("渲染完成 output=%s", output)


def render_checkpoint(video: Path, model: "YOLO", output: Path, device: int | str) -> None:
    """Decode, annotate and encode frames at the source frame rate."""
    import cv2

    capture = cv2.VideoCapture(str(video))
    writer = None
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"无法读取视频：{video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            raise ValueError(f"无法获取视频帧率：{video}")
        height, width = frame.shape[:2]
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise OSError(f"无法写入视频：{output}")
        while ok:
            prediction = model.predict(frame, device=device, verbose=False)[0]
            writer.write(prediction.plot())
            ok, frame = capture.read()
    finally:
        capture.release()
        if writer is not None:
            writer.release()
