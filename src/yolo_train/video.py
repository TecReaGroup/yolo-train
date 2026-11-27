"""Render a detection video using configured weights."""

import logging
import os
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ultralytics import YOLO

LOGGER = logging.getLogger("video")
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpeg", ".mpg", ".wmv", ".webm", ".ts"}
MAX_SEEK_ATTEMPTS = 3


class VideoDecodeError(ValueError):
    """The input has no usable frames or frame rate."""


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

    # Configure the native FFmpeg backend before Ultralytics imports OpenCV.
    os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights))
    LOGGER.info("待处理视频=%d model=%s device=%s", len(jobs), weights, device)
    failed = 0
    for video, output in jobs:
        LOGGER.info("开始识别 video=%s", video)
        try:
            render_checkpoint(video, model, output, device)
        except VideoDecodeError as exc:
            failed += 1
            LOGGER.warning("跳过视频 %s：%s", video, exc)
    if failed:
        raise ValueError(f"有 {failed}/{len(jobs)} 个视频无法渲染，详见日志")


def render_checkpoint(video: Path, model: "YOLO", output: Path, device: int | str) -> None:
    """Decode, annotate and encode frames at the source frame rate."""
    import cv2

    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    writer = None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            raise VideoDecodeError("无法打开视频或读取帧率")
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        expected = int(count) if isfinite(count) and count > 0 else 0
        position = written = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                # Bound retries even when a damaged container reports a bogus length.
                for offset in range(1, MAX_SEEK_ATTEMPTS + 1):
                    target = position + offset
                    if target >= expected or not capture.set(cv2.CAP_PROP_POS_FRAMES, target):
                        break
                    ok, frame = capture.read()
                    if ok:
                        position = target
                        break
                if not ok:
                    break
            if writer is None:
                height, width = frame.shape[:2]
                output.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                if not writer.isOpened():
                    raise OSError(f"无法写入视频：{output}")
            prediction = model.predict(frame, device=device, verbose=False)[0]
            writer.write(prediction.plot())
            written += 1
            position += 1
        if not written:
            raise VideoDecodeError("没有可解码的视频帧")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    if expected > written or position > written:
        LOGGER.warning("可能缺帧：已渲染 %d 帧，文件标称 %d 帧，已保存可读部分 output=%s", written, expected, output)
    else:
        LOGGER.info("渲染完成 frames=%d output=%s", written, output)
