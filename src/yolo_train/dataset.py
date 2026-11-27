"""Discover YOLO datasets for preview and training."""

from pathlib import Path


def discover_datasets(input_dir: Path) -> list[Path]:
    """Return the input dataset itself or datasets immediately below it."""
    if (input_dir / "images").is_dir():
        return [input_dir]
    return sorted(path for path in input_dir.iterdir() if (path / "images").is_dir())
