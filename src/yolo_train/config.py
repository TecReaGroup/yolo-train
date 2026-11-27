"""Application configuration loaded from TOML and environment variables."""

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ENVIRONMENT = "development"
DEFAULT_LOG_LEVEL = "INFO"
PROJECT_DIRECTORY = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_DIRECTORY / "config" / "config.toml"
LOG_LEVELS = ("DEBUG", "PERF", "INFO", "WARNING", "ERROR", "CRITICAL")


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime settings."""

    environment: str = DEFAULT_ENVIRONMENT
    log_level: str = DEFAULT_LOG_LEVEL
    input_dir: Path = PROJECT_DIRECTORY / "data" / "input"
    input_video: Path = PROJECT_DIRECTORY / "data" / "input.mp4"
    output_video_folder: Path = PROJECT_DIRECTORY / "data" / "video_output"
    video_model: Path | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        """Load TOML settings with environment variable overrides."""
        config = {}
        if CONFIG_PATH.exists():
            with CONFIG_PATH.open("rb") as config_file:
                config = tomllib.load(config_file)
        configured_level = config.get("logging", {}).get("level", DEFAULT_LOG_LEVEL)
        input_dir = config.get("dataset", {}).get("input_dir", "data/input")
        if not isinstance(input_dir, str) or not input_dir.strip():
            raise ValueError("dataset.input_dir must be a non-empty path string")
        log_level = os.getenv("LOG_LEVEL", configured_level)
        video = config.get("video", {})
        def video_path(key: str, default: str) -> Path:
            """Read a video path relative to the project root unless absolute."""
            value = video.get(key, default)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"video.{key} must be a non-empty path string")
            return PROJECT_DIRECTORY / value

        if not isinstance(log_level, str) or log_level.upper() not in LOG_LEVELS:
            raise ValueError(f"logging.level must be one of {', '.join(LOG_LEVELS)}")
        return cls(
            environment=os.getenv("APP_ENV", DEFAULT_ENVIRONMENT),
            log_level=log_level.upper(),
            input_dir=(PROJECT_DIRECTORY / input_dir).resolve(),
            input_video=video_path("input_video", "data/input.mp4"),
            output_video_folder=video_path("output_video_folder", "data/video_output"),
            video_model=video_path("model", "") if "model" in video else None,
        )
