"""Stage 5: Pipe rendered RGB frames to ffmpeg and mux with original audio."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from stages.transcribe import get_audio_duration


def find_ffmpeg_executable() -> str:
    """Return system ffmpeg path if available, else bundled imageio-ffmpeg binary."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "ffmpeg executable not found on PATH and imageio-ffmpeg is unavailable."
        ) from exc


def get_media_duration(media_path: str | Path) -> float:
    """Inspect video or audio duration in seconds via PyAV."""
    import av

    with av.open(str(media_path)) as container:
        if container.duration is not None:
            return float(container.duration) / 1_000_000.0
        for stream in container.streams:
            if stream.duration is not None and stream.time_base is not None:
                return float(stream.duration * stream.time_base)
    raise RuntimeError(f"Could not read duration for {media_path}")


def compose_video(
    frames: Iterable[np.ndarray],
    audio_path: str | Path,
    out_path: str | Path,
    width: int,
    height: int,
    fps: int = 30,
    duration: Optional[float] = None,
) -> Path:
    """Encode RGB24 frames via ffmpeg H.264 + AAC and mux with audio_path."""
    audio_file = Path(audio_path)
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if width % 2 != 0 or height % 2 != 0:
        raise ValueError(f"Video dimensions must be even for yuv420p, got {width}x{height}")

    target_duration = duration if duration is not None else get_audio_duration(audio_file)
    ffmpeg_exe = find_ffmpeg_executable()

    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-i",
        str(audio_file),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-t",
        f"{target_duration:.6f}",
        "-movflags",
        "+faststart",
        str(out_file),
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None

    frame_count = 0
    try:
        for frame in frames:
            if frame.shape != (height, width, 3) or frame.dtype != np.uint8:
                raise ValueError(
                    f"Expected uint8 RGB frame ({height}, {width}, 3), got {frame.shape} {frame.dtype}"
                )
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            frame_count += 1
    except BrokenPipeError:
        pass
    finally:
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass
            proc.stdin = None

    stdout_data, stderr_data = proc.communicate()
    if proc.returncode != 0:
        err_tail = stderr_data.decode("utf-8", errors="replace")[-2000:]
        raise RuntimeError(
            f"ffmpeg exited with code {proc.returncode} after {frame_count} frames:\n{err_tail}"
        )

    if not out_file.exists() or out_file.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg produced empty or missing output: {out_file}")

    return out_file
