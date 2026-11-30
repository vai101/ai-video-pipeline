from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


class MediaExtractionError(RuntimeError):
    """Raised when input media is corrupted or lacks an audio stream."""


@dataclass(frozen=True)
class VideoMetadata:
    duration_sec: float
    width: int
    height: int
    fps: float
    has_audio: bool


@dataclass(frozen=True)
class AudioChunkSpec:
    index: int
    start_sec: float
    end_sec: float
    local_path: Path


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str == "0/0":
        return 30.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        den_f = float(den)
        return round(float(num) / den_f, 3) if den_f else 30.0
    return float(rate_str)


def ffprobe_video(video_path: Path) -> VideoMetadata:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise MediaExtractionError(f"ffprobe failed: {proc.stderr.strip()}")

    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if not video_stream:
        raise MediaExtractionError("Uploaded file contains no video stream.")
    if not audio_stream:
        raise MediaExtractionError("Uploaded video contains no audio stream to transcribe.")

    duration = float(
        data.get("format", {}).get("duration")
        or video_stream.get("duration")
        or 0.0
    )
    if duration <= 0.1:
        raise MediaExtractionError("Video duration is invalid or too short (< 0.1s).")

    return VideoMetadata(
        duration_sec=round(duration, 3),
        width=int(video_stream.get("width", 1920)),
        height=int(video_stream.get("height", 1080)),
        fps=_parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate")),
        has_audio=True,
    )


def extract_16k_mono_wav(video_path: Path, wav_path: Path) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(video_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        str(wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise MediaExtractionError(f"Audio extraction failed: {proc.stderr[-500:]}")
    return wav_path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def detect_silence_midpoints(
    wav_path: Path,
    noise_db: str = "-30dB",
    min_silence_sec: float = 0.35,
) -> list[float]:
    """Run FFmpeg silencedetect and return midpoints of each detected pause."""
    cmd = [
        "ffmpeg",
        "-i", str(wav_path),
        "-af", f"silencedetect=noise={noise_db}:d={min_silence_sec}",
        "-f", "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    stderr = proc.stderr

    starts = [float(m) for m in re.findall(r"silence_start:\s*([0-9.]+)", stderr)]
    ends = [float(m) for m in re.findall(r"silence_end:\s*([0-9.]+)", stderr)]

    midpoints: list[float] = []
    for s, e in zip(starts, ends):
        if e > s:
            midpoints.append(round((s + e) / 2.0, 3))
    return midpoints


def plan_chunks(
    duration_sec: float,
    silence_midpoints: list[float],
    target_sec: float = 24.0,
    max_sec: float = 28.0,
    min_sec: float = 8.0,
) -> list[tuple[float, float]]:
    """
    Partition [0, duration_sec] into chunks that break cleanly on pauses
    while guaranteeing every chunk stays <= max_sec (critical for Sarvam's 30s limit).
    """
    if duration_sec <= max_sec:
        return [(0.0, round(duration_sec, 3))]

    windows: list[tuple[float, float]] = []
    cursor = 0.0

    while cursor < duration_sec - 0.05:
        remaining = duration_sec - cursor
        if remaining <= max_sec:
            windows.append((round(cursor, 3), round(duration_sec, 3)))
            break

        earliest = cursor + min_sec
        latest = min(cursor + max_sec, duration_sec)
        ideal = cursor + target_sec

        candidates = [t for t in silence_midpoints if earliest <= t <= latest]
        if candidates:
            # Prefer the silence midpoint closest to our target duration
            split_at = min(candidates, key=lambda t: abs(t - ideal))
        else:
            # No pause detected; hard split at max_sec to respect API caps
            split_at = latest

        windows.append((round(cursor, 3), round(split_at, 3)))
        cursor = split_at

    return windows


def slice_wav_chunks(
    wav_path: Path,
    out_dir: Path,
    windows: list[tuple[float, float]],
) -> list[AudioChunkSpec]:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs: list[AudioChunkSpec] = []

    for idx, (start_sec, end_sec) in enumerate(windows):
        chunk_path = out_dir / f"chunk_{idx:04d}.wav"
        cmd = [
            "ffmpeg",
            "-y",
            "-ss", f"{start_sec:.3f}",
            "-to", f"{end_sec:.3f}",
            "-i", str(wav_path),
            "-c", "copy",
            str(chunk_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise MediaExtractionError(f"Chunk {idx} slice failed: {proc.stderr[-300:]}")
        specs.append(
            AudioChunkSpec(
                index=idx,
                start_sec=start_sec,
                end_sec=end_sec,
                local_path=chunk_path,
            )
        )
    return specs