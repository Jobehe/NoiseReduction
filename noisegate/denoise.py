"""Write a denoised copy of one WAV or MP3 file.

The original file is only opened for reading. Steady noise (room hum, hiss)
is reduced with noisereduce's stationary spectral gate. The noise profile is
the quietest half-second of the recording, which is the library's intended
input when the foreground sound is not constant.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

# Shortest clip the spectral gate can usefully process (one small FFT window).
MIN_FRAMES = 256
_MAX_NAME_TRIES = 10_000


class DenoiseError(Exception):
    """Failure the window can show as a short message."""

    def __init__(self, user_message: str) -> None:
        super().__init__(user_message)
        self.user_message = user_message


def denoise_file(source: Path, output_dir: Path) -> Path:
    """Denoise `source` and write one new file into `output_dir`.

    Returns the path of the new file. Never overwrites an existing file and
    never writes to `source`.
    """
    source = Path(source)
    output_dir = Path(output_dir)
    extension = source.suffix.lower()
    if extension not in {".wav", ".mp3"}:
        raise DenoiseError("Fehler: Nur WAV- oder MP3-Dateien.")
    if not source.is_file():
        raise DenoiseError("Fehler: Die Datei wurde nicht gefunden.")
    if not output_dir.is_dir():
        raise DenoiseError("Fehler: Der Zielordner wurde nicht gefunden.")

    if extension == ".wav":
        samples, sample_rate, subtype = _read_wav(source)
    else:
        samples, sample_rate = _read_mp3(source)
        subtype = None

    cleaned = _reduce(samples, sample_rate)
    destination = reserve_output_path(output_dir, source.stem, extension)
    if destination.resolve() == source.resolve():
        destination.unlink(missing_ok=True)
        raise DenoiseError("Fehler: Die Datei konnte nicht geschrieben werden.")

    try:
        if subtype is None:
            _write_mp3(destination, cleaned, sample_rate, source)
        else:
            _write_wav(destination, cleaned, sample_rate, subtype)
        if destination.stat().st_size == 0:
            raise DenoiseError("Fehler: Die Datei konnte nicht geschrieben werden.")
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return destination


def reserve_output_path(directory: Path, stem: str, extension: str) -> Path:
    """Create an empty file with a free `<stem>_cleaned` name and return it."""
    for index in range(1, _MAX_NAME_TRIES + 1):
        if index == 1:
            name = f"{stem}_cleaned{extension}"
        else:
            name = f"{stem}_cleaned_{index}{extension}"
        path = directory / name
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            continue
        except OSError as exc:
            raise DenoiseError("Fehler: Die Datei konnte nicht geschrieben werden.") from exc
        else:
            os.close(fd)
            return path
    raise DenoiseError("Fehler: Zu viele Dateien mit diesem Namen.")


def _reduce(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    import noisereduce as nr

    if samples.ndim != 2 or samples.shape[1] < 1:
        raise DenoiseError("Fehler: Die Datei konnte nicht gelesen werden.")
    frames, channels = samples.shape
    if sample_rate <= 0 or frames < MIN_FRAMES:
        raise DenoiseError("Fehler: Die Datei ist zu kurz.")
    if not np.isfinite(samples).all():
        raise DenoiseError("Fehler: Die Datei konnte nicht gelesen werden.")

    n_fft = _choose_n_fft(frames)
    mixed = samples.mean(axis=1) if channels > 1 else samples[:, 0]
    noise_clip = _quietest_clip(mixed, sample_rate, n_fft)
    freq_hz, time_ms = _mask_smoothing(sample_rate, n_fft)
    if channels == 1:
        waveform = np.ascontiguousarray(samples[:, 0], dtype=np.float32)
    else:
        waveform = np.ascontiguousarray(samples.T, dtype=np.float32)

    try:
        reduced = nr.reduce_noise(
            y=waveform,
            y_noise=noise_clip,
            sr=sample_rate,
            stationary=True,
            prop_decrease=1.0,
            n_std_thresh_stationary=1.5,
            n_fft=n_fft,
            freq_mask_smooth_hz=freq_hz,
            time_mask_smooth_ms=time_ms,
            use_tqdm=False,
            n_jobs=1,
            use_torch=False,
        )
    except (ValueError, RuntimeError) as exc:
        raise DenoiseError("Fehler: Die Datei konnte nicht verarbeitet werden.") from exc

    return _match_layout(np.asarray(reduced), frames, channels)


def _choose_n_fft(frames: int) -> int:
    limit = min(1024, frames)
    n_fft = 256
    while n_fft * 2 <= limit:
        n_fft *= 2
    return n_fft


def _mask_smoothing(sample_rate: int, n_fft: int) -> tuple[int, int]:
    """Keep noisereduce's default smoothing when the sample rate allows it."""
    bin_hz = sample_rate / (n_fft / 2)
    freq_hz = 500 if 500 >= bin_hz else int(bin_hz) + 1
    frame_ms = ((n_fft // 4) / sample_rate) * 1000
    time_ms = 50 if 50 >= frame_ms else int(frame_ms) + 1
    return int(freq_hz), int(time_ms)


def _quietest_clip(mono: np.ndarray, sample_rate: int, n_fft: int) -> np.ndarray:
    """Return the quietest half-second as the stationary noise profile."""
    window = max(int(sample_rate * 0.5), n_fft)
    frames = int(mono.shape[0])
    if window >= frames:
        return np.ascontiguousarray(mono, dtype=np.float32)

    hop = max(window // 4, 1)
    power = np.square(mono, dtype=np.float64)
    cumulative = np.empty(frames + 1, dtype=np.float64)
    cumulative[0] = 0.0
    np.cumsum(power, out=cumulative[1:])
    best_start = 0
    best_energy = float("inf")
    for start in range(0, frames - window + 1, hop):
        energy = float(cumulative[start + window] - cumulative[start])
        if energy < best_energy:
            best_energy = energy
            best_start = start
    clip = mono[best_start : best_start + window]
    return np.ascontiguousarray(clip, dtype=np.float32)


def _match_layout(reduced: np.ndarray, frames: int, channels: int) -> np.ndarray:
    if channels == 1:
        audio = np.reshape(np.asarray(reduced, dtype=np.float32), -1)[:, None]
    else:
        audio = np.asarray(reduced, dtype=np.float32)
        if audio.ndim != 2 or audio.shape[0] != channels:
            raise DenoiseError("Fehler: Die Datei konnte nicht verarbeitet werden.")
        audio = np.ascontiguousarray(audio.T)

    if audio.shape[0] > frames:
        audio = audio[:frames]
    elif audio.shape[0] < frames:
        pad = np.zeros((frames - audio.shape[0], channels), dtype=np.float32)
        audio = np.concatenate([audio, pad], axis=0)

    np.nan_to_num(audio, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
    np.clip(audio, -1.0, 1.0, out=audio)
    if channels == 1:
        return np.ascontiguousarray(audio[:, 0])
    return np.ascontiguousarray(audio)


def _read_wav(path: Path) -> tuple[np.ndarray, int, str]:
    try:
        data, sample_rate = sf.read(str(path), always_2d=True, dtype="float32")
        info = sf.info(str(path))
    except sf.LibsndfileError as exc:
        raise DenoiseError("Fehler: Die Datei konnte nicht gelesen werden.") from exc
    subtype = info.subtype if info.subtype else "PCM_16"
    return data, int(sample_rate), subtype


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int, subtype: str) -> None:
    available = sf.available_subtypes("WAV")
    if subtype not in available:
        subtype = "PCM_16"
    try:
        sf.write(str(path), samples, sample_rate, format="WAV", subtype=subtype)
    except (sf.LibsndfileError, OSError) as exc:
        raise DenoiseError("Fehler: Die Datei konnte nicht geschrieben werden.") from exc


def _read_mp3(path: Path) -> tuple[np.ndarray, int]:
    with tempfile.TemporaryDirectory(prefix="noisegate-") as tmp:
        decoded = Path(tmp) / "decoded.wav"
        _run_ffmpeg(
            ["-i", str(path), "-acodec", "pcm_f32le", "-y", str(decoded)],
            "Fehler: Die Datei konnte nicht gelesen werden.",
        )
        try:
            data, sample_rate = sf.read(str(decoded), always_2d=True, dtype="float32")
        except sf.LibsndfileError as exc:
            raise DenoiseError("Fehler: Die Datei konnte nicht gelesen werden.") from exc
    if sample_rate <= 0 or data.size == 0:
        raise DenoiseError("Fehler: Die Datei konnte nicht gelesen werden.")
    return data, int(sample_rate)


def _write_mp3(
    path: Path,
    samples: np.ndarray,
    sample_rate: int,
    source: Path,
) -> None:
    bitrate = _mp3_bitrate(source)
    with tempfile.TemporaryDirectory(prefix="noisegate-") as tmp:
        wav_path = Path(tmp) / "cleaned.wav"
        sf.write(str(wav_path), samples, sample_rate, format="WAV", subtype="FLOAT")
        _run_ffmpeg(
            [
                "-i",
                str(wav_path),
                "-i",
                str(source),
                "-map",
                "0:a:0",
                "-map_metadata",
                "1",
                "-vn",
                "-codec:a",
                "libmp3lame",
                "-b:a",
                bitrate,
                "-y",
                str(path),
            ],
            "Fehler: Die Datei konnte nicht geschrieben werden.",
        )


def _mp3_bitrate(path: Path) -> str:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return "192k"
    completed = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=bit_rate",
            "-show_entries",
            "format=bit_rate",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return "192k"
    try:
        payload = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError:
        return "192k"

    candidates: list[object] = []
    streams = payload.get("streams") or []
    if streams and isinstance(streams[0], dict):
        candidates.append(streams[0].get("bit_rate"))
    fmt = payload.get("format") or {}
    if isinstance(fmt, dict):
        candidates.append(fmt.get("bit_rate"))
    for value in candidates:
        try:
            bits_per_second = int(str(value))
        except (TypeError, ValueError):
            continue
        if bits_per_second > 0:
            kbps = max(32, min(320, int(round(bits_per_second / 1000))))
            return f"{kbps}k"
    return "192k"


def _run_ffmpeg(args: list[str], fail_message: str) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise DenoiseError("Fehler: Für MP3 wird ffmpeg benötigt.")
    try:
        completed = subprocess.run(
            [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", *args],
            capture_output=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise DenoiseError("Fehler: Für MP3 wird ffmpeg benötigt.") from exc
    if completed.returncode != 0:
        raise DenoiseError(fail_message)
