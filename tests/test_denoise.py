"""Checks for the denoiser, output names, and the window labels."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from noisegate.app import CHOOSE_FILE, CHOOSE_FOLDER, START, NoiseApp
from noisegate.denoise import DenoiseError, denoise_file, reserve_output_path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tone_amp(samples: np.ndarray, sample_rate: int, frequency: float) -> float:
    times = np.arange(samples.shape[0]) / sample_rate
    reference = np.sin(2 * np.pi * frequency * times)
    return abs(float(np.dot(samples, reference) / np.dot(reference, reference)))


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples))))


def _write_speech_like_wav(path: Path, sample_rate: int = 16000) -> np.ndarray:
    """Three seconds: hum and hiss, with a louder tone only in the middle second."""
    frames = sample_rate * 3
    times = np.arange(frames) / sample_rate
    rng = np.random.default_rng(1)
    hiss = rng.normal(0, 0.04, frames).astype(np.float32)
    hum = (0.1 * np.sin(2 * np.pi * 50 * times)).astype(np.float32)
    voice = np.zeros(frames, dtype=np.float32)
    burst = times[sample_rate : 2 * sample_rate]
    voice[sample_rate : 2 * sample_rate] = (
        0.3 * np.sin(2 * np.pi * 880 * burst) + 0.15 * np.sin(2 * np.pi * 1760 * burst)
    ).astype(np.float32)
    mixed = (hiss + hum + voice).astype(np.float32)
    sf.write(str(path), mixed, sample_rate, subtype="PCM_16")
    return mixed


class DenoiseTests(unittest.TestCase):
    def test_wav_copy_reduces_steady_noise_and_keeps_original(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "interview.wav"
            original = _write_speech_like_wav(source)
            before = _sha256(source)

            destination = denoise_file(source, root)

            self.assertEqual(before, _sha256(source))
            self.assertEqual(destination.name, "interview_cleaned.wav")
            self.assertNotEqual(destination.resolve(), source.resolve())

            cleaned, sample_rate = sf.read(str(destination), always_2d=False)
            info = sf.info(str(destination))
            self.assertEqual(sample_rate, 16000)
            self.assertEqual(info.subtype, "PCM_16")
            self.assertEqual(cleaned.shape[0], original.shape[0])
            self.assertEqual(info.channels, 1)

            noise = slice(0, sample_rate // 2)
            self.assertLess(_rms(cleaned[noise]), _rms(original[noise]) * 0.55)
            self.assertLess(
                _tone_amp(cleaned[noise], sample_rate, 50),
                _tone_amp(original[noise], sample_rate, 50) * 0.45,
            )
            voice = slice(sample_rate, 2 * sample_rate)
            correlation = np.corrcoef(cleaned[voice], original[voice])[0, 1]
            self.assertGreater(correlation, 0.75)

    def test_existing_name_is_left_in_place(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "talk.wav"
            _write_speech_like_wav(source)
            taken = root / "talk_cleaned.wav"
            taken.write_bytes(b"keep-me")
            also_taken = root / "talk_cleaned_2.wav"
            also_taken.write_bytes(b"keep-two")

            destination = denoise_file(source, root)

            self.assertEqual(taken.read_bytes(), b"keep-me")
            self.assertEqual(also_taken.read_bytes(), b"keep-two")
            self.assertEqual(destination.name, "talk_cleaned_3.wav")
            self.assertGreater(destination.stat().st_size, 0)

    def test_reserve_output_path_uses_cleaned_then_a_number(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = reserve_output_path(root, "clip", ".wav")
            second = reserve_output_path(root, "clip", ".wav")
            self.assertEqual(first.name, "clip_cleaned.wav")
            self.assertEqual(second.name, "clip_cleaned_2.wav")
            self.assertTrue(first.is_file())
            self.assertTrue(second.is_file())

    def test_rejects_other_types_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "song.flac"
            source.write_bytes(b"not audio")
            output = root / "out"
            output.mkdir()
            with self.assertRaises(DenoiseError) as caught:
                denoise_file(source, output)
            self.assertIn("WAV", caught.exception.user_message)
            self.assertEqual(list(output.iterdir()), [])

    def test_corrupt_wav_leaves_no_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "broken.wav"
            source.write_bytes(b"this is not a wav" * 20)
            before = _sha256(source)
            output = root / "out"
            output.mkdir()
            with self.assertRaises(DenoiseError):
                denoise_file(source, output)
            self.assertEqual(_sha256(source), before)
            self.assertEqual(list(output.iterdir()), [])

    def test_missing_output_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "talk.wav"
            source.write_bytes(b"unused")
            with self.assertRaises(DenoiseError) as caught:
                denoise_file(source, root / "missing")
            self.assertIn("Zielordner", caught.exception.user_message)
            self.assertEqual(_sha256(source), hashlib.sha256(b"unused").hexdigest())

    def test_short_wav_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "tiny.wav"
            sf.write(str(source), np.zeros(100, dtype=np.float32), 16000, subtype="PCM_16")
            output = root / "out"
            output.mkdir()
            with self.assertRaises(DenoiseError) as caught:
                denoise_file(source, output)
            self.assertIn("kurz", caught.exception.user_message)
            self.assertEqual(list(output.iterdir()), [])

    def test_stereo_wav_keeps_two_channels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "stereo.wav"
            rng = np.random.default_rng(2)
            frames = 16000
            left = rng.normal(0, 0.05, frames).astype(np.float32)
            right = rng.normal(0, 0.05, frames).astype(np.float32)
            left[4000:12000] += (
                0.25 * np.sin(2 * np.pi * 440 * np.arange(8000) / 16000)
            ).astype(np.float32)
            sf.write(str(source), np.column_stack([left, right]), 16000, subtype="PCM_24")
            before = _sha256(source)

            destination = denoise_file(source, root)

            self.assertEqual(_sha256(source), before)
            info = sf.info(str(destination))
            cleaned, sample_rate = sf.read(str(destination), always_2d=True)
            self.assertEqual(sample_rate, 16000)
            self.assertEqual(info.channels, 2)
            self.assertEqual(info.subtype, "PCM_24")
            self.assertEqual(cleaned.shape, (frames, 2))
            correlation = np.corrcoef(cleaned[4000:12000, 0], left[4000:12000])[0, 1]
            self.assertGreater(correlation, 0.7)

    def test_mp3_round_trip_keeps_format_and_original(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "notes.mp3"
            _make_mp3(source)
            before = _sha256(source)
            output = root / "out"
            output.mkdir()

            destination = denoise_file(source, output)

            self.assertEqual(_sha256(source), before)
            self.assertEqual(destination.name, "notes_cleaned.mp3")
            self.assertEqual(list(output.iterdir()), [destination])
            probed = _ffprobe(destination)
            stream = probed["streams"][0]
            self.assertEqual(stream["codec_name"], "mp3")
            self.assertEqual(int(stream["sample_rate"]), 44100)
            self.assertEqual(int(stream["channels"]), 1)
            bitrate = int(stream["bit_rate"])
            self.assertGreater(bitrate, 100_000)
            self.assertLess(bitrate, 160_000)
            duration = float(probed["format"]["duration"])
            self.assertAlmostEqual(duration, 2.0, delta=0.25)


class AppTests(unittest.TestCase):
    def test_window_uses_german_labels_and_reports_fertig(self) -> None:
        import tkinter as tk

        with tempfile.TemporaryDirectory() as tmp:
            root_dir = Path(tmp)
            source = root_dir / "clip.wav"
            _write_speech_like_wav(source)
            output = root_dir / "out"
            output.mkdir()

            window = tk.Tk()
            try:
                app = NoiseApp(window)
                labels = _button_texts(window)
                self.assertIn(CHOOSE_FILE, labels)
                self.assertIn(CHOOSE_FOLDER, labels)
                self.assertIn(START, labels)
                self.assertEqual(window.title(), "Rauschreduzierung")

                app.start()
                self.assertEqual(app.status.get(), "Bitte eine Datei wählen.")

                app.input_path = source
                app.start()
                self.assertEqual(app.status.get(), "Bitte einen Zielordner wählen.")

                app.output_dir = output
                app.start()
                deadline = time.time() + 30

                def _wait_until_done() -> None:
                    if not app._running or time.time() > deadline:
                        window.quit()
                        return
                    window.after(50, _wait_until_done)

                window.after(50, _wait_until_done)
                window.mainloop()
                self.assertFalse(app._running)
                self.assertEqual(app.status.get(), "Fertig: clip_cleaned.wav")
                self.assertTrue((output / "clip_cleaned.wav").is_file())
                self.assertEqual(app.start_button.instate(["!disabled"]), True)
            finally:
                window.destroy()


def _button_texts(widget) -> list[str]:
    import tkinter as tk
    from tkinter import ttk

    found: list[str] = []
    if isinstance(widget, (tk.Button, ttk.Button)):
        found.append(str(widget.cget("text")))
    for child in widget.winfo_children():
        found.extend(_button_texts(child))
    return found


def _make_mp3(path: Path) -> None:
    completed = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=1000:duration=2:sample_rate=44100",
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=color=white:duration=2:sample_rate=44100:amplitude=0.15",
            "-filter_complex",
            "[0:a]volume=0.2[s];[1:a]volume=0.4[n];[n][s]amix=inputs=2:duration=longest",
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "128k",
            str(path),
        ],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.decode("utf-8", errors="replace"))


def _ffprobe(path: Path) -> dict:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name,sample_rate,channels,bit_rate",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr)
    return json.loads(completed.stdout)


if __name__ == "__main__":
    unittest.main()
