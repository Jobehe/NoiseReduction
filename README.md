# NoiseGate

Small Linux desktop app that removes steady background noise from one WAV or MP3 file and writes a cleaned copy. The file you pick is never modified.

The window labels are German. Processing stays on this computer.

## Requirements

- Python 3.11 or newer
- Tk, the window toolkit (`python3-tk` on Debian and Ubuntu)
- ffmpeg, for MP3 files (WAV files do not need it)

## Install

```bash
sudo apt install python3-tk python3-venv ffmpeg
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Start

From this directory, with the virtual environment active:

```bash
python -m noisegate
```

## Use

1. **Datei wählen** — pick one `.wav` or `.mp3` file.
2. **Zielordner** — pick the folder for the cleaned copy.
3. **Start** — writes `<name>_cleaned.wav` or `<name>_cleaned.mp3`.

If that name is already taken, the app uses `<name>_cleaned_2`, then `<name>_cleaned_3`, and so on. It does not overwrite an existing file.

WAV input is written as WAV, keeping the original sample rate, channel count, and PCM subtype when the file is a normal WAV. MP3 input is written as MP3 at about the original bitrate. MP3 output is a new encode, not a bit-exact copy of the source frames.

## Denoiser

Noise reduction uses [noisereduce](https://github.com/timsainb/noisereduce) stationary spectral gating. The noise profile is the quietest half-second of the file.

It handles steady room hum, hiss, and fan noise well when the recording has a quieter moment (a pause, a breath, a gap before speech).

It handles these poorly:

- Noise that changes, such as traffic, other people talking, music, or clicks
- Recordings where the sound you want never drops, such as a constant tone or a drone, because that sound is treated as part of the noise
- Clips with no quieter moment, and clips shorter than 256 samples
- Already clean audio, which can sound slightly dull or watery

The whole file is loaded into memory, so long recordings take longer and need more RAM.
