# NoiseGate

Small local app that removes steady background noise from one WAV or MP3 file and writes a cleaned copy. The file you pick is never modified. A page opens in your browser. Processing stays on this computer.

## Install and start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m noisegate
```

Python 3.11 or newer. The command prints a local address, `http://127.0.0.1:<port>/`, and opens it in the browser.

MP3 files are decoded and encoded with the ffmpeg binary installed by the Python packages. WAV files keep their sample rate, channel count, and PCM subtype.

## Use

1. **Datei wählen** — pick one `.wav` or `.mp3` file.
2. **Zielordner** — pick the folder for the cleaned copy.
3. **Start** — writes `<name>_cleaned.wav` or `<name>_cleaned.mp3`.

If that name is already taken, the app uses `<name>_cleaned_2`, then `<name>_cleaned_3`, and so on. It does not overwrite an existing file.

MP3 output is a new encode at about the original bitrate, not a bit-exact copy of the source frames.

## Denoiser

Noise reduction uses [noisereduce](https://github.com/timsainb/noisereduce) stationary spectral gating. The noise profile is the quietest half-second of the file.

It handles steady room hum, hiss, and fan noise well when the recording has a quieter moment (a pause, a breath, a gap before speech).

It handles these poorly:

- Noise that changes, such as traffic, other people talking, music, or clicks
- Recordings where the sound you want never drops, such as a constant tone or a drone, because that sound is treated as part of the noise
- Clips with no quieter moment, and clips shorter than 256 samples
- Already clean audio, which can sound slightly dull or watery

The whole file is loaded into memory, so long recordings take longer and need more RAM.
