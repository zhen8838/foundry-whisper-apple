"""Decode a 16 kHz WAV window or read a precomputed Whisper log-mel."""

import wave

import numpy as np
import torch

from model import MEL_SHAPE


def log_mel(samples):
    samples = np.pad(samples, (0, 480000 - samples.size), mode="constant")
    centered = np.pad(samples, (200, 200), mode="reflect")
    window = np.hanning(401)[:-1].astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(centered, 400)[::160][:3000]
    power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    scale = np.log(6.4) / 27
    mel_edges = np.linspace(0, 15 + np.log(8) / scale, 130)
    hz = np.where(mel_edges >= 15, 1000 * np.exp((mel_edges - 15) * scale), mel_edges * (200 / 3))
    fft = np.linspace(0, 8000, 201)
    lo, mid, hi = hz[:-2, None], hz[1:-1, None], hz[2:, None]
    filters = np.maximum(0, np.minimum((fft - lo) / (mid - lo), (hi - fft) / (hi - mid))) * (2 / (hi - lo))
    log = np.log10(np.maximum(filters @ power.T, 1e-10))
    return ((np.maximum(log, log.max() - 8.0) + 4) / 4).astype(np.float16).reshape(MEL_SHAPE)


def read_wav_mel(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (1, 16000, 2):
            raise ValueError("expected a 16 kHz mono PCM16 WAV")
        nframes = wav.getnframes()
        if not 0 < nframes <= 480000:
            raise ValueError("expected one WAV window of at most 30 seconds")
        samples = np.frombuffer(wav.readframes(nframes), dtype="<i2").astype(np.float32) / 32768
    return mel_tensor(log_mel(samples)), nframes


def read_mel(path):
    suffix = path.suffix.lower()
    if suffix == ".wav":
        mel, _ = read_wav_mel(path)
        return mel
    if suffix == ".npy":
        mel = np.load(path, allow_pickle=False)
    elif suffix == ".mel":
        mel = np.fromfile(path, dtype="<f2").reshape(MEL_SHAPE)
    else:
        raise ValueError("expected .wav, .npy or .mel")
    return mel_tensor(mel)


def mel_tensor(mel):
    if mel.shape != MEL_SHAPE or mel.dtype != np.float16 or not np.isfinite(mel).all():
        raise ValueError(f"expected finite fp16 mel of shape {MEL_SHAPE}")
    return torch.from_numpy(np.ascontiguousarray(mel))
