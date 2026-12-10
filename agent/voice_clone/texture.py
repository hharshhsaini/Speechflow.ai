"""
Recording "texture" for cloned voices: the tonal balance and faint room/tape
noise of the reference recording, so synthesized speech sounds like it was
captured the same way instead of studio-clean.

    profile  measured once from the reference recording (stored as <name>.texture.npz):
             long-term speech spectrum, noise spectrum in the pauses, speech-to-noise ratio
    eq       per voice: reference speech spectrum minus our own synthesized spectrum
    apply    EQ the rendered chunk, then lay the shaped noise under all of it
             (pauses included, so silence sounds like the room, not digital zero)
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
from scipy.signal import welch

SR = 24000
NPERSEG = 2048
_FRAME = 480  # 20 ms


def texture_path(refs_dir: str, name: str) -> str:
    return os.path.join(refs_dir, f"{name}.texture.npz")


def _frames_db(audio: np.ndarray) -> np.ndarray:
    n = len(audio) // _FRAME
    if n == 0:
        return np.zeros(0)
    fr = audio[: n * _FRAME].reshape(n, _FRAME)
    return 20 * np.log10(np.sqrt(np.mean(fr ** 2, axis=1)) + 1e-9)


def _split_speech_noise(audio: np.ndarray):
    db = _frames_db(audio)
    floor, top = np.percentile(db, 10), np.percentile(db, 90)
    thr = floor + 0.35 * (top - floor)
    speech_mask = db > thr
    noise_mask = db < floor + 0.15 * (top - floor)
    n = len(db)
    fr = audio[: n * _FRAME].reshape(n, _FRAME)
    return fr[speech_mask].ravel(), fr[noise_mask].ravel(), top - floor


def ltas_db(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Long-term average spectrum (dB) of the speech-active part of `audio`."""
    speech, _, _ = _split_speech_noise(audio)
    if len(speech) < NPERSEG:
        speech = audio
    f, p = welch(speech, SR, nperseg=NPERSEG)
    return f, 10 * np.log10(p + 1e-14)


def build_profile(audio: np.ndarray) -> dict:
    """Measure a reference recording (mono float32, 24 kHz)."""
    speech, noise, snr = _split_speech_noise(audio)
    f, ps = welch(speech, SR, nperseg=NPERSEG)
    _, pn = welch(noise if len(noise) >= NPERSEG else audio, SR, nperseg=NPERSEG)
    return {"freqs": f, "speech_db": 10 * np.log10(ps + 1e-14),
            "noise_db": 10 * np.log10(pn + 1e-14), "snr_db": np.float64(snr)}


def save_profile(path: str, profile: dict):
    np.savez(path, **profile)


def load_profile(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _smooth_octave(f: np.ndarray, db: np.ndarray, frac: float = 1 / 3) -> np.ndarray:
    out = np.empty_like(db)
    for i, fc in enumerate(f):
        if fc <= 0:
            out[i] = db[i]
            continue
        lo, hi = fc * 2 ** (-frac / 2), fc * 2 ** (frac / 2)
        m = (f >= lo) & (f <= hi)
        out[i] = db[m].mean() if m.any() else db[i]
    return out


def build_eq(profile: dict, synth_audio: np.ndarray, max_db: float = 15.0) -> np.ndarray:
    """EQ curve (dB per profile frequency) that maps our synthesized voice onto the
    reference recording's tonal balance. Loudness-neutral around 300 Hz - 3 kHz."""
    f = profile["freqs"]
    _, synth = ltas_db(synth_audio)
    diff = _smooth_octave(f, profile["speech_db"]) - _smooth_octave(f, synth)
    band = (f >= 300) & (f <= 3000)
    diff = diff - diff[band].mean()
    diff[f < 60] = np.minimum(diff[f < 60], 0)  # never boost sub-bass rumble
    return np.clip(diff, -max_db * 2, max_db)


def apply(audio: np.ndarray, profile: dict, eq_db: Optional[np.ndarray],
          rng: np.random.Generator, noise_gain_db: float = 0.0, add_noise: bool = True) -> np.ndarray:
    if audio.size == 0:
        return audio
    f = profile["freqs"]
    n = len(audio)
    nfft = 1 << int(np.ceil(np.log2(n + 1)))
    bins = np.fft.rfftfreq(nfft, 1 / SR)
    speech_level = np.percentile(_frames_db(audio), 90) if n >= _FRAME else -20.0
    if eq_db is not None:
        gain = 10 ** (np.interp(bins, f, eq_db) / 20)
        audio = np.fft.irfft(np.fft.rfft(audio, nfft) * gain, nfft)[:n].astype(np.float32)
    if not add_noise:
        return audio
    # Shaped noise at the reference's speech-to-noise ratio, relative to this chunk's speech level.
    shape = 10 ** (np.interp(bins, f, profile["noise_db"]) / 20)
    noise = np.fft.irfft(np.fft.rfft(rng.standard_normal(nfft)) * shape, nfft)[:n]
    noise_rms = np.sqrt(np.mean(noise ** 2)) or 1.0
    target = 10 ** ((speech_level - float(profile["snr_db"]) + noise_gain_db) / 20)
    # frame RMS p90 is above the long-term level; this keeps noise at the measured floor
    audio = audio + (noise / noise_rms * target).astype(np.float32)
    return audio.astype(np.float32)
