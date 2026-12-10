"""
Soft inhalations laid into the pauses of rendered speech, so long-form
narration sounds like someone breathing between thoughts instead of a model
switching on and off.

Breaths are synthesized, not sampled: shaped noise with a few broad vocal-tract
resonances and an inhale envelope, varied every time so no two are identical.
(Breaths in real discourse recordings sit only a few dB above the room noise,
so cutting them out gives mostly hiss.)

    breathe(audio, pauses, level_db, rng)
        pauses    (start, end) sample ranges that are silent in `audio`
        level_db  breath loudness relative to the speech's loud frames (e.g. -24)
"""
from __future__ import annotations

import numpy as np

SR = 24000
_FRAME = 480


def _speech_level_db(audio: np.ndarray) -> float:
    n = len(audio) // _FRAME
    if n == 0:
        return -20.0
    fr = audio[: n * _FRAME].reshape(n, _FRAME)
    db = 20 * np.log10(np.sqrt(np.mean(fr ** 2, axis=1)) + 1e-9)
    return float(np.percentile(db, 90))


def inhale(duration: float, rng: np.random.Generator) -> np.ndarray:
    """One inhalation, unit RMS at its loudest part."""
    n = max(256, int(duration * SR))
    nfft = 1 << int(np.ceil(np.log2(n)))
    f = np.fft.rfftfreq(nfft, 1 / SR)
    spec = np.fft.rfft(rng.standard_normal(nfft))
    fs = np.maximum(f, 20.0)
    gain = fs ** -0.5                                         # pinkish
    gain *= 1 / (1 + (220 / fs) ** 4)                         # no rumble
    gain *= 1 / (1 + (fs / 3200) ** 3)                        # warm, not hissy
    for centre, width, boost in ((rng.uniform(450, 700), 0.45, 2.2),
                                 (rng.uniform(1200, 1700), 0.35, 1.8),
                                 (rng.uniform(2300, 2900), 0.3, 1.4)):
        gain *= 1 + (boost - 1) * np.exp(-0.5 * (np.log(fs / centre) / width) ** 2)
    x = np.fft.irfft(spec * gain, nfft)[:n]
    # Inhale envelope: slow swell, brief top, quicker release.
    t = np.linspace(0, 1, n)
    peak = rng.uniform(0.55, 0.75)
    rise = np.sin(0.5 * np.pi * np.clip(t / peak, 0, 1)) ** 2
    fall = np.cos(0.5 * np.pi * np.clip((t - peak) / (1 - peak), 0, 1)) ** 1.5
    env = np.where(t < peak, rise, fall)
    # slight airflow flutter
    k = max(1, n // 40)
    flutter = np.convolve(rng.standard_normal(n), np.ones(k) / k, mode="same")
    flutter /= np.max(np.abs(flutter)) or 1.0
    env *= 1 + 0.18 * flutter
    x *= env
    top = x[int(n * peak * 0.6): int(n * min(1.0, peak * 1.3))]
    rms = np.sqrt(np.mean(top ** 2)) if top.size else np.sqrt(np.mean(x ** 2))
    return (x / (rms or 1.0)).astype(np.float32)


def breathe(audio: np.ndarray, pauses: list, level_db: float, rng: np.random.Generator,
            long_pause: float = 0.65, short_pause: float = 0.4) -> np.ndarray:
    """Place a breath near the end of most long pauses and a few shorter ones,
    finishing just before the next phrase starts (that is when people inhale)."""
    if not pauses or not level_db:
        return audio
    level = 10 ** ((_speech_level_db(audio) + level_db) / 20)
    audio = audio.copy()
    for a, b in pauses:
        span = (b - a) / SR
        if b >= len(audio) and span < long_pause:
            continue
        if span >= long_pause:
            chance = 0.8
        elif span >= short_pause:
            chance = 0.22
        else:
            continue
        if rng.random() > chance:
            continue
        gap = rng.uniform(0.08, 0.16)               # breath ends this long before speech resumes
        dur = min(rng.uniform(0.32, 0.6), span - gap - 0.12)
        if dur < 0.2:
            continue
        loud = level * rng.uniform(0.7, 1.15) * (1.0 if span >= long_pause else 0.75)
        x = inhale(dur, rng) * loud
        end = min(len(audio), b - int(gap * SR))
        start = end - len(x)
        if start <= a:
            continue
        audio[start:end] += x[: end - start]
    return audio
