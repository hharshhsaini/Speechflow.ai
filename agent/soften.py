"""
Softening for calm voices: tame piercing "s / sh / ch" moments (de-essing) and
round off sudden peaks, so long listening stays easy on the ear.

    soften(audio)   mono float32, 24 kHz

De-esser: in each 21 ms frame, if the 4-11 kHz band stands out more than
`sib_thresh_db` above the 150-4000 Hz body of the sound, that band is pulled
down by the excess (up to `max_cut_db`), smoothed over time so it never pumps.
Peaks: a slow soft compressor (2:1 above `comp_thresh_db` under the loud
speech level) then a gentle limiter.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import istft, stft

SR = 24000


def deess(audio: np.ndarray, sib_thresh_db: float = -10.0, max_cut_db: float = 12.0) -> np.ndarray:
    if audio.size < 1024:
        return audio
    f, _, Z = stft(audio, SR, nperseg=512, noverlap=384)
    P = np.abs(Z) ** 2
    hi_band = (f >= 4000) & (f < 11000)
    body = (f >= 150) & (f < 4000)
    hi = 10 * np.log10(P[hi_band].sum(0) + 1e-12)
    lo = 10 * np.log10(P[body].sum(0) + 1e-12)
    cut = np.clip(hi - lo - sib_thresh_db, 0, max_cut_db)
    k = 5  # ~25 ms smoothing
    cut = np.convolve(cut, np.ones(k) / k, mode="same")
    gain = np.ones_like(P)
    # fade the cut in from 3 kHz so there is no hard edge in the spectrum
    ramp = np.clip((f - 3000) / 1000, 0, 1)[:, None]
    gain = 10 ** (-cut[None, :] * ramp / 20)
    _, y = istft(Z * gain, SR, nperseg=512, noverlap=384)
    return y[: audio.size].astype(np.float32)


def compress(audio: np.ndarray, comp_thresh_db: float = -6.0, ratio: float = 2.0) -> np.ndarray:
    hop = 240
    n = len(audio) // hop
    if n < 4:
        return audio
    fr = audio[: n * hop].reshape(n, hop)
    db = 20 * np.log10(np.sqrt(np.mean(fr ** 2, axis=1)) + 1e-9)
    loud = np.percentile(db[db > db.max() - 40], 90)
    over = np.clip(db - (loud + comp_thresh_db), 0, None)
    g_db = -over * (1 - 1 / ratio)
    # attack ~20 ms, release ~150 ms
    sm = np.empty_like(g_db)
    cur = 0.0
    for i, g in enumerate(g_db):
        cur = cur + (g - cur) * (0.6 if g < cur else 0.07)
        sm[i] = cur
    gain = np.interp(np.arange(len(audio)), np.arange(n) * hop + hop / 2, 10 ** (sm / 20))
    out = audio * gain.astype(np.float32)
    # gentle limiter: soft-clip anything far above the loud speech level
    lim = 10 ** ((loud + 9) / 20)
    return (np.tanh(out / lim) * lim).astype(np.float32)


def soften(audio: np.ndarray) -> np.ndarray:
    if audio.size == 0:
        return audio
    return compress(deess(audio))
