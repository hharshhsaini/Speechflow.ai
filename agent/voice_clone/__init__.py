"""
Voice cloning via OpenVoice V2's tone-color converter.

Kokoro still does the speaking (text, pacing, pauses); the converter then
re-colours the timbre of that audio to match a reference speaker. This keeps
the long-form streaming fast (the converter runs many times faster than
real time on CPU) and keeps every pause the prosody planner inserted.

    reference audio --(enroll)--> target embedding  local_models/voice_refs/<name>.pt
    Kokoro audio + source embedding + target embedding --(convert)--> cloned audio

Enroll a reference once:
    python -m agent.voice_clone.enroll path/to/reference.mp3 --name osho

Model code under ./openvoice is vendored from github.com/myshell-ai/OpenVoice
(MIT, commit 74a1d147); weights are downloaded from the myshell-ai/OpenVoiceV2
Hugging Face repo on first use.
"""
from __future__ import annotations

import json
import os
import threading
from typing import Optional

import numpy as np
import torch
from scipy.signal import resample_poly

REFS_DIR = os.path.join("local_models", "voice_refs")
HF_REPO = "myshell-ai/OpenVoiceV2"
OV_SR = 22050
APP_SR = 24000
# 24000 <-> 22050 = 160 : 147
_UP_TO_OV, _DOWN_TO_OV = 147, 160

_lock = threading.Lock()
_converter = None
_load_error: Optional[str] = None


class _HParams(dict):
    def __getattr__(self, key):
        value = self[key]
        return _HParams(value) if isinstance(value, dict) else value


def _spectrogram(y: torch.Tensor, n_fft: int, hop: int, win: int) -> torch.Tensor:
    window = torch.hann_window(win, dtype=y.dtype, device=y.device)
    pad = (n_fft - hop) // 2
    y = torch.nn.functional.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    spec = torch.stft(y, n_fft, hop_length=hop, win_length=win, window=window,
                      center=False, normalized=False, onesided=True, return_complex=True)
    return torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-6)


class ToneConverter:
    def __init__(self, device: str = "cpu"):
        from huggingface_hub import hf_hub_download
        from agent.voice_clone.openvoice.models import SynthesizerTrn

        config_path = hf_hub_download(HF_REPO, "converter/config.json")
        ckpt_path = hf_hub_download(HF_REPO, "converter/checkpoint.pth")
        with open(config_path) as f:
            self.hps = _HParams(json.load(f))
        data = self.hps.data
        self.model = SynthesizerTrn(
            0, data.filter_length // 2 + 1, n_speakers=data.n_speakers, **self.hps["model"]
        ).to(device).eval()
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        missing, _ = self.model.load_state_dict(state["model"], strict=False)
        needed = [k for k in missing if not k.startswith("enc_p.")]
        if needed:
            raise RuntimeError(f"OpenVoice checkpoint is missing weights: {needed[:5]}")
        self.device = device

    def _spec(self, audio_ov: np.ndarray) -> torch.Tensor:
        d = self.hps.data
        y = torch.from_numpy(np.ascontiguousarray(audio_ov, dtype=np.float32)).to(self.device).unsqueeze(0)
        return _spectrogram(y, d.filter_length, d.hop_length, d.win_length)

    @torch.no_grad()
    def embed(self, segments_24k: list[np.ndarray]) -> torch.Tensor:
        """Speaker (tone colour) embedding averaged over several speech segments."""
        gs = []
        for seg in segments_24k:
            ov = resample_poly(seg, _UP_TO_OV, _DOWN_TO_OV).astype(np.float32)
            spec = self._spec(ov)
            gs.append(self.model.ref_enc(spec.transpose(1, 2)).unsqueeze(-1))
        return torch.stack(gs).mean(0).cpu()

    @torch.no_grad()
    def convert(self, audio_24k: np.ndarray, src_se: torch.Tensor, tgt_se: torch.Tensor,
                tau: float = 0.3) -> np.ndarray:
        if audio_24k.size < 2048:
            return audio_24k
        ov = resample_poly(audio_24k, _UP_TO_OV, _DOWN_TO_OV).astype(np.float32)
        spec = self._spec(ov)
        lengths = torch.LongTensor([spec.size(-1)]).to(self.device)
        out = self.model.voice_conversion(
            spec, lengths, sid_src=src_se.to(self.device), sid_tgt=tgt_se.to(self.device), tau=tau
        )[0][0, 0].cpu().float().numpy()
        out = resample_poly(out, _DOWN_TO_OV, _UP_TO_OV).astype(np.float32)
        # keep exact length so pause timing and chunk durations stay intact
        if out.size >= audio_24k.size:
            return out[: audio_24k.size]
        return np.pad(out, (0, audio_24k.size - out.size))


def get_converter() -> Optional[ToneConverter]:
    """Lazily loads the converter; returns None (and remembers why) if unavailable."""
    global _converter, _load_error
    if _converter is not None or _load_error is not None:
        return _converter
    with _lock:
        if _converter is None and _load_error is None:
            try:
                _converter = ToneConverter()
                print("OpenVoice tone-color converter loaded.")
            except Exception as e:  # missing weights / offline etc.
                _load_error = str(e)
                print(f"Voice cloning unavailable, falling back to plain persona voice: {e}")
    return _converter


def ref_path(name: str) -> str:
    return os.path.join(REFS_DIR, f"{name}.pt")


def has_reference(name: str) -> bool:
    return os.path.exists(ref_path(name))


def load_reference(name: str) -> Optional[torch.Tensor]:
    path = ref_path(name)
    if not os.path.exists(path):
        return None
    return torch.load(path, map_location="cpu", weights_only=True)


def split_speech(audio: np.ndarray, sr: int = APP_SR, min_s: float = 3.0, max_s: float = 10.0,
                 threshold: float = 0.01) -> list[np.ndarray]:
    """Cut audio into speech segments of min_s..max_s seconds at quiet points."""
    hop = int(sr * 0.02)
    rms = np.array([np.sqrt(np.mean(audio[i:i + hop] ** 2)) for i in range(0, len(audio) - hop, hop)])
    quiet = rms < threshold
    segments, start = [], 0
    for i in range(len(rms)):
        length = (i - start) * hop / sr
        if (quiet[i] and length >= min_s) or length >= max_s:
            seg = audio[start * hop: i * hop]
            if np.mean(rms[start:i] > threshold) > 0.5:  # mostly speech
                segments.append(seg)
            start = i + 1
    tail = audio[start * hop:]
    if len(tail) >= min_s * sr:
        segments.append(tail)
    return segments or [audio]
