"""
Enroll a reference speaker for tone-color cloning.

    python -m agent.voice_clone.enroll path/to/reference.mp3 --name naam

Writes, in local_models/voice_refs/:
  <name>.pt    the speaker embedding (the reference audio itself is not kept)
  <name>.json  display name, gender, languages and pitch, used to show the
               voice as cards in the UI ("<Name> (Hindi)", "<Name> (English)")
"""
import argparse
import json
import os
import re
import subprocess
import tempfile
import time

import numpy as np
import soundfile as sf
import torch

from agent.voice_clone import APP_SR, REFS_DIR, get_converter, ref_path, split_speech

LANGS = {"hi": "h", "en": "a"}
STYLES = ("natural", "discourse")
ACCENTS = ("indian", "american")


def meta_path(name: str) -> str:
    return os.path.join(REFS_DIR, f"{name}.json")


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9_]+", "_", name.strip().lower()).strip("_")
    if not slug:
        raise ValueError("Voice name must contain letters or digits")
    return slug[:40]


def load_audio(path: str) -> np.ndarray:
    """Decode any format ffmpeg understands to mono 24 kHz float32."""
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-i", path, "-ac", "1", "-ar", str(APP_SR), tmp.name],
            check=True,
        )
        audio, _ = sf.read(tmp.name, dtype="float32")
    peak = float(np.max(np.abs(audio))) or 1.0
    return audio / peak * 0.9


def median_f0(audio: np.ndarray, sr: int = APP_SR, fmin: float = 60, fmax: float = 400) -> float:
    """YIN-style pitch estimate over voiced frames (enough for gender / pitch matching)."""
    W, hop = 1024, 480
    tmin, tmax = int(sr / fmax), int(sr / fmin)
    f0s = []
    x = audio[: sr * 60]
    for i in range(0, len(x) - W - tmax, hop):
        frame = x[i:i + W + tmax]
        if np.sqrt(np.mean(frame[:W] ** 2)) < 0.015:
            continue
        d = np.array([np.sum((frame[:W] - frame[t:t + W]) ** 2) for t in range(tmax + 1)])
        cmnd = np.ones_like(d)
        cmnd[1:] = d[1:] * np.arange(1, tmax + 1) / np.maximum(np.cumsum(d[1:]), 1e-9)
        cand = np.where(cmnd[tmin:] < 0.12)[0]
        if not len(cand):
            continue
        t = tmin + cand[0]
        while t + 1 < len(cmnd) and cmnd[t + 1] < cmnd[t]:
            t += 1
        f0s.append(sr / t)
    return float(np.median(f0s)) if f0s else 0.0


_GENDER_BASES = {"Male": [("hm_omega", "h"), ("am_michael", "a")],
                 "Female": [("hf_alpha", "h"), ("af_heart", "a")]}


def guess_gender(converter, se: torch.Tensor, f0: float) -> str:
    """Compare the reference timbre with male and female base voices.

    Pitch alone misjudges soft, high male voices (~190 Hz), so this uses the
    converter's speaker embedding; pitch is only the fallback.
    """
    try:
        cache = os.path.join(REFS_DIR, "_gender_bases.pt")
        if os.path.exists(cache):
            bases = torch.load(cache, map_location="cpu", weights_only=True)
        else:
            from agent import longform as L
            bases = {}
            for gender, voices in _GENDER_BASES.items():
                for voice, lang in voices:
                    audio = L.synthesize_unit(
                        L.get_pipeline(lang), L._blend_tensor(((voice, 1.0),), lang),
                        L._PITCH_PROBE[lang] * 3, L.DEFAULT_PROSODY,
                    )
                    bases[f"{gender}:{voice}"] = converter.embed(split_speech(audio))
            os.makedirs(REFS_DIR, exist_ok=True)
            torch.save(bases, cache)
        cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))
        score = {g: sum(cos(se, v) for k, v in bases.items() if k.startswith(g + ":")) for g in _GENDER_BASES}
        return max(score, key=score.get)
    except Exception as e:
        print(f"Timbre-based gender detection failed ({e}); using pitch")
        return "Female" if f0 >= 165 else "Male"


def enroll(audio_path: str, name: str, display_name: str = None, gender: str = "auto",
           langs=("hi", "en"), accent: str = "indian", style: str = "natural") -> dict:
    """Enroll a voice and return its metadata. Raises ValueError on bad input."""
    if not os.path.isfile(audio_path):
        raise ValueError(f"Audio file not found: {audio_path}")
    slug = slugify(name)
    langs = [l for l in langs if l in LANGS] or ["hi", "en"]
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}")
    if accent not in ACCENTS:
        raise ValueError(f"accent must be one of {ACCENTS}")

    converter = get_converter()
    if converter is None:
        raise RuntimeError("OpenVoice converter could not be loaded")

    audio = load_audio(audio_path)
    segments = split_speech(audio)
    speech_seconds = sum(len(s) for s in segments) / APP_SR
    if speech_seconds < 5:
        raise ValueError(f"Only {speech_seconds:.1f}s of speech found; use at least 10-20s of clear speech")

    f0 = median_f0(audio)
    se = converter.embed(segments)
    gender = guess_gender(converter, se, f0) if gender == "auto" else gender.capitalize()
    os.makedirs(REFS_DIR, exist_ok=True)
    torch.save(se, ref_path(slug))
    meta = {
        "name": slug,
        "display_name": (display_name or name).strip()[:40],
        "gender": gender,
        "langs": langs,
        "accent": accent,
        "style": style,
        "pitch_hz": round(f0, 1),
        "speech_seconds": round(speech_seconds, 1),
        "created": int(time.time()),
    }
    with open(meta_path(slug), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # Pre-compute the one-time per-voice setup (pitch match + clone calibration)
    # so the first stream with the new card starts as fast as later ones.
    from agent import longform
    for pid in longform.persona_registry_entries():
        if pid.startswith(f"clone_{slug}_"):
            try:
                longform.resolve_clone(pid)
            except Exception as e:
                print(f"Warm-up for {pid} failed: {e}")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", help="reference recording (mp3/wav/m4a...), ideally 20s+ of clean speech")
    parser.add_argument("--name", required=True, help="short id, e.g. 'meri_awaaz'")
    parser.add_argument("--display-name", help="name shown on the voice card (default: --name)")
    parser.add_argument("--gender", default="auto", choices=["auto", "male", "female"])
    parser.add_argument("--langs", default="hi,en", help="comma list of hi,en (one card per language)")
    parser.add_argument("--accent", default="indian", choices=ACCENTS, help="accent for English cards")
    parser.add_argument("--style", default="natural", choices=STYLES,
                        help="'discourse' = slow with long contemplative pauses")
    args = parser.parse_args()

    if not os.path.isfile(args.audio):
        raise SystemExit(f"Audio file not found: {args.audio}\n"
                         "Pass the real path to your recording, e.g. ~/Downloads/voice.mp3")
    try:
        meta = enroll(args.audio, args.name, args.display_name, args.gender,
                      args.langs.split(","), args.accent, args.style)
    except (ValueError, RuntimeError) as e:
        raise SystemExit(str(e))
    print(f"Enrolled '{meta['display_name']}' ({meta['gender']}, ~{meta['pitch_hz']:.0f} Hz, "
          f"{meta['speech_seconds']}s of speech). It now shows up as a voice card; refresh the page.")


if __name__ == "__main__":
    main()
