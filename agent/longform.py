"""
Long-form synthesis: persona voices (Osho-style discourse delivery) and chunked
streaming for very long texts (1 lakh+ characters).

Kokoro cannot clone a real speaker, so a "persona" here is:
  * a blended speaker embedding built from the stock voice packs
    (soft, fairly high, Indian-accented male timbre), and
  * a prosody profile that reproduces the *delivery*: unhurried tempo and
    deliberate silences after phrases and sentences.

The Osho profile was tuned against a reference recording by measuring pitch
(YIN), speaking rate and pause lengths (Whisper word timestamps):
    reference: f0 median 195 Hz (p25 169 / p75 231), 3.8 syll/s while
               speaking, comma pause ~0.68 s, sentence pause ~1.1 s,
               ~29% silence overall.

Text is planned into small "delivery chunks" so the first audio is ready in
about a second and later chunks are generated while earlier ones play.
"""
from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import os
import random
import re
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterator, Optional

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from agent.tts import (
    VOICE_REGISTRY,
    get_pipeline,
    get_voice_lang_code,
    resolve_voice_path,
    translate_for_voice,
)

SAMPLE_RATE = 24000

# The model is not re-entrant friendly under heavy concurrent use on CPU;
# serialise inference across websocket sessions.
_synth_lock = threading.Lock()


# --------------------------------------------------------------------------- #
# Personas
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Prosody:
    speed: float = 1.0               # model speaking rate (before pitch trick)
    pitch_semitones: float = 0.0     # negative = deeper, positive = higher
    phrase_mode: bool = False        # synthesize phrase-by-phrase with custom pauses
    pause_comma: float = 0.0
    pause_semicolon: float = 0.0
    pause_dash: float = 0.0          # em dash / ellipsis: the trailing "..." pause
    pause_sentence: float = 0.25
    pause_question: float = 0.3
    pause_exclaim: float = 0.3
    pause_paragraph: float = 0.6     # added on top of the sentence pause
    jitter: float = 0.0              # +/- fraction of random variation in pauses
    breath_words: int = 0            # split unpunctuated phrases longer than this (0 = never)
    pause_breath: float = 0.0        # pause after such a split / any unpunctuated phrase end
    breath_db: float = 0.0           # audible inhalations in pauses, dB below speech (0 = none)


@dataclass(frozen=True)
class Persona:
    id: str
    name: str
    lang: str
    lang_code: str
    gender: str
    blend: tuple                     # ((voice_id, weight), ...)
    prosody: Prosody
    description: str = ""
    clone_ref: Optional[str] = None  # enrolled reference in local_models/voice_refs/
    clone_tau: float = 0.3           # OpenVoice conversion strength (lower = closer to target)
    target_f0: float = 0.0           # enrolled voices: reference pitch to steer the base voice toward
    clone_passes: int = 1            # 2 = convert twice (closer timbre, measured per voice)
    texture: bool = False            # add the reference recording's room/tape noise
    tone_match: bool = False         # EQ the output toward the reference's tonal balance
    engine: str = "kokoro"           # "svara": Svara-TTS speaks directly in the reference voice
    svara_ref: Optional[str] = None  # local_models/voice_refs/<svara_ref>.svara.wav


# Osho's discourse style: unhurried, soft and fairly high, a pause after
# almost every phrase, and a long silence after each sentence.
#
# APPROVED VOICE (2026-12-01): OSHO_BLEND + clone_ref="osho" (tau 0.3) and
# pitch +2.0 is the timbre the owner signed off on for Hindi and English.
# Tempo/pauses were then sped up on request (was speed 0.88, comma 0.68 s,
# sentence 1.1 s), which felt too slow in real use. The player's speed control
# scales tempo and pauses further at request time (scale_prosody).
OSHO_PROSODY = Prosody(
    speed=1.0,
    pitch_semitones=2.0,
    phrase_mode=True,
    pause_comma=0.32,
    pause_semicolon=0.42,
    pause_dash=0.55,
    pause_sentence=0.6,
    pause_question=0.7,
    pause_exclaim=0.65,
    pause_paragraph=0.55,
    jitter=0.1,
)

# hm_omega gives the Indian accent; hf_alpha lifts pitch and softens the
# timbre without the formant smear a large pitch shift would cause.
OSHO_BLEND = (("hm_omega", 0.6), ("hf_alpha", 0.4))

# Hindi v2 (2026-12-01), matched by measurement to an original Osho discourse
# recording ("Kano Suni So Juth Sab", reference "osho_hindi"):
#   timbre   0.91 similarity on held-out parts of the recording (v1 ref: 0.72)
#   pitch    ~160 Hz (original 157-178 Hz)
#   pace     4.6 syllables/s while speaking; ~45% of the time is silence,
#            pauses mostly 0.7-2 s and up to ~3 s
#   texture  the recording's faint tape/room noise under speech and pauses
OSHO_HINDI_PROSODY = Prosody(
    speed=1.0,
    pitch_semitones=-1.0,
    phrase_mode=True,
    pause_comma=0.8,
    pause_semicolon=0.95,
    pause_dash=1.9,
    pause_sentence=1.35,
    pause_question=1.6,
    pause_exclaim=1.45,
    pause_paragraph=1.3,
    jitter=0.35,
    breath_words=8,
    pause_breath=0.35,
)
OSHO_HINDI_BLEND = (("hm_omega", 0.5), ("hm_psi", 0.5))

# Calm (2026-12-01): matched to a short fish.audio Osho clip the owner liked
# ("osho_calm", 10 s). Same base blend as the approved voice, one semitone
# deeper (~146 Hz like the clip), two converter passes (similarity 0.93),
# slightly slower with unhurried pauses, soft synthesized inhalations in most
# sentence pauses, and a gentle EQ toward the clip's dark, warm tone.
OSHO_CALM_PROSODY = Prosody(
    speed=0.94,
    pitch_semitones=-1.0,
    phrase_mode=True,
    pause_comma=0.42,
    pause_semicolon=0.55,
    pause_dash=0.9,
    pause_sentence=0.85,
    pause_question=0.95,
    pause_exclaim=0.9,
    pause_paragraph=0.75,
    jitter=0.25,
    breath_words=11,
    pause_breath=0.28,
    breath_db=0.0,  # breaths removed: owner heard them as blowing air (2026-12-02)
)

# Svara engine (2026-12-02): kenpath/svara-tts-voiceclone-beta speaks in the
# reference voice itself, so pauses and intonation inside a sentence come from
# the model; we only add the silence between sentences and paragraphs.
SVARA_PROSODY = Prosody(
    speed=1.0,
    phrase_mode=False,
    pause_dash=0.6,
    pause_sentence=0.55,
    pause_question=0.65,
    pause_exclaim=0.6,
    pause_semicolon=0.45,
    pause_comma=0.35,
    pause_paragraph=0.6,
    jitter=0.2,
)

PERSONAS: dict[str, Persona] = {
    "osho_svara_hi": Persona(
        id="osho_svara_hi",
        name="Osho Natural (Hindi)",
        lang="Hindi",
        lang_code="h",
        gender="Male",
        blend=OSHO_BLEND,
        prosody=SVARA_PROSODY,
        description="Svara voice-clone model: speaks directly in the reference voice",
        engine="svara",
        svara_ref="osho_calm",
    ),
    "osho_svara_en": Persona(
        id="osho_svara_en",
        name="Osho Natural (English)",
        lang="American English",
        lang_code="a",
        gender="Male",
        blend=OSHO_BLEND,
        prosody=SVARA_PROSODY,
        description="Svara voice-clone model: speaks directly in the reference voice",
        engine="svara",
        svara_ref="osho_calm",
    ),
    "osho_calm_hi": Persona(
        id="osho_calm_hi",
        name="Osho Calm (Hindi)",
        lang="Hindi",
        lang_code="h",
        gender="Male",
        blend=OSHO_BLEND,
        prosody=OSHO_CALM_PROSODY,
        description="Calm and warm, with natural pauses and soft breaths",
        clone_ref="osho_calm",
        clone_passes=2,
        tone_match=True,
    ),
    "osho_calm_en": Persona(
        id="osho_calm_en",
        name="Osho Calm (English)",
        lang="American English",
        lang_code="a",
        gender="Male",
        blend=OSHO_BLEND,
        prosody=OSHO_CALM_PROSODY,
        description="Calm and warm, with natural pauses and soft breaths",
        clone_ref="osho_calm",
        clone_passes=2,
        tone_match=True,
    ),
    "osho_hi": Persona(
        id="osho_hi",
        name="Osho (Hindi)",
        lang="Hindi",
        lang_code="h",
        gender="Male",
        blend=OSHO_HINDI_BLEND,
        prosody=OSHO_HINDI_PROSODY,
        description="Matched to an original Osho discourse: timbre, pauses and recording texture",
        clone_ref="osho_hindi",
        clone_tau=0.3,
        clone_passes=2,
        texture=True,
    ),
    "osho_hi_v1": Persona(
        id="osho_hi_v1",
        name="Osho (Hindi) v1",
        lang="Hindi",
        lang_code="h",
        gender="Male",
        blend=OSHO_BLEND,
        prosody=OSHO_PROSODY,
        description="Soft, unhurried discourse style with contemplative pauses",
        clone_ref="osho",
    ),
    "osho_en": Persona(
        id="osho_en",
        name="Osho (English)",
        lang="American English",
        lang_code="a",
        gender="Male",
        blend=OSHO_BLEND,
        prosody=OSHO_PROSODY,
        description="Soft, Indian-accented English discourse with contemplative pauses",
        clone_ref="osho",
    ),
}

DEFAULT_PROSODY = Prosody()

# Slow delivery with long pauses, for enrolled voices with style "discourse".
DISCOURSE_PROSODY = dataclasses.replace(OSHO_PROSODY, pitch_semitones=0.0)

# Base Kokoro voices for enrolled clones: (gender, lang_code, accent) -> blend.
# hm_omega / hf_alpha read English with an Indian accent.
_CLONE_BASES = {
    ("Male", "h", "indian"): (("hm_omega", 1.0),),
    ("Female", "h", "indian"): (("hf_alpha", 1.0),),
    ("Male", "a", "indian"): (("hm_omega", 0.7), ("am_michael", 0.3)),
    ("Female", "a", "indian"): (("hf_alpha", 0.7), ("af_heart", 0.3)),
    ("Male", "a", "american"): (("am_michael", 1.0),),
    ("Female", "a", "american"): (("af_heart", 1.0),),
}
_LANG_LABELS = {"h": ("hi", "Hindi", "Hindi"), "a": ("en", "American English", "English")}
_dynamic_cache = {"sig": None, "personas": {}}


def _dynamic_personas() -> dict:
    """Personas for every voice enrolled with metadata in local_models/voice_refs/.

    Re-read whenever the folder changes, so a newly enrolled voice shows up
    without restarting the server.
    """
    from agent.voice_clone import REFS_DIR
    try:
        files = sorted(f for f in os.listdir(REFS_DIR) if f.endswith(".json"))
        sig = tuple((f, os.path.getmtime(os.path.join(REFS_DIR, f))) for f in files)
    except FileNotFoundError:
        return {}
    if sig == _dynamic_cache["sig"]:
        return _dynamic_cache["personas"]
    reserved = {p.clone_ref for p in PERSONAS.values()}
    personas = {}
    for f in files:
        try:
            with open(os.path.join(REFS_DIR, f), encoding="utf-8") as fh:
                meta = json.load(fh)
            name = meta["name"]
            if name in reserved or not os.path.exists(os.path.join(REFS_DIR, f"{name}.pt")):
                continue
            gender = "Female" if str(meta.get("gender", "")).lower() == "female" else "Male"
            accent = meta.get("accent", "indian")
            prosody = DISCOURSE_PROSODY if meta.get("style") == "discourse" else DEFAULT_PROSODY
            for lang in meta.get("langs", ["hi", "en"]):
                lang_code = {"hi": "h", "en": "a"}.get(lang)
                if not lang_code:
                    continue
                suffix, group, label = _LANG_LABELS[lang_code]
                blend = _CLONE_BASES.get((gender, lang_code, accent if lang_code == "a" else "indian"))
                pid = f"clone_{name}_{suffix}"
                personas[pid] = Persona(
                    id=pid,
                    name=f"{meta.get('display_name') or name} ({label})",
                    lang=group,
                    lang_code=lang_code,
                    gender=gender,
                    blend=blend,
                    prosody=prosody,
                    description="Cloned from your reference recording",
                    clone_ref=name,
                    target_f0=float(meta.get("pitch_hz") or 0.0),
                )
        except Exception as e:
            print(f"Skipping enrolled voice {f}: {e}")
    _dynamic_cache.update(sig=sig, personas=personas)
    return personas


def get_persona(voice: str) -> Optional[Persona]:
    return PERSONAS.get(voice) or _dynamic_personas().get(voice)


def persona_registry_entries() -> dict:
    """Entries in the same shape as VOICE_REGISTRY, for the /voices endpoint."""
    entries = {}
    for p in list(PERSONAS.values()) + list(_dynamic_personas().values()):
        if p.engine == "svara":
            from agent import svara
            if not (svara.available() and svara.has_reference(p.svara_ref)):
                continue
        entries[p.id] = {
            "name": p.name,
            "lang": p.lang,
            "gender": p.gender,
            "lang_code": p.lang_code,
            "quality": "P",
            "persona": True,
            "cloned": p.id.startswith("clone_"),
            "description": p.description,
        }
    return entries


def is_persona(voice: str) -> bool:
    return get_persona(voice) is not None


def voice_lang_code(voice: str) -> str:
    p = get_persona(voice)
    return p.lang_code if p else get_voice_lang_code(voice)


@lru_cache(maxsize=32)
def _blend_tensor(blend: tuple, lang_code: str) -> torch.FloatTensor:
    pipeline = get_pipeline(lang_code)
    packs, weights = [], []
    for vid, w in blend:
        packs.append(pipeline.load_single_voice(resolve_voice_path(vid)))
        weights.append(w)
    weights_t = torch.tensor(weights, dtype=packs[0].dtype)
    weights_t = weights_t / weights_t.sum()
    stacked = torch.stack(packs)  # (n, 510, 1, 256)
    blended = (stacked * weights_t.view(-1, *([1] * (stacked.dim() - 1)))).sum(dim=0)
    return blended.float()


_PITCH_PROBE = {
    "h": "मैं बहुत धीरे और शांति से बोल रहा हूँ, ताकि हर शब्द साफ़ सुनाई दे।",
    "a": "I am speaking slowly and calmly, so that every word can be heard clearly.",
}


@lru_cache(maxsize=32)
def _base_f0(blend: tuple, lang_code: str) -> float:
    from agent.voice_clone.enroll import median_f0
    audio = synthesize_unit(get_pipeline(lang_code), _blend_tensor(blend, lang_code),
                            _PITCH_PROBE[lang_code], DEFAULT_PROSODY)
    return median_f0(audio)


def _persona_prosody(p: Persona) -> Prosody:
    """Enrolled voices: shift the base voice's pitch toward the reference (the
    tone-color converter changes timbre but largely keeps the pitch contour)."""
    if not p.target_f0:
        return p.prosody
    base = _base_f0(p.blend, p.lang_code)
    if not base:
        return p.prosody
    semis = float(np.clip(12 * np.log2(p.target_f0 / base), -4.0, 4.0))
    return dataclasses.replace(p.prosody, pitch_semitones=round(semis, 1))


SPEED_MIN, SPEED_MAX = 0.6, 1.8


def scale_prosody(prosody: Prosody, multiplier: float) -> Prosody:
    """Player speed control: faster talking and proportionally shorter pauses."""
    m = float(np.clip(multiplier or 1.0, SPEED_MIN, SPEED_MAX))
    if m == 1.0:
        return prosody
    return dataclasses.replace(
        prosody,
        speed=prosody.speed * m,
        pause_comma=prosody.pause_comma / m,
        pause_semicolon=prosody.pause_semicolon / m,
        pause_dash=prosody.pause_dash / m,
        pause_sentence=prosody.pause_sentence / m,
        pause_question=prosody.pause_question / m,
        pause_exclaim=prosody.pause_exclaim / m,
        pause_paragraph=prosody.pause_paragraph / m,
    )


def resolve_voice(voice: str):
    """Returns (pipeline, voice_arg, prosody, lang_code)."""
    p = get_persona(voice)
    if p is not None and p.engine == "svara":
        from agent import svara
        if not svara.available():
            raise RuntimeError("Svara-TTS model is not downloaded (local_models/svara-tts-voiceclone-beta)")
        v = svara.load_voice(p.svara_ref, default_cps=9.5 if p.lang_code == "h" else 10.0)
        if v is None:
            raise RuntimeError(f"No Svara reference clip for {p.svara_ref}")
        return None, v, p.prosody, p.lang_code
    if p is not None:
        return get_pipeline(p.lang_code), _blend_tensor(p.blend, p.lang_code), _persona_prosody(p), p.lang_code
    lang_code = get_voice_lang_code(voice)
    return get_pipeline(lang_code), resolve_voice_path(voice), DEFAULT_PROSODY, lang_code


_CALIBRATION_TEXT = {
    "h": "आखिरी बार तुम पूरी तरह अकेले कब थे? मेरा मतलब है अकेले। न कोई स्क्रीन, न कोई आवाज़, न कोई काम। "
         "बस तुम, और वह जो तुम हो, जब और कुछ भी वहाँ नहीं है। ध्यान कोई क्रिया नहीं है, ध्यान एक अवस्था है।",
    "a": "When was the last time you were completely alone? Not with your phone, not with a podcast playing. "
         "Just you, and whatever you are when nothing else is there. Meditation is not an action; it is a state.",
}
_clone_cache: dict = {}
_clone_lock = threading.Lock()


@dataclass
class CloneSetup:
    converter: object
    src_ses: list            # source embedding per conversion pass
    tgt_se: object
    tau: float
    texture: Optional[tuple] = None  # (profile, eq_db, add_noise) of the reference recording


def resolve_clone(voice: str):
    """(converter, src_se, tgt_se, tau) for a persona with an enrolled reference, else None.

    The source embedding describes Kokoro's own rendering of the persona; it is
    measured once from a calibration passage and cached next to the reference.
    """
    persona = get_persona(voice)
    if persona is None or not persona.clone_ref:
        return None
    from agent import voice_clone as vc
    if not vc.has_reference(persona.clone_ref):
        return None
    cache_key = (voice, os.path.getmtime(vc.ref_path(persona.clone_ref)))
    with _clone_lock:
        if cache_key in _clone_cache:
            return _clone_cache[cache_key]
        converter = vc.get_converter()
        if converter is None:
            _clone_cache[cache_key] = None
            return None
        tgt_se = vc.load_reference(persona.clone_ref)
        pipeline, voice_arg, prosody, lang_code = resolve_voice(voice)
        # The source embedding depends only on how Kokoro renders the base voice.
        from agent.voice_clone import texture as tx
        wants_profile = persona.texture or persona.tone_match
        profile = tx.load_profile(tx.texture_path(vc.REFS_DIR, persona.clone_ref)) if wants_profile else None
        parts = (persona.blend, prosody.speed, prosody.pitch_semitones, lang_code)
        if persona.clone_passes > 1 or profile is not None:
            parts += (persona.clone_passes, profile is not None, persona.clone_tau,
                      os.path.getmtime(vc.ref_path(persona.clone_ref)))
        if persona.tone_match:
            parts += ("eq",)
        key = hashlib.sha1(repr(parts).encode()).hexdigest()[:10]
        src_path = os.path.join(vc.REFS_DIR, f"_src_{voice}_{key}.pt")
        if os.path.exists(src_path):
            cal = torch.load(src_path, map_location="cpu", weights_only=False)
        else:
            text = _CALIBRATION_TEXT.get(lang_code, _CALIBRATION_TEXT["a"])
            audio = np.concatenate([render_chunk(c, pipeline, voice_arg, prosody)
                                    for c in plan_chunks(text, prosody, lang_code)])
            src_se = converter.embed(vc.split_speech(audio))
            cal = {"src": [src_se], "eq": None}
            # Each extra pass starts from the previous pass's output, so measure it again.
            for _ in range(persona.clone_passes - 1):
                audio = converter.convert(audio, cal["src"][-1], tgt_se, tau=persona.clone_tau)
                cal["src"].append(converter.embed(vc.split_speech(audio)))
            # No EQ for the discourse voice: matching that recording's spectrum moved
            # the timbre away from the reference (0.91 -> 0.86). Calm voices get a
            # gentle one (+/-4 dB) toward their clip's warm tone.
            if persona.tone_match and profile is not None:
                # the loop above applied every pass but the last
                audio = converter.convert(audio, cal["src"][-1], tgt_se, tau=persona.clone_tau)
                cal["eq"] = np.clip(tx.build_eq(profile, audio), -4.0, 4.0)
            os.makedirs(vc.REFS_DIR, exist_ok=True)
            torch.save(cal, src_path)
        if isinstance(cal, torch.Tensor):  # cache files from before multi-pass support
            cal = {"src": [cal], "eq": None}
        texture = (profile, cal.get("eq"), persona.texture) if profile is not None else None
        _clone_cache[cache_key] = CloneSetup(converter, cal["src"], tgt_se, persona.clone_tau, texture)
        return _clone_cache[cache_key]


def translation_voice(voice: str) -> str:
    """translate_for_voice keys off the voice's language; map personas to a stock voice."""
    p = get_persona(voice)
    if p is not None:
        return "hm_omega" if p.lang_code == "h" else "af_heart"
    return voice


# --------------------------------------------------------------------------- #
# Text planning
# --------------------------------------------------------------------------- #

SENTENCE_END = r"[.!?।॥。！？]"
_SENT_SPLIT = re.compile(rf"(?<={SENTENCE_END})[\"'”’)\]]*\s+|(?<=…)\s+")
_PHRASE_SPLIT = re.compile(r"(?<=[,;:،，；：])\s+|(?<=\.\.\.)\s+|(?<=…)\s+|(?<=[—–])\s*|(?<=\s-)\s+")


@dataclass
class Unit:
    """A phrase spoken in one model call, followed by a pause."""
    text: str
    pause: float


@dataclass
class Chunk:
    index: int
    text: str
    char_start: int
    char_end: int
    units: list = field(default_factory=list)


def _ending_pause(text: str, prosody: Prosody, last_in_paragraph: bool, rng: random.Random) -> float:
    t = text.rstrip("\"'”’)] ")
    if t.endswith(("...", "…", "—", "–", "-")):
        base = prosody.pause_dash
    elif t.endswith("?") or t.endswith("？"):
        base = prosody.pause_question
    elif t.endswith("!") or t.endswith("！"):
        base = prosody.pause_exclaim
    elif re.search(rf"{SENTENCE_END}$", t):
        base = prosody.pause_sentence
    elif t.endswith((";", ":", "；", "：")):
        base = prosody.pause_semicolon
    elif t.endswith((",", "،", "，")):
        base = prosody.pause_comma
    else:
        base = prosody.pause_sentence if last_in_paragraph else (prosody.pause_breath or prosody.pause_comma)
    if last_in_paragraph:
        base += prosody.pause_paragraph
    if prosody.jitter and base > 0:
        base *= 1 + rng.uniform(-prosody.jitter, prosody.jitter)
    return max(0.0, base)


def _split_long(text: str, limit: int) -> list[str]:
    """Hard-split a run-on sentence on word boundaries so the model never truncates."""
    if len(text) <= limit:
        return [text]
    words, out, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if cur and len(trial) > limit:
            out.append(cur)
            cur = w
        else:
            cur = trial
    if cur:
        out.append(cur)
    # Single huge "word" (e.g. CJK without spaces)
    final = []
    for piece in out:
        final.extend(piece[i:i + limit] for i in range(0, len(piece), limit))
    return final


def _phrases(sentence: str, prosody: Prosody) -> list[str]:
    if not prosody.phrase_mode:
        return [sentence]
    parts = [p.strip() for p in _PHRASE_SPLIT.split(sentence) if p and p.strip()]
    # Merge one-word fragments forward so the model has enough context to sound natural.
    merged: list[str] = []
    carry = ""
    for i, p in enumerate(parts):
        p = f"{carry} {p}".strip() if carry else p
        if len(p.split()) < 2 and not re.search(rf"{SENTENCE_END}$", p) and i < len(parts) - 1:
            carry = p
            continue
        carry = ""
        merged.append(p)
    if carry:
        if merged:
            merged[-1] = f"{merged[-1]} {carry}"
        else:
            merged.append(carry)
    merged = merged or [sentence]
    if prosody.breath_words:
        merged = [piece for p in merged for piece in _breath_split(p, prosody.breath_words)]
    return merged


# Words a speaker naturally breathes before (Hindi + English conjunctions/relatives).
_BREATH_BEFORE = {"और", "लेकिन", "पर", "परंतु", "क्योंकि", "कि", "तो", "जो", "जब", "तब", "जैसे",
                  "यदि", "अगर", "या", "ताकि", "वह", "वे", "यह", "मगर", "बल्कि",
                  "and", "but", "because", "that", "which", "when", "then", "so", "or", "if", "who"}


def _breath_split(phrase: str, max_words: int) -> list[str]:
    """Split a long unpunctuated phrase where a speaker would take a breath:
    preferably before a conjunction, never leaving a piece shorter than 3 words."""
    words = phrase.split()
    if len(words) <= max_words:
        return [phrase]
    best = None
    for i in range(3, len(words) - 2):
        if words[i].strip("\"'“‘(").lower() in _BREATH_BEFORE:
            score = abs(i - len(words) / 2)
            if best is None or score < best[0]:
                best = (score, i)
    i = best[1] if best else len(words) // 2
    return _breath_split(" ".join(words[:i]), max_words) + _breath_split(" ".join(words[i:]), max_words)


def plan_chunks(text: str, prosody: Prosody, lang_code: str,
                first_chunk_chars: int = 140, chunk_chars: int = 420,
                seed: int = 7, start_index: int = 0, char_offset: int = 0) -> list[Chunk]:
    """Split text into delivery chunks made of (phrase, pause) units."""
    rng = random.Random(seed)
    unit_limit = 100 if lang_code in ("j", "z") else 280
    chunks: list[Chunk] = []
    cur_units: list[Unit] = []
    cur_start: Optional[int] = None
    cur_len = 0

    def flush(end_pos: int):
        nonlocal cur_units, cur_start, cur_len
        if cur_units:
            chunks.append(Chunk(
                index=start_index + len(chunks),
                text=" ".join(u.text for u in cur_units),
                char_start=char_offset + (cur_start or 0),
                char_end=char_offset + end_pos,
                units=cur_units,
            ))
        cur_units, cur_start, cur_len = [], None, 0

    end_pos = 0
    for para_match in re.finditer(r"\S[\s\S]*?(?=\n\s*\n|\Z)", text):
        raw = para_match.group(0)
        para = re.sub(r"\s+", " ", raw).strip()
        if not para:
            continue
        # map positions in the whitespace-normalised paragraph back to the source text
        scale = len(raw) / max(1, len(para))
        to_src = lambda i: para_match.start() + min(len(raw), int(round(i * scale)))
        sentences = [s.strip() for s in _SENT_SPLIT.split(para) if s and s.strip()]
        para_cursor = 0
        for si, sentence in enumerate(sentences):
            last_sentence = si == len(sentences) - 1
            found = para.find(sentence, para_cursor)
            sent_start = found if found >= 0 else para_cursor
            para_cursor = sent_start + len(sentence)
            phrases = []
            for ph in _phrases(sentence, prosody):
                phrases.extend(_split_long(ph, unit_limit))
            for pi, ph in enumerate(phrases):
                is_last = last_sentence and pi == len(phrases) - 1
                if prosody.phrase_mode or pi == len(phrases) - 1:
                    pause = _ending_pause(ph, prosody, is_last, rng)
                else:
                    pause = 0.0
                if cur_start is None:
                    cur_start = to_src(sent_start)
                cur_units.append(Unit(ph, pause))
                cur_len += len(ph)
            end_pos = para_match.end() if last_sentence else to_src(para_cursor)
            # Ramp chunk sizes up (140 -> 260 -> 420 chars) so each chunk finishes
            # rendering before the previous one finishes playing, even with cloning.
            ordinal = start_index + len(chunks)
            limit = (first_chunk_chars, int(first_chunk_chars * 1.85), chunk_chars)[min(ordinal, 2)]
            if cur_len >= limit:
                flush(end_pos)
        end_pos = para_match.end()
        # start a fresh chunk at a paragraph boundary once the current one is reasonably full
        if cur_len >= chunk_chars * 0.5:
            flush(end_pos)
    flush(end_pos)
    return chunks


# --------------------------------------------------------------------------- #
# Audio
# --------------------------------------------------------------------------- #

def _fade(audio: np.ndarray, ms: float = 12.0) -> np.ndarray:
    n = min(len(audio) // 2, int(SAMPLE_RATE * ms / 1000))
    if n <= 1:
        return audio
    ramp = np.linspace(0.0, 1.0, n, dtype=audio.dtype)
    audio = audio.copy()
    audio[:n] *= ramp
    audio[-n:] *= ramp[::-1]
    return audio


def _trim_silence(audio: np.ndarray, threshold: float = 0.006, pad_ms: float = 40.0) -> np.ndarray:
    """Trim the model's own leading/trailing silence so our pauses are exact."""
    idx = np.where(np.abs(audio) > threshold)[0]
    if idx.size == 0:
        return audio
    pad = int(SAMPLE_RATE * pad_ms / 1000)
    return audio[max(0, idx[0] - pad): min(len(audio), idx[-1] + pad)]


def _pitch_ratio(semitones: float) -> tuple[int, int]:
    ratio = 2 ** (-semitones / 12.0)  # >1 stretches (deeper), <1 compresses (higher)
    up = int(round(ratio * 1000))
    g = np.gcd(up, 1000)
    return up // g, 1000 // g


def synthesize_unit(pipeline, voice_arg, text: str, prosody: Prosody) -> np.ndarray:
    pitch = prosody.pitch_semitones
    # Shift pitch by resampling (which also changes duration), so ask the
    # model for a compensating rate to land at the requested tempo.
    stretch = 2 ** (-pitch / 12.0) if pitch else 1.0
    speed = prosody.speed * stretch
    pieces = []
    with _synth_lock:
        for result in pipeline(text, voice=voice_arg, speed=speed, split_pattern=None):
            if result.audio is not None:
                pieces.append(result.audio.numpy())
    if not pieces:
        return np.zeros(0, dtype=np.float32)
    audio = np.concatenate(pieces).astype(np.float32)
    if pitch:
        up, down = _pitch_ratio(pitch)
        audio = resample_poly(audio, up, down).astype(np.float32)
    return audio


def _group_for_svara(units: list, prosody: Prosody, max_chars: int = 200) -> list:
    """Svara invents words after very short inputs, so speak 2-3 sentences per call
    (the model pauses naturally between them) and keep our own silence only at the
    end of a group, always at paragraph breaks."""
    para = prosody.pause_sentence + prosody.pause_paragraph * 0.5
    groups: list = []
    cur: list = []
    for u in units:
        if cur and len(" ".join(x.text for x in cur)) + 1 + len(u.text) > max_chars:
            groups.append(Unit(" ".join(x.text for x in cur), cur[-1].pause))
            cur = []
        cur.append(u)
        if u.pause >= para:
            groups.append(Unit(" ".join(x.text for x in cur), u.pause))
            cur = []
    if cur:
        groups.append(Unit(" ".join(x.text for x in cur), cur[-1].pause))
    return groups


class RenderCancelled(Exception):
    pass


def render_chunk(chunk: Chunk, pipeline, voice_arg, prosody: Prosody, clone=None,
                 cancel: Optional[threading.Event] = None) -> np.ndarray:
    """Render one delivery chunk. `cancel` is checked between phrases so a stopped
    stream frees the model within one phrase instead of one whole chunk."""
    out = []
    silences = []  # (start, end) sample ranges that must stay silent after conversion
    pos = 0
    from agent import svara
    is_svara = isinstance(voice_arg, svara.SvaraVoice)
    units = _group_for_svara(chunk.units, prosody) if is_svara else chunk.units
    if is_svara:
        # all groups of the chunk are generated together (batched) and checked
        lang = "hi" if re.search(r"[\u0900-\u097F]", chunk.text) else "en"
        try:
            with _synth_lock:
                spoken = svara.synthesize_many(voice_arg, [u.text for u in units], lang,
                                               seed=chunk.index + 1, cancel=cancel)
        except svara.Cancelled:
            raise RenderCancelled()
    for ui, unit in enumerate(units):
        if cancel is not None and cancel.is_set():
            raise RenderCancelled()
        if is_svara:
            audio = spoken[ui]
        else:
            audio = synthesize_unit(pipeline, voice_arg, unit.text, prosody)
        if audio.size:
            if prosody.phrase_mode or is_svara:
                audio = _trim_silence(audio)
            out.append(_fade(audio))
            pos += out[-1].size
        if unit.pause > 0:
            n = int(SAMPLE_RATE * unit.pause)
            out.append(np.zeros(n, dtype=np.float32))
            silences.append((pos, pos + n))
            pos += n
    if not out:
        return np.zeros(0, dtype=np.float32)
    audio = np.concatenate(out)
    if clone is not None:
        if cancel is not None and cancel.is_set():
            raise RenderCancelled()
        with _synth_lock:
            for src_se in clone.src_ses:
                audio = clone.converter.convert(audio, src_se, clone.tgt_se, tau=clone.tau)
        fade = int(SAMPLE_RATE * 0.015)
        for a, b in silences:
            # silence the pause, with a short fade out of the preceding speech
            a2 = min(b, a + fade)
            if a2 > a:
                audio[a:a2] *= np.linspace(1.0, 0.0, a2 - a, dtype=np.float32)
            audio[a2:b] = 0.0
    rng = np.random.default_rng(chunk.index * 7919 + 1)
    if prosody.breath_db:
        from agent import breath
        audio = breath.breathe(audio, silences, prosody.breath_db, rng)
    if clone is not None and clone.texture is not None:
        from agent.voice_clone import texture as tx
        profile, eq_db, add_noise = clone.texture
        audio = tx.apply(audio, profile, eq_db, rng, add_noise=add_noise)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.98:
        audio = audio * (0.98 / peak)
    return audio


def to_wav_bytes(audio: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Translation-aware chunk stream
# --------------------------------------------------------------------------- #

_SCRIPT_RANGES = {
    "h": re.compile(r"[ऀ-ॿ]"),
    "j": re.compile(r"[぀-ヿ一-鿿]"),
    "z": re.compile(r"[一-鿿]"),
    "k": re.compile(r"[가-힯]"),
}


def needs_translation(text: str, lang_code: str) -> bool:
    sample = text[:4000]
    letters = [c for c in sample if c.isalpha()]
    if not letters:
        return False
    if lang_code in _SCRIPT_RANGES:
        native = len(_SCRIPT_RANGES[lang_code].findall(sample))
        return native / len(letters) < 0.5
    if lang_code in ("a", "b"):
        ascii_letters = sum(1 for c in letters if c.isascii())
        return ascii_letters / len(letters) < 0.8
    return True  # latin-script languages: let the translator decide


def _translation_blocks(text: str, limit: int = 1500) -> list[tuple[int, str]]:
    """Paragraph-aligned blocks with their offsets in the original text."""
    blocks, start, cur_len = [], None, 0
    last_end = 0
    for m in re.finditer(r"\S[\s\S]*?(?=\n\s*\n|\Z)", text):
        if start is None:
            start = m.start()
        if cur_len and cur_len + len(m.group(0)) > limit:
            blocks.append((start, text[start:last_end]))
            start, cur_len = m.start(), 0
        cur_len += len(m.group(0))
        last_end = m.end()
    if start is not None:
        blocks.append((start, text[start:last_end]))
    # Oversized single paragraphs: split on sentences.
    out = []
    for off, block in blocks:
        if len(block) <= limit * 2:
            out.append((off, block))
            continue
        acc, acc_off, p = "", off, off
        for s in re.split(rf"(?<={SENTENCE_END})\s+", block):
            if acc and len(acc) + len(s) > limit:
                out.append((acc_off, acc))
                acc, acc_off = "", p
            acc = f"{acc} {s}".strip()
            p += len(s) + 1
        if acc:
            out.append((acc_off, acc))
    return out


def iter_chunks(text: str, voice: str, translate: bool,
                prosody: Optional[Prosody] = None) -> Iterator[Chunk]:
    """Yields delivery chunks lazily (translation happens block by block)."""
    _, _, default_prosody, lang_code = resolve_voice(voice)
    prosody = prosody or default_prosody
    p = get_persona(voice)
    # Svara generates a chunk's sentence groups in one batch, so give it bigger chunks.
    sizes = {"first_chunk_chars": 260, "chunk_chars": 800} if p is not None and p.engine == "svara" else {}
    do_translate = translate and needs_translation(text, lang_code)
    if not do_translate:
        yield from plan_chunks(text, prosody, lang_code, **sizes)
        return
    index = 0
    for offset, block in _translation_blocks(text):
        translated = translate_for_voice(block, translation_voice(voice))
        block_chunks = plan_chunks(
            translated, prosody, lang_code, start_index=index,
            seed=7 + index, **sizes,
        )
        span = len(block)
        for c in block_chunks:
            # map translated offsets back proportionally onto the source text
            ratio_s = (c.char_start) / max(1, len(translated))
            ratio_e = (c.char_end) / max(1, len(translated))
            c.char_start = offset + int(ratio_s * span)
            c.char_end = offset + int(ratio_e * span)
            yield c
        index += len(block_chunks)
