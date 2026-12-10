"""
Svara-TTS voice-clone engine (kenpath/svara-tts-voiceclone-beta).

Unlike the Kokoro + tone-converter path, this model speaks directly in the
reference speaker's voice: a Llama-style LM (3B) writes SNAC audio tokens,
conditioned on the reference clip's own tokens, and SNAC decodes them to 24 kHz
audio. Hindi and Indian English are both supported.

    reference   local_models/voice_refs/<name>.svara.wav   (~10-20 s, one speaker)
                local_models/voice_refs/<name>.svara.txt   optional transcript of it
    tokens      cached next to it as <name>.svara.npy

Prompt (from github.com/Kenpath/svara-tts-inference):
    BOS [human: transcript] [ai: reference audio tokens] [human: target text] SOA SOS
and the model generates audio tokens until END_OF_SPEECH.

Generation is sentence-sized; long texts are planned and paced by longform.
Each sentence is checked against an expected duration and re-sampled if the
model rambled or stopped early (a known failure mode of this model family).
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

MODEL_DIR = os.path.join("local_models", "svara-tts-voiceclone-beta")   # original weights + tokenizer
MLX_DIR = os.path.join("local_models", "svara-mlx-4bit")                # what actually runs (Apple MLX, 4-bit)
SNAC_DIR = os.path.join("local_models", "snac_24khz")
REFS_DIR = os.path.join("local_models", "voice_refs")
SR = 24000

BOS = 128000
END_OF_TURN = 128009
AUDIO_TOKEN = 156939
START_OF_SPEECH, END_OF_SPEECH = 128257, 128258
START_OF_HUMAN, END_OF_HUMAN = 128259, 128260
START_OF_AI, END_OF_AI = 128261, 128262
AUDIO_START = 128266
VOCAB = 4096
TOKENS_PER_SEC = 7 * SR / 2048   # 7 tokens per SNAC frame (~85 ms)

_lock = threading.Lock()
_state: dict = {}

# MLX GPU streams belong to the thread that created them, while jobs and the
# streaming player call us from their own threads. So every MLX call (import,
# load, prefix cache, generation) runs on this one worker thread.
from concurrent.futures import ThreadPoolExecutor
_mlx = ThreadPoolExecutor(max_workers=1, thread_name_prefix="svara-mlx")
_mlx_thread: dict = {}


def _on_mlx(fn, *args, **kwargs):
    if _mlx_thread.get("ident") == threading.get_ident():
        return fn(*args, **kwargs)

    def run():
        _mlx_thread["ident"] = threading.get_ident()
        return fn(*args, **kwargs)
    return _mlx.submit(run).result()


def available() -> bool:
    return os.path.exists(os.path.join(MLX_DIR, "config.json")) and \
        os.path.exists(os.path.join(SNAC_DIR, "config.json"))


def _device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _load():
    return _on_mlx(_load_impl)


def _load_impl():
    with _lock:
        if "model" in _state:
            return _state
        # The 3B LM runs in Apple MLX at 4 bits (~1.8 GB): the fp16 PyTorch model
        # (6.6 GB) does not fit next to the rest of the engine on a 16 GB Mac and
        # ran ~15x slower. Measured on an M4: 4-bit 46 tok/s, 8-bit 26 tok/s
        # (real time needs 82), same pronunciation accuracy. Convert once with:
        #   python -m mlx_lm convert --hf-path local_models/svara-tts-voiceclone-beta \
        #          --mlx-path local_models/svara-mlx-4bit -q --q-bits 4 --q-group-size 64
        from mlx_lm import load as mlx_load
        from snac import SNAC
        dev = _device()
        model, tok = mlx_load(MLX_DIR)
        snac = SNAC.from_pretrained(SNAC_DIR).eval().to(dev)
        _state.update(model=model, tok=tok, snac=snac, dev=dev)
        print(f"Svara-TTS loaded (MLX 4-bit, SNAC on {dev}).")
        return _state


# --------------------------------------------------------------------------- #
# Reference voice
# --------------------------------------------------------------------------- #

@dataclass
class SvaraVoice:
    name: str
    tokens: list            # reference audio tokens (with vocabulary offsets)
    transcript: str
    chars_per_sec: float    # speaking rate used to sanity-check generated length


def ref_paths(name: str) -> tuple[str, str, str]:
    base = os.path.join(REFS_DIR, f"{name}.svara")
    return base + ".wav", base + ".txt", base + ".npy"


def has_reference(name: str) -> bool:
    return os.path.exists(ref_paths(name)[0])


def _encode(audio: np.ndarray) -> list:
    st = _load()
    x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).to(st["dev"]).view(1, 1, -1)
    with torch.inference_mode():
        codes = st["snac"].encode(x)
    c0, c1, c2 = (c[0].tolist() for c in codes)
    out = []
    for i in range(len(c0)):
        frame = (c0[i], c1[2 * i], c2[4 * i], c2[4 * i + 1], c1[2 * i + 1], c2[4 * i + 2], c2[4 * i + 3])
        out.extend(AUDIO_START + k * VOCAB + code for k, code in enumerate(frame))
    return out


_voices: dict = {}


def load_voice(name: str, default_cps: float = 13.0) -> Optional[SvaraVoice]:
    wav, txt, npy = ref_paths(name)
    if not os.path.exists(wav):
        return None
    key = (name, os.path.getmtime(wav))
    if key in _voices:
        return _voices[key]
    import soundfile as sf
    audio, sr = sf.read(wav, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly
        g = np.gcd(sr, SR)
        audio = resample_poly(audio, SR // g, sr // g).astype(np.float32)
    if os.path.exists(npy) and os.path.getmtime(npy) >= os.path.getmtime(wav):
        tokens = np.load(npy).tolist()
    else:
        tokens = _encode(audio)
        np.save(npy, np.array(tokens, dtype=np.int64))
    transcript = open(txt, encoding="utf-8").read().strip() if os.path.exists(txt) else ""
    # A reference clip's own reading rate is a poor guide (e.g. a spelled-out
    # alphabet), so the length check uses a typical calm speaking rate.
    _voices[key] = SvaraVoice(name, tokens, transcript, default_cps)
    return _voices[key]


# --------------------------------------------------------------------------- #
# Synthesis
# --------------------------------------------------------------------------- #

def _text_ids(text: str) -> list:
    tok = _load()["tok"]
    return list(tok.encode(text, add_special_tokens=False))


def _prefix_ids(voice: SvaraVoice) -> list:
    """The part of the prompt that is the same for every sentence: the reference."""
    ids = [BOS]
    if voice.transcript:
        ids += [START_OF_HUMAN, AUDIO_TOKEN] + _text_ids(voice.transcript) \
            + [END_OF_HUMAN, END_OF_TURN]
    return ids + [START_OF_AI, START_OF_SPEECH] + voice.tokens + [END_OF_SPEECH, END_OF_AI, END_OF_TURN]


def _suffix_ids(text: str) -> list:
    return [START_OF_HUMAN, AUDIO_TOKEN] + _text_ids(text) \
        + [END_OF_HUMAN, END_OF_TURN, START_OF_AI, START_OF_SPEECH]


def _prompt_ids(voice: SvaraVoice, text: str) -> list:
    return _prefix_ids(voice) + _suffix_ids(text)


_prefix_cache: dict = {}


def _cached_prefix(voice: SvaraVoice):
    """KV cache of the reference prefix, computed once per voice (saves ~2 s a sentence).
    Returned trimmed back to the prefix, ready for the next sentence."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
    key = (voice.name, id(voice))
    entry = _prefix_cache.get(key)
    if entry is None:
        model = _load()["model"]
        ids = _prefix_ids(voice)
        cache = make_prompt_cache(model)
        model(mx.array(ids)[None], cache=cache)
        mx.eval([c.state for c in cache])
        entry = _prefix_cache[key] = (cache, len(ids))
    cache, n = entry
    extra = cache[0].offset - n
    if extra > 0:
        trim_prompt_cache(cache, extra)
    return cache


def _decode(generated: list) -> np.ndarray:
    codes = [t - AUDIO_START for t in generated if AUDIO_START <= t < AUDIO_START + 7 * VOCAB]
    frames = len(codes) // 7
    if frames < 2:
        return np.zeros(0, dtype=np.float32)
    f = np.array(codes[: frames * 7]).reshape(frames, 7) - np.arange(7) * VOCAB
    f = np.clip(f, 0, VOCAB - 1)
    st = _load()
    dev = st["dev"]
    c0 = torch.tensor(f[:, 0], device=dev).view(1, -1)
    c1 = torch.tensor(f[:, [1, 4]].reshape(-1), device=dev).view(1, -1)
    c2 = torch.tensor(f[:, [2, 3, 5, 6]].reshape(-1), device=dev).view(1, -1)
    with torch.inference_mode():
        audio = st["snac"].decode([c0, c1, c2])
    return audio.reshape(-1).float().cpu().numpy().astype(np.float32)


def synthesize(voice: SvaraVoice, text: str, seed: int = 0, temperature: float = 0.6,
               top_p: float = 0.9, repetition_penalty: float = 1.1, attempts: int = 3) -> np.ndarray:
    """Speak one sentence (or a few) in the reference voice."""
    return _on_mlx(_synthesize, voice, text, seed, temperature, top_p, repetition_penalty, attempts)


def _synthesize(voice, text, seed, temperature, top_p, repetition_penalty, attempts):
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_logits_processors, make_sampler
    st = _load()
    model = st["model"]
    expected = max(0.8, len(text) / voice.chars_per_sec)
    max_new = int(min(4000, (expected * 2.2 + 2) * TOKENS_PER_SEC))
    prompt = mx.array(_suffix_ids(text))
    sampler = make_sampler(temp=temperature, top_p=top_p)
    procs = make_logits_processors(repetition_penalty=repetition_penalty, repetition_context_size=64)
    best = None
    for attempt in range(attempts):
        mx.random.seed(seed * 1000 + attempt)
        gen = []
        finished = False
        cache = _cached_prefix(voice)
        for token, _ in generate_step(prompt, model, max_tokens=max_new, sampler=sampler,
                                      logits_processors=procs, prompt_cache=cache):
            t = int(token)
            if t == END_OF_SPEECH or t == END_OF_AI:
                finished = True
                break
            gen.append(t)
        audio = _decode(gen)
        dur = len(audio) / SR
        ratio = dur / expected
        # Outside this band the model usually skipped text or invented extra words.
        ok = finished and 0.6 <= ratio <= 1.5
        score = abs(np.log(max(ratio, 1e-3))) + (0 if finished else 1)
        if best is None or score < best[0]:
            best = (score, audio)
        if ok:
            return audio
    return best[1]


# --------------------------------------------------------------------------- #
# Batched synthesis with checking (long-form)
# --------------------------------------------------------------------------- #

class Cancelled(Exception):
    pass


BATCH = 4   # sequences generated together: ~97 tok/s on an M4 vs ~40 one at a time
_asr: dict = {}


def _whisper():
    if "model" not in _asr:
        import whisper
        _asr["model"] = whisper.load_model("small", device="cpu")
    return _asr["model"]


def _norm(s: str) -> str:
    import re
    return re.sub(r"[\s,.;:!?।॥\"'“”‘’()\-—–…]", "", s.lower())


def heard_match(audio: np.ndarray, text: str, lang: str) -> float:
    """How closely Whisper's transcript of `audio` matches `text` (0..1).
    Whisper's own Hindi spelling noise puts correct speech around 0.8-0.9;
    skipped or invented words drop it well below 0.7."""
    import difflib
    from scipy.signal import resample_poly
    if audio.size < SR // 4:
        return 0.0
    x = resample_poly(audio, 2, 3).astype(np.float32)  # 24k -> 16k
    out = _whisper().transcribe(x, language=lang, fp16=False, condition_on_previous_text=False)
    return difflib.SequenceMatcher(None, _norm(text), _norm(out["text"])).ratio()


def _generate_batch(voice: SvaraVoice, texts: list, seeds: list, temperature: float,
                    top_p: float, repetition_penalty: float) -> list:
    import mlx.core as mx
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.sample_utils import make_logits_processors, make_sampler
    st = _load_impl()
    prompts = [_prompt_ids(voice, t) for t in texts]
    max_tokens = [int(min(4000, (max(0.8, len(t) / voice.chars_per_sec) * 1.7 + 2) * TOKENS_PER_SEC))
                  for t in texts]
    mx.random.seed(int(seeds[0]))
    gen = BatchGenerator(
        st["model"], stop_tokens=[[END_OF_SPEECH], [END_OF_AI]],
        sampler=make_sampler(temp=temperature, top_p=top_p),
        logits_processors=make_logits_processors(repetition_penalty=repetition_penalty,
                                                 repetition_context_size=64),
    )
    try:
        uids = gen.insert(prompts, max_tokens)
        tokens = {u: [] for u in uids}
        finished = {u: False for u in uids}
        while responses := gen.next_generated():
            for r in responses:
                if r.finish_reason == "stop":
                    finished[r.uid] = True
                else:
                    tokens[r.uid].append(r.token)
    finally:
        gen.close()
    return [(_decode(tokens[u]), finished[u]) for u in uids]


def synthesize_many(voice: SvaraVoice, texts: list, lang: str, seed: int = 0,
                    temperature: float = 0.6, top_p: float = 0.9, repetition_penalty: float = 1.1,
                    rounds: int = 3, min_match: float = 0.72, cancel=None) -> list:
    """Speak several sentence groups, BATCH at a time. Each result is checked for
    length and with Whisper; failures are regenerated (new seed) up to `rounds`
    times and the best take is kept."""
    return _on_mlx(_synthesize_many, voice, texts, lang, seed, temperature, top_p,
                   repetition_penalty, rounds, min_match, cancel)


def _synthesize_many(voice, texts, lang, seed, temperature, top_p, repetition_penalty,
                     rounds, min_match, cancel):
    best: list = [None] * len(texts)   # (score, audio)
    todo = list(range(len(texts)))
    for rnd in range(rounds):
        if not todo:
            break
        failed = []
        for b in range(0, len(todo), BATCH):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            idx = todo[b:b + BATCH]
            results = _generate_batch(voice, [texts[i] for i in idx],
                                      [seed * 7919 + rnd * 104729 + i for i in idx],
                                      temperature, top_p, repetition_penalty)
            for i, (audio, finished) in zip(idx, results):
                expected = max(0.8, len(texts[i]) / voice.chars_per_sec)
                ratio = len(audio) / SR / expected
                if finished and 0.55 <= ratio <= 1.6:
                    match = heard_match(audio, texts[i], lang)
                else:
                    match = 0.0
                score = match - (0 if finished else 0.5) - 0.1 * abs(np.log(max(ratio, 1e-3)))
                if os.environ.get("SVARA_DEBUG"):
                    print(f"svara round {rnd} group {i}: {len(texts[i])} chars, ratio {ratio:.2f}, "
                          f"finished {finished}, heard {match:.2f}", flush=True)
                if best[i] is None or score > best[i][0]:
                    best[i] = (score, audio)
                if match < min_match:
                    failed.append(i)
        todo = failed
    return [b[1] if b is not None else np.zeros(0, dtype=np.float32) for b in best]
