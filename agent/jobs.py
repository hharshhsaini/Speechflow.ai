"""
Background TTS jobs: "Generate" renders the whole text to disk, chunk by chunk,
independently of playback. The player fetches finished chunks to listen while
the rest is still generating, and the full file can be downloaded once done
(or after cancelling, for the part generated so far).

Each job lives in its own temp folder:
    chunk_00000.wav, chunk_00001.wav, ...   playable pieces (24 kHz mono PCM16)
    full.wav                                 written when the job finishes/cancels
    full.mp3                                 encoded on first MP3 download (ffmpeg)
    job.json                                 text, voice and chunk list, rewritten after
                                             every chunk so jobs survive an engine restart

On startup, jobs found on disk are reloaded: finished ones stay downloadable,
and ones the restart cut off become "interrupted" and can be resumed.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

import soundfile as sf

from agent import longform

JOBS_ROOT = os.environ.get("SPEECHFLOW_JOBS_DIR") or os.path.join(tempfile.gettempdir(), "speechflow_jobs")
MAX_JOBS_KEPT = 5
MAX_CHARS = 150_000


@dataclass
class Job:
    id: str
    text: str
    voice: str
    speed: float
    translate: bool
    dir: str
    state: str = "queued"            # queued | running | done | cancelled | error | interrupted
    error: Optional[str] = None
    chunks: list = field(default_factory=list)  # {index, duration, text, char_start, char_end}
    created: float = field(default_factory=time.time)
    finished: Optional[float] = None
    cancel: threading.Event = field(default_factory=threading.Event)
    full_ready: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    def status(self) -> dict:
        with self.lock:
            chunks = list(self.chunks)
        done_chars = chunks[-1]["char_end"] if chunks else 0
        if self.state == "done":
            done_chars = len(self.text)
        return {
            "id": self.id,
            "state": self.state,
            "error": self.error,
            "voice": self.voice,
            "speed": self.speed,
            "total_chars": len(self.text),
            "done_chars": done_chars,
            "progress": round(min(1.0, done_chars / max(1, len(self.text))), 4),
            "duration": round(sum(c["duration"] for c in chunks), 3),
            "chunks": chunks,
            "download_ready": self.full_ready,
            "resumable": self.resumable,
            "created": self.created,
        }

    @property
    def resumable(self) -> bool:
        if self.state not in ("interrupted", "cancelled", "error") or not self.text:
            return False
        with self.lock:
            end = self.chunks[-1]["char_end"] if self.chunks else 0
        return end < len(self.text.rstrip()) - 1

    def chunk_path(self, index: int) -> str:
        return os.path.join(self.dir, f"chunk_{index:05d}.wav")

    @property
    def full_wav(self) -> str:
        return os.path.join(self.dir, "full.wav")


JOBS: dict[str, Job] = {}
_jobs_lock = threading.Lock()


def _save_meta(job: Job):
    with job.lock:
        meta = {"id": job.id, "text": job.text, "voice": job.voice, "speed": job.speed,
                "translate": job.translate, "state": job.state, "error": job.error,
                "created": job.created, "finished": job.finished, "chunks": list(job.chunks)}
    tmp = os.path.join(job.dir, "job.json.part")
    with open(tmp, "w") as f:
        json.dump(meta, f, ensure_ascii=False)
    os.replace(tmp, os.path.join(job.dir, "job.json"))


def _load_from_disk():
    """Reload jobs left by a previous engine process."""
    for job_dir in glob.glob(os.path.join(JOBS_ROOT, "*")):
        if not os.path.isdir(job_dir):
            continue
        job_id = os.path.basename(job_dir)
        meta_file = os.path.join(job_dir, "job.json")
        try:
            if os.path.exists(meta_file):
                with open(meta_file) as f:
                    meta = json.load(f)
            else:  # older job without metadata: rebuild the chunk list from the files
                meta = {"text": "", "voice": "unknown", "speed": 1.0, "translate": True,
                        "state": "done", "created": os.path.getmtime(job_dir), "chunks": []}
                for i, path in enumerate(sorted(glob.glob(os.path.join(job_dir, "chunk_*.wav")))):
                    meta["chunks"].append({"index": i, "duration": round(sf.info(path).duration, 3),
                                           "text": "", "char_start": 0, "char_end": 0})
            job = Job(id=job_id, text=meta.get("text", ""), voice=meta.get("voice", "unknown"),
                      speed=float(meta.get("speed") or 1.0), translate=bool(meta.get("translate", True)),
                      dir=job_dir, state=meta.get("state", "done"), error=meta.get("error"),
                      created=float(meta.get("created") or os.path.getmtime(job_dir)),
                      finished=meta.get("finished"))
            # Trust only chunks whose file was fully written.
            chunks = []
            for c in meta.get("chunks", []):
                if c["index"] != len(chunks) or not os.path.exists(job.chunk_path(c["index"])):
                    break
                chunks.append(c)
            job.chunks = chunks
            if job.state in ("queued", "running"):
                job.state = "interrupted"
                job.error = "Engine stopped while generating"
            job.full_ready = os.path.exists(job.full_wav)
            if not chunks:
                shutil.rmtree(job_dir, ignore_errors=True)
                continue
            JOBS[job_id] = job
            if not job.full_ready:
                threading.Thread(target=_write_full, args=(job,), daemon=True).start()
            if os.path.exists(meta_file):
                _save_meta(job)
        except Exception as e:
            print(f"Could not reload TTS job {job_id}: {e}")


def _cleanup_old_jobs():
    with _jobs_lock:
        finished = sorted((j for j in JOBS.values() if j.state not in ("queued", "running")),
                          key=lambda j: j.created)
        excess = len(JOBS) - MAX_JOBS_KEPT
        for job in finished[:max(0, excess)]:
            JOBS.pop(job.id, None)
            shutil.rmtree(job.dir, ignore_errors=True)


def _write_full(job: Job):
    """Concatenate finished chunks into one WAV without loading them all into memory."""
    with job.lock:
        count = len(job.chunks)
    if not count:
        return
    tmp = job.full_wav + ".part"
    with sf.SoundFile(tmp, "w", samplerate=longform.SAMPLE_RATE, channels=1, subtype="PCM_16", format="WAV") as out:
        for i in range(count):
            data, _ = sf.read(job.chunk_path(i), dtype="int16")
            out.write(data)
    os.replace(tmp, job.full_wav)
    job.full_ready = True


def _run(job: Job, offset: int = 0):
    job.state = "running"
    _save_meta(job)
    try:
        pipeline, voice_arg, prosody, _ = longform.resolve_voice(job.voice)
        clone = longform.resolve_clone(job.voice)
        prosody = longform.scale_prosody(prosody, job.speed)
        for chunk in longform.iter_chunks(job.text[offset:], job.voice, job.translate, prosody):
            chunk.char_start += offset
            chunk.char_end += offset
            if job.cancel.is_set():
                raise longform.RenderCancelled()
            audio = longform.render_chunk(chunk, pipeline, voice_arg, prosody, clone, job.cancel)
            if not audio.size:
                continue
            with job.lock:
                index = len(job.chunks)
            sf.write(job.chunk_path(index), audio, longform.SAMPLE_RATE, subtype="PCM_16")
            with job.lock:
                job.chunks.append({
                    "index": index,
                    "duration": round(len(audio) / longform.SAMPLE_RATE, 3),
                    "text": chunk.text,
                    "char_start": chunk.char_start,
                    "char_end": chunk.char_end,
                })
            _save_meta(job)
        _write_full(job)
        job.state = "done"
    except longform.RenderCancelled:
        _write_full(job)  # keep what was generated downloadable
        job.state = "cancelled"
    except Exception as e:
        print(f"TTS job {job.id} failed: {e}")
        job.error = str(e)
        job.state = "error"
        try:
            _write_full(job)
        except Exception:
            pass
    finally:
        job.finished = time.time()
        try:
            _save_meta(job)
        except Exception as e:
            print(f"Could not save TTS job {job.id}: {e}")


def start_job(text: str, voice: str, speed: float = 1.0, translate: bool = True) -> Job:
    text = (text or "").strip()
    if not text:
        raise ValueError("Empty text")
    if len(text) > MAX_CHARS:
        raise ValueError(f"Text exceeds {MAX_CHARS:,} characters")
    # Single-user studio: a new Generate replaces any job still running.
    for other in list(JOBS.values()):
        if other.state in ("queued", "running"):
            other.cancel.set()
    _cleanup_old_jobs()
    job_id = uuid.uuid4().hex[:12]
    job_dir = os.path.join(JOBS_ROOT, job_id)
    os.makedirs(job_dir, exist_ok=True)
    job = Job(id=job_id, text=text, voice=voice, speed=float(speed or 1.0),
              translate=bool(translate), dir=job_dir)
    with _jobs_lock:
        JOBS[job_id] = job
    threading.Thread(target=_run, args=(job,), daemon=True, name=f"tts-job-{job_id}").start()
    return job


def get_job(job_id: str) -> Optional[Job]:
    return JOBS.get(job_id)


def latest_job() -> Optional[Job]:
    return max(JOBS.values(), key=lambda j: j.created, default=None)


def resume_job(job_id: str) -> Job:
    """Continue an interrupted/cancelled job from where its audio ends."""
    job = JOBS.get(job_id)
    if job is None:
        raise KeyError(job_id)
    if not job.resumable:
        raise ValueError("This generation has nothing left to resume")
    for other in list(JOBS.values()):
        if other is not job and other.state in ("queued", "running"):
            other.cancel.set()
    with job.lock:
        offset = job.chunks[-1]["char_end"] if job.chunks else 0
    for name in ("full.wav", "full.mp3"):
        try:
            os.remove(os.path.join(job.dir, name))
        except FileNotFoundError:
            pass
    job.full_ready = False
    job.cancel = threading.Event()
    job.error = None
    job.state = "queued"
    threading.Thread(target=_run, args=(job, offset), daemon=True, name=f"tts-job-{job_id}").start()
    return job


def cancel_job(job_id: str) -> Optional[Job]:
    job = JOBS.get(job_id)
    if job and job.state in ("queued", "running"):
        job.cancel.set()
    return job


def mp3_path(job: Job) -> str:
    """Encode full.wav to MP3 once (cached)."""
    path = os.path.join(job.dir, "full.mp3")
    if not os.path.exists(path):
        tmp = path + ".part.mp3"
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-i", job.full_wav,
             "-codec:a", "libmp3lame", "-b:a", "128k", tmp],
            check=True,
        )
        os.replace(tmp, path)
    return path


_load_from_disk()
