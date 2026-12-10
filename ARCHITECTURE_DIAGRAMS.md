# 🏗️ SpeechFlow.ai - Architecture Diagrams

## System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         CLIENT BROWSER                          │
│                                                                  │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐   │
│  │ Neural Studio  │  │ Document Reader│  │   Voice Lab    │   │
│  │    (TTS)       │  │   (PDF Audio)  │  │  (Testing)     │   │
│  └────────┬───────┘  └────────┬───────┘  └────────┬───────┘   │
│           │                    │                    │           │
│           └────────────────────┼────────────────────┘           │
│                               │                                 │
└───────────────────────────────┼─────────────────────────────────┘
                                │
                    HTTP / WebSocket
                                │
┌───────────────────────────────▼─────────────────────────────────┐
│                    FASTAPI SERVER (Python)                       │
│                          server.py                               │
│                                                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐         │
│  │ REST APIs    │  │  WebSockets  │  │ Static Files │         │
│  │ /synthesize  │  │  /ws/stream  │  │  /static/*   │         │
│  │ /tokenize    │  │  /ws/stt     │  │              │         │
│  │ /upload-pdf  │  │ /ws/book-rd  │  │              │         │
│  └──────┬───────┘  └──────┬───────┘  └──────────────┘         │
│         │                  │                                     │
│         └──────────────────┼─────────────────────────────────┐ │
│                           │                                   │ │
│  ┌────────────────────────▼─────────────────────────────┐   │ │
│  │              BUSINESS LOGIC LAYER                     │   │ │
│  │  ┌───────────────┐  ┌───────────────┐  ┌──────────┐ │   │ │
│  │  │   agent/      │  │ speechflow/   │  │ PDF Proc │ │   │ │
│  │  │  - tts.py     │  │  - pipeline   │  │  (fitz)  │ │   │ │
│  │  │  - stt.py     │  │  - model.py   │  │          │ │   │ │
│  │  └───────┬───────┘  └───────┬───────┘  └────┬─────┘ │   │ │
│  └──────────┼──────────────────┼───────────────┼───────┘   │ │
│             │                  │               │           │ │
└─────────────┼──────────────────┼───────────────┼───────────┼─┘
              │                  │               │           │
              ▼                  ▼               ▼           ▼
┌─────────────────────────────────────────────────────────────────┐
│                      MODEL & DATA LAYER                          │
│                                                                  │
│  ┌──────────────────┐  ┌──────────────┐  ┌──────────────────┐ │
│  │ Kokoro TTS Model │  │ Whisper STT  │  │  PDF Cache       │ │
│  │ kokoro-v1_0.pth  │  │  (downloaded)│  │  (in-memory)     │ │
│  │    (120MB)       │  │  base/small  │  │                  │ │
│  └──────────────────┘  └──────────────┘  └──────────────────┘ │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │           Voice Embeddings (54 files)                     │  │
│  │  af_heart.pt, af_bella.pt, bm_george.pt, etc.           │  │
│  │  (local_models/voices/)                                   │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## TTS (Text-to-Speech) Flow Diagram



```
┌─────────────────────────────────────────────────────────────────┐
│                    TTS REQUEST FLOW                             │
└─────────────────────────────────────────────────────────────────┘

User Input
  │
  │ "Hello World" + voice: "af_heart" + speed: 1.0
  │
  ▼
┌───────────────────────────────────────┐
│  POST /synthesize                     │
│  FastAPI Endpoint (server.py)         │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  synthesize() - agent/tts.py          │
│  ┌─────────────────────────────────┐  │
│  │ 1. Get language code from voice │  │
│  │    af_heart → lang_code = 'a'   │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  [Optional] Translation               │
│  ┌─────────────────────────────────┐  │
│  │ If translate=True AND voice is  │  │
│  │ non-English → Google Translate  │  │
│  │ "Hello" → "Hola" (Spanish)      │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  get_pipeline(lang_code)              │
│  ┌─────────────────────────────────┐  │
│  │ - Check cache first             │  │
│  │ - Initialize if not exists      │  │
│  │ - Load shared model (lazy)      │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  G2P (Grapheme-to-Phoneme)            │
│  speechflow/pipeline.py               │
│  ┌─────────────────────────────────┐  │
│  │ Text: "Hello World"             │  │
│  │   ↓                             │  │
│  │ Phonemes: "həˈloʊ wɜrld"       │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  Text Chunking (if > 510 phonemes)    │
│  ┌─────────────────────────────────┐  │
│  │ - Split on sentence boundaries  │  │
│  │ - Waterfall algorithm           │  │
│  │ - Priority: .!? > :; > ,—       │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  Neural Model Inference               │
│  speechflow/model.py                  │
│  ┌─────────────────────────────────┐  │
│  │ Input: Phoneme sequence         │  │
│  │   ↓                             │  │
│  │ Text Encoder (Transformer)      │  │
│  │   ↓                             │  │
│  │ Duration Predictor              │  │
│  │   ↓                             │  │
│  │ Length Regulator                │  │
│  │   ↓                             │  │
│  │ Mel Decoder                     │  │
│  │   ↓                             │  │
│  │ Output: Mel-spectrogram         │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  ISTFT Vocoder                        │
│  speechflow/istftnet.py               │
│  ┌─────────────────────────────────┐  │
│  │ Mel-spectrogram                 │  │
│  │   ↓                             │  │
│  │ Inverse STFT                    │  │
│  │   ↓                             │  │
│  │ Audio Waveform (numpy array)    │  │
│  │ Sample rate: 24000 Hz           │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  WAV Encoding                         │
│  ┌─────────────────────────────────┐  │
│  │ import soundfile as sf          │  │
│  │ buffer = io.BytesIO()           │  │
│  │ sf.write(buffer, audio, 24000)  │  │
│  │ return buffer.getvalue()        │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  HTTP Response                        │
│  Content-Type: audio/wav              │
│  Body: WAV file bytes                 │
└───────────┬───────────────────────────┘
           │
           ▼
        Browser
    Audio Playback
```

---

## STT (Speech-to-Text) Flow Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    STT WEBSOCKET FLOW                            │
└─────────────────────────────────────────────────────────────────┘

Microphone
  │
  │ Raw audio stream
  │
  ▼
┌───────────────────────────────────────┐
│  Frontend: Capture Audio              │
│  ┌─────────────────────────────────┐  │
│  │ navigator.mediaDevices          │  │
│  │   .getUserMedia({audio: true})  │  │
│  │                                 │  │
│  │ AudioContext                    │  │
│  │   - Sample rate: 16000 Hz       │  │
│  │   - Format: PCM int16           │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           │ WebSocket Connection
           ▼
┌───────────────────────────────────────┐
│  WS /ws/stt                           │
│  server.py                            │
│  ┌─────────────────────────────────┐  │
│  │ await websocket.accept()        │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  Audio Buffer Management              │
│  ┌─────────────────────────────────┐  │
│  │ audio_buffer = bytearray()      │  │
│  │                                 │  │
│  │ Receive chunks:                 │  │
│  │   audio_buffer.extend(chunk)    │  │
│  │                                 │  │
│  │ Min size: 32KB (2 seconds)      │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  transcribe() - agent/stt.py          │
│  ┌─────────────────────────────────┐  │
│  │ 1. Audio Preprocessing          │  │
│  │    ┌─────────────────────────┐  │  │
│  │    │ bytes → numpy int16     │  │  │
│  │    │ int16 → float32 / 32768 │  │  │
│  │    │ Remove DC offset        │  │  │
│  │    │ Normalize amplitude     │  │  │
│  │    └─────────────────────────┘  │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  Whisper Model Inference              │
│  ┌─────────────────────────────────┐  │
│  │ model = whisper.load_model()    │  │
│  │                                 │  │
│  │ result = model.transcribe(      │  │
│  │   audio_float32,                │  │
│  │   language='en',                │  │
│  │   beam_size=3,                  │  │
│  │   temperature=0                 │  │
│  │ )                               │  │
│  │                                 │  │
│  │ return result["text"]           │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  WebSocket Response                   │
│  ┌─────────────────────────────────┐  │
│  │ await websocket.send_json({     │  │
│  │   "text": "hello world",        │  │
│  │   "is_final": False  # interim  │  │
│  │ })                              │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
        Frontend
  Display Transcription
```

---

## PDF Reader Flow Diagram



```
┌─────────────────────────────────────────────────────────────────┐
│                 PDF AUDIO READER FLOW                            │
└─────────────────────────────────────────────────────────────────┘

User Uploads PDF
  │
  ▼
┌───────────────────────────────────────┐
│  POST /upload-pdf                     │
│  server.py                            │
│  ┌─────────────────────────────────┐  │
│  │ 1. Save to temp file            │  │
│  │ 2. Open with PyMuPDF            │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  Extract All Pages                    │
│  ┌─────────────────────────────────┐  │
│  │ for page_num in range(len(doc)):│  │
│  │   page = doc[page_num]          │  │
│  │                                 │  │
│  │   # Extract text                │  │
│  │   text = page.get_text("text")  │  │
│  │                                 │  │
│  │   # Extract word coordinates    │  │
│  │   words = page.get_text("words")│  │
│  │   # [(x0,y0,x1,y1,text), ...]   │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  Cache in Memory                      │
│  ┌─────────────────────────────────┐  │
│  │ PDF_SESSION = {                 │  │
│  │   "doc": document,              │  │
│  │   "pages": [                    │  │
│  │     {                           │  │
│  │       "page_num": 0,            │  │
│  │       "text": "...",            │  │
│  │       "words": [{...}, ...]     │  │
│  │     },                          │  │
│  │     ...                         │  │
│  │   ]                             │  │
│  │ }                               │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  Pre-warm Page Images                 │
│  (Async background task)              │
│  ┌─────────────────────────────────┐  │
│  │ Render pages 0, 1, 2, 3 as PNG  │  │
│  │ Cache in page_image_cache        │  │
│  └─────────────────────────────────┘  │
└───────────────────────────────────────┘

          ⏱️ (User clicks "Read Page 1")
                      │
                      ▼
┌───────────────────────────────────────┐
│  WS /ws/book-reader                   │
│  server.py                            │
│  ┌─────────────────────────────────┐  │
│  │ Request: {                      │  │
│  │   page_num: 0,                  │  │
│  │   voice: "af_heart",            │  │
│  │   speed: 1.0,                   │  │
│  │   start_word: 0                 │  │
│  │ }                               │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  Get Page Words                       │
│  ┌─────────────────────────────────┐  │
│  │ page_data = PDF_SESSION["pages"]│  │
│  │   [page_num]                    │  │
│  │                                 │  │
│  │ words = page_data["words"]      │  │
│  │   [start_word_idx:]             │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  Split into Sentences                 │
│  ┌─────────────────────────────────┐  │
│  │ sentences = []                  │  │
│  │ current = []                    │  │
│  │                                 │  │
│  │ for word in words:              │  │
│  │   current.append(word)          │  │
│  │   if word ends with [.!?]:      │  │
│  │     sentences.append(current)   │  │
│  │     current = []                │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  Split into Chunks (max 120 chars)    │
│  ┌─────────────────────────────────┐  │
│  │ for sentence in sentences:      │  │
│  │   chunks = []                   │  │
│  │   current = []                  │  │
│  │   char_count = 0                │  │
│  │                                 │  │
│  │   for word in sentence:         │  │
│  │     current.append(word)        │  │
│  │     char_count += len(word)     │  │
│  │                                 │  │
│  │     if char_count >= 120:       │  │
│  │       chunks.append(current)    │  │
│  │       current = []              │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  Generate Audio (TTS)                 │
│  ┌─────────────────────────────────┐  │
│  │ for chunk in chunks:            │  │
│  │   text = join_words(chunk)      │  │
│  │                                 │  │
│  │   # TTS synthesis               │  │
│  │   audio = pipeline(             │  │
│  │     text,                       │  │
│  │     voice=voice,                │  │
│  │     speed=speed                 │  │
│  │   )                             │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  Calculate Word Timing                │
│  ┌─────────────────────────────────┐  │
│  │ def build_reader_timing():      │  │
│  │   # Assign weights              │  │
│  │   for word in chunk:            │  │
│  │     weight = len(word.text)     │  │
│  │     if word.endswith(','):      │  │
│  │       weight += 0.75            │  │
│  │     if word.endswith('.'):      │  │
│  │       weight += 1.35            │  │
│  │                                 │  │
│  │   # Calculate ratios            │  │
│  │   timing = []                   │  │
│  │   for word, weight in words:    │  │
│  │     start = current / total     │  │
│  │     current += weight           │  │
│  │     end = current / total       │  │
│  │                                 │  │
│  │     timing.append({             │  │
│  │       "word_index": idx,        │  │
│  │       "start_ratio": start,     │  │
│  │       "end_ratio": end          │  │
│  │     })                          │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  Send Audio + Timing                  │
│  ┌─────────────────────────────────┐  │
│  │ await websocket.send_json({     │  │
│  │   "type": "audio_with_timing",  │  │
│  │   "audio": base64_audio,        │  │
│  │   "timing": [                   │  │
│  │     {                           │  │
│  │       "word_index": 0,          │  │
│  │       "start_ratio": 0.0,       │  │
│  │       "end_ratio": 0.15,        │  │
│  │       "word": "Hello"           │  │
│  │     },                          │  │
│  │     ...                         │  │
│  │   ],                            │  │
│  │   "text": "Hello world"         │  │
│  │ })                              │  │
│  └─────────────────────────────────┘  │
└───────────┬───────────────────────────┘
           │
           ▼
┌───────────────────────────────────────┐
│  Frontend: Play & Highlight           │
│  ┌─────────────────────────────────┐  │
│  │ // Play audio                   │  │
│  │ audio.play()                    │  │
│  │                                 │  │
│  │ // Update highlights            │  │
│  │ audio.ontimeupdate = () => {    │  │
│  │   const current = audio.time    │  │
│  │   const duration = audio.dur    │  │
│  │                                 │  │
│  │   timing.forEach(t => {         │  │
│  │     const start = t.start *dur  │  │
│  │     const end = t.end * dur     │  │
│  │                                 │  │
│  │     if (current >= start &&     │  │
│  │         current < end) {        │  │
│  │       highlight(t.word_index)   │  │
│  │     }                           │  │
│  │   })                            │  │
│  │ }                               │  │
│  └─────────────────────────────────┘  │
└───────────────────────────────────────┘
```

---

## Caching Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    CACHING LAYERS                                │
└─────────────────────────────────────────────────────────────────┘

┌───────────────────────────────────────┐
│  Level 1: Model Cache (Global)        │
│  ┌─────────────────────────────────┐  │
│  │ _shared_model = None            │  │
│  │                                 │  │
│  │ def get_shared_model():         │  │
│  │   if _shared_model is None:     │  │
│  │     _shared_model = load()      │  │
│  │   return _shared_model          │  │
│  │                                 │  │
│  │ Benefit: Single instance        │  │
│  │ Size: ~480 MB                   │  │
│  │ Lifetime: Process lifetime      │  │
│  └─────────────────────────────────┘  │
└───────────────────────────────────────┘

┌───────────────────────────────────────┐
│  Level 2: Pipeline Cache (Per-Lang)   │
│  ┌─────────────────────────────────┐  │
│  │ _pipeline_cache = {             │  │
│  │   'a': KPipeline(model),  # EN  │  │
│  │   'e': KPipeline(model),  # ES  │  │
│  │   'j': KPipeline(model),  # JA  │  │
│  │   ...                           │  │
│  │ }                               │  │
│  │                                 │  │
│  │ Benefit: Reuse G2P              │  │
│  │ Size: ~10 MB per language       │  │
│  │ Lifetime: Process lifetime      │  │
│  └─────────────────────────────────┘  │
└───────────────────────────────────────┘

┌───────────────────────────────────────┐
│  Level 3: Translation Cache (LRU)     │
│  ┌─────────────────────────────────┐  │
│  │ @lru_cache(maxsize=256)         │  │
│  │ def _translate_chunk():         │  │
│  │   ...                           │  │
│  │                                 │  │
│  │ Cache key:                      │  │
│  │   (text, target_lang)           │  │
│  │                                 │  │
│  │ Benefit: Skip API calls         │  │
│  │ Size: ~256 * 5KB = 1.3 MB       │  │
│  │ Lifetime: Process lifetime      │  │
│  │ Eviction: LRU (least recent)    │  │
│  └─────────────────────────────────┘  │
└───────────────────────────────────────┘

┌───────────────────────────────────────┐
│  Level 4: PDF Session Cache           │
│  ┌─────────────────────────────────┐  │
│  │ PDF_SESSION = {                 │  │
│  │   "doc": PyMuPDF doc,           │  │
│  │   "pages": [...],  # Text data  │  │
│  │   "page_image_cache": {         │  │
│  │     0: png_bytes,               │  │
│  │     1: png_bytes,               │  │
│  │     ...                         │  │
│  │   },                            │  │
│  │   "version": 1                  │  │
│  │ }                               │  │
│  │                                 │  │
│  │ Benefit: Fast page access       │  │
│  │ Size: ~2 MB per page image      │  │
│  │ Lifetime: Until new PDF upload  │  │
│  │ Pre-warming: Next 2-3 pages     │  │
│  └─────────────────────────────────┘  │
└───────────────────────────────────────┘

         Cache Hit Rate Targets:
         ┌────────────────────────┐
         │ Model Cache:     100%  │
         │ Pipeline Cache:  100%  │
         │ Translation:     60%+  │
         │ PDF Images:      80%+  │
         └────────────────────────┘
```

---

## Deployment Architecture



```
┌─────────────────────────────────────────────────────────────────┐
│                    PRODUCTION DEPLOYMENT                         │
└─────────────────────────────────────────────────────────────────┘

                    Internet
                       │
                       ▼
┌─────────────────────────────────────────┐
│         Load Balancer (NGINX)           │
│  - SSL Termination                      │
│  - Rate Limiting                        │
│  - Static File Caching                  │
└───────────┬─────────────────────────────┘
           │
           │ Round Robin
           ├──────────────┬──────────────┐
           ▼              ▼              ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│ Container 1  │ │ Container 2  │ │ Container 3  │
│              │ │              │ │              │
│ FastAPI App  │ │ FastAPI App  │ │ FastAPI App  │
│ Port: 8000   │ │ Port: 8000   │ │ Port: 8000   │
│              │ │              │ │              │
│ Models:      │ │ Models:      │ │ Models:      │
│ - Kokoro     │ │ - Kokoro     │ │ - Kokoro     │
│ - Whisper    │ │ - Whisper    │ │ - Whisper    │
│              │ │              │ │              │
│ Memory: 2GB  │ │ Memory: 2GB  │ │ Memory: 2GB  │
│ CPU: 2 cores │ │ CPU: 2 cores │ │ CPU: 2 cores │
└──────────────┘ └──────────────┘ └──────────────┘

┌─────────────────────────────────────────┐
│           Shared Storage (S3)           │
│  - User uploaded PDFs                   │
│  - Generated audio cache (optional)     │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│      Monitoring & Logging               │
│  - Prometheus (metrics)                 │
│  - Grafana (dashboards)                 │
│  - ELK Stack (logs)                     │
│  - Sentry (error tracking)              │
└─────────────────────────────────────────┘
```

---

## Request/Response Timing Breakdown

```
┌─────────────────────────────────────────────────────────────────┐
│              TTS REQUEST TIMELINE (500ms total)                  │
└─────────────────────────────────────────────────────────────────┘

0ms     ┌─────────────────────────────────────────────────────┐
        │ HTTP Request Received                               │
10ms    ├─────────────────────────────────────────────────────┤
        │ Input Validation & Parsing                          │
        │ - Parse JSON                                        │
        │ - Validate text length                              │
        │ - Validate voice ID                                 │
30ms    ├─────────────────────────────────────────────────────┤
        │ [Optional] Translation                              │
        │ - API call: 0-500ms                                 │
        │ - Cache hit: 0ms                                    │
100ms   ├─────────────────────────────────────────────────────┤
        │ G2P (Grapheme to Phoneme)                           │
        │ - Text parsing                                      │
        │ - Dictionary lookup                                 │
        │ - Phoneme generation                                │
150ms   ├─────────────────────────────────────────────────────┤
        │ Model Inference                                     │
        │ - Text encoder: 50ms                                │
        │ - Duration predictor: 30ms                          │
        │ - Mel decoder: 120ms                                │
350ms   ├─────────────────────────────────────────────────────┤
        │ ISTFT Vocoder                                       │
        │ - Mel to audio waveform                             │
        │ - ~100ms                                            │
450ms   ├─────────────────────────────────────────────────────┤
        │ WAV Encoding                                        │
        │ - Numpy to WAV format                               │
        │ - ~30ms                                             │
480ms   ├─────────────────────────────────────────────────────┤
        │ Network Transfer                                    │
        │ - ~20ms (local)                                     │
        │ - ~100ms (internet)                                 │
500ms   └─────────────────────────────────────────────────────┘
        Response Complete

Optimization Opportunities:
├─ Use GPU → 50% faster inference (350ms → 175ms)
├─ Model quantization → 2x faster (350ms → 175ms)
├─ Translation cache → Skip 500ms API call
└─ Batch processing → 30% overhead reduction
```

---

## Data Flow Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    DATA FLOW OVERVIEW                            │
└─────────────────────────────────────────────────────────────────┘

User Actions                 Data Type           Processing
    │                            │                    │
    ▼                            ▼                    ▼

┌─────────────┐            ┌─────────────┐     ┌──────────────┐
│ Type Text   │ ────────►  │ String      │ ──► │ Validation   │
└─────────────┘            │ (UTF-8)     │     │ - Max length │
                           │ Max: 10KB   │     │ - Sanitize   │
                           └─────────────┘     └──────────────┘
                                  │
                                  ▼
                           ┌─────────────┐     ┌──────────────┐
                           │ Translation │ ──► │ Google API   │
                           │ (optional)  │     │ or Cache     │
                           └─────────────┘     └──────────────┘
                                  │
                                  ▼
                           ┌─────────────┐     ┌──────────────┐
                           │ Phonemes    │ ──► │ G2P Engine   │
                           │ (string)    │     │ - Dictionary │
                           │ Max: 510    │     │ - Rules      │
                           └─────────────┘     └──────────────┘
                                  │
                                  ▼
                           ┌─────────────┐     ┌──────────────┐
                           │ Token IDs   │ ──► │ Neural Model │
                           │ (tensor)    │     │ - Encoder    │
                           │ Shape: [N]  │     │ - Decoder    │
                           └─────────────┘     └──────────────┘
                                  │
                                  ▼
                           ┌─────────────┐     ┌──────────────┐
                           │ Mel-Spec    │ ──► │ ISTFT        │
                           │ (tensor)    │     │ Vocoder      │
                           │ Shape:      │     │              │
                           │ [T, 80]     │     │              │
                           └─────────────┘     └──────────────┘
                                  │
                                  ▼
                           ┌─────────────┐     ┌──────────────┐
                           │ Audio       │ ──► │ WAV Encoder  │
                           │ (numpy)     │     │              │
                           │ 24000 Hz    │     │              │
                           │ float32     │     │              │
                           └─────────────┘     └──────────────┘
                                  │
                                  ▼
                           ┌─────────────┐     ┌──────────────┐
                           │ WAV Bytes   │ ──► │ HTTP         │
                           │ (bytes)     │     │ Response     │
                           │ ~50KB/sec   │     │              │
                           └─────────────┘     └──────────────┘
                                  │
                                  ▼
┌─────────────┐            ┌─────────────┐     ┌──────────────┐
│ Play Audio  │ ◄──────────│ Audio       │ ◄── │ Browser      │
└─────────────┘            │ Playback    │     │ Decode       │
                           └─────────────┘     └──────────────┘
```

---

## Error Handling Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                    ERROR HANDLING STRATEGY                       │
└─────────────────────────────────────────────────────────────────┘

                  Request Received
                         │
                         ▼
              ┌──────────────────────┐
              │ Input Validation     │
              └──────────┬───────────┘
                         │
         ┌───────────────┼───────────────┐
         │ Valid?                        │ Invalid
         ▼                               ▼
    ┌─────────┐                  ┌──────────────┐
    │ Process │                  │ HTTP 400     │
    └────┬────┘                  │ Bad Request  │
         │                       └──────────────┘
         ▼
┌─────────────────┐
│ Try Synthesis   │
└────┬────────────┘
     │
     │ Exception?
     ├──────────────────┬───────────────────┐
     │ Success          │ Model Error       │ Network Error
     ▼                  ▼                   ▼
┌─────────┐      ┌──────────────┐   ┌──────────────┐
│ Return  │      │ Try Fallback │   │ Retry 3x     │
│ Audio   │      │ Voice        │   │ with backoff │
└─────────┘      └──────┬───────┘   └──────┬───────┘
                        │                  │
                        │ Still fails?     │ Still fails?
                        ▼                  ▼
                 ┌──────────────┐   ┌──────────────┐
                 │ HTTP 500     │   │ HTTP 503     │
                 │ Log error    │   │ Service      │
                 │ Alert team   │   │ Unavailable  │
                 └──────────────┘   └──────────────┘

Error Response Format:
{
  "error": {
    "code": "SYNTHESIS_FAILED",
    "message": "Failed to generate audio",
    "details": "Model inference timeout",
    "retry_after": 5  # seconds
  }
}

Fallback Chain:
1. Try requested voice
2. Try default voice for that language
3. Try 'af_heart' (universal fallback)
4. Return error if all fail
```

---

## Security Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    SECURITY LAYERS                               │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ Layer 1: Network Security               │
│  ┌───────────────────────────────────┐  │
│  │ • HTTPS only (SSL/TLS)            │  │
│  │ • CORS configuration              │  │
│  │ • Rate limiting (100 req/min)     │  │
│  │ • DDoS protection                 │  │
│  └───────────────────────────────────┘  │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ Layer 2: Input Validation               │
│  ┌───────────────────────────────────┐  │
│  │ • Text length limits (10KB)       │  │
│  │ • File size limits (50MB)         │  │
│  │ • Format validation               │  │
│  │ • SQL injection prevention        │  │
│  │ • XSS prevention                  │  │
│  └───────────────────────────────────┘  │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ Layer 3: Authentication (Optional)       │
│  ┌───────────────────────────────────┐  │
│  │ • API key authentication          │  │
│  │ • JWT tokens                      │  │
│  │ • OAuth2 integration              │  │
│  └───────────────────────────────────┘  │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ Layer 4: Data Protection                │
│  ┌───────────────────────────────────┐  │
│  │ • Temp file cleanup               │  │
│  │ • No persistent user data         │  │
│  │ • Environment variable secrets    │  │
│  │ • No logging of sensitive data    │  │
│  └───────────────────────────────────┘  │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ Layer 5: Resource Limits                │
│  ┌───────────────────────────────────┐  │
│  │ • Memory limits per request       │  │
│  │ • Timeout limits (30s)            │  │
│  │ • Concurrent request limits       │  │
│  │ • Disk space monitoring           │  │
│  └───────────────────────────────────┘  │
└─────────────────────────────────────────┘
```

---

## Summary: Key Architecture Decisions

### ✅ What We Did Well:
1. **Local-first approach** - Privacy & speed
2. **Lazy loading** - Fast startup, memory efficient
3. **Caching strategy** - Multiple layers for performance
4. **Async I/O** - Handle concurrent requests
5. **WebSocket streaming** - Real-time user experience
6. **Fallback mechanisms** - Graceful degradation
7. **Modular design** - Easy to maintain & extend

### 🎯 Trade-offs Made:
| Decision | Pro | Con |
|----------|-----|-----|
| Monolithic | Simple deployment | Hard to scale components independently |
| In-memory cache | Fast access | Lost on restart |
| Local models | Privacy, speed | Large memory footprint |
| Lazy loading | Fast startup | First request slower |
| WebSocket | Real-time | More complex than REST |

### 🚀 Future Scalability:
- Horizontal scaling with load balancer
- Redis for distributed caching
- GPU acceleration for 2-3x speedup
- Model quantization for 50% memory reduction
- CDN for static assets
- Microservices split (TTS, STT, PDF services)

