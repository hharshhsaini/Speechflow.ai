'# 🎯 SpeechFlow.ai - Complete Interview Preparation Guide

## 📋 Table of Contents
1. [Project Overview](#project-overview)
2. [Tech Stack Deep Dive](#tech-stack-deep-dive)
3. [Project Architecture](#project-architecture)
4. [File-by-File Code Explanation](#file-by-file-code-explanation)
5. [Key Features Explained](#key-features-explained)
6. [Interview Questions & Answers](#interview-questions--answers)
7. [Common Challenges & Solutions](#common-challenges--solutions)

---

## 🎯 Project Overview

### Kya hai ye project?
**SpeechFlow.ai** ek professional-grade AI platform hai jo 3 main features provide karta hai:
1. **Text-to-Speech (TTS)** - Text ko natural voice mein convert karta hai
2. **Speech-to-Text (STT)** - Voice recording ko text mein convert karta hai
3. **PDF Reader** - PDF documents ko audio mein convert karke read karta hai

### Kyun banaya?
- Local-first approach (privacy focused)
- High-fidelity voice synthesis
- 54+ different voices in multiple languages
- Real-time transcription

### Main USPs:
✅ **Completely Local** - Internet ki zarurat nahi (optional LLM ke liye)  
✅ **54+ Voices** - Multiple accents aur languages  
✅ **Real-time Processing** - Fast response time  
✅ **Professional UI** - Modern glassmorphism design  

---

## 🛠️ Tech Stack Deep Dive

### Backend Technologies

#### 1. **FastAPI** (Python Web Framework)
```python
# Kyun use kiya?
- Async support (better performance)
- Automatic API documentation (Swagger UI)
- Type hints support
- WebSocket support (real-time communication)
- Fast performance (Starlette + Pydantic)
```

**Interview Questions:**
- Q: FastAPI vs Flask difference?
- A: FastAPI async hai, type hints support karta hai, aur built-in validation hai. Flask synchronous hai aur simpler hai.

#### 2. **Kokoro TTS Engine**
```python
# Neural network based TTS
- Local model (.pth file) - 120MB
- Phoneme-based synthesis
- Multiple voice embeddings
- High quality output
```

**Key Concepts:**
- **Phonemes**: Smallest unit of sound (like "th", "s", "a")
- **Voice Embedding**: Mathematical representation of a voice
- **ISTFT**: Inverse Short-Time Fourier Transform (audio generation)

#### 3. **OpenAI Whisper** (Speech Recognition)
```python
# Models available:
- tiny: 39M params (fastest)
- base: 74M params (balanced)
- small: 244M params (good quality)
- medium: 769M params
- large: 1550M params (best quality)
```

#### 4. **PyMuPDF** (PDF Processing)
```python
# Features:
- PDF text extraction
- Page-by-page reading
- Sentence-level chunking
```

### Frontend Technologies

#### 1. **Vanilla JavaScript**
- No framework overhead
- Direct DOM manipulation
- WebSocket communication
- Audio handling

#### 2. **Modern CSS**
- Glassmorphism effects
- Dark mode design
- Responsive layout
- CSS Grid & Flexbox

#### 3. **HTML5 Audio API**
- Real-time audio playback
- Recording capabilities
- Format conversion

---

## 🏗️ Project Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    CLIENT BROWSER                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │  Neural      │  │   Document   │  │  Voice Lab   │  │
│  │  Studio      │  │   Reader     │  │              │  │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  │
│         │                  │                  │          │
│         └──────────────────┼──────────────────┘          │
│                           │                              │
└───────────────────────────┼──────────────────────────────┘
                            │ HTTP/WebSocket
                            ▼
┌─────────────────────────────────────────────────────────┐
│                  FASTAPI SERVER (server.py)             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │   /tts       │  │   /stt       │  │  /pdf-read   │  │
│  │  endpoint    │  │  endpoint    │  │   endpoint   │  │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  │
│         │                  │                  │          │
└─────────┼──────────────────┼──────────────────┼──────────┘
          │                  │                  │
          ▼                  ▼                  ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│  Kokoro TTS     │ │ Whisper STT     │ │  PyMuPDF        │
│  Engine         │ │ Engine          │ │  Engine         │
│  (speechflow/)  │ │ (agent/stt.py)  │ │                 │
└─────────────────┘ └─────────────────┘ └─────────────────┘
          │                  │                  │
          ▼                  ▼                  ▼
┌─────────────────────────────────────────────────────────┐
│              LOCAL MODEL FILES                          │
│  • kokoro-v1_0.pth (120MB TTS model)                   │
│  • 54 voice embeddings (.bin files)                     │
│  • Whisper model (auto-downloaded)                      │
└─────────────────────────────────────────────────────────┘
```

### Request Flow Example:

**TTS Flow:**
```
1. User types text → "Hello World"
2. Frontend sends POST /tts with {text, voice}
3. Server converts text to phonemes
4. Kokoro model generates mel-spectrogram
5. ISTFT converts to audio waveform
6. Server returns audio file
7. Browser plays audio
```

**STT Flow:**
```
1. User records voice
2. Frontend sends audio to /stt
3. Whisper model transcribes
4. Server returns text
5. Frontend displays text
```

---

## 📁 File-by-File Code Explanation

### Core Files Analysis



## 📄 1. SERVER.PY - Main Application File

### Overview
Ye main FastAPI application file hai jo saare endpoints handle karti hai.

### Key Components:

#### A. **Imports & Setup**
```python
from fastapi import FastAPI, WebSocket
from agent.tts import synthesize, tokenize_for_voice
from agent.stt import transcribe
```
**Interview Question**: FastAPI kyun use kiya?
**Answer**: 
- Async support for better performance
- Automatic API documentation (Swagger UI at /docs)
- Type validation via Pydantic
- WebSocket support for real-time communication

#### B. **PDF Session Management**
```python
PDF_SESSION = {
    "doc": None,           # PyMuPDF document object
    "pages": [],          # Cached page data
    "path": "",           # Temporary file path
    "version": 0,         # Session versioning
    "page_image_cache": {}, # Pre-rendered page images
    "page_image_tasks": {}  # Async rendering tasks
}
```
**Kyun**: In-memory caching se fast access milta hai. PDF baar-baar disk se read nahi karna padta.

#### C. **Main Endpoints**

##### 1. **GET /**
```python
@app.get("/")
async def get_index():
    return FileResponse("static/index.html")
```
- Homepage serve karta hai

##### 2. **GET /voices**
```python
@app.get("/voices")
async def api_voices():
    registry = get_all_voices()
    grouped = {}
    for vid, info in registry.items():
        lang = info['lang']
        if lang not in grouped:
            grouped[lang] = []
        grouped[lang].append(item)
    return grouped
```
**Kya karta hai**: 54 voices ko language ke basis pe group karke return karta hai
**Output Format**: 
```json
{
  "American English": [
    {"id": "af_heart", "name": "Heart", "gender": "Female"},
    ...
  ],
  "British English": [...],
  ...
}
```

##### 3. **POST /synthesize** (TTS - Text to Speech)
```python
@app.post("/synthesize")
async def api_synthesize(req: SynthesisRequest):
    audio_bytes = synthesize(
        req.text, 
        voice=req.voice, 
        speed=req.speed, 
        translate=req.translate
    )
    return HTMLResponse(content=audio_bytes, media_type="audio/wav")
```

**Flow**:
```
Text Input → Phoneme Conversion → Neural Model → Audio Waveform → WAV File
```

**Pydantic Model**:
```python
class SynthesisRequest(BaseModel):
    text: str              # Input text
    voice: str            # Voice ID (e.g., 'af_heart')
    speed: Optional[float] = 1.0  # Speed multiplier
    translate: Optional[bool] = True  # Auto-translate to target language
```

##### 4. **POST /tokenize** 
```python
@app.post("/tokenize")
async def api_tokenize(req: TokenizeRequest):
    token_data = await asyncio.to_thread(
        tokenize_for_voice, 
        req.text, 
        req.voice, 
        req.translate
    )
    return token_data
```
**Kya karta hai**: Text ko phonemes mein convert karta hai WITHOUT audio generation
**Use Case**: Frontend pe real-time phoneme display karna (Neural Tokens feature)

**Output**:
```json
{
  "text": "Hello World",
  "phonemes": "həˈloʊ wɜrld"
}
```

##### 5. **WebSocket /ws/stream** (Real-time Streaming TTS)
```python
@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    await websocket.accept()
    while True:
        data = await websocket.receive_text()
        # Parse request
        text = data.get("text")
        voice = data.get("voice")
        
        # Generate audio in chunks
        for _, ps, audio in pipeline(text, voice=voice, speed=speed):
            if audio is not None:
                # Send chunk to client
                await websocket.send_json({
                    "type": "audio_chunk",
                    "data": base64.b64encode(audio_bytes),
                    "phonemes": ps
                })
        
        await websocket.send_json({"type": "done"})
```

**Interview Question**: WebSocket vs HTTP difference?
**Answer**:
- **HTTP**: Request-response model, client initiates
- **WebSocket**: Bi-directional, persistent connection, real-time data streaming
- **Use case**: Streaming audio chunks as they're generated (better UX)

##### 6. **WebSocket /ws/stt** (Real-time Speech Recognition)
```python
@app.websocket("/ws/stt")
async def websocket_stt(websocket: WebSocket):
    audio_buffer = bytearray()
    
    while True:
        message = await websocket.receive()
        
        # Receive audio chunks
        data = message.get("bytes")
        audio_buffer.extend(data)
        
        # Transcribe when buffer is sufficient
        if len(audio_buffer) >= STT_INTERIM_MIN_BYTES:
            transcript = await asyncio.to_thread(
                transcribe, 
                bytes(audio_buffer)
            )
            await websocket.send_json({
                "text": transcript, 
                "is_final": False
            })
```

**Key Concepts**:
- **Streaming transcription**: Audio chunks continuously receive aur process hote hain
- **Interim results**: Partial transcripts send karte hain for better UX
- **Buffer management**: Memory efficient processing

##### 7. **POST /upload-pdf**
```python
@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    # Save to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    
    # Open with PyMuPDF
    doc = fitz.open(tmp_path)
    
    # Extract all pages
    for i in range(len(doc)):
        page_info = build_pdf_page_info(i)
        PDF_SESSION["pages"].append(page_info)
    
    return {"total_pages": len(doc), "pages": pages_data}
```

**What happens**:
1. PDF upload hoti hai
2. Temporary file mein save hoti hai
3. PyMuPDF se open karke text extract karte hain
4. Word-level coordinates save karte hain (highlighting ke liye)
5. Memory mein cache kar lete hain

##### 8. **GET /pdf-page-image/{page_num}**
```python
@app.get("/pdf-page-image/{page_num}")
async def get_pdf_page_image(page_num: int):
    img_data = await get_cached_pdf_page_image(page_num)
    return Response(content=img_data, media_type="image/png")
```

**Caching Strategy**:
```python
async def get_cached_pdf_page_image(page_num: int):
    # Check cache first
    if page_num in PDF_SESSION["page_image_cache"]:
        return PDF_SESSION["page_image_cache"][page_num]
    
    # Render asynchronously
    image_bytes = await asyncio.to_thread(
        render_pdf_page_image_bytes, 
        page_num
    )
    
    # Cache for future requests
    PDF_SESSION["page_image_cache"][page_num] = image_bytes
    return image_bytes
```

**Pre-warming**:
```python
async def prewarm_pdf_page_images(page_numbers: list[int]):
    for page_num in page_numbers:
        await get_cached_pdf_page_image(page_num)

# Usage: Pre-render next 2-3 pages
asyncio.create_task(prewarm_pdf_page_images([page_num, page_num+1, page_num+2]))
```

**Interview Question**: Caching kyun important hai?
**Answer**: 
- PDF rendering CPU-intensive hai (100-200ms per page)
- Pre-caching se user ko instant response milta hai
- Memory trade-off: Space ke badle speed

##### 9. **WebSocket /ws/book-reader** (PDF Audio Reader)
```python
@app.websocket("/ws/book-reader")
async def websocket_book_reader(websocket: WebSocket):
    # Get page data
    page_data = get_cached_pdf_page_info(page_num)
    words_to_read = page_data["words"][start_word_idx:]
    
    # Split into sentences
    sentences = split_into_sentences(words_to_read)
    
    for sent_words in sentences:
        # Further split into chunks
        reader_chunks = split_reader_chunks(sent_words, max_chars=120)
        
        for chunk_words in reader_chunks:
            text_to_synthesize = join_reader_words(chunk_words)
            
            # Generate audio
            results = [r for r in pipeline(text_to_synthesize, voice=voice)]
            
            # Build timing data for word highlighting
            timing_data = build_reader_timing(chunk_words)
            
            # Send audio + timing
            await websocket.send_json({
                "type": "audio_with_timing",
                "audio": base64_audio,
                "timing": timing_data,
                "text": text_to_synthesize
            })
```

**Key Algorithm: Text Chunking**
```python
def split_reader_chunks(words, max_chars: int = 120):
    chunks = []
    current = []
    current_chars = 0
    
    for word in words:
        current.append(word)
        current_chars += len(word["text"])
        
        # Break on punctuation
        is_strong_break = bool(re.search(r'[.!?]$', word["text"]))
        
        if is_strong_break or current_chars >= max_chars:
            chunks.append(current)
            current = []
            current_chars = 0
    
    return chunks
```

**Word Timing Algorithm**:
```python
def build_reader_timing(words):
    weighted_words = []
    total_weight = 0.0
    
    for word in words:
        # Weight based on word length
        weight = float(max(1, len(word["text"])))
        
        # Extra weight for punctuation
        if re.search(r'[,;:]$', word["text"]):
            weight += 0.75
        if re.search(r'[.!?]$', word["text"]):
            weight += 1.35
        
        weighted_words.append((word, weight))
        total_weight += weight
    
    # Calculate time ratios
    timing = []
    current = 0.0
    
    for word, weight in weighted_words:
        start_ratio = current / total_weight
        current += weight
        end_ratio = current / total_weight
        
        timing.append({
            "word_index": word["word_index"],
            "start_ratio": start_ratio,
            "end_ratio": end_ratio,
            "word": word["text"]
        })
    
    return timing
```

**Interview Question**: Timing calculation mein weight kyun use kiya?
**Answer**: 
- Longer words zyada time lete hain speak karne mein
- Punctuation marks natural pauses add karte hain
- Proportional distribution se better synchronization milta hai

---

## 📄 2. AGENT/TTS.PY - Text-to-Speech Engine

### Overview
Ye file Kokoro TTS model ko manage karti hai aur voice synthesis handle karti hai.

### Key Components:

#### A. **Model Loading (Lazy Loading)**
```python
_shared_model = None

def get_shared_model():
    global _shared_model
    if _shared_model is None:
        if os.path.exists(LOCAL_MODEL_PATH):
            _shared_model = KModel(
                config=LOCAL_CONFIG_PATH, 
                model=LOCAL_MODEL_PATH
            ).eval()
        else:
            # Auto-download from Hugging Face
            _shared_model = KModel().eval()
    return _shared_model
```

**Interview Question**: Lazy loading kyun use kiya?
**Answer**:
- Model load karna slow hai (2-3 seconds)
- Server startup fast hota hai (health checks pass ho jate hain)
- Memory efficient (jab zarurat ho tabhi load hota hai)

#### B. **Voice Registry**
```python
VOICE_REGISTRY = {
    'af_heart': {
        'name': 'Heart',
        'lang': 'American English',
        'gender': 'Female',
        'lang_code': 'a',
        'quality': 'A'
    },
    # ... 54 voices total
}
```

**Language Codes**:
- `a` = American English
- `b` = British English  
- `e` = Spanish (español)
- `f` = French (français)
- `h` = Hindi
- `i` = Italian
- `j` = Japanese
- `k` = Korean
- `p` = Portuguese
- `z` = Chinese (中文)

#### C. **Translation System**
```python
def translate_for_voice(text: str, voice: str) -> str:
    # Get target language
    settings = get_voice_settings(voice)
    target_lang = settings['translate_code']  # e.g., 'es' for Spanish
    
    # Split long text into chunks (max 3500 chars)
    for chunk in _split_translation_text(text):
        # Call Google Translate API
        translated = _translate_chunk(chunk, target_lang)
        translated_chunks.append(translated)
    
    return "\n\n".join(translated_chunks)
```

**API Details**:
```python
@lru_cache(maxsize=256)  # Cache translations
def _translate_chunk(text: str, target_lang: str) -> str:
    url = "https://translate.googleapis.com/translate_a/single"
    params = {
        "client": "gtx",
        "sl": "auto",      # Auto-detect source language
        "tl": target_lang, # Target language
        "dt": "t",         # Translation type
        "dj": "1",         # JSON format
    }
    
    # Make HTTP request
    req = request.Request(url + "?" + urlencode(params))
    with request.urlopen(req, timeout=20) as resp:
        data = json.load(resp)
    
    # Extract translation
    translated = "".join(
        part.get("trans", "") 
        for part in data.get("sentences", [])
    )
    
    return translated
```

**Interview Question**: @lru_cache ka kya use hai?
**Answer**: 
- Repeated translations cache ho jate hain
- Network calls reduce hoti hain
- Performance improve hota hai
- maxsize=256 means 256 recent translations memory mein rahengi

#### D. **Text Chunking**
```python
def _split_translation_text(text: str, limit: int = 3500) -> list[str]:
    # Split on paragraph boundaries
    paragraphs = re.split(r'\n\s*\n', text)
    
    chunks = []
    current = []
    current_len = 0
    
    for paragraph in paragraphs:
        # Split on sentence boundaries if too long
        if len(paragraph) > limit:
            segments = re.split(r'(?<=[.!?])\s+', paragraph)
        else:
            segments = [paragraph]
        
        for segment in segments:
            # Add to current chunk
            projected_len = current_len + len(segment)
            
            if current and projected_len > limit:
                # Flush current chunk
                chunks.append("\n\n".join(current))
                current = []
                current_len = 0
            
            current.append(segment)
            current_len += len(segment)
    
    return chunks
```

**Why**: Google Translate API has 5000 character limit per request

#### E. **Voice Path Resolution**
```python
def resolve_voice_path(voice: str) -> str:
    # Check local directory first
    voice_path = os.path.join(LOCAL_VOICES_DIR, f"{voice}.pt")
    if os.path.exists(voice_path):
        return voice_path
    
    # Check fallbacks (e.g., Korean uses Hindi voice)
    if voice in VOICE_ASSET_FALLBACKS:
        return VOICE_ASSET_FALLBACKS[voice]
    
    # Return voice ID (will download from HuggingFace)
    return voice
```

**Fallbacks**:
```python
VOICE_ASSET_FALLBACKS = {
    'kf_alpha': 'hf_alpha',  # Korean uses Hindi voice embedding
}
```

#### F. **Pipeline Management**
```python
_pipeline_cache = {}

def get_pipeline(lang_code: str) -> KPipeline:
    if lang_code not in _pipeline_cache:
        print(f"Initializing pipeline for lang_code: {lang_code}")
        _pipeline_cache[lang_code] = KPipeline(
            lang_code=lang_code, 
            model=get_shared_model()
        )
    return _pipeline_cache[lang_code]
```

**Interview Question**: Pipeline caching kyun kiya?
**Answer**: 
- Har language ka alag G2P (Grapheme-to-Phoneme) system hai
- Pipeline initialization expensive hai
- Reuse karne se performance improve hoti hai

#### G. **Main Synthesis Function**
```python
def synthesize(
    text: str, 
    voice: str = 'af_heart', 
    speed: float = 1.0, 
    translate: bool = False
) -> bytes:
    try:
        # 1. Get language code from voice
        lang_code = get_voice_lang_code(voice)
        
        # 2. Translate if needed
        text_to_speak = prepare_text_for_voice(text, voice, translate)
        
        # 3. Get pipeline
        pipeline = get_pipeline(lang_code)
        actual_voice = resolve_voice_path(voice)
        
        # 4. Generate audio chunks
        generator = pipeline(text_to_speak, voice=actual_voice, speed=speed)
        audio_chunks = []
        
        for _, _, audio in generator:
            if audio is not None:
                audio_chunks.append(audio)
        
        # 5. Concatenate all chunks
        full_audio = np.concatenate(audio_chunks)
        
        # 6. Convert to WAV format
        buffer = io.BytesIO()
        sf.write(buffer, full_audio, 24000, format='WAV')
        
        return buffer.getvalue()
        
    except Exception as e:
        # Fallback to default voice
        if voice != 'af_heart':
            return synthesize(text, 'af_heart', speed, translate)
        return b""
```

**Audio Processing Flow**:
```
Text → Translation → Phonemes → Mel-Spectrogram → ISTFT → Audio Waveform → WAV
```

---

## 📄 3. AGENT/STT.PY - Speech-to-Text Engine

### Overview
OpenAI Whisper model use karke audio ko text mein convert karta hai.

### Key Components:

#### A. **Model Loading**
```python
_whisper_model = None

def get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        model_name = os.getenv("WHISPER_MODEL", "small")
        print(f"Loading Whisper model: {model_name}...")
        _whisper_model = whisper.load_model(model_name)
    return _whisper_model
```

**Model Sizes**:
| Model  | Parameters | Size   | Speed | Quality |
|--------|-----------|--------|-------|---------|
| tiny   | 39M       | 75MB   | Fast  | Low     |
| base   | 74M       | 140MB  | Fast  | Medium  |
| small  | 244M      | 460MB  | Good  | Good    |
| medium | 769M      | 1.5GB  | Slow  | Better  |
| large  | 1550M     | 3GB    | Slow  | Best    |

#### B. **Audio Preprocessing**
```python
def transcribe(audio_bytes: bytes, language: str = None) -> str:
    # 1. Convert bytes to numpy array
    audio_int16 = np.frombuffer(audio_bytes, np.int16)
    
    # 2. Convert to float32 and normalize
    audio_float32 = audio_int16.astype(np.float32) / 32768.0
    
    # 3. Remove DC offset
    audio_float32 = audio_float32 - np.mean(audio_float32)
    
    # 4. Normalize amplitude
    peak = np.max(np.abs(audio_float32))
    if peak > 0:
        audio_float32 = audio_float32 / peak
    
    # 5. Transcribe
    result = model.transcribe(audio_float32, ...)
    
    return result["text"].strip()
```

**Why Preprocessing**:
- **DC offset removal**: Background noise hatana
- **Normalization**: Volume ko standardize karna
- **Float32 conversion**: Whisper expects [-1, 1] range

#### C. **Whisper Configuration**
```python
result = model.transcribe(
    audio_float32,
    fp16=torch.cuda.is_available(),  # Use GPU if available
    language=language,               # Force language (optional)
    task="transcribe",               # vs "translate"
    beam_size=3,                     # Beam search width
    best_of=3,                       # Number of candidates
    patience=1.2,                    # Beam search patience
    temperature=0,                   # Deterministic output
    condition_on_previous_text=False, # No context
    no_speech_threshold=0.15,        # Silence detection
    logprob_threshold=-1.0,          # Quality threshold
    compression_ratio_threshold=2.4, # Repetition detection
    verbose=False
)
```

**Interview Question**: beam_size kya hai?
**Answer**: 
- Beam search ek decoding algorithm hai
- Multiple candidates parallel explore karta hai
- beam_size=3 means top 3 most likely sequences track karta hai
- Higher beam = better accuracy but slower

---

## 📄 4. SPEECHFLOW/PIPELINE.PY - Core TTS Pipeline

### Overview
Ye file text ko phonemes mein convert karti hai aur audio generate karti hai.

### Key Components:

#### A. **G2P (Grapheme-to-Phoneme) Systems**
```python
class KPipeline:
    def __init__(self, lang_code: str, model: KModel):
        if lang_code in 'ab':  # English
            self.g2p = en.G2P(
                trf=trf,  # Transformer-based
                british=lang_code=='b',
                fallback=espeak_fallback
            )
        elif lang_code == 'j':  # Japanese
            from misaki import ja
            self.g2p = ja.JAG2P(version='pyopenjtalk')
        elif lang_code == 'z':  # Chinese
            from misaki import zh
            self.g2p = zh.ZHG2P(version='1.1')
        else:  # Other languages (espeak)
            language = LANG_CODES[lang_code]
            self.g2p = espeak.EspeakG2P(language=language)
```

**What is G2P**:
- Grapheme = written text (letters)
- Phoneme = sound units
- Example: "hello" → "həˈloʊ"

#### B. **Text Chunking for English**
```python
def en_tokenize(self, tokens: List[MToken]):
    tks = []
    pcount = 0  # phoneme count
    
    for t in tokens:
        next_ps = t.phonemes + (' ' if t.whitespace else '')
        next_pcount = pcount + len(next_ps)
        
        # Check if exceeds limit (510 phonemes)
        if next_pcount > 510:
            # Find best break point (sentence boundary)
            z = self.waterfall_last(tks, next_pcount)
            
            # Yield chunk
            text = self.tokens_to_text(tks[:z])
            ps = self.tokens_to_ps(tks[:z])
            yield text, ps, tks[:z]
            
            # Reset for next chunk
            tks = tks[z:]
            pcount = len(self.tokens_to_ps(tks))
        
        tks.append(t)
        pcount += len(next_ps)
    
    # Yield remaining
    if tks:
        yield text, ps, tks
```

**Waterfall Algorithm**:
```python
def waterfall_last(tokens, next_count, waterfall=['!.?', ':;', ',—']):
    # Try to break on strong punctuation first
    for w in waterfall:
        z = next((i for i, t in reversed(list(enumerate(tokens))) 
                  if t.phonemes in set(w)), None)
        if z is not None:
            return z + 1
    
    # No good break point found
    return len(tokens)
```

**Priority**:
1. Strong punctuation: `.!?`
2. Medium punctuation: `:;`
3. Weak punctuation: `,—`

#### C. **Audio Generation**
```python
def __call__(self, text: str, voice: str, speed: float = 1.0):
    # 1. Convert to phonemes
    ps, tokens = self.g2p(text)
    
    # 2. Chunk if needed
    for gs, ps, tks in self.en_tokenize(tokens):
        if len(ps) > 510:
            ps = ps[:510]  # Hard truncate
        
        # 3. Generate audio
        output = self.infer(model, ps, voice_pack, speed)
        
        # 4. Calculate timestamps
        if output.pred_dur is not None:
            self.join_timestamps(tks, output.pred_dur)
        
        yield Result(
            graphemes=gs,
            phonemes=ps,
            tokens=tks,
            output=output
        )
```

#### D. **Timestamp Calculation**
```python
def join_timestamps(tokens: List[MToken], pred_dur: torch.LongTensor):
    MAGIC_DIVISOR = 80  # Converts frames to seconds
    
    left = right = 2 * max(0, pred_dur[0].item() - 3)
    i = 1
    
    for t in tokens:
        j = i + len(t.phonemes)
        
        # Start time
        t.start_ts = left / MAGIC_DIVISOR
        
        # Token duration
        token_dur = pred_dur[i:j].sum().item()
        space_dur = pred_dur[j].item() if t.whitespace else 0
        
        # End time
        left = right + (2 * token_dur) + space_dur
        t.end_ts = left / MAGIC_DIVISOR
        
        # Move to next token
        right = left + space_dur
        i = j + (1 if t.whitespace else 0)
```

**Interview Question**: pred_dur kya hai?
**Answer**: 
- Predicted duration tensor from neural model
- Har phoneme ka duration frames mein
- Sample rate 24000 Hz, frame rate 40 Hz
- 1 frame = 600 samples = 0.025 seconds

---



## 🎓 Interview Questions & Answers

### Section 1: General Project Questions

**Q1: Is project ka main purpose kya hai?**
**A**: SpeechFlow.ai ek local-first multimodal AI platform hai jo 3 main features provide karta hai:
1. High-fidelity Text-to-Speech (54+ voices, 10 languages)
2. Real-time Speech-to-Text (Whisper model)
3. PDF-to-Audio converter with word-level highlighting

**Q2: Local-first ka matlab kya hai?**
**A**: 
- Saari processing locally hoti hai (user ke machine pe)
- Internet ki zarurat sirf optional features ke liye (LLM, translation)
- Privacy aur security better hai (no data sent to cloud)
- Faster response time (no network latency)

**Q3: Aapne kaun kaun si technologies use ki aur kyun?**
**A**: 
- **FastAPI**: Async support, auto-documentation, WebSocket
- **Kokoro**: Open-source, high-quality TTS, local model
- **Whisper**: State-of-the-art STT, multilingual
- **PyMuPDF**: Fast PDF processing
- **Vanilla JS**: Lightweight, no framework overhead

---

### Section 2: FastAPI & Backend Questions

**Q4: FastAPI mein async/await ka kya role hai?**
**A**: 
```python
# Async example
async def api_synthesize(req: SynthesisRequest):
    # I/O operations ko await karte hain
    audio_bytes = await asyncio.to_thread(synthesize, req.text)
    return audio_bytes
```
- I/O-bound operations (file read, network) ko non-blocking banata hai
- Multiple requests simultaneously handle kar sakte hain
- Better throughput aur resource utilization

**Q5: Pydantic models ka kya use hai?**
**A**:
```python
class SynthesisRequest(BaseModel):
    text: str              # Required field
    voice: str
    speed: Optional[float] = 1.0  # Optional with default
```
- Automatic data validation
- Type checking at runtime
- Auto-generated API documentation
- Serialization/deserialization

**Q6: WebSocket vs HTTP kab use karein?**
**A**:
- **HTTP**: Simple request-response (GET /voices, POST /synthesize)
- **WebSocket**: Real-time bi-directional (streaming audio, live transcription)
- **Example**: PDF reader mein audio chunks continuously send karne ke liye

**Q7: CORS kya hai aur kyun zaruri hai?**
**A**:
```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
```
- Cross-Origin Resource Sharing
- Browser security feature
- Frontend (different origin) ko API access karne deta hai

---

### Section 3: TTS (Text-to-Speech) Questions

**Q8: TTS kaise kaam karta hai?**
**A**: 
```
Text → Translation → Phoneme Conversion → Mel-Spectrogram → Audio Waveform
```

**Step-by-step**:
1. **Text Preprocessing**: Normalize, clean text
2. **G2P**: Convert letters to phonemes ("hello" → "həˈloʊ")
3. **Neural Model**: Phonemes → Mel-spectrogram (frequency representation)
4. **Vocoder**: Mel-spectrogram → Audio waveform (ISTFT)
5. **Post-processing**: Speed adjustment, format conversion

**Q9: Phonemes kya hote hain?**
**A**: 
- Smallest unit of sound
- Language-specific
- Example: 
  - English "cat" → /kæt/
  - Hindi "कल" → /kəl/

**Q10: Voice embedding kya hai?**
**A**:
- Mathematical representation of a voice
- Vector of ~192 dimensions
- Captures voice characteristics (pitch, tone, accent)
- Different voices = different embeddings

**Q11: Speed control kaise implement kiya?**
**A**:
```python
def infer(model, phonemes, voice_pack, speed=1.0):
    output = model(phonemes, voice_pack, speed)
    return output
```
- Speed parameter directly model mein pass hota hai
- Model internally duration prediction ko adjust karta hai
- Range: 0.5 (slow) to 2.0 (fast)

**Q12: Translation feature kaise kaam karta hai?**
**A**:
```python
def translate_for_voice(text: str, voice: str) -> str:
    # 1. Detect target language from voice
    target_lang = get_voice_settings(voice)['translate_code']
    
    # 2. Split long text into chunks (3500 chars max)
    chunks = _split_translation_text(text)
    
    # 3. Translate each chunk via Google Translate API
    for chunk in chunks:
        translated = _translate_chunk(chunk, target_lang)
    
    return translated_text
```
- Free Google Translate API use karte hain
- Caching se repeated translations fast hote hain
- Fallback mechanism agar API fail ho jaye

---

### Section 4: STT (Speech-to-Text) Questions

**Q13: Whisper model kaise kaam karta hai?**
**A**:
- Transformer architecture (encoder-decoder)
- Trained on 680,000 hours of audio
- Multilingual (98 languages)
- Automatic language detection

**Q14: Audio preprocessing kyun zaruri hai?**
**A**:
```python
# Raw audio (int16) → Normalized float32
audio_float32 = audio_int16.astype(np.float32) / 32768.0

# Remove DC offset (background noise)
audio_float32 = audio_float32 - np.mean(audio_float32)

# Normalize amplitude
peak = np.max(np.abs(audio_float32))
audio_float32 = audio_float32 / peak
```
- Model expects [-1, 1] range
- Removes background noise
- Improves accuracy

**Q15: Beam search kya hai?**
**A**:
- Decoding algorithm for sequence generation
- Multiple hypotheses (candidates) parallel explore karta hai
- beam_size=3 → top 3 likely sequences track karta hai
- Trade-off: Accuracy vs Speed

**Q16: Real-time transcription kaise achieve kiya?**
**A**:
```python
# Buffer audio chunks
audio_buffer = bytearray()

while True:
    # Receive chunk from microphone
    chunk = await websocket.receive()
    audio_buffer.extend(chunk)
    
    # Transcribe when sufficient data
    if len(audio_buffer) >= MIN_BYTES:
        transcript = transcribe(audio_buffer)
        
        # Send interim result
        await websocket.send_json({
            "text": transcript,
            "is_final": False
        })
```
- Streaming via WebSocket
- Partial results for better UX
- Buffer management for efficiency

---

### Section 5: PDF Reader Questions

**Q17: PDF se text extraction kaise hota hai?**
**A**:
```python
import fitz  # PyMuPDF

doc = fitz.open("document.pdf")
page = doc[0]

# Extract text
text = page.get_text("text", sort=True)

# Extract word coordinates
words = page.get_text("words", sort=True)
for x0, y0, x1, y1, word_text in words:
    print(f"{word_text} at ({x0}, {y0})")
```
- PyMuPDF library
- Word-level coordinates for highlighting
- Sorted by reading order

**Q18: Word highlighting synchronization kaise implement kiya?**
**A**:
```python
def build_reader_timing(words):
    # 1. Assign weight to each word
    for word in words:
        weight = len(word["text"])
        
        # Extra weight for punctuation (natural pauses)
        if word["text"].endswith(','):
            weight += 0.75
        if word["text"].endswith('.'):
            weight += 1.35
    
    # 2. Calculate time ratios
    for word, weight in weighted_words:
        start_ratio = current_weight / total_weight
        end_ratio = (current_weight + weight) / total_weight
        
        timing.append({
            "word_index": word["word_index"],
            "start_ratio": start_ratio,
            "end_ratio": end_ratio
        })
```
- Proportional time distribution
- Punctuation adds natural pauses
- Frontend calculates absolute timestamps using audio duration

**Q19: Page caching strategy kya hai?**
**A**:
```python
PDF_SESSION = {
    "page_image_cache": {},  # Rendered page images
    "pages": [],             # Text & word data
    "version": 0             # Session versioning
}

# Pre-warming next pages
async def prewarm_pdf_page_images(page_nums):
    for page_num in page_nums:
        await get_cached_pdf_page_image(page_num)

# Usage
asyncio.create_task(prewarm_pdf_page_images([page+1, page+2]))
```
- In-memory caching for speed
- Pre-warming future pages
- Session versioning prevents stale data

**Q20: Sentence chunking algorithm explain karo.**
**A**:
```python
def split_into_sentences(words):
    sentences = []
    current_sent = []
    
    for word in words:
        current_sent.append(word)
        
        # End sentence on punctuation
        if re.search(r'[.!?。！？]$', word["text"]):
            sentences.append(current_sent)
            current_sent = []
    
    return sentences

def split_reader_chunks(words, max_chars=120):
    # Further split long sentences
    chunks = []
    current = []
    
    for word in words:
        current.append(word)
        char_count = sum(len(w["text"]) for w in current)
        
        # Break on punctuation or max length
        if char_count >= max_chars:
            chunks.append(current)
            current = []
    
    return chunks
```
- Natural sentence boundaries
- Max 120 chars per chunk (prevents phoneme overflow)
- Maintains word integrity

---

### Section 6: Performance & Optimization Questions

**Q21: Lazy loading ka kya benefit hai?**
**A**:
```python
_shared_model = None

def get_shared_model():
    global _shared_model
    if _shared_model is None:
        _shared_model = KModel().eval()
    return _shared_model
```
**Benefits**:
- Fast server startup (health checks pass immediately)
- Memory efficient (load only when needed)
- Single instance shared across all requests

**Q22: LRU cache kaise kaam karta hai?**
**A**:
```python
@lru_cache(maxsize=256)
def _translate_chunk(text: str, target_lang: str) -> str:
    # Expensive operation
    return translated_text
```
- Least Recently Used cache
- Stores 256 most recent results
- Automatic eviction of old entries
- Thread-safe

**Q23: Async I/O vs Threading difference?**
**A**:
| Feature | Async I/O | Threading |
|---------|-----------|-----------|
| Model | Single-threaded, event loop | Multi-threaded |
| Overhead | Low | High (context switching) |
| Best for | I/O-bound (network, disk) | CPU-bound (heavy compute) |
| Python | `async/await` | `threading` module |

**Example**:
```python
# Async (better for I/O)
async def download_file(url):
    async with aiohttp.get(url) as response:
        return await response.read()

# Threading (better for CPU)
def process_image(image_data):
    return heavy_computation(image_data)
```

**Q24: Memory management kaise karte hain?**
**A**:
- **Model sharing**: Single model instance across all requests
- **Pipeline caching**: Per-language pipeline reuse
- **PDF session**: Limited cache size, version-based invalidation
- **Temporary files**: Auto-cleanup after use

**Q25: Bottlenecks kaha ho sakte hain?**
**A**:
1. **Model inference**: 200-500ms per request
   - Solution: GPU acceleration, model quantization
   
2. **PDF rendering**: 100-200ms per page
   - Solution: Pre-warming, caching
   
3. **Translation API**: 500-1000ms per request
   - Solution: LRU caching, batching
   
4. **Audio encoding**: 50-100ms
   - Solution: Streaming, chunking

---

### Section 7: Architecture & Design Questions

**Q26: Microservices vs Monolith - aapne kya choose kiya?**
**A**: 
**Monolithic** architecture choose kiya because:
- Simple deployment (single Docker container)
- Low latency (no inter-service communication)
- Easier development (everything in one place)
- Sufficient for current scale

**Future**: Microservices mein split kar sakte hain:
- TTS Service
- STT Service  
- PDF Service
- Gateway/API Service

**Q27: Error handling strategy kya hai?**
**A**:
```python
def synthesize(text: str, voice: str = 'af_heart'):
    try:
        # Main logic
        return generate_audio(text, voice)
    except Exception as e:
        print(f"Synthesis error: {e}")
        
        # Fallback to default voice
        if voice != 'af_heart':
            return synthesize(text, 'af_heart')
        
        # Return empty if all fails
        return b""
```
- Graceful degradation
- Fallback mechanisms
- User-friendly error messages
- Logging for debugging

**Q28: Scalability challenges aur solutions?**
**A**:

**Challenges**:
1. **Model loading**: 2-3 seconds per language
2. **Memory**: 2GB+ for all models
3. **Concurrent requests**: Limited by GPU/CPU

**Solutions**:
1. **Horizontal scaling**: Multiple server instances with load balancer
2. **Model quantization**: Reduce model size (INT8 instead of FP32)
3. **Request queuing**: Rate limiting, priority queue
4. **CDN**: Cache static assets
5. **GPU acceleration**: CUDA for faster inference

**Q29: Security considerations?**
**A**:
1. **Input validation**: Max text length, file size limits
2. **Rate limiting**: Prevent abuse
3. **CORS**: Restrict origins in production
4. **File uploads**: Virus scanning, format validation
5. **API keys**: Environment variables, never hardcode

**Q30: Testing strategy kya hogi?**
**A**:
```python
# Unit tests
def test_phoneme_conversion():
    result = tokenize_for_voice("hello", "af_heart")
    assert result["phonemes"] == "həˈloʊ"

# Integration tests
def test_tts_endpoint():
    response = client.post("/synthesize", json={
        "text": "test",
        "voice": "af_heart"
    })
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"

# Load tests
def test_concurrent_requests():
    # Use locust or k6
    pass
```

---

### Section 8: Frontend & UI Questions

**Q31: Frontend architecture kya hai?**
**A**:
```
static/index.html
├── Neural Studio Tab
│   ├── Text input
│   ├── Voice selector
│   ├── Phoneme display
│   └── Audio player
├── Document Reader Tab
│   ├── PDF upload
│   ├── Page renderer
│   ├── Word highlighter
│   └── Audio controls
└── Voice Lab Tab
    ├── Voice list
    ├── Test buttons
    └── Performance metrics
```

**Q32: WebSocket communication kaise handle kiya?**
**A**:
```javascript
// Connect
const ws = new WebSocket('ws://localhost:8000/ws/stream');

// Send request
ws.send(JSON.stringify({
    text: "Hello world",
    voice: "af_heart",
    speed: 1.0
}));

// Receive chunks
ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    
    if (data.type === 'audio_chunk') {
        playAudioChunk(data.data);
    } else if (data.type === 'done') {
        console.log('Synthesis complete');
    }
};
```

**Q33: Audio playback kaise implement kiya?**
**A**:
```javascript
// Decode base64 to audio
const audioData = atob(base64Audio);
const arrayBuffer = new ArrayBuffer(audioData.length);
const view = new Uint8Array(arrayBuffer);

for (let i = 0; i < audioData.length; i++) {
    view[i] = audioData.charCodeAt(i);
}

// Create audio blob
const blob = new Blob([arrayBuffer], { type: 'audio/wav' });
const audioUrl = URL.createObjectURL(blob);

// Play
const audio = new Audio(audioUrl);
audio.play();
```

**Q34: Word highlighting algorithm?**
**A**:
```javascript
function highlightWord(timing, currentTime, audioDuration) {
    // Calculate absolute timestamps
    const startTime = timing.start_ratio * audioDuration;
    const endTime = timing.end_ratio * audioDuration;
    
    // Check if current
    if (currentTime >= startTime && currentTime < endTime) {
        const wordElement = document.querySelector(
            `[data-word-index="${timing.word_index}"]`
        );
        wordElement.classList.add('highlight');
    }
}

// Update on timeupdate event
audio.addEventListener('timeupdate', () => {
    const currentTime = audio.currentTime;
    timingData.forEach(timing => {
        highlightWord(timing, currentTime, audio.duration);
    });
});
```

---

### Section 9: Deployment Questions

**Q35: Docker kaise use kiya?**
**A**:
```dockerfile
FROM python:3.12-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . /app
WORKDIR /app

# Expose port
EXPOSE 8000

# Run server
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Q36: Environment variables kaise manage karte hain?**
**A**:
```bash
# .env file
ANTHROPIC_API_KEY=sk-xxx
WHISPER_MODEL=small
DEFAULT_VOICE=af_heart
HOST=0.0.0.0
PORT=8000

# Load in Python
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("ANTHROPIC_API_KEY")
```

**Q37: Production deployment checklist?**
**A**:
- [ ] Environment variables set
- [ ] HTTPS enabled
- [ ] CORS configured properly
- [ ] Rate limiting enabled
- [ ] Logging configured
- [ ] Health check endpoint
- [ ] Error monitoring (Sentry)
- [ ] Backup strategy
- [ ] Auto-scaling rules
- [ ] Load balancer setup

---

### Section 10: Advanced Concepts

**Q38: Neural network architecture samjhao (high-level).**
**A**:
```
Kokoro TTS Architecture:

Input: Phoneme sequence
  ↓
Text Encoder (Transformer)
  ↓
Duration Predictor
  ↓
Length Regulator (upsampling)
  ↓
Mel Decoder (Transformer)
  ↓
Output: Mel-spectrogram
  ↓
Vocoder (ISTFT)
  ↓
Output: Audio waveform
```

**Q39: ISTFT kya hai?**
**A**:
- **Inverse Short-Time Fourier Transform**
- Frequency domain → Time domain conversion
- Mel-spectrogram → Audio waveform
- Fast and deterministic (vs neural vocoder)

**Q40: Model quantization kya hai?**
**A**:
```python
# Float32 (original)
model = KModel()  # 480 MB

# INT8 quantization
quantized_model = torch.quantization.quantize_dynamic(
    model, 
    {torch.nn.Linear},  # Which layers to quantize
    dtype=torch.qint8
)  # ~120 MB (4x smaller)
```
**Benefits**: 
- 4x smaller model size
- 2-4x faster inference
- Minimal accuracy loss

---

## 🎯 Common Interview Scenarios

### Scenario 1: "How would you add a new voice?"

**Answer**:
```python
# Step 1: Add to VOICE_REGISTRY
VOICE_REGISTRY['am_john'] = {
    'name': 'John',
    'lang': 'American English',
    'gender': 'Male',
    'lang_code': 'a',
    'quality': 'A'
}

# Step 2: Add voice embedding file
# Place am_john.pt in local_models/voices/

# Step 3: Test
audio = synthesize("Hello world", voice="am_john")

# Step 4: Deploy
# Restart server, new voice available via API
```

### Scenario 2: "User reports slow synthesis. How do you debug?"

**Answer**:
```python
# Step 1: Add timing logs
import time

def synthesize(text, voice):
    start = time.time()
    
    # Log each step
    t1 = time.time()
    text_preprocessed = prepare_text(text)
    print(f"Preprocess: {(time.time()-t1)*1000}ms")
    
    t2 = time.time()
    phonemes = g2p(text_preprocessed)
    print(f"G2P: {(time.time()-t2)*1000}ms")
    
    t3 = time.time()
    audio = model.infer(phonemes, voice)
    print(f"Inference: {(time.time()-t3)*1000}ms")
    
    print(f"Total: {(time.time()-start)*1000}ms")
    return audio

# Step 2: Identify bottleneck
# Most likely: model inference (200-500ms)

# Step 3: Optimize
# - Use GPU if available
# - Model quantization
# - Batch processing
# - Caching
```

### Scenario 3: "How to add support for a new language?"

**Answer**:
```python
# Step 1: Add language code
LANG_CODES['r'] = 'Russian'

# Step 2: Setup G2P
# Use espeak for basic support
self.g2p = espeak.EspeakG2P(language='ru')

# Step 3: Add language settings
LANGUAGE_SETTINGS['r'] = {
    'translate_code': 'ru',
    'health_text': 'Проверка нейронной целостности.'
}

# Step 4: Add voices
VOICE_REGISTRY['rf_anna'] = {
    'name': 'Anna',
    'lang': 'Russian',
    'lang_code': 'r',
    ...
}

# Step 5: Train/add voice embeddings
# Place rf_anna.pt in voices folder
```

---

## 💡 Pro Tips for Interview

### Do's:
✅ Explain the "why" behind decisions, not just "what"
✅ Mention trade-offs (e.g., "I used caching for speed, but it uses more memory")
✅ Show awareness of alternatives (e.g., "I could also use Redis for caching")
✅ Discuss scalability and future improvements
✅ Be honest about limitations and challenges

### Don'ts:
❌ Don't memorize code word-by-word
❌ Don't claim to know everything
❌ Don't bash other technologies unnecessarily
❌ Don't ignore error handling and edge cases

### Key Points to Remember:
1. **Architecture**: Monolithic, FastAPI, local-first
2. **Core Tech**: Kokoro TTS, Whisper STT, PyMuPDF
3. **Performance**: Caching, lazy loading, async I/O
4. **Scalability**: Horizontal scaling, load balancing
5. **Security**: Input validation, rate limiting

---

## 📚 Further Learning Resources

### Books:
- "Designing Data-Intensive Applications" by Martin Kleppmann
- "Python for Data Analysis" by Wes McKinney
- "Speech and Language Processing" by Jurafsky & Martin

### Online Courses:
- FastAPI official tutorial
- Deep Learning Specialization (Coursera)
- System Design Interview (YouTube)

### Papers:
- "Attention Is All You Need" (Transformer)
- "WaveNet: A Generative Model for Raw Audio"
- "Robust Speech Recognition via Large-Scale Weak Supervision" (Whisper)

---

## 🎬 Final Checklist

Before interview, make sure you can explain:
- [ ] How TTS pipeline works end-to-end
- [ ] How STT preprocessing improves accuracy
- [ ] Why you chose FastAPI over Flask
- [ ] How WebSocket differs from HTTP
- [ ] PDF word highlighting synchronization
- [ ] Caching strategy and benefits
- [ ] Error handling and fallback mechanisms
- [ ] Scalability challenges and solutions
- [ ] Security best practices
- [ ] One feature you'd add next and why

---

**Good Luck! 🚀**

*Remember: Confidence + Clarity = Success*

