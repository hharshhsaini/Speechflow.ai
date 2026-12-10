# 📝 SpeechFlow.ai - Quick Reference Guide

## 🎯 Project Overview (30-second pitch)

**SpeechFlow.ai** is a **local-first multimodal AI platform** built with **FastAPI** (Python) that provides:
1. **High-fidelity Text-to-Speech** (54+ voices, 10 languages)
2. **Real-time Speech-to-Text** (OpenAI Whisper)
3. **PDF-to-Audio** converter with word-level highlighting

**Key Features**: Privacy-focused, fast response, professional UI, completely local processing.

---

## 🛠️ Tech Stack Cheat Sheet

| Component | Technology | Why? |
|-----------|-----------|------|
| Backend | FastAPI | Async, WebSocket, auto-docs |
| TTS Engine | Kokoro | Local, high-quality, open-source |
| STT Engine | Whisper | State-of-the-art, multilingual |
| PDF Processing | PyMuPDF (fitz) | Fast extraction, word coordinates |
| Frontend | Vanilla JS | Lightweight, no framework overhead |
| Deployment | Docker + Render | Containerized, scalable |

---

## 📁 Project Structure

```
speechflow/
├── server.py              # Main FastAPI app (all endpoints)
├── agent/
│   ├── tts.py            # Text-to-Speech (Kokoro wrapper)
│   ├── stt.py            # Speech-to-Text (Whisper wrapper)
│   ├── llm.py            # LLM integration (optional)
│   └── voice_pipeline.py # Voice agent pipeline
├── speechflow/           # Core TTS engine
│   ├── model.py         # Neural model
│   ├── pipeline.py      # G2P + audio generation
│   ├── istftnet.py      # Audio synthesis
│   └── modules.py       # Neural network modules
├── local_models/
│   ├── kokoro-v1_0.pth  # TTS model weights (120MB)
│   ├── config.json      # Model config
│   └── voices/          # 54 voice embeddings (.pt files)
└── static/
    └── index.html       # Frontend UI
```

---

## 🔥 Most Important Functions

### 1. TTS Synthesis
```python
# agent/tts.py
def synthesize(text: str, voice: str = 'af_heart', speed: float = 1.0) -> bytes:
    """
    Flow: Text → Translation → Phonemes → Mel-spec → Audio → WAV
    Returns: WAV audio bytes
    """
```

### 2. STT Transcription
```python
# agent/stt.py
def transcribe(audio_bytes: bytes, language: str = None) -> str:
    """
    Flow: Audio bytes → Preprocessing → Whisper model → Text
    Returns: Transcribed text
    """
```

### 3. PDF Text Extraction
```python
# server.py
def build_pdf_page_info(page_num: int):
    """
    Extracts text + word coordinates from PDF page
    Returns: {text, words: [{x0, y0, x1, y1, text}], ...}
    """
```

### 4. Audio Pipeline
```python
# speechflow/pipeline.py
class KPipeline:
    def __call__(self, text: str, voice: str, speed: float):
        """
        Flow: Text → G2P → Phonemes → Neural Model → Audio
        Yields: (graphemes, phonemes, audio) chunks
        """
```

---

## 🌐 API Endpoints

### Core Endpoints
```python
GET  /                    # Homepage
GET  /health             # Health check
GET  /voices             # List all 54 voices (grouped by language)

POST /synthesize         # Generate TTS audio
     Body: {text, voice, speed, translate}
     Returns: audio/wav

POST /tokenize           # Convert text to phonemes
     Body: {text, voice, translate}
     Returns: {text, phonemes}

GET  /voices/test/{id}   # Test a voice (health check)
```

### WebSocket Endpoints
```python
WS /ws/stream           # Streaming TTS (chunk-by-chunk)
WS /ws/stt              # Real-time transcription
WS /ws/book-reader      # PDF audio reading with timing
```

### PDF Endpoints
```python
POST /upload-pdf              # Upload and parse PDF
GET  /pdf-page-image/{num}    # Get page as PNG image
GET  /pdf-page-data/{num}     # Get page text + word coords
```

---

## 🎤 Voice System

### Language Codes
```
a = American English    e = Spanish (español)    j = Japanese
b = British English     f = French (français)    k = Korean
h = Hindi              i = Italian              p = Portuguese
z = Chinese (中文)
```

### Voice Format
```python
{voice_id}: {
    'name': 'Heart',
    'lang': 'American English',
    'gender': 'Female',
    'lang_code': 'a',
    'quality': 'A'  # A = High, B = Medium
}
```

### Total: 54 voices
- American English: 19 voices
- British English: 8 voices
- Japanese: 3 voices
- Chinese: 2 voices
- Spanish: 2 voices
- Others: 20 voices

---

## ⚡ Key Concepts

### 1. G2P (Grapheme-to-Phoneme)
```
Text: "hello"
Phonemes: "həˈloʊ"
```
- Converts written text to pronunciation
- Language-specific algorithms
- Essential for TTS

### 2. Phoneme Limit
- Max 510 phonemes per synthesis call
- Chunking required for long text
- Uses "waterfall" algorithm (break on punctuation)

### 3. Voice Embedding
- 192-dimensional vector
- Captures voice characteristics
- Stored as `.pt` PyTorch tensors

### 4. Lazy Loading
```python
_model = None
def get_model():
    global _model
    if _model is None:
        _model = KModel().eval()
    return _model
```
- Load only when needed
- Fast server startup
- Memory efficient

### 5. Caching Strategy
```python
@lru_cache(maxsize=256)  # Translation cache
_pipeline_cache = {}     # Per-language pipelines
PDF_SESSION["page_image_cache"] = {}  # PDF page images
```

### 6. Async vs Sync
```python
# Async (I/O-bound)
async def api_synthesize(req):
    audio = await asyncio.to_thread(synthesize, req.text)
    
# Sync (CPU-bound)
def synthesize(text, voice):
    return model.generate(text, voice)
```

---

## 🔧 Common Flows

### TTS Flow
```
User Input: "Hello World" + voice: "af_heart"
  ↓
[Optional] Translation (if voice is non-English)
  ↓
G2P: "Hello World" → "həˈloʊ wɜrld"
  ↓
Neural Model: phonemes → mel-spectrogram
  ↓
ISTFT Vocoder: mel-spec → audio waveform
  ↓
WAV Encoding: waveform → .wav file bytes
  ↓
Response: audio/wav (playable audio)
```

### STT Flow
```
Microphone → Audio Chunks (WebSocket)
  ↓
Buffer Management (accumulate chunks)
  ↓
Audio Preprocessing:
  - int16 → float32
  - Normalization [-1, 1]
  - DC offset removal
  ↓
Whisper Model: audio → text
  ↓
Response: transcribed text (interim + final)
```

### PDF Reader Flow
```
User uploads PDF
  ↓
PyMuPDF: Extract text + word coordinates per page
  ↓
Cache in memory (PDF_SESSION)
  ↓
User clicks "Read Page 1"
  ↓
Split text into sentences → chunks (max 120 chars)
  ↓
Generate audio for each chunk (TTS)
  ↓
Calculate word timing (weighted by length + punctuation)
  ↓
Stream audio + timing data (WebSocket)
  ↓
Frontend: Play audio + highlight words in sync
```

---

## 📊 Performance Numbers

| Operation | Time | Notes |
|-----------|------|-------|
| Model Loading | 2-3s | One-time (lazy load) |
| TTS Synthesis | 200-500ms | Depends on text length |
| STT Transcription | 100-300ms | Per audio chunk |
| PDF Page Render | 100-200ms | Cached after first render |
| Translation API | 500-1000ms | Cached with LRU |

---

## 🐛 Common Issues & Solutions

### Issue 1: Slow Synthesis
**Cause**: CPU inference is slow  
**Solution**: Use GPU (CUDA), model quantization

### Issue 2: Out of Memory
**Cause**: Too many models loaded  
**Solution**: Lazy loading, pipeline caching, clear unused

### Issue 3: PDF Highlighting Drift
**Cause**: Timing calculation mismatch  
**Solution**: Weighted timing algorithm with punctuation

### Issue 4: WebSocket Disconnect
**Cause**: Long processing time, no keepalive  
**Solution**: Stream chunks, send heartbeat messages

### Issue 5: Translation Fails
**Cause**: Network error, API limit  
**Solution**: Retry logic, fallback to original text

---

## 🎯 Interview "Gotcha" Questions

**Q: Why FastAPI over Flask?**
A: Async support, WebSocket, auto-docs, type validation, better performance

**Q: Why local models over cloud APIs?**
A: Privacy, speed (no network latency), cost (no per-request fees), offline support

**Q: How do you handle long text?**
A: Chunking algorithm - split on sentence boundaries, max 510 phonemes, waterfall priority

**Q: What if a voice file is missing?**
A: Fallback mechanism - tries fallback voice, then downloads from HuggingFace, then default voice

**Q: How to scale to 1000 concurrent users?**
A: Horizontal scaling (multiple instances), load balancer, request queue, GPU acceleration

**Q: Security concerns?**
A: Input validation (max length), rate limiting, file upload scanning, CORS config, env variables

**Q: Why WebSocket for audio?**
A: Real-time streaming, bi-directional, lower latency vs HTTP polling, chunk-by-chunk delivery

**Q: What's the hardest part you implemented?**
A: PDF word highlighting sync - required weighted timing algorithm, handle punctuation pauses, coordinate mapping

---

## 💡 Quick Wins to Mention

1. **Lazy Loading** → Fast startup, passes health checks
2. **LRU Caching** → Translation performance 10x improvement
3. **Pre-warming** → PDF pages load instantly
4. **Fallback Mechanism** → Graceful degradation, never fails completely
5. **Async I/O** → Handle multiple requests efficiently
6. **Chunking Algorithm** → Handles unlimited text length
7. **WebSocket Streaming** → Better UX, real-time feedback

---

## 🚀 Future Improvements

If interviewer asks "What would you add next?":

1. **Voice Cloning** - Custom voice training from user samples
2. **Background Noise Reduction** - Better STT accuracy
3. **Emotion Control** - Happy/sad/angry voice variations
4. **Multi-speaker** - Different voices in same audio (dialogue)
5. **Real-time Translation** - Speak English → output Spanish audio
6. **Pronunciation Dictionary** - Custom word pronunciations
7. **SSML Support** - Fine-grained control (pause, emphasis)
8. **Batch Processing** - Process multiple texts in parallel
9. **Model Quantization** - 4x smaller, 2x faster
10. **Redis Caching** - Persistent cache across server restarts

---

## 🎓 Study Priority (Last Minute)

### High Priority (Must Know):
✅ TTS flow (Text → Audio)
✅ STT flow (Audio → Text)
✅ FastAPI basics (endpoints, WebSocket)
✅ Main endpoints (/synthesize, /ws/stream, /upload-pdf)
✅ Caching strategy
✅ Why local-first approach

### Medium Priority:
⚡ Phoneme chunking algorithm
⚡ PDF word highlighting sync
⚡ Translation system
⚡ Error handling & fallbacks
⚡ Performance optimization

### Low Priority (Nice to Know):
📚 Neural network architecture details
📚 ISTFT mathematics
📚 Whisper beam search internals
📚 PyMuPDF rendering engine

---

## 🔑 Key Takeaways

### What Makes This Project Special:
1. **Privacy-first**: Everything runs locally
2. **High Quality**: Kokoro produces natural speech
3. **Fast**: Optimized with caching, lazy loading, async
4. **Multilingual**: 10 languages, 54 voices
5. **Complete**: TTS + STT + PDF reader in one platform

### Technical Highlights:
- Async I/O for performance
- WebSocket for real-time streaming
- Smart caching strategy
- Graceful error handling
- Production-ready (Docker, health checks)

### Your Role (What to Say):
"I built a **local-first AI platform** using **FastAPI** that provides **high-fidelity voice synthesis** and **real-time transcription**. Key challenges included **managing model loading efficiently**, **implementing word-level highlighting synchronization**, and **optimizing performance with caching**. The system handles **54 voices across 10 languages** and processes requests in **under 500ms**."

---

**Remember**: 
- Be confident
- Explain the "why" behind decisions
- Mention trade-offs
- Show awareness of alternatives
- Discuss scalability

**Good Luck! 🎉**

