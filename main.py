import os, logging, tempfile 
from contextlib import asynccontextmanager 
from pathlib import Path 
from dotenv import load_dotenv 
from fastapi import FastAPI, UploadFile, File, HTTPException 
from fastapi.responses import JSONResponse 
from faster_whisper import WhisperModel 
from preprocessor import preprocess_audio, validate_format, get_duration 
  
load_dotenv() 
logging.basicConfig(level=logging.INFO) 
log = logging.getLogger(__name__) 
  
model = None 
  
@asynccontextmanager 
async def lifespan(app: FastAPI): 
    global model 
    log.info('Loading Whisper base model on CPU with int8...') 
    model = WhisperModel('base', device='cpu', compute_type='int8', cpu_threads=int(os.getenv('CT2_INTER_THREADS','4'))) 
    log.info('Whisper ready!') 
    yield 
  
app = FastAPI(title='EduVoice Whisper Service', version='1.0.0', lifespan=lifespan) 
  
@app.get('/health') 
async def health(): 
    return {'status': 'ok', 'model': 'base', 'compute': 'int8-cpu'} 
  
@app.post('/transcribe') 
async def transcribe(audio: UploadFile = File(...)): 
    if model is None: 
        raise HTTPException(503, 'Model not loaded') 
    try: 
        validate_format(audio.filename or 'upload.wav') 
    except ValueError as e: 
        raise HTTPException(400, str(e)) 
  
    content = await audio.read() 
    if len(content) > 10 * 1024 * 1024:  # 10 MB max 
        raise HTTPException(413, 'File too large (max 10 MB)') 
  
    with tempfile.TemporaryDirectory() as tmp: 
        ext = Path(audio.filename or 'audio.wav').suffix or '.wav' 
        raw = os.path.join(tmp, f'raw{ext}') 
        with open(raw, 'wb') as f: 
            f.write(content) 
  
        try: 
            clean = preprocess_audio(raw) 
        except RuntimeError as e: 
            raise HTTPException(422, f'Audio preprocessing failed: {e}') 
  
        duration = get_duration(clean) 
        log.info(f'Transcribing {duration:.1f}s of audio...') 
  
        segments, info = model.transcribe( 
            clean, 
            beam_size=5, 
            language=None,       # Auto-detect: Arabic / French / English 
            vad_filter=True, 
            vad_parameters={'min_silence_duration_ms': 500}, 
        ) 
        transcript = ' '.join(s.text.strip() for s in segments).strip() 
        log.info(f'Done. Lang={info.language} ({info.language_probability:.1%})') 
  
        return JSONResponse({ 
            'transcript': transcript, 
            'language':   info.language, 
            'language_probability': round(info.language_probability, 4), 
            'duration_seconds': round(duration, 2)
        })