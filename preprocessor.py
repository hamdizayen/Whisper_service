import subprocess, os 
from pathlib import Path 
  
SUPPORTED = {'.m4a','.aac','.mp3','.ogg','.opus','.webm','.wav','.flac'} 
  
def validate_format(filename: str): 
    ext = Path(filename).suffix.lower() 
    if ext not in SUPPORTED: 
        raise ValueError(f'Unsupported audio format: {ext}') 
  
def preprocess_audio(input_path: str) -> str: 
    """Convert any smartphone audio to 16kHz mono PCM WAV for Whisper.""" 
    suffix = Path(input_path).suffix 
    output_path = input_path.replace(suffix, '_ready.wav') 
    cmd = [ 
        'ffmpeg', '-i', input_path, 
        '-ar', '16000',          # 16 kHz sample rate 
        '-ac', '1',              # Mono channel 
        '-c:a', 'pcm_s16le',     # 16-bit PCM 
        '-af', 'silenceremove=1:0:-50dB',  # Strip leading silence 
        '-vn',                   # Drop video track 
        '-y', output_path 
    ] 
    result = subprocess.run(cmd, capture_output=True, timeout=60) 
    if result.returncode != 0: 
        raise RuntimeError(f'FFmpeg error: {result.stderr.decode()}') 
    if not os.path.exists(output_path) or os.path.getsize(output_path) == 0: 
        raise RuntimeError('FFmpeg produced empty output') 
    return output_path 
  
def get_duration(wav_path: str) -> float: 
    result = subprocess.run(
        ['ffprobe','-v','error','-show_entries','format=duration', 
         '-of','default=noprint_wrappers=1:nokey=1', wav_path], 
        capture_output=True, text=True 
    ) 
    try: return float(result.stdout.strip()) 
    except: return 0.0