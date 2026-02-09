
import shutil
import os
import subprocess
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime

# 引入项目现有逻辑
import sys
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "app"))

from app.waterfall_amt.transcriber import transcribe_audio_to_midi, download_checkpoint

def get_audio_duration(path: Path) -> float:
    """Get duration of audio file in seconds using ffprobe."""
    try:
        # Try ffprobe first as it's most reliable for media files
        # Check if ffprobe is in path or in imageio_ffmpeg
        ffprobe_cmd = "ffprobe"
        if not shutil.which(ffprobe_cmd):
            try:
                import imageio_ffmpeg
                # imageio_ffmpeg usually only gives ffmpeg exe, but sometimes includes ffprobe
                # We can try to guess or just fall back
                pass 
            except ImportError:
                pass
        
        cmd = [
            ffprobe_cmd, 
            "-v", "error", 
            "-show_entries", "format=duration", 
            "-of", "default=noprint_wrappers=1:nokey=1", 
            str(path)
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode == 0:
            dur = float(result.stdout.strip())
            print(f"[Server] Duration from ffprobe: {dur}s")
            return dur
    except Exception as e:
        print(f"[Server] ffprobe failed: {e}")

    # Fallback to soundfile
    try:
        import soundfile as sf
        info = sf.info(str(path))
        print(f"[Server] Duration from soundfile: {info.duration}s")
        return info.duration
    except Exception:
        pass

    # Fallback to librosa
    try:
        import librosa
        dur = librosa.get_duration(path=str(path))
        print(f"[Server] Duration from librosa: {dur}s")
        return dur
    except Exception:
        pass
        
    print(f"[Server] Warning: Could not determine duration for {path}")
    return 0.0

app = FastAPI()

# 允许跨域（方便前端调试）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

import threading

# 确保模型存在 (Global State)
CKPT_PATH = PROJECT_ROOT / "models" / "note_F1=0.9677_pedal_F1=0.9186.pth"

class ModelStatus:
    def __init__(self):
        self.status = "init"  # init, downloading, ready, error
        self.progress = 0
        self.total = 0
        self.error_msg = ""
        self.lock = threading.Lock()

    def set_downloading(self, downloaded, total):
        with self.lock:
            self.status = "downloading"
            self.progress = downloaded
            self.total = total
    
    def set_ready(self):
        with self.lock:
            self.status = "ready"
            self.progress = self.total
    
    def set_error(self, msg):
        with self.lock:
            self.status = "error"
            self.error_msg = msg

model_status = ModelStatus()

def background_download_model():
    """Background task to download model"""
    if CKPT_PATH.exists():
        # Check size quickly first? Or rely on download_checkpoint logic
        pass

    try:
        def progress_cb(downloaded, total):
            model_status.set_downloading(downloaded, total)

        download_checkpoint(CKPT_PATH, progress_callback=progress_cb)
        model_status.set_ready()
    except Exception as e:
        print(f"Model download failed: {e}")
        model_status.set_error(str(e))

@app.on_event("startup")
async def startup_event():
    # Start download in background
    t = threading.Thread(target=background_download_model, daemon=True)
    t.start()

# 输出目录
OUTPUT_DIR = PROJECT_ROOT / "outputs_web"
OUTPUT_DIR.mkdir(exist_ok=True)

@app.get("/model-status")
async def get_model_status():
    with model_status.lock:
        return {
            "status": model_status.status,
            "progress": model_status.progress,
            "total": model_status.total,
            "error": model_status.error_msg
        }

@app.post("/upload")
async def upload_audio(
    file: UploadFile = File(...),
    onset_threshold: float = Form(0.5),
    frame_threshold: float = Form(0.3),
    min_note_duration: float = Form(0.02),
    enable_harmonic_filter: bool = Form(False),
    remove_pedal: bool = Form(False)
):
    """上传音频/MIDI 文件并处理"""
    # Check model status first
    if model_status.status != "ready":
         return JSONResponse(
             status_code=503, 
             content={
                 "status": "error", 
                 "message": f"Model is not ready (current status: {model_status.status}). Please wait."
             }
         )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    task_dir = OUTPUT_DIR / timestamp
    task_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存上传的文件
    filename = file.filename
    file_path = task_dir / filename
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    midi_path = task_dir / "transcribed.mid"
    json_path = midi_path.with_suffix(".mid.json")
    
    # 检查是否是 MIDI 文件
    is_midi = filename.lower().endswith(('.mid', '.midi'))
    
    try:
        if is_midi:
            # 如果是 MIDI，直接重命名/复制为 transcribed.mid
            # 这样后续逻辑（生成视频）可以直接找到它
            shutil.copy(file_path, midi_path)
            # MIDI 文件没有对应的音频转录过程，也没有 JSON（除非我们解析它，但暂时跳过）
            return {
                "status": "success", 
                "message": "MIDI uploaded successfully",
                "midi_url": f"/download/{timestamp}/transcribed.mid",
                "json_url": None, # 无 JSON
                "is_midi_input": True
            }
        else:
            # 音频转录
            print(f"[Server] Transcribing with: onset={onset_threshold}, frame={frame_threshold}, min_dur={min_note_duration}, harm_filt={enable_harmonic_filter}, no_pedal={remove_pedal}")
            transcribe_audio_to_midi(
                audio_path=file_path,
                output_midi_path=midi_path,
                device="auto",
                checkpoint_path=CKPT_PATH,
                save_debug_json=True,
                onset_threshold=onset_threshold,
                frame_threshold=frame_threshold,
                min_note_duration=min_note_duration,
                enable_harmonic_filter=enable_harmonic_filter,
                remove_pedal=remove_pedal
            )
            
            return {
                "status": "success", 
                "message": "Transcription complete",
                "midi_url": f"/download/{timestamp}/transcribed.mid",
                "json_url": f"/download/{timestamp}/transcribed.mid.json",
                "is_midi_input": False
            }
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})

@app.post("/generate_video")
async def generate_video(data: dict):
    """
    生成瀑布流视频
    data: { 
        "timestamp": "...", 
        "audio_filename": "...",
        "theme": "classic",
        "speed": 1.0
    }
    """
    timestamp = data.get("timestamp")
    audio_filename = data.get("audio_filename")
    theme = data.get("theme", "classic")
    speed = data.get("speed", 1.0)
    note_offset = data.get("note_offset", 0)
    velocity_sensitivity = data.get("velocity_sensitivity", 1.0)
    
    if not timestamp or not audio_filename:
        return JSONResponse(status_code=400, content={"message": "Missing timestamp or audio_filename"})
        
    task_dir = OUTPUT_DIR / timestamp
    midi_path = task_dir / "transcribed.mid"
    audio_path = task_dir / audio_filename
    
    if not midi_path.exists() or not audio_path.exists():
        # 如果 audio_path 不存在，可能是纯 MIDI 模式，允许这种情况
        if midi_path.exists() and audio_filename.lower().endswith(('.mid', '.midi')):
            pass # 允许
        elif not midi_path.exists() or not audio_path.exists():
            return JSONResponse(status_code=404, content={"message": "Files not found"})
        
    # Calculate duration
    duration = 0.0
    if audio_path.exists() and not audio_filename.lower().endswith(('.mid', '.midi')):
        duration = get_audio_duration(audio_path)
        print(f"Audio duration: {duration}s")

    # Generate unique filename to avoid file lock issues on Windows
    gen_id = datetime.now().strftime("%H%M%S")
    video_filename = f"output_{theme}_{speed}_{note_offset}_{velocity_sensitivity}_{gen_id}.mp4"
    video_path = task_dir / video_filename

    # 调用 run.py 生成视频
    # 命令: python run.py --midi <midi> --input-audio <audio> --save-video <video> --theme <theme> --speed <speed> --note-offset <offset> --min-duration <dur> --velocity-sensitivity <sens> --no-gui
    cmd = [
        sys.executable, "run.py",
        "--midi", str(midi_path),
        "--save-video", str(video_path),
        "--theme", str(theme),
        "--speed", str(speed),
        "--note-offset", str(note_offset),
        "--velocity-sensitivity", str(velocity_sensitivity),
        "--min-duration", str(duration),
        "--no-gui"
    ]
    
    # 只有当 audio 存在且不是 MIDI 时才添加 input-audio 参数
    if audio_path.exists() and not audio_filename.lower().endswith(('.mid', '.midi')):
        cmd.extend(["--input-audio", str(audio_path)])
    
    print(f"Generating video: {' '.join(cmd)}")
    
    try:
        # 使用 subprocess 调用，cwd 设置为项目根目录
        result = subprocess.run(
            cmd, 
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True
        )
        if result.returncode != 0:
            print("Video generation failed:", result.stderr)
            return JSONResponse(status_code=500, content={"message": "Video generation failed", "details": result.stderr})
            
        return {
            "status": "success",
            "video_url": f"/download/{timestamp}/{video_filename}"
        }
        
    except Exception as e:
        return JSONResponse(status_code=500, content={"message": str(e)})

@app.get("/download/{timestamp}/{filename}")
async def download_file(timestamp: str, filename: str):
    """下载生成的文件"""
    file_path = OUTPUT_DIR / timestamp / filename
    if file_path.exists():
        return FileResponse(file_path)
    return JSONResponse(status_code=404, content={"message": "File not found"})

@app.get("/")
async def read_index():
    # Prefer waterfull_visualizer.html if it exists, otherwise index.html
    html_path = PROJECT_ROOT / "waterfull_visualizer.html"
    if not html_path.exists():
        html_path = PROJECT_ROOT / "index.html"
    return FileResponse(html_path)

if __name__ == "__main__":
    import uvicorn
    import webbrowser
    import threading
    import time

    def open_browser():
        time.sleep(1.5)
        webbrowser.open("http://localhost:7860")

    threading.Thread(target=open_browser, daemon=True).start()
    print("Starting Web Server at http://localhost:7860")
    uvicorn.run(app, host="0.0.0.0", port=7860)
