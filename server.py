
import shutil
import os
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime

# 引入项目现有逻辑
import sys
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "app"))

from app.waterfall_amt.transcriber import transcribe_audio_to_midi, download_checkpoint

app = FastAPI()

# 允许跨域（方便前端调试）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 确保模型存在
CKPT_PATH = PROJECT_ROOT / "models" / "note_F1=0.9677_pedal_F1=0.9186.pth"
if not CKPT_PATH.exists():
    print("Downloading model checkpoint...")
    download_checkpoint(CKPT_PATH)

# 输出目录
OUTPUT_DIR = PROJECT_ROOT / "outputs_web"
OUTPUT_DIR.mkdir(exist_ok=True)

@app.post("/upload")
async def upload_audio(file: UploadFile = File(...)):
    """上传音频文件并开始转录"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    task_dir = OUTPUT_DIR / timestamp
    task_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存上传的文件
    file_path = task_dir / file.filename
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    midi_path = task_dir / "transcribed.mid"
    
    try:
        # 调用核心转录逻辑
        transcribe_audio_to_midi(
            audio_path=file_path,
            output_midi_path=midi_path,
            device="auto",
            checkpoint_path=CKPT_PATH,
            save_debug_json=True # 生成 JSON 供前端可视化使用
        )
        
        json_path = midi_path.with_suffix(".mid.json")
        
        return {
            "status": "success", 
            "message": "Transcription complete",
            "midi_url": f"/download/{timestamp}/transcribed.mid",
            "json_url": f"/download/{timestamp}/transcribed.mid.json"
        }
        
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})

@app.post("/generate_video")
async def generate_video(data: dict):
    """
    生成瀑布流视频
    data: { "timestamp": "...", "audio_filename": "..." }
    """
    timestamp = data.get("timestamp")
    audio_filename = data.get("audio_filename")
    
    if not timestamp or not audio_filename:
        return JSONResponse(status_code=400, content={"message": "Missing timestamp or audio_filename"})
        
    task_dir = OUTPUT_DIR / timestamp
    midi_path = task_dir / "transcribed.mid"
    audio_path = task_dir / audio_filename
    video_filename = "output.mp4"
    video_path = task_dir / video_filename
    
    if not midi_path.exists() or not audio_path.exists():
        return JSONResponse(status_code=404, content={"message": "Files not found"})
        
    # 调用 run.py 生成视频
    # 命令: python run.py --midi <midi> --input-audio <audio> --save-video <video> --no-gui
    cmd = [
        sys.executable, "run.py",
        "--midi", str(midi_path),
        "--input-audio", str(audio_path),
        "--save-video", str(video_path),
        "--no-gui"
    ]
    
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

if __name__ == "__main__":
    import uvicorn
    print("Starting Web Server at http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
