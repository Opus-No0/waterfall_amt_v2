# Waterfall AMT 2.0（录音 → 转 MIDI → 瀑布可视化，含力度）

这是一个**开箱即用**的小项目：

- **输入**：音频文件（wav/mp3/flac/...）或直接录麦克风
- **中间**：使用 `piano_transcription_inference` 的预训练模型把音频转成 MIDI（包含 velocity）
- **输出**：
  - `transcribed.mid`（含力度/velocity）
  - `transcribed.mid.json`（可选调试：note/pedal 事件列表）
  - pygame 瀑布流可视化（颜色 + 动效会体现力度）

> 说明：本项目内置了 `piano_transcription_inference` 源码（在 `vendor/`），
> 权重文件 **首次运行会自动从 Zenodo 下载**到 `./models/`（约 165MB）。

---

## 目录结构

```
waterfall_amt_2_0/
  run.py                      # 一条命令跑完整流程
  requirements.txt
  README.md
  models/                      # 预训练权重（首次运行自动下载）
  outputs/                     # 你的录音、MIDI 输出都会放在这里（按时间戳分目录）
  app/waterfall_amt/           # 你的瀑布渲染、录音、转录代码
  vendor/piano_transcription_inference/  # 上游项目（推理模型）
  server.py                    #启动服务器，交互式个性化生成瀑布流视频
  index.html                   #前端页面，用于交互式生成瀑布流视频
```

---

## 1) 安装

### 1.1 建议先建虚拟环境

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1
```

### 1.2 安装 PyTorch（必须）

`piano_transcription_inference` 依赖 PyTorch。

- CPU 版本（通用、最省事）：

```bash
pip install torch torchaudio torchvision
```

- 如果你想用 GPU（CUDA），请按官方页面选择对应的安装命令：

```text
https://pytorch.org/get-started/locally/
```

### 1.3 安装其余依赖

在项目根目录执行：

```bash
pip install -r requirements.txt
```

> 如果你用 `mp3` 输入，可能需要系统安装 `ffmpeg`（否则 librosa 读不了 mp3）。

---

## 2) 直接使用：音频文件 → MIDI → 瀑布

```bash
python run.py --audio /path/to/piano.wav
```

- 第一次运行会自动下载权重到：
  - `./models/note_F1=0.9677_pedal_F1=0.9186.pth`

输出会在：
- `./outputs/<时间戳>/transcribed.mid`
- `./outputs/<时间戳>/transcribed.mid.json`



---

### 2.1) 播放声音（可选）

如果你想在播放瀑布动画时也听到声音：

- 播放原始音频（推荐，用于 --audio / --record）：

```bash
python run.py --audio /path/to/piano.wav --play-audio
```

- 播放 MIDI 音色（需要系统有 MIDI 输出/合成器）：

先列出可用输出端口：

```bash
python run.py --list-midi-outputs
```

然后选择一个端口：

```bash
python run.py --midi /path/to/file.mid --midi-out "你的端口名"
```

> 提示：macOS 需要有可用的 MIDI 合成器或 DAW/软件音源，否则可能没有声音。

### 2.2) 视频存储（可选）

如果你想把可视化结果保存为视频：

```bash
python run.py --audio /path/to/piano.wav --save-video /path/to/output.mp4
```

- 默认视频分辨率是 1280x720，你也可以改：

```bash
python run.py --audio /path/to/piano.wav --save-video /path/to/output.mp4 --video-size 1920x1080
```

---

## 3) 直接录音 N 秒 → MIDI → 瀑布

```bash
python run.py --record 8
```

- 默认录音采样率是 16000（与模型一致），你也可以改：

```bash
python run.py --record 8 --record-sr 44100
```

---

## 4) 只导出 MIDI（不打开 GUI）

```bash
python run.py --audio /path/to/piano.wav --no-gui
```

---

## 5) 选择麦克风设备（可选）

先列出设备：

```bash
python run.py --list-audio-devices
```

然后用 index 录音：

```bash
python run.py --record 8 --record-device 3
```

---

## 6) 可视化小调参（可选）

如果你发现瀑布显示的音高整体偏移（比如整体高/低了半音），可以用：

```bash
python run.py --audio /path/to/piano.wav --note-offset 1
```

默认 `--note-offset 0`。

---

## 7) Web 可视化界面 (交互式)

除了命令行工具 `run.py`，本项目还提供了一个基于 Web 的图形界面，方便直接在浏览器中操作。

### 启动方式

```bash
python server.py
```

### 功能特点
1. **自动启动**：运行脚本后会自动打开浏览器访问 `http://localhost:8000`。
2. **拖拽上传**：直接将音频文件拖入网页即可开始处理。
3. **在线预览**：处理完成后，可以直接在网页上播放生成的瀑布流视频。
4. **结果下载**：支持下载生成的视频文件。

### 依赖说明
Web 界面需要额外的 Python 库（已包含在 `requirements.txt` 中）：
- `fastapi`
- `uvicorn`
- `python-multipart`

如果启动报错，请确保已安装这些依赖：
```bash
pip install fastapi uvicorn python-multipart
```

---

## 常见问题

### Q1：权重下载失败怎么办？

`run.py` 会自动下载权重。如果你的网络环境不允许自动下载，你也可以手动下载：

- Zenodo record: `4034264`
- 文件名：`CRNN_note_F1=0.9677_pedal_F1=0.9186.pth`

下载后把它放到：

```
./models/note_F1=0.9677_pedal_F1=0.9186.pth
```

然后重新运行即可。

### Q2：录音报错（sounddevice / PortAudio）

某些系统需要额外安装 PortAudio（sounddevice 的底层依赖）。
如果你不想折腾录音，也可以先用系统自带录音软件录成 wav，再用 `--audio` 走转换。

---

## 版权与来源说明

- `vendor/piano_transcription_inference` 来自上游开源推理项目（README 中说明了用于下载预训练模型）。
- 本项目只做“录音/文件输入 → 推理 → 写 MIDI → 瀑布渲染”的工程整合与可视化增强。
