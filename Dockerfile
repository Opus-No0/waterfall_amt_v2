FROM pytorch/pytorch:2.1.2-cuda11.8-cudnn8-runtime

# 设置环境变量
# 防止 Python 生成 .pyc 文件
ENV PYTHONDONTWRITEBYTECODE=1
# 防止 Python 缓冲 stdout/stderr
ENV PYTHONUNBUFFERED=1
# 设置 pygame 无头模式，避免在服务器上尝试打开窗口
ENV SDL_VIDEODRIVER=dummy
# 设置 pip 镜像源为阿里云，加速国内构建
ENV PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/

# 设置工作目录
WORKDIR /app

# 安装系统依赖
# ffmpeg: 音频处理
# libsndfile1: soundfile 库依赖
# libasound2-dev: sounddevice/rtmidi 可能需要
# fluid-soundfont-gm: fluidsynth 需要的默认音色库 (可选，视项目是否需要)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    libasound2-dev \
    fluidsynth \
    fluid-soundfont-gm \
    fonts-freefont-ttf \
    libportaudio2 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# 复制项目文件
COPY . /app

# 安装 Python 依赖
# 注意：我们先安装 requirements.txt，这会自动处理 vendor 下的本地包安装（因为里面有 -e ./vendor/...）
RUN pip install --no-cache-dir -r requirements.txt

# 暴露 7860 端口（ModelScope 要求）
EXPOSE 7860

# 启动命令
# 使用 uvicorn 直接启动 app，绕过 server.py 中的 main 块
# 指定 host 为 0.0.0.0 和 port 为 7860
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
