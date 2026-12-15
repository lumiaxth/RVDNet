@echo off
REM RVDNet 视频去雪 Web Demo 一键启动
REM 默认使用已安装 torch + gradio 的 f5-tts 环境，找不到时回退到系统 python。

setlocal
cd /d "%~dp0"

set "PY=E:\anaconda\envs\f5-tts\python.exe"
if not exist "%PY%" set "PY=python"

echo [RVDNet] 使用 Python: %PY%
"%PY%" -c "import torch, gradio; print('[RVDNet] torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| gradio', gradio.__version__)"
if errorlevel 1 (
    echo [RVDNet] 缺少依赖：请先安装 torch 与 gradio，或修改本脚本里的 PY 路径。
    pause
    exit /b 1
)

"%PY%" app_gradio.py %*
if errorlevel 1 pause
