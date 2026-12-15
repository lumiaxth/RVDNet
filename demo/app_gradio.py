#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RVDNet 视频去雪 Web Demo（Gradio 界面）

启动：
    E:\\anaconda\\envs\\f5-tts\\python.exe app_gradio.py
或双击 run_demo_web.bat

浏览器打开 http://127.0.0.1:7860 ，上传雪天视频，点击「开始去雪」即可。
"""

import argparse
import os
import sys
import time
import traceback

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(DEMO_DIR)
CODE_DIR = os.path.join(REPO_DIR, "code")
for _p in (DEMO_DIR, CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gradio as gr  # noqa: E402

from video_desnow_demo import (  # noqa: E402
    DEFAULT_CKPT_C, DEFAULT_CKPT_F, RVDNetDesnower, probe_video, process_video,
)

WEB_OUT = os.path.join(REPO_DIR, "out", "web")
_MODELS = {}


def get_model(half: bool = True) -> RVDNetDesnower:
    """按精度缓存模型，避免每次请求都重新加载权重。"""
    key = bool(half)
    if key not in _MODELS:
        _MODELS[key] = RVDNetDesnower(DEFAULT_CKPT_C, DEFAULT_CKPT_F, half=half)
    return _MODELS[key]


def _as_path(video):
    """兼容不同 gradio 版本的输入格式。"""
    if video is None:
        return None
    if isinstance(video, str):
        return video
    if isinstance(video, (tuple, list)):
        return video[0] if video else None
    if isinstance(video, dict):
        return video.get("path") or video.get("video") or video.get("name")
    return None


def run_desnow(video, max_size, half, make_compare, max_frames,
               progress=gr.Progress()):
    logs = []

    def log(msg: str) -> None:
        logs.append(str(msg))
        print(msg, flush=True)

    try:
        path = _as_path(video)
        if not path or not os.path.isfile(path):
            raise gr.Error("请先上传一个雪天视频文件")

        progress(0.02, desc="加载模型…")
        model = get_model(half=half)
        log(model.describe())

        info = probe_video(path)
        total = info.nb_frames
        if total is None and info.duration:
            total = int(round(info.duration * info.fps))
        if max_frames and int(max_frames) > 0:
            total = min(total, int(max_frames)) if total else int(max_frames)

        stamp = time.strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.join(WEB_OUT, stamp)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "desnow.mp4")
        cmp_path = os.path.join(out_dir, "compare.mp4") if make_compare else None

        def on_progress(done: int) -> None:
            frac = min(1.0, done / total) if total else 0.0
            progress(0.02 + 0.98 * frac,
                     desc="去雪中 %d/%s 帧" % (done, total if total else "?"))

        stats = process_video(
            model, path, out_path,
            max_size=int(max_size) if max_size else None,
            limit=int(max_frames) if max_frames and int(max_frames) > 0 else None,
            compare_path=cmp_path,
            progress=on_progress,
            log=log,
        )
        progress(1.0, desc="完成")

        status = (
            "### 完成\n"
            "- 输入：%dx%d，%.2f fps，%s 帧%s\n"
            "- 处理分辨率：%dx%d\n"
            "- 共处理 **%d** 帧，用时 **%.1fs**（%.2f fps）\n"
        ) % (
            info.width, info.height, info.fps,
            info.nb_frames if info.nb_frames else "?",
            "，含音轨" if info.has_audio else "",
            stats["size"][0], stats["size"][1],
            stats["frames"], stats["seconds"], stats["fps"],
        )
        return status, out_path, cmp_path, out_path, "\n".join(logs)

    except gr.Error:
        raise
    except Exception as exc:  # 把异常完整写进日志，方便排查
        log(traceback.format_exc())
        return ("### 处理失败\n\n`%s`" % exc), None, None, None, "\n".join(logs)


def build_ui() -> "gr.Blocks":
    with gr.Blocks(title="RVDNet 视频去雪 Demo") as ui:
        gr.Markdown(
            "# ❄️ RVDNet 视频去雪 Demo\n"
            "两阶段网络（CoarseNet + FastDVDNet）逐帧去雪，"
            "流式 5 帧滑窗推理，显存占用恒定。\n\n"
            "> 提示：处理时长边越大越慢；1080p 视频建议先用 **960**；"
            "RTX 4060 约 1.5~3.5 fps（含编码）。"
        )
        with gr.Row():
            with gr.Column(scale=1):
                video_in = gr.Video(label="输入视频（含雪）")
                max_size = gr.Slider(320, 1920, value=960, step=32,
                                     label="处理时长边上限（越小越快，结果会放大回原分辨率）")
                half = gr.Checkbox(value=True, label="使用 FP16（仅 GPU，更快）")
                make_compare = gr.Checkbox(value=True, label="生成「原图 | 粗结果 | 精结果」对比视频")
                max_frames = gr.Number(value=0, precision=0,
                                       label="最多处理帧数（0 = 全部，用于快速预览）")
                btn = gr.Button("开始去雪", variant="primary")
            with gr.Column(scale=2):
                status = gr.Markdown("等待输入…")
                video_out = gr.Video(label="去雪结果", autoplay=False)
                video_cmp = gr.Video(label="对比：原图 | 粗结果 | 精结果", autoplay=False)
                file_out = gr.File(label="下载去雪视频")
                log_box = gr.Textbox(label="日志", lines=12, max_lines=20)

        btn.click(
            fn=run_desnow,
            inputs=[video_in, max_size, half, make_compare, max_frames],
            outputs=[status, video_out, video_cmp, file_out, log_box],
        )
        gr.Markdown(
            "### 说明\n"
            "- 粗网 `Conv3d` 是 1×1×1，逐帧推理与 5 帧整送等价，因此可以流式处理长视频；\n"
            "- 精网只输出 5 帧窗口的中心帧，首尾各复制 2 帧补齐；\n"
            "- 权重：`code/checkpoint/best/t7/C_checkpoints_best_117.pth.tar` + "
            "`F_checkpoints_best_113.pth.tar`。"
        )
    return ui


def main() -> int:
    ap = argparse.ArgumentParser(description="RVDNet 视频去雪 Web Demo")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="生成 gradio 公网分享链接")
    ap.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    args = ap.parse_args()

    os.makedirs(WEB_OUT, exist_ok=True)
    ui = build_ui()
    ui.queue()  # 串行处理，避免两次请求同时占用显存
    ui.launch(server_name=args.host, server_port=args.port, share=args.share,
              inbrowser=not args.no_browser, show_error=True,
              # gradio 只允许返回工作目录/临时目录下的文件，输出在 out/web 下需要显式放行
              allowed_paths=[WEB_OUT, os.path.join(REPO_DIR, "out")])
    return 0


if __name__ == "__main__":
    sys.exit(main())
