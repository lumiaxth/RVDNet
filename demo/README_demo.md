# RVDNet 视频去雪 Demo 使用说明

本目录（`RVDNet/demo/`）集中存放本次新增的 demo 文件，**没有修改仓库原有代码**：

| 文件 | 作用 |
|---|---|
| `video_desnow_demo.py` | 推理核心 + 命令行 |
| `app_gradio.py` | 网页界面（上传视频 → 去雪 → 下载） |
| `run_demo_web.bat` | Windows 一键启动网页（自动选用 `f5-tts` 环境） |
| `README_demo.md` | 本说明 |

脚本会自己把 `../code` 加入 `sys.path`，直接复用原来的 `models/` 与
`checkpoint/best/t7/`（粗网 `C_checkpoints_best_117.pth.tar`、
精网 `F_checkpoints_best_113.pth.tar`），与 `models/net_dvd_grl_t_noLSTM.py`
和 `models/net_dvd_grl_t_noLSTM_cin_mdc.py` 的结构严格匹配。

## 环境

依赖清单见 `requirements.txt`，已实测可直接使用现成 conda 环境（无需安装任何依赖）：

```
E:\anaconda\envs\f5-tts\python.exe    # Python 3.10 / torch 2.7.1+cu118 / gradio 6.20 / CUDA 可用
```

换新机器时：

```powershell
# 1) 先装 CUDA 版 torch（版本按显卡驱动选 cu118 / cu121 / cu124）
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
# 2) 再装其余依赖
pip install -r requirements.txt
# 3) 确认 ffmpeg / ffprobe 在 PATH 中
ffmpeg -version
```

## 命令行

```powershell
cd D:\Code\RVDNet\demo
& E:\anaconda\envs\f5-tts\python.exe video_desnow_demo.py `
    --input  "D:\Pictures\2023\202312\video_20231211_123629.mp4" `
    --output "D:\Code\RVDNet\out\video_desnow\desnow.mp4" `
    --compare "D:\Code\RVDNet\out\video_desnow\compare.mp4"
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--max-size 960` | 处理时长边上限（默认 960），结果再放大回原分辨率；`0` = 不缩放 |
| `--limit 60` | 只处理前 60 帧，用于快速预览 |
| `--half / --no-half` | GPU 上用 FP16（默认）或 FP32 |
| `--no-cache` | 关闭精网子窗口缓存（更慢，结果一致） |
| `--compare PATH` | 额外输出「原图 \| 粗结果 \| 精结果」三宫格对比视频 |
| `--save-frames DIR` | 把每帧的 input/coarse/fine 存成 png |
| `--crf 18 --preset medium` | x264 编码质量 |
| `--no-audio` | 不拷贝源视频音轨（默认保留） |

图片序列模式（可用于定量验证）：

```powershell
& E:\anaconda\envs\f5-tts\python.exe video_desnow_demo.py `
    --input  "D:\Dataset\SnowScape\SnowScape\Dataset_Testing_Synthetic\t1_Snow_01" `
    --output "D:\Code\RVDNet\out\demo_t1" `
    --gt     "D:\Dataset\SnowScape\SnowScape\Dataset_Testing_Synthetic\t1_GT"
```

输出目录里是 `<序号>_fine.png` / `_coarse.png`，终端会打印 PSNR。

## 网页界面

双击 `run_demo_web.bat`，或：

```powershell
& E:\anaconda\envs\f5-tts\python.exe app_gradio.py
```

浏览器自动打开 http://127.0.0.1:7860 。可选参数 `--port 7861`、`--no-browser`、`--share`。
网页端同样支持长边上限、FP16、对比视频、帧数限制，结果保存在 `out/web/<时间戳>/`。

## 实测结果

RTX 4060 Laptop 8GB，FP16 + 子窗口缓存（含 ffmpeg 编解码）：

| 输入 | 处理分辨率 | 速度 |
|---|---|---|
| 640×480 图片序列 | 原生 | 3.4 fps |
| 1920×1080 视频（209 帧，含音轨） | 960×540 | 2.95 fps |
| 1280×720 视频 | 原生 | ~1.9 fps |

SnowScape `t1`（180 帧）定量结果：

```
PSNR  输入: 23.79 dB | 粗结果: 34.00 dB | 精结果: 38.37 dB
```

## 实现要点

* **粗网流式**：`CoarseNet` 的 `Conv3d` 是 1×1×1，时间维无耦合，所以逐帧推理与
  5 帧整送数学等价（实测最大差 2.5e-4，仅浮点累加顺序），显存从 O(5 帧) 降到 O(1 帧)。
* **精网滑窗**：`FastDVDNet` 用 5 帧输入、3 个 3 帧子窗口，只输出**中心帧**；
  首尾各复制 2 帧补齐。注意子窗口展平是「通道优先」
  （`torch.stack(..., dim=2).flatten(1, 2)`），写成通道拼接会导致结果完全错误。
* **子窗口缓存**：相邻输出帧共享 3 个 3 帧子窗口中的 2 个，复用后约 1.6× 提速，结果不变。
* **尺寸约束**：ResNet 下采样 32 倍 + `PixelShuffle`，必须把分辨率 reflect-pad 到 32 的
  倍数再裁回，否则会报 `size of tensor a (102) must match ...`。
* **预处理**：ImageNet mean/std 归一化；输出先按 ImageNet 统计量反归一化再 clamp 到 [0,1]；
  精网输入用**未 clamp** 的粗结果（与 `test_Fastdvd.py` 一致）。
* **工程细节**：Windows 匿名管道吞吐只有 ~50 MB/s，所以缩放交给 ffmpeg 在解码/编码端完成，
  管道只传处理分辨率；音轨用 `-c:a copy` 原样保留。
* **容错**：视频先写 `*.part.mp4`，成功后才改名，中途中断不会留下打不开的文件；
  网页端 `launch(allowed_paths=[out/web, out])` 以允许返回工作目录外的结果文件。

## 已知限制

* 模型在 640×480 上训练，1080p 原生推理慢且存在域偏移，默认缩到长边 960。
* 5 帧窗口使输出相对输入有 2 帧延迟（首尾复制补齐），长时间视频无误差累积。
* 8GB 显存下 1080p 原生推理（不缩放）峰值约 7GB，可能 OOM。
