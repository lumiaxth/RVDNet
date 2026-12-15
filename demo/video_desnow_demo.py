#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RVDNet 视频去雪 Demo（命令行 + 可复用的推理核心）

算法：ICASSP 2024 "RVDNet: A Two-Stage Network for Real-World Video Desnowing
with Domain Adaptation"
    Stage-1  CoarseNet   (ResNet18 + D_resnet + MFF + 1x1x1 Conv3d)  逐帧粗去雪
    Stage-2  FastDVDNet  (5 帧滑窗, M_U_Net_GRL + M_U_Net)          时域精去雪

本文件只做「推理」，不改动仓库里任何原有源码，直接复用 models/ 下的网络定义。

用法示例
--------
# 视频 -> 视频（默认长边缩到 960 再放大回原尺寸，速度约 3.5 fps @ RTX4060）
python video_desnow_demo.py --input in.mp4 --output out.mp4

# 同时输出「原图 | 粗结果 | 精结果」三宫格对比视频
python video_desnow_demo.py --input in.mp4 --output out.mp4 --compare cmp.mp4

# 快速试跑（只处理前 60 帧）
python video_desnow_demo.py --input in.mp4 --output out.mp4 --limit 60

# 图片序列模式（SnowScape 定量验证，会打印 PSNR）
python video_desnow_demo.py --input <clip_dir> --output out/t1 --gt <gt_dir>

说明
----
* 粗网的 Conv3d 卷积核是 1x1x1，对时间维完全独立，因此可以逐帧流式推理，
  与把 5 帧一起送进粗网在数学上等价（实测差异仅浮点累加顺序 ~1e-4），
  显存占用也降到 1/5。
* 精网 5 帧滑窗只输出中心帧；首尾各补齐 2 帧（复制边界帧）。
* 精网 stage-1 的子窗口输出被缓存复用：相邻输出帧 3 个 3 帧窗口里复用 2 个，
  实测提速约 1.6 倍，且结果完全一致。
"""

import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------------
# 路径与依赖
# ----------------------------------------------------------------------------
DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(DEMO_DIR)
CODE_DIR = os.path.join(REPO_DIR, "code")     # models/ 与 checkpoint/ 都在这里
for _p in (CODE_DIR, DEMO_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# models/modules.py 里使用了 F.upsample，新版 torch 中已废弃，做个兜底
if not hasattr(F, "upsample"):  # pragma: no cover
    F.upsample = F.interpolate  # type: ignore[attr-defined]

from models import modules  # noqa: E402
from models.backbone_dict import backbone_dict  # noqa: E402
from models.net_dvd_grl_t_noLSTM import CoarseNet  # noqa: E402
from models.net_dvd_grl_t_noLSTM_cin_mdc import FastDVDNet  # noqa: E402


# ----------------------------------------------------------------------------
# 常量
# ----------------------------------------------------------------------------
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MEAN = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
STD = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)

PAD_MULTIPLE = 32   # ResNet 下采样 32 倍；M_U_Net 的 PixelShuffle 要求 4 的倍数
WINDOW = 5          # 时域窗口大小
HALF_PAD = WINDOW // 2

DEFAULT_CKPT_C = os.path.join(CODE_DIR, "checkpoint", "best", "t7", "C_checkpoints_best_117.pth.tar")
DEFAULT_CKPT_F = os.path.join(CODE_DIR, "checkpoint", "best", "t7", "F_checkpoints_best_113.pth.tar")

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


# ----------------------------------------------------------------------------
# 基础张量 / 图像工具
# ----------------------------------------------------------------------------
def frame_to_tensor(frame: np.ndarray, device: torch.device) -> torch.Tensor:
    """HWC uint8 RGB -> (1,3,H,W) 归一化后的 float32 张量。"""
    arr = np.ascontiguousarray(frame)
    if not arr.flags.writeable:
        arr = arr.copy()
    t = torch.from_numpy(arr).to(device)
    t = t.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
    return (t - MEAN.to(device)) / STD.to(device)


def tensor_to_frame(t: torch.Tensor) -> np.ndarray:
    """(1,3,H,W) 归一化张量 -> HWC uint8 RGB。"""
    t = t.detach().float()
    x = t * STD.to(t.device) + MEAN.to(t.device)
    x = x.clamp_(0.0, 1.0).mul_(255.0).round_().clamp_(0, 255)
    return x[0].permute(1, 2, 0).to(torch.uint8).cpu().numpy()


def pad_to_multiple(t: torch.Tensor, multiple: int = PAD_MULTIPLE) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """把 (1,C,H,W) 反射填充到 multiple 的整数倍，返回填充后的张量和 (top, left) 偏移。"""
    _, _, h, w = t.shape
    ph, pw = (-h) % multiple, (-w) % multiple
    if ph == 0 and pw == 0:
        return t, (0, 0)
    top, left = ph // 2, pw // 2
    mode = "reflect" if (h > ph and w > pw) else "replicate"
    out = F.pad(t, (left, pw - left, top, ph - top), mode=mode)
    return out, (top, left)


def crop_offset(t: torch.Tensor, top: int, left: int, h: int, w: int) -> torch.Tensor:
    return t[:, :, top:top + h, left:left + w]


def resize_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    if frame.shape[1] == width and frame.shape[0] == height:
        return frame
    return np.asarray(Image.fromarray(frame).resize((width, height), Image.BILINEAR))


def scale_size(width: int, height: int, max_size: Optional[int]) -> Tuple[int, int]:
    """按长边上限等比缩放；结果取偶数值（libx264 yuv420p 要求）。"""
    if not max_size or max(width, height) <= max_size:
        return width, height
    s = max_size / float(max(width, height))
    w = max(2, int(round(width * s)) // 2 * 2)
    h = max(2, int(round(height * s)) // 2 * 2)
    return w, h


# ----------------------------------------------------------------------------
# ffmpeg / ffprobe 封装
# ----------------------------------------------------------------------------
@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    fps_str: str
    nb_frames: Optional[int]
    has_audio: bool
    duration: Optional[float]


def _parse_rate(rate: str) -> float:
    try:
        if "/" in rate:
            num, den = rate.split("/")
            return float(num) / float(den or 1)
        return float(rate)
    except Exception:
        return 30.0


def probe_video(path: str) -> VideoInfo:
    cmd = [FFPROBE, "-v", "error", "-print_format", "json",
           "-show_streams", "-show_format", path]
    data = json.loads(subprocess.check_output(cmd))
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v is None:
        raise RuntimeError("输入文件中没有视频流: %s" % path)
    fps_str = v.get("r_frame_rate") or v.get("avg_frame_rate") or "30/1"
    nb = v.get("nb_frames")
    duration = None
    try:
        duration = float(data.get("format", {}).get("duration"))
    except Exception:
        pass
    return VideoInfo(
        width=int(v["width"]),
        height=int(v["height"]),
        fps=_parse_rate(fps_str),
        fps_str=fps_str,
        nb_frames=int(nb) if nb not in (None, "N/A") else None,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
        duration=duration,
    )


class RawVideoReader:
    """用 ffmpeg 管道逐帧解码为 rgb24。

    注意：Windows 匿名管道吞吐只有 ~50MB/s，1080p 一帧就是 6MB，
    所以解码时就交给 ffmpeg 缩放到处理分辨率，管道只传小图。
    """

    def __init__(self, path: str, src_width: int, src_height: int,
                 width: Optional[int] = None, height: Optional[int] = None):
        self.width = width or src_width
        self.height = height or src_height
        self.frame_bytes = self.width * self.height * 3
        cmd = [FFMPEG, "-v", "error", "-nostdin", "-i", path, "-map", "0:v:0"]
        if (self.width, self.height) != (src_width, src_height):
            cmd += ["-vf", "scale=%d:%d" % (self.width, self.height)]
        cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        # 解码错误统一由「读到的字节数不足」发现；stderr 丢弃，避免提前停止时
        # 的 Broken pipe 噪音混进 Web 日志
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, bufsize=10 ** 6)

    def __iter__(self) -> Iterator[np.ndarray]:
        assert self.proc.stdout is not None
        while True:
            buf = self.proc.stdout.read(self.frame_bytes)
            if not buf or len(buf) < self.frame_bytes:
                break
            yield np.frombuffer(buf, np.uint8).reshape(self.height, self.width, 3)

    def close(self) -> None:
        if self.proc.stdout:
            try:
                self.proc.stdout.close()
            except Exception:
                pass
        try:
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


class RawVideoWriter:
    """接收 rgb24 裸帧，编码成 mp4；可选从源视频拷贝音轨。

    pipe_width/pipe_height 是实际写进管道的帧尺寸，out_width/out_height 是最终视频尺寸，
    两者不同时由 ffmpeg 做放大（管道带宽有限，放大交给 swscale 更快）。
    """

    def __init__(self, path: str, pipe_width: int, pipe_height: int,
                 out_width: int, out_height: int, fps_str: str,
                 audio_source: Optional[str] = None, crf: int = 18,
                 preset: str = "medium", shortest: bool = False):
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        cmd = [FFMPEG, "-y", "-v", "error", "-nostats",
               "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "%dx%d" % (pipe_width, pipe_height), "-r", fps_str, "-i", "pipe:0"]
        if audio_source:
            cmd += ["-i", audio_source, "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy"]
        vf = []
        if (out_width, out_height) != (pipe_width, pipe_height):
            vf.append("scale=%d:%d" % (out_width, out_height))
        if out_width % 2 or out_height % 2:
            # yuv420p 要求偶数分辨率
            vf.append("scale=trunc(iw/2)*2:trunc(ih/2)*2")
        if vf:
            cmd += ["-vf", ",".join(vf)]
        cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        if shortest and audio_source:
            cmd += ["-shortest"]
        cmd.append(path)
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, bufsize=10 ** 6)

    def write(self, frame: np.ndarray) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        if self.proc.stdin:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
        try:
            self.proc.wait(timeout=120)
        except Exception:
            self.proc.kill()
        if self.proc.returncode not in (0, None):
            raise RuntimeError("ffmpeg 编码失败（退出码 %s）" % self.proc.returncode)

    def terminate(self) -> None:
        try:
            self.proc.kill()
        except Exception:
            pass


# ----------------------------------------------------------------------------
# 模型
# ----------------------------------------------------------------------------
@dataclass
class FrameResult:
    index: int                 # 原始帧序号
    source: np.ndarray         # 处理分辨率下的输入帧（HWC uint8）
    coarse: np.ndarray         # 粗去雪结果
    fine: np.ndarray           # 精去雪结果


def _load_state_dict(path: str) -> dict:
    if not os.path.isfile(path):
        raise FileNotFoundError("找不到权重文件: %s" % path)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    return {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}


class RVDNetDesnower:
    """封装两阶段网络的加载与推理。"""

    def __init__(self, ckpt_c: str = DEFAULT_CKPT_C, ckpt_f: str = DEFAULT_CKPT_F,
                 device: Optional[str] = None, half: bool = True, verbose: bool = True):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.half = bool(half) and self.device.type == "cuda"
        self.dtype = torch.float16 if self.half else torch.float32

        t0 = time.time()
        self.net_c = self._build_coarse()
        self.net_f = FastDVDNet()
        self._load(self.net_c, ckpt_c, "粗去雪网络")
        self._load(self.net_f, ckpt_f, "精去雪网络")
        self.net_c.to(self.device).eval()
        self.net_f.to(self.device).eval()
        if self.half:
            self.net_c.half()
            self.net_f.half()
        if verbose:
            print("[RVDNet] device=%s half=%s 加载耗时 %.2fs" %
                  (self.device, self.half, time.time() - t0))

    @staticmethod
    def _build_coarse() -> CoarseNet:
        backbone = backbone_dict["resnet18"](pretrained=False, use_bn=False, model_dir=None)
        encoder = modules.E_resnet(backbone, use_bn=False)
        decoder = modules.D_resnet(num_features=512)
        return CoarseNet(encoder, decoder,
                         block_channel=[64, 128, 256, 512],
                         refinenet="R_CLSTM_5",
                         bidirectional=False,
                         input_residue=True)

    @staticmethod
    def _load(model: torch.nn.Module, path: str, name: str) -> None:
        sd = _load_state_dict(path)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        # 只报真正的结构不匹配，忽略 DataParallel 前缀等问题
        missing = [k for k in missing if not k.endswith("num_batches_tracked")]
        if missing or unexpected:
            raise RuntimeError(
                "%s 权重不匹配\n  缺少: %s\n  多余: %s\n(请确认用的是 checkpoint/best/t7 下的 "
                "C_checkpoints_best_117 / F_checkpoints_best_113)" %
                (name, missing[:5], unexpected[:5]))

    def describe(self) -> str:
        return ("RVDNet (ResNet18+DA / FastDVDNet-cin)\n"
                "  device : %s\n  dtype  : %s" %
                (self.device, "float16" if self.half else "float32"))


class StreamingDesnower:
    """流式（O(1) 显存）5 帧滑窗推理器。

    输入是 (原始帧序号, HWC uint8) 序列，输出逐帧 FrameResult。
    内部：
      1. 逐帧跑粗网（与 5 帧整送等价）；
      2. 维护 5 帧缓冲，缓冲满时算 3 个 3 帧子窗口；
      3. 子窗口结果缓存在对应缓冲项上，下一步复用其中 2 个。
    """

    def __init__(self, model: RVDNetDesnower, use_cache: bool = True):
        self.model = model
        self.use_cache = use_cache
        self._size: Optional[Tuple[int, int]] = None
        self._offset: Tuple[int, int] = (0, 0)

    @torch.inference_mode()
    def _coarse(self, frame: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = self.model.device
        x = frame_to_tensor(frame, dev)
        x_pad, off = pad_to_multiple(x)
        out, _ = self.model.net_c(x_pad.unsqueeze(2).to(self.model.dtype))
        return out[:, :, 0], x_pad.to(self.model.dtype), off

    def run(self, frames: Iterable[Tuple[int, np.ndarray]],
            progress: Optional[Callable[[int], None]] = None) -> Iterator[FrameResult]:
        model = self.model
        buf: deque = deque(maxlen=WINDOW)
        emitted = 0

        with torch.inference_mode():
            for orig_idx, frame in _with_edge_pad(frames, HALF_PAD):
                h, w = frame.shape[:2]
                if self._size is None:
                    self._size = (h, w)
                elif self._size != (h, w):
                    raise RuntimeError("帧尺寸不一致: %s vs %s" % (self._size, (h, w)))

                c_out, c_in, off = self._coarse(frame)
                buf.append({
                    "idx": orig_idx,
                    "c_out": c_out,
                    "pair": torch.cat((c_out, c_in), 1),
                    "stage1": None,
                })
                if len(buf) < WINDOW:
                    continue

                for k in range(WINDOW - 2):
                    if buf[k]["stage1"] is None or not self.use_cache:
                        # 注意：原始实现是 frames[:, :, i:i+3].contiguous().view(b,-1,h,w)，
                        # 展平顺序是「通道优先」：c_out0(t0,t1,t2), c_out1(...), ... c_in2(...)
                        inp18 = torch.stack(
                            (buf[k]["pair"], buf[k + 1]["pair"], buf[k + 2]["pair"]), dim=2
                        ).flatten(1, 2)
                        buf[k]["stage1"] = model.net_f.block1(inp18, buf[k + 1]["c_out"])[0]

                data_temp = torch.cat((buf[0]["stage1"], buf[1]["stage1"], buf[2]["stage1"]), 1)
                fine = model.net_f.block2(data_temp, buf[2]["c_out"])

                top, left = off
                coarse_u8 = tensor_to_frame(crop_offset(buf[2]["c_out"], top, left, h, w))
                fine_u8 = tensor_to_frame(crop_offset(fine, top, left, h, w))

                emitted += 1
                if progress is not None:
                    progress(emitted)
                yield FrameResult(index=buf[2]["idx"], source=frame,
                                  coarse=coarse_u8, fine=fine_u8)


def _with_edge_pad(frames: Iterable[Tuple[int, np.ndarray]],
                   pad: int) -> Iterator[Tuple[int, np.ndarray]]:
    """首尾各复制 pad 帧，使滑窗能覆盖所有原始帧。"""
    it = iter(frames)
    try:
        first_idx, first = next(it)
    except StopIteration:
        return
    for _ in range(pad):
        yield first_idx, first
    # next() 已经消费掉第一帧，这里补回来，保证首帧本身也参与滑窗
    yield first_idx, first
    last_idx, last = first_idx, first
    for idx, f in it:
        last_idx, last = idx, f
        yield idx, f
    for _ in range(pad):
        yield last_idx, last


# ----------------------------------------------------------------------------
# 指标
# ----------------------------------------------------------------------------
def calculate_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    a = img1.astype(np.float64)
    b = img2.astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 0:
        return float("inf")
    return 20.0 * np.log10(255.0 / np.sqrt(mse))


# ----------------------------------------------------------------------------
# 视频处理
# ----------------------------------------------------------------------------
class ConsoleProgress:
    def __init__(self, total: Optional[int], enabled: bool = True):
        self.total = total
        self.enabled = enabled
        self.t0 = time.time()
        self.last = 0.0

    def __call__(self, done: int, extra: str = "") -> None:
        if not self.enabled:
            return
        now = time.time()
        if now - self.last < 0.2 and (self.total is None or done < self.total):
            return
        self.last = now
        elapsed = now - self.t0
        fps = done / elapsed if elapsed > 0 else 0.0
        if self.total:
            pct = 100.0 * done / self.total
            eta = (self.total - done) / fps if fps > 0 else 0.0
            msg = "\r  %d/%d (%.1f%%)  %.2f fps  已用 %.1fs  剩余 %.0fs %s" % (
                done, self.total, pct, fps, elapsed, eta, extra)
        else:
            msg = "\r  %d 帧  %.2f fps  已用 %.1fs %s" % (done, fps, elapsed, extra)
        sys.stdout.write(msg.ljust(90))
        sys.stdout.flush()

    def done(self) -> None:
        if self.enabled:
            elapsed = time.time() - self.t0
            print("\r  完成 %d 帧，用时 %.1fs (%.2f fps)%s" %
                  (getattr(self, "total", 0) or 0, elapsed,
                   (getattr(self, "total", 0) or 0) / max(elapsed, 1e-6), " " * 30))


def process_video(desnower: RVDNetDesnower, input_path: str, output_path: str,
                  max_size: Optional[int] = 960, limit: Optional[int] = None,
                  compare_path: Optional[str] = None,
                  save_frames_dir: Optional[str] = None,
                  crf: int = 18, preset: str = "medium",
                  keep_audio: bool = True, use_cache: bool = True,
                  progress: Optional[Callable[[int], None]] = None,
                  log: Optional[Callable[[str], None]] = None) -> dict:
    """处理单个视频文件，返回统计信息。"""
    def _log(msg: str) -> None:
        if log:
            log(msg)
        else:
            print(msg)

    info = probe_video(input_path)
    src_w, src_h = info.width, info.height
    proc_w, proc_h = scale_size(src_w, src_h, max_size)
    total = info.nb_frames
    if total is None and info.duration:
        total = int(round(info.duration * info.fps))
    if limit:
        total = min(total, limit) if total else limit

    _log("输入: %s  %dx%d  %.3f fps  %s 帧%s" %
         (os.path.basename(input_path), src_w, src_h, info.fps,
          info.nb_frames if info.nb_frames else "?", " +音轨" if info.has_audio else ""))
    _log("处理分辨率: %dx%d（长边上限 %s）" %
         (proc_w, proc_h, max_size if max_size else "不缩放"))

    reader = RawVideoReader(input_path, src_w, src_h, proc_w, proc_h)
    # 先写临时文件，成功后再改名，避免中断时留下无 moov 的损坏 mp4
    out_tmp = output_path + ".part.mp4"
    cmp_tmp = (compare_path + ".part.mp4") if compare_path else None
    writer = RawVideoWriter(out_tmp, proc_w, proc_h, src_w, src_h, info.fps_str,
                            audio_source=input_path if keep_audio and info.has_audio else None,
                            crf=crf, preset=preset, shortest=bool(limit))
    cmp_writer = None
    if cmp_tmp:
        cmp_writer = RawVideoWriter(cmp_tmp, proc_w * 3, proc_h, src_w * 3, src_h,
                                    info.fps_str, crf=crf, preset=preset,
                                    shortest=bool(limit))
    if save_frames_dir:
        os.makedirs(save_frames_dir, exist_ok=True)

    raw_frames = ((i, f) for i, f in enumerate(reader))
    if total:
        raw_frames = _take(raw_frames, total)

    streaming = StreamingDesnower(desnower, use_cache=use_cache)
    t0 = time.time()
    count = 0
    interrupted = False
    try:
        for result in streaming.run(raw_frames, progress=progress):
            writer.write(result.fine)
            if cmp_writer is not None:
                cmp_writer.write(np.concatenate((result.source, result.coarse, result.fine), axis=1))
            if save_frames_dir:
                name = "%06d" % result.index
                Image.fromarray(result.fine).save(os.path.join(save_frames_dir, name + "_fine.png"))
                Image.fromarray(result.coarse).save(os.path.join(save_frames_dir, name + "_coarse.png"))
                Image.fromarray(result.source).save(os.path.join(save_frames_dir, name + "_input.png"))
            count += 1
    except KeyboardInterrupt:
        interrupted = True
        _log("用户中断，正在收尾…")
    finally:
        reader.close()
        writer.close()
        if cmp_writer is not None:
            cmp_writer.close()

    if total and count < total and not interrupted:
        _log("警告: 只解码到 %d/%d 帧，输入视频可能损坏或长度与元数据不符" % (count, total))

    # 只有正常跑完才把临时文件改名为正式输出
    if interrupted or count == 0:
        for p in (out_tmp, cmp_tmp):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
    else:
        os.replace(out_tmp, output_path)
        if cmp_tmp:
            os.replace(cmp_tmp, compare_path)

    elapsed = time.time() - t0
    stats = {
        "frames": count,
        "seconds": elapsed,
        "fps": count / elapsed if elapsed > 0 else 0.0,
        "output": output_path,
        "compare": compare_path,
        "size": (proc_w, proc_h),
    }
    _log("输出: %s  %d 帧, 用时 %.1fs (%.2f fps)" %
         (output_path, count, elapsed, stats["fps"]))
    if compare_path:
        _log("对比: %s（原图 | 粗结果 | 精结果）" % compare_path)
    return stats


def _take(iterable: Iterable, n: int) -> Iterator:
    for i, item in enumerate(iterable):
        if i >= n:
            return
        yield item


# ----------------------------------------------------------------------------
# 图片序列处理（用于定量验证）
# ----------------------------------------------------------------------------
def _list_images(directory: str) -> List[str]:
    return sorted(os.path.join(directory, f) for f in os.listdir(directory)
                  if f.lower().endswith(IMAGE_EXTS))


def process_image_sequence(desnower: RVDNetDesnower, input_dir: str, output_dir: str,
                           gt_dir: Optional[str] = None, limit: Optional[int] = None,
                           progress: Optional[Callable[[int], None]] = None,
                           log: Optional[Callable[[str], None]] = None) -> dict:
    def _log(msg: str) -> None:
        if log:
            log(msg)
        else:
            print(msg)

    in_files = _list_images(input_dir)
    if not in_files:
        raise RuntimeError("目录下没有图片: %s" % input_dir)
    gt_files = None
    if gt_dir:
        gt_map = {os.path.basename(p): p for p in _list_images(gt_dir)}
        gt_files = []
        for p in in_files:
            g = gt_map.get(os.path.basename(p))
            if g is None:
                raise RuntimeError("GT 目录缺少同名文件: %s" % os.path.basename(p))
            gt_files.append(g)
    if limit:
        in_files = in_files[:limit]
        if gt_files:
            gt_files = gt_files[:limit]

    os.makedirs(output_dir, exist_ok=True)
    _log("图片序列: %d 张 -> %s" % (len(in_files), output_dir))

    def frames():
        for i, path in enumerate(in_files):
            img = Image.open(path).convert("RGB")
            yield i, np.asarray(img)

    streaming = StreamingDesnower(desnower)
    psnr_in = []
    psnr_c = []
    psnr_f = []
    t0 = time.time()
    for result in streaming.run(frames(), progress=progress):
        name = os.path.splitext(os.path.basename(in_files[result.index]))[0]
        Image.fromarray(result.fine).save(os.path.join(output_dir, name + "_fine.png"))
        Image.fromarray(result.coarse).save(os.path.join(output_dir, name + "_coarse.png"))
        if gt_files:
            gt = np.asarray(Image.open(gt_files[result.index]).convert("RGB"))
            src = result.source
            psnr_in.append(calculate_psnr(src, gt))
            psnr_c.append(calculate_psnr(result.coarse, gt))
            psnr_f.append(calculate_psnr(result.fine, gt))

    elapsed = time.time() - t0
    stats = {"frames": len(in_files), "seconds": elapsed,
             "fps": len(in_files) / elapsed if elapsed > 0 else 0.0}
    if gt_files:
        stats.update({
            "psnr_in": float(np.mean(psnr_in)),
            "psnr_coarse": float(np.mean(psnr_c)),
            "psnr_fine": float(np.mean(psnr_f)),
        })
        _log("PSNR  输入: %.3f dB | 粗结果: %.3f dB | 精结果: %.3f dB" %
             (stats["psnr_in"], stats["psnr_coarse"], stats["psnr_fine"]))
    _log("用时 %.1fs (%.2f fps)" % (elapsed, stats["fps"]))
    return stats


# ----------------------------------------------------------------------------
# 命令行
# ----------------------------------------------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="RVDNet 视频去雪 demo（输入视频/图片序列，输出去雪视频）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--input", required=True, help="输入视频文件或图片序列目录")
    p.add_argument("--output", required=True, help="输出视频文件；图片序列模式下为输出目录")
    p.add_argument("--gt", default=None, help="图片序列模式：GT 目录，用于计算 PSNR")
    p.add_argument("--ckpt-c", default=DEFAULT_CKPT_C, help="粗去雪网络权重")
    p.add_argument("--ckpt-f", default=DEFAULT_CKPT_F, help="精去雪网络权重")
    p.add_argument("--device", default=None, help="cuda / cpu / cuda:0，默认自动")
    p.add_argument("--max-size", type=int, default=960,
                   help="处理时长边上限，0 表示保持原分辨率")
    p.add_argument("--half", dest="half", action="store_true", default=True,
                   help="GPU 上使用 float16（默认开启）")
    p.add_argument("--no-half", dest="half", action="store_false", help="使用 float32")
    p.add_argument("--no-cache", dest="cache", action="store_false", default=True,
                   help="关闭 stage-1 子窗口缓存（更慢，结果一致）")
    p.add_argument("--limit", type=int, default=None, help="只处理前 N 帧")
    p.add_argument("--compare", default=None, help="输出「原图|粗结果|精结果」三宫格对比视频")
    p.add_argument("--save-frames", default=None, help="把每帧结果导出为 png 的目录")
    p.add_argument("--crf", type=int, default=18, help="x264 质量，越小越好")
    p.add_argument("--preset", default="medium", help="x264 preset")
    p.add_argument("--no-audio", action="store_true", help="不拷贝源视频音轨")
    p.add_argument("--quiet", action="store_true", help="不打印进度")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    desnower = RVDNetDesnower(args.ckpt_c, args.ckpt_f, device=args.device,
                              half=args.half, verbose=not args.quiet)
    if not args.quiet:
        print(desnower.describe())

    if os.path.isdir(args.input):
        stats = process_image_sequence(desnower, args.input, args.output,
                                       gt_dir=args.gt, limit=args.limit)
    else:
        info = probe_video(args.input)
        total = args.limit or info.nb_frames
        progress = ConsoleProgress(total, enabled=not args.quiet)
        stats = process_video(desnower, args.input, args.output,
                              max_size=args.max_size or None,
                              limit=args.limit,
                              compare_path=args.compare,
                              save_frames_dir=args.save_frames,
                              crf=args.crf, preset=args.preset,
                              keep_audio=not args.no_audio,
                              use_cache=args.cache,
                              progress=progress)
        progress.done()
    return 0 if stats.get("frames", 0) > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
