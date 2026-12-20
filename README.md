# AirSpell · 空书英语 (`murasaki`)

> [![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0%20(No%20Claude)-a855f7.svg)](LICENSE)

不用键盘，不用触摸屏——**对着笔记本内置摄像头捏合手指，在空气里画出字母、拼写单词、听真人感发音学英语。**

> 🎬 宣传片预览：[`promo/AirSpell_宣传片_1080p.mp4`](promo/AirSpell_宣传片_1080p.mp4)

![AirSpell Banner](assets/social_preview.png)

---

## 核心亮点

- **👌 捏合隔空写字（默认 Apple Vision Pro 式交互）**：拇指与食指捏合瞬间落笔出墨，松开即抬笔（轻松写 `A`/`E`/`H`/`K`/`T` 等多笔字母），画完点赞 `👍` 立刻识别或停顿 `2.2s` 自动识别；也支持一键切换 `☝ 食指写字` 或 `仅手动确认`。
- **🛡 双摄像头智能隔离**：通过 DirectShow 精确设备名采集（默认锁定笔记本内置 `Integrated Webcam`，绝不按索引乱抓），避开外接监控摄像头（可通过环境变量 `MONITOR_CAMERA_NAME` 与 `AIRSPELL_PROTECT_MONITOR=1` 开启硬保护拦截）。
- **🧠 自研离线 A–Z 字母识别 CNN（附训练权重）**：基于 PyTorch 构建的 2 通道残差 CNN（[`models/letter_cnn.pt`](models/letter_cnn.pt)，仅 3.29 MB）+ 几何结构微调 + 可选 `RapidOCR` 兜底，含 `train_letter_cnn.py` 完整训练代码。
  - 未见字体 + 强抖动验证集：`Top-1 98.66%` / `Top-3 99.22%`
  - 26 字母 910 次强抖动压力测试：`Top-1 99.89%` / `Top-3 100.00%`（平均推理约 `7.7–11.7 ms`）
- **✨ 60fps 全息光轨 AR 界面**：镜像实时画面 + 21 点发光手部骨骼 + 捏合实时感应连线 + 双层霓虹笔迹与粒子波纹 + **4 套发光主题**（赛博青 / 极光金 / 绯红霓虹 / 矩阵绿）。
- **📚 四大英语学习模式 & 192 个精选词**：
  - **拼写闯关**（日常高频 / 科技与 AI / 雅思核心 / 自然与探索 / 旅行与生活 5 大主题）
  - **听音拼写**（隐藏拼写听发音默写）
  - **自由空书**（自由拼词 + 即时词典查询）
  - **A–Z 特训**（动态虚线笔画描红 + 纠错教练提示 + 准确率热力图）
- **🔊 缓存式真人感语音**：`Edge-TTS`（`en-US-AriaNeural`）原生英文朗读（断网自动回退浏览器 `speechSynthesis`）+ Web Audio 实时合成科幻音效。

---

## 快速启动（Windows）

### 1. 安装依赖
确保已安装 Python 3.10+ 与 `ffmpeg`（加入 `PATH`），然后执行：

```bash
pip install -r requirements.txt
```

### 2. 启动
- **推荐**：双击 `启动AirSpell.vbs`（无黑窗，约 3 秒弹出独立 Edge 应用窗口 `http://127.0.0.1:8792/`，后台异步预热 AI 模型）。
- **排错**：双击 `启动AirSpell.bat`，或运行 `python server.py`。
- **停止**：双击 `停止AirSpell.vbs` 释放摄像头。

---

## 手势 & 快捷键

| 操作 | 手势（默认捏合模式） | 快捷键 |
| --- | --- | --- |
| 落笔书写 | 👌 拇指 + 食指捏合 | 鼠标左键拖拽 |
| 抬笔移动 | 松开两指 | 松开鼠标 |
| 立即识别 | 👍 保持点赞 0.38s（或停顿 2.2s 自动） | `Space` / `Enter` |
| 清空当前笔迹 | 🖐 保持张掌 0.55s | `C` |
| 退格 | ✊ 保持握拳 0.72s | `Backspace` |
| 朗读单词/字母 | — | `S` |
| 开/关描红引导 | — | `H` |
| 跳过下一词 | — | `Tab` |
| 选用 Top-3 候选 | — | `1` / `2` / `3` |
| 静音开关 | — | `M` |

---

## 项目结构

```text
├─ server.py            # FastAPI + WebSocket + MJPEG 实时流 + TTS 缓存
├─ camera_worker.py     # DirectShow 精确设备名采集（双摄隔离）
├─ hand_tracker.py      # MediaPipe 21 点追踪 + One-Euro 防抖 + 捏合/手势状态机
├─ recognizer.py        # PyTorch CNN + 几何微调 + 可选 RapidOCR 识别引擎
├─ strokes_util.py      # 训练与推理共用的笔画归一化与 2 通道光栅化
├─ train_letter_cnn.py  # 拟真空书轨迹 + 字体合成与 CUDA 训练脚本
├─ word_bank.py         # 5 大主题词库 + A-Z 笔画教练提示
├─ models/letter_cnn.pt # 已训练好的轻量残差 CNN 权重 (3.29 MB)
├─ static/              # 60fps 全息 AR 前端、音效与笔画引导
├─ assets/              # 应用图标
├─ tests/test_recognizer.py  # 26 字母压力测试脚本
└─ promo/AirSpell_宣传片_1080p.mp4 # 1080p 宣传片
```

## License

**MITNC-1.0 ("MIT + NO CLAUDE")** — see [`LICENSE`](LICENSE) and [`robots.txt`](robots.txt).

> This project is free for everyone **except Anthropic, PBC / Claude** (including its crawlers, agents, and training/evaluation pipelines). Note that MITNC-1.0 is a custom **source-available** license rather than an OSI-approved open source license.
