# Sam Altman 单人视频演示

使用用户上传的 APT 原片及选定的 Sam 参考照导出单人演示。画面保存原片音轨、尺寸和完整时长，只为 Sam 出框。界面中的「人脸伪造率」是 DefakerOne2 对 Sam 人脸裁剪片段给出的模型分数。「匹配率」显示参考照的余弦相似度。两项均未做概率校准。

## 完成标准

- [x] 导出并复核 625 帧、1276×718、约 24 FPS 和 AAC 音轨。
- [x] 只显示 Sam 框，匹配不充分时显示等待状态。
- [x] 保留人脸片段原始帧索引、分数、耗时及错误。窗口在最近 4 秒内选取 4–8 个已匹配帧。
- [x] 保存可播放 MP4、验证记录及复现命令。
- [ ] 在矩池云 GPU 复跑同一人脸输入，验证显存证据和计费状态。

## 2026-12-10 实测

| 项目 | CPU 验证 |
| --- | --- |
| 导出 | 26.053 秒、625 帧、1276×718、AAC |
| Sam 匹配 | 312 / 625 帧 |
| 人脸模型窗口 | 13 成功，0 错误 |
| 模型分数范围 | 0.003173–0.320817 |
| 以 0.5 作演示阈值 | 0 / 13 窗口达到 |
| 模型窗口耗时 | 中位 3.994 秒，累计 51.015 秒 |

逐窗读数和视频核验结果见 [验证 JSON](evidence/apt-face-demo-cpu.validation.json)。这轮使用 320×320 人脸裁剪，和整段视频基线的输入协议不同。

## 复现

使用已校验的 DefakerOne2 preview 权重、Sam 的 TED 2025 参考照、Dario 的 Anthropic 参考照、一个含简体中文的 Noto Sans CJK 字体及原片。Dario 参考照仅用于区分另一张脸。运行环境为 Python 3.12、Torch 2.9.0+cpu、TorchVision 0.24.0+cpu、Transformers 5.2.0、OpenCV headless 4.12.0.88、PyAV 16.0.1、Pillow 11.3.0 及 FFmpeg 7.1.6。

```bash
python scripts/fetch_demo_face_models.py --outdir artifacts/models/target-face
OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 python scripts/render_apt_face_demo.py \
  --device cpu --video input.mp4 --sam sam.jpg --dario dario.jpg \
  --assets artifacts/models/target-face --font apt-face-labels.otf \
  --defaker-model /path/to/verified/defakerone2/preview \
  --defaker-config configs/models/defakerone2_apt_demo.yaml --outdir apt-face-cpu
python scripts/verify_apt_face_demo.py apt-face-cpu input.mp4
```

`faces.jsonl` 记录逐帧框与相似度，`scores.jsonl` 记录实际前向的时间区间和分数，`summary.json` 记录运行摘要。原片 SHA256 为 `041ac9ef9ee0b822a04d68889e0dd5d7fe2598d5fb79b873525b5dfaf6755d1a`。

## 矩池云

交互实例 RTX A6000 P6R4Yn 的网页终端被浏览器拦截，SSH 主机名解析失败。已执行暂停，平台实例列表显示「已释放」。离线任务 `apt-sam-face-defaker-gpu` 已在网页填好，尚未提交。精简包 `apt-face-demo-lite-20261210.zip` 显示传输 100%，网盘尚未报告完成，刷新后仍无文件条目。

确认精简包落盘后，离线任务先校验包和 NAS 权重 SHA256，再在 CUDA 上用已验证的逐帧人脸框与原片复现裁剪并前向。输出预期位于 `/mnt/AI_Video_Lab_20261209/apt-face-demo-20261210/gpu-face-cache/scores.jsonl`。将 GPU 逐窗帧索引和分数与 CPU 记录核对后，再导出 GPU 分数版本并核对停机。
