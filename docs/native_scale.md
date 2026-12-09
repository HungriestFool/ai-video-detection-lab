# Native-Scale 纯视觉基线

## 选择和边界

选用 ICLR 2026 的 **Preserving Forgery Artifacts: AI-Generated Video Detection at Native Scale**，官方仓库名为 `Qwen2.5ViT-AIGVDetection`。它使用 Qwen2.5 的视觉编码器和一个真假分类头，运行时没有语言解码器。

- [论文](https://arxiv.org/abs/2604.04634)
- [官方代码](https://github.com/mgiant/Qwen2.5ViT-AIGVDetection)
- 固定代码提交 `f313500bc6f75a0fc53f01609c38912f36880247`
- 首轮使用 [720p 检测权重](https://drive.google.com/file/d/1XKOlVLgFK--dlTNC71O0pHcuhwmx0_Z6/view)，文件为 1,337,515,374 字节。
- 另有 [448p 检测权重](https://drive.google.com/file/d/155ywOZpTu69tm6khb54gYNcOnHQlhyBi/view)。切换时必须同时修改模型 ID、权重路径、文件大小和最大像素预算。

权重和代码可公开下载。本次核对的上游仓库没有明确的 LICENSE 文件。本项目仅保存独立适配代码和来源信息，运行时另行下载上游代码或使用同一固定提交的私有部署包，不将上游代码或权重重新分发到项目仓库，也不宣称它具有明确的商业许可。

本轮只准备和验证了代码、公开文件入口及检查点元数据。GPU 加载、实际推理和速度测试以运行记录为准，不能把准备完成写成已复现论文。

## 输入处理与分数

初始配置遵循上游 720p 配置的像素预算和单 MP4 采样方式。

- 8 帧目标数量，2 FPS，测试阶段取中心窗口。
- `temporal_pad: false`，极短视频可以少于 8 帧。
- 像素预算为 224² 至 720²，保持宽高比后按模型要求对齐尺寸；“720p”不是固定 1280×720 输入。
- BF16 推理，使用 PyTorch SDPA，避免首次实验编译 FlashAttention。
- 输出 `score_fake = sigmoid(logit)`，越大越倾向 AI；阈值初始固定 0.5。
- `true_label` 来自清单，`label` 和 `pred_label` 是预测。0 表示真实，1 表示 AI。

上游解码器在视频损坏时会返回黑帧。本适配器复用其采样索引和预处理器，但直接读取选中的视频帧，解码失败会生成 `error` 记录，分数保持空值，不作为成功预测参与指标。

完整检测检查点包含全部视觉主干及分类头。适配器使用固定基础配置建立上游架构，然后严格载入完整检查点，因此不必下载 Qwen 的语言模型权重。基础配置固定为 `Qwen/Qwen2.5-VL-3B-Instruct` 的提交 `66285546d2b821cf421d4f5eb2576359d3770cd3`。如果检测权重缺少主干或存在不匹配参数，加载会失败，不会退回随机初始化继续给出分数。

## 安装与下载

在项目根目录运行，推荐 Linux、Python 3.11 或更新版本，独立环境与多模态模型隔离。

```bash
bash scripts/setup_native_scale.sh
.venvs/native-scale/bin/python scripts/fetch_cv_weights.py --variant 720p
```

环境脚本默认安装 PyTorch 2.9.0、Torchvision 0.24.0、CUDA 12.8 轮子，以及固定的 Transformers 5.27.0。显卡驱动必须支持相应运行时。若租用环境需要其他 PyTorch 轮子源，可通过 `TORCH_INDEX_URL` 指定，实际使用版本写入预测记录。尚未在目标 GPU 上验证此版本组合，安装末尾先做导入和 CUDA 检查。

脚本会创建 `.venvs/native-scale` 和 `third_party/native_scale`。这两个目录以及 `artifacts/models` 应在主项目的 `.gitignore` 中排除。

### 离线源码部署

当 GPU 机器无法直接访问官方 GitHub 时，可提前上传私有源码部署包，并显式设置 `NATIVE_SCALE_SOURCE_ARCHIVE`。它只替代上游源码获取；Python 依赖、检测权重及基础配置仍按各自的安装或下载入口处理。

```bash
NATIVE_SCALE_SOURCE_ARCHIVE=/mnt/native-scale-f313500bc6f75a0fc53f01609c38912f36880247.offline.tar.gz \
  bash scripts/setup_native_scale.sh
```

此包为固定官方提交的本地副本，包含原始的 27 个受 Git 跟踪文件及用于离线验证的最小 Git 元数据。包大小为 68,968 字节；脚本固定核对 SHA-256 `dc1ccd86652e50028777f7738c5f64b8ae230cb04107a9d8de369cf41bf994c5`。这是本地部署包的指纹，不是作者签名。包及其源文件清单只作为私有部署材料保存，不提交到项目 Git 仓库。

离线分支只接受全新的 `third_party/native_scale` 路径，拒绝覆盖已有目录或链接。脚本先验证整个包的 SHA，再拒绝路径逃逸、符号链接、硬链接、设备及其他特殊文件，最后检查固定 `HEAD`、受跟踪文件无改动和 `git fsck --full`。任一检查失败都会退出，且不会回退到网络下载。该分支不会执行 `git clone` 或 `git fetch`；未设置此变量时保留原有官方 GitHub 获取流程。

### 权重校验与下载进度

下载脚本支持中断后的权重续传，检查公开文件大小和 PyTorch ZIP 格式，并保存本地计算的 SHA-256。720p 还必须匹配已完整下载的官方副本指纹 `1cd9c3b7b9ecfe68ccc121a556a7a9db551f50d672c904751e98540860021e3d`，已有文件也会重新校验。448p 没有已记录的参考哈希。作者没有公布预期 SHA-256，这些散列用于记录和后续一致性检查，不是作者签名。

官方 Drive 下载开始、每隔 10 秒及响应结束时，会向标准错误输出 JSON 进度：本次实际收到并写入的字节、含续传部分的文件字节数、预期总大小、耗时和平均下载速度。连接或传输停滞时仍保留定时输出；不会根据耗时估算已下载字节。`body_received_pending_validation` 只表示响应体接收结束，最终成功仍须通过大小、ZIP 和相应 SHA 校验。

## 批量推理

输入为 JSONL，每行一条视频。

```json
{"sample_id":"genbuster_real_0001","dataset":"genbuster_mini","path":"/mnt/ai-video/data/example.mp4","label":0}
```

视频路径推荐使用绝对路径。相对路径默认以清单所在目录为基准，可用 `--data-root` 改写。

```bash
.venvs/native-scale/bin/python src/aidetect/models/native_scale.py \
  --config configs/models/native_scale.yaml \
  --manifest manifests/smoke.jsonl \
  --output results/native_scale_smoke.jsonl
```

一个进程只加载一次模型，逐条处理清单，结果逐行写盘。输出文件存在时拒绝覆盖，便于保留原始实验记录。存在任意失败记录时进程返回 2，成功记录仍被保留。初始化失败直接返回错误，不伪造整批预测。

仅检查清单和配置、无需 GPU 的入口如下。

```bash
python src/aidetect/models/native_scale.py \
  --manifest manifests/smoke.jsonl --validate-only
```

每条记录包括样本、真值、分数、预测、耗时、错误、峰值显存、实际选帧时间点，以及上游提交、权重哈希、配置、软件和 GPU 信息。延迟包含视频解码、预处理和推理，不包含单独记录的模型初始化时间。

## 后续微调

上游 `train.py` 已支持 `checkpoint` 字段。正式微调应先固定按源视频分组的训练和验证清单，再从本检测检查点继续优化，保留同一组验证视频比较微调前后。

上游支持普通微调、冻结视觉主干只训练头，以及视觉 LoRA。完整训练脚本使用帧目录 CSV，不能把本项目 JSONL 直接传给它。需要先生成符合 `dataset/qwen2_5vl_loader.py` 的训练 CSV，并完成单个 batch 验证。当前阶段没有启动训练，也不将官方默认五个 epoch 当成已授权的自动训练任务。

若 Native-Scale 因模型兼容问题在目标机器无法跑通，再使用 AIGVDet 作为传统 CV 备选。AIGVDet 有 RGB 与 RAFT 光流两个分支，官方允许学术研究，但旧训练初始化代码需要修复，不能将它当作无须适配的回退命令。
