# DefakerOne2 视频推理适配器

## 当前实现与边界

这里部署的是 **DefakerOne2 preview 的 video-only 基线**：输入一个视频，均匀抽帧，使用官方提示词，输出该视频的 Real/Fake 分数。它不要求人脸，也不做人脸身份匹配。

**这不是论文完整系统的复现。** 目前没有实现 entropy routing、分支融合、动态帧率搜索、图片分支或自适应区域裁剪。默认 `max_frames=32`，与检查点默认上限 768 不同，因此不能把论文表格里的准确率直接写成这个适配器的准确率。真实效果需要在固定样本、独立测试集上实际测量。

代码使用原生 Transformers，避免依赖官方示例中变化较大的 ms-swift CLI。权重真实架构为 `Qwen3_5ForConditionalGeneration`，其配置标注 Transformers 5.2.0；处理器为 `Qwen3VLProcessor`。优先测试 `preview`，`release` 是另一套权重，应独立记录。

## 已核对的来源

- [官方代码与模型说明](https://github.com/inclusionAI/DefakerOne2)
- [官方 Hugging Face 权重目录](https://huggingface.co/qcf568/DefakerOne2/tree/00111bb17f534a42fa66ccd07bb82390a0019174)
- [preview 模型配置](https://huggingface.co/qcf568/DefakerOne2/blob/00111bb17f534a42fa66ccd07bb82390a0019174/preview/config.json)
- [preview 处理器配置](https://huggingface.co/qcf568/DefakerOne2/blob/00111bb17f534a42fa66ccd07bb82390a0019174/preview/processor_config.json)
- [Transformers 5.2.0 的 Qwen3.5 forward 接口](https://github.com/huggingface/transformers/blob/v5.2.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py)
- [Transformers 5.2.0 的 Qwen3VL 视频采样与缩放](https://github.com/huggingface/transformers/blob/v5.2.0/src/transformers/models/qwen3_vl/video_processing_qwen3_vl.py)
- [Transformers 5.2.0 的 Qwen3VL 处理器](https://github.com/huggingface/transformers/blob/v5.2.0/src/transformers/models/qwen3_vl/processing_qwen3_vl.py)

固定权重 revision：`00111bb17f534a42fa66ccd07bb82390a0019174`。下载目录应保留下载清单与 revision；仅凭本地文件夹名字不能验证权重来源，所以本地加载时输出 `local_revision_verified=false`，并保存配置文件 SHA-256。它不会把用户传入的 revision 声称为已经验证的本地权重版本。

## 安装和显存参数

推荐独立 Python 3.12 环境、支持 BF16 的 CUDA GPU。安装脚本固定主要依赖：Torch 2.9.0、TorchVision 0.24.0、Transformers 5.2.0、Accelerate 1.12.0、PyAV 16.0.1、NumPy 2.2.6、Pillow 11.3.0、PyYAML 6.0.3。默认使用官方 CUDA 12.8 wheel 源；驱动必须支持该运行时。若所租镜像另有约束，调整安装环境后把实际版本保存在实验记录中。

```bash
bash scripts/setup_defakerone2.sh
source .venvs/defakerone2/bin/activate
```

脚本只安装依赖，不下载模型或数据。可用 `DEFAKER_PYTHON`、`DEFAKER_VENV`、`DEFAKER_TORCH_INDEX` 指定 Python、虚拟环境目录和 Torch wheel 源。

默认 BF16、SDPA attention、单视频推理、`use_cache=False`，且只生成末尾一个位置的 logits，避免保存整段词表 logits。没有强制安装 FlashAttention 或 Mamba 编译扩展。默认参数应先在高显存卡上测试，**没有预先承诺某个显存容量一定够用**。输入尺寸、视频时长、抽帧数量都会影响实际显存。每条结果记录峰值显存；显存不足时先把总像素预算降为 `8388608`，再考虑降低帧数，并把这次改变视为另一套实验配置。

### 16GB 起始配置

`configs/models/defakerone2_16gb.yaml` 是为 A4000 16GB 本次部署准备的独立起始配置。它保留 **2 FPS、最多 32 帧、覆盖整个视频** 的时间采样设置，只把总视频像素上限从 `25165824` 降到 `8388608`，并使用明确的模型标识 `defakerone2-preview-video-only-8m`。默认配置文件保持原样。

这个调整降低空间分辨率预算，可能影响分类效果，不能把两套配置的结果混为同一实验。它仍然是 video-only 基线，**不是论文完整方法的复现，也没有实测保证 16GB 一定不会 OOM**。部署后仍需检查真实视频前向、每条错误、采样网格和显存峰值；只通过第一条视频并不能保证其余视频都能运行。运行时指定：

```bash
--config configs/models/defakerone2_16gb.yaml
```

统一 runner 的对应入口是 `--defaker-config configs/models/defakerone2_16gb.yaml`。该预算和模型标识会写入预测结果，便于独立报告本次 8M 配置的效果。

## 准备权重

可由项目统一下载脚本下载 pinned revision 下的 `preview/`。也可在 GPU 机直接执行：

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="qcf568/DefakerOne2",
    revision="00111bb17f534a42fa66ccd07bb82390a0019174",
    allow_patterns=["preview/*", "README.md", "LICENSE*"],
    local_dir="/mnt/models/defakerone2",
)
PY
```

本地目录传 `/mnt/models/defakerone2/preview`；传上一级目录也会自动寻找所选 variant。不给 `--model-path` 时，Transformers 会在线读取上述 pinned revision，仅选择指定 subfolder。

### 下一次部署的下载日志设置

2026-12-09 的 v5 下载实际安装了 `huggingface_hub==1.33.0`、`hf-xet==1.8.2`。该 Hub 版本在非 TTY 批处理环境可能隐藏字节进度，但继续显示 `Fetching 9 files`；文件完成数不代表字节完成比例。下面仅作为**下一次新下载进程启动前**的可选配置；本次文档修改没有把它加入运行脚本，也没有改变正在运行的任务：

```bash
# 将 <RUN_ID> 替换为下一次任务已存在的持久运行目录。
export HF_XET_LOG_DEST="/mnt/ai-video/runs/<RUN_ID>/xet.log"
export RUST_LOG=info
export TQDM_POSITION=-1
export TQDM_MININTERVAL=10
```

`HF_XET_LOG_DEST` 是 hf-xet 1.8.2 的日志入口；默认日志位于 `$HF_HOME/xet/logs/`。分享日志前需隐藏下载令牌、Authorization 和签名 URL 的查询参数。该 Hub 版本使用独立临时文件，普通异常退出会清理它们，**不能承诺新进程会从原 `.incomplete` 继续下载**；进程内部的 HTTP 重试续传是另一种行为。已有文件增长时，不应仅为了添加日志而中断它。

此次观测、源码依据和未确认的原因见 [权重传输调查记录](../reports/weight-transfer-investigation-20261209.md)。

## 输入与运行

JSONL manifest 每行一个视频：

```json
{"sample_id":"datasetA-real-0001","path":"videos/real_0001.mp4","label":0,"dataset":"datasetA"}
{"sample_id":"datasetA-fake-0001","path":"videos/fake_0001.mp4","label":1,"dataset":"datasetA"}
```

`label` 的真值约定是 **0=真实，1=AI**；未标注视频可省略 `label` 或设为 `null`。相对路径默认相对于 manifest 所在目录，可用 `--data-root` 改变基准。`sample_id` 在一次运行中必须唯一。

```bash
python src/aidetect/models/defakerone2.py \
  --config configs/models/defakerone2.yaml \
  --model-path /mnt/models/defakerone2/preview \
  --manifest manifests/smoke_datasetA.jsonl \
  --output results/defakerone2_datasetA.jsonl \
  --limit 10
```

无 GPU 时只验证清单和文件存在性：

```bash
python src/aidetect/models/defakerone2.py \
  --config configs/models/defakerone2.yaml \
  --manifest manifests/smoke_datasetA.jsonl \
  --output results/unused.jsonl --dry-run
```

为了两个模型的公平比较，先生成固定 10 条的视频清单，再给两个模型使用同一个清单；不要分别随机抽 10 条。模型之间的帧数/缩放可以按各自官方接口设置，但应保留这些差异。当前 CLI 是逐视频推理，不会把帧打乱为独立样本。

## 采样和分数的含义

默认按检查点的规则计算目标帧数：视频时长 × 2 FPS，至少 4 帧，最多 32 帧，而且不超过原始总帧数。然后在整个视频内均匀选择这些帧。短于 4 帧的视频保留现有帧；时间补齐由处理器完成。`--num-frames 16` 可改为固定帧数，仍覆盖完整视频。`--fps` 与 `--num-frames` 在命令行互斥。PyAV 读取视频并保留原始 FPS 与实际帧索引；容器没有帧数时先计数再采样，不把完整视频驻留内存。遇到损坏的帧数/FPS 元数据会输出错误，不伪造默认 FPS。变帧率视频的时间戳采用平均 FPS 近似，需严格时间分析时应预先统一帧率并记录转换。

Qwen 视频处理器中的 `size.shortest_edge/longest_edge` 实际对应 **整段抽帧后视频的 T×H×W 像素预算**，不是边长，也不是单帧像素数。当前配置保留权重默认值 4096 / 25165824，处理器按比例缩放，时间维也参与预算。

使用官方问题 `Is this video real or fake? Answer only Real or Fake`，关闭 thinking，以 `logits_to_keep=1` 取第一个回答位置的完整词表 logits。自动寻找解码后严格等于 Real 或 Fake 的单 token 形式，覆盖大小写和可用的前导空格，不使用子串匹配。

`score_fake` 是 Fake 词元集合的概率质量除以 Real 与 Fake 词元集合的总概率质量，范围 [0,1]；默认阈值 0.5。这表示模型在两个回答类别之间的相对分数，**不是已经校准的“视频确实由 AI 生成的概率”**。这里用完整 logits 精确计算，不复刻官方示例基于 top-20 logprob 补缺失质量的近似算法；两者的数值可能不同。

结果额外保存 `label_probability_mass` 和贪心首 token。如果模型首 token 不是 Real/Fake，或标签总概率质量低于配置阈值，会记录 warning。`--strict-output` 可以把这种情况升级为失败。不要只看条件分数很高就忽略这些警告。

## 输出与失败处理

每个视频写一行 JSON：`sample_id`、`model_id`、`score_fake`、`label`、`pred_label`、`true_label`、`latency_s`、`error`、`provenance`、`diagnostics`。**输出的 `label` / `pred_label` 是预测，`true_label` 才是 manifest 标签。** 延迟包括视频解码、预处理、设备传输和模型前向，不包含首次加载权重。首条还可能受 CUDA 初始化/内核预热影响。

成功时 `error=null`；失败时 `score_fake/label/pred_label=null`，并保存错误类型和消息，避免把解码失败当成“真实”。部分失败仍保存其余视频结果，进程以非零状态退出。评测时应单独报告失败数，不默默删除失败样本。

`--resume` 仅允许相同清单、参数和模型路径，跳过已有样本；**不会自动重跑已有失败行**。需要改变模型设置或重跑失败时，使用新输出文件。`--overwrite` 明确替换现有输出。实际抽帧索引、时间戳、视觉网格、输入 token 数、GPU 峰值显存、软件版本、提示词、权重请求 revision 和适配器文件 hash 都写入结果。

## 后续微调入口

先保留 preview 的原始基线；达到可运行和无明显评分异常后再做 LoRA。训练时仍使用同样的用户提示，assistant 监督为 `Real` 或 `Fake`，只对回答 token 计算 loss，视频和问题部分设为忽略；验证阶段继续用相同的条件分数。保持视频来源/生成器隔离的验证集，避免同一视频不同剪辑进入训练与测试。

官方仓库提供微调脚本，可作为数据转换和训练配置的参考，但它依赖 ms-swift，且多卡设置与本部署环境不同。不要直接把旧脚本套进此推理环境。后续应使用独立训练环境核对当前 Qwen3.5 + PEFT/ms-swift 接口，先做一小批梯度前向/反向验证，再选择 LoRA target modules；先冻结视觉编码器可以降低显存。这里没有执行完整训练，也没有附带一条未经验证却声称可用的训练命令。

## 本地验证状态

适配器以标准库延迟导入设计，允许在没有 Torch/Transformers 的机器运行帮助、配置读取、清单校验、分数计算和采样逻辑检查。GPU 权重加载、真实视频处理器输入、显存与十条推理效果必须到 GPU 机完成；源码接口检查和 CPU 单元检查不能代替这些步骤。该文件不声称已有实测准确率。
