# 网络诊断：2026-12-09

## 结论

**诊断实例存在可用公网下载路线，当前问题具有来源和文件类型差异。** PyPI 包的 2 MB 样本均成功，HF 数据镜像样本成功；HF 模型镜像可以取得 64 KiB，但未在 12 秒内完成 2 MB，模型组没有合格下载源。不能据此说“机器没有外网”或“必须使用 VPN”，也不能把短样本成功等同于完整权重已下载。

诊断任务已完成，实例已由平台确认释放：A4000 1 区、driver 560，运行 3 分钟，现金计费 ¥0.00。**没有运行模型推理。**

## 时间、方法和退出状态

- 实测窗口：2026-12-09 **10:06:08–10:07:02 UTC**，即北京时间 **18:06:08–18:07:02**。
- 网络小探针每请求最多 65,536 字节；分组下载样本为 **2,000,000 字节**，单来源限时 **12 秒**。下表 MB/s 使用十进制 MB，速度包含响应等待时间。
- 分组包含 PyPI、HF 数据、HF 模型三类，共七个来源；所有请求保留正常 TLS 校验。
- `launcher-result.json`：入口退出 **0**，表示诊断执行完毕；`probe-exits.json`：基础网络诊断 **0**，分组下载探针 **1**，表示至少一组没有合格源。
- `download-probe.json` 状态为 `some_groups_have_no_eligible_source`，缺失的组为 **HF 模型**。这不是模型部署成功记录。

来源：本次 `network.json`、`download-probe.json`、`probe-exits.json`、`launcher-result.json`；指纹见末节。原始代理配置、内部 DNS/IP、账号信息与签名 URL 不进入本报告。

## 分组下载实测

| 组 / 入口 | 成功读取字节 | 用时（秒） | 端到端 MB/s | 结果 |
| --- | ---: | ---: | ---: | --- |
| PyPI 官方 | 2,000,000 | 2.813 | 0.711 | 成功，HTTP 206 |
| PyPI TUNA | 2,000,000 | 3.567 | 0.561 | 成功，HTTP 206 |
| PyPI USTC | 2,000,000 | 1.770 | **1.130** | 本轮最快；最终重定向至 TUNA |
| HF 数据官方 | 0 | 6.013 | — | 请求错误，未取得样本 |
| HF 数据第三方镜像 | 2,000,000 | 6.316 | **0.317** | 成功，HTTP 206 |
| HF 模型官方 | 0 | 6.013 | — | 请求错误，未取得样本 |
| HF 模型第三方镜像 | **674,669** | **12.001** | — | 达到限时，2 MB 样本未完成 |

数据取自 `download-probe.json`。成功项均返回与请求对应的 Range。USTC 是本次选择的包入口，但实际内容响应来自 TUNA，不能将两者解释为完全独立线路。HF 数据的入口选择不能直接推广到 HF 模型。

另一个 64 KiB 小探针中，HF 模型镜像于 **3.522 秒**成功返回 65,536 字节；官方 HF 模型、测试的 GitHub 仓库页及 Google Drive 模型页均在约 12 秒限时内失败/超时。Google Drive 这里测试的是模型页面，不是完整检测权重下载，不能从该结果断言所有 Drive 文件传输均失败。（来源：`network.json`。）

## 对象与内容校验范围

| 测试对象 | 固定内容 | 完整文件大小 |
| --- | --- | ---: |
| PyPI | `uv` 0.9.4 Linux x86_64 wheel | 21,308,444 字节 |
| HF 数据 | `JoeLeelyf/ViF-CoT-4K` 的 `source_videos.zip`，revision `c9e9b30e47e216f72c50664c43750674a79c0ded` | 1,294,907,616 字节 |
| HF 模型 | `qcf568/DefakerOne2` 的 `preview/model.safetensors`，revision `00111bb17f534a42fa66ccd07bb82390a0019174` | 4,426,558,864 字节 |

元信息来源：[uv 官方发布元数据](https://pypi.org/pypi/uv/0.9.4/json)、[ViF 官方固定版本](https://huggingface.co/datasets/JoeLeelyf/ViF-CoT-4K/tree/c9e9b30e47e216f72c50664c43750674a79c0ded)、[Defaker 官方固定版本](https://huggingface.co/qcf568/DefakerOne2/tree/00111bb17f534a42fa66ccd07bb82390a0019174)。

此次所有来源的 `full_file_sha256_verified` 均为 **false**：没有通过这次探针下载完整文件。PyPI 前缀与已核对官方完整 wheel 的前缀指纹匹配；HF 成功数据样本通过结构/Range 检查，完整 SHA-256 仍须在完整下载后核对。模型组本次未选出源，不能把不完整响应提升为成功。

## 实际解释器环境

`environment.json` 确认了三个不同环境：

| 解释器 | Python | Torch / Torchvision |
| --- | --- | --- |
| 系统 `python3` | 3.10.12 | 未装 |
| Conda 根解释器 | 3.11.4 | 未装 |
| `/root/miniconda3/envs/myconda/bin/python` | **3.11.13** | **2.6.0+cu124 / 0.21.0+cu124** |

应使用最后一项作为复用镜像 Torch 的候选，不能仅因根 Conda 也是 Python 3.11 就选错环境。新实例仍需重新核验路径；本次版本读取和网络诊断没有替代 CUDA 运算或模型前向测试。

## 本地下载对照与下一步

另一次本地对照下载已完成并验证 GenBuster-mini **10 条（5 真 + 5 假）**。清单中的 10 个文件均存在、有 SHA-256 且 `available=true`。360 秒外层预算在开始 ViF 阶段到期，退出码 124；不能将其解释为已完成全部 30 条或 ViF 永久不可下载。

本地清单：`/workspace/scratch/614633324d6f/local-smoke-data/manifests/genbuster-mini/smoke10.jsonl`，SHA-256 `e32b197be3eb9c4afb69be5a01bd52e87cec6ab4c1df9ab285ee7bd75acd5baa`。这 10 条**尚未上传云端**。

下一步优先上传这 10 条，为 Defaker 的单条预检与首轮提供输入，同时落实完整权重传输和校验；不等 FilmBench/Native-Scale 全部就绪。测速结论只描述本次实例和时间窗口：镜像模型通道有响应但短时吞吐不足，完整 4.43 GB 下载的稳定性还没有证据，不能从部分字节外推完成时间。

## 原始证据指纹

原始 7 文件保留在 `deployment_evidence/network-diagnosis-20261209-01`（项目上一级）；只提交本脱敏报告，不提交原始日志。以下 hash 仅用于核对本次证据文件，没有泄露其配置内容。

| 文件 | SHA-256 |
| --- | --- |
| `diagnosis.log` | `6ff0a0c8558c951fa4f2e01f7a0d964b2a82f49b4e8bbb761252b110ab08ca15` |
| `download-probe.json` | `ad4d3f22ef2dd497e09ca707d22709a91ddb4a89bcc883ad74fb9a552f148ca1` |
| `environment.json` | `41d1baddb0bcec6f9dc2b5858a13387927166c536cec4fa22638e2315315ff94` |
| `gpu.txt` | `ac5bf4ee8fd716de1498ae2340d02350aa31639dbe9a02041520f06bfe624367` |
| `launcher-result.json` | `d36f390eddca50b549a5077a2bce28e7286c60dc16093bb5a719f946cbee9dcc` |
| `network.json` | `7bb9bc144b5e50cf6395312f6e286e628f3162246585dcfc47fb602f312cd4ca` |
| `probe-exits.json` | `9d2b7a38e4e6d9412402c9827ea8703bb9d785736484c1251c816b0dccf6212e` |
