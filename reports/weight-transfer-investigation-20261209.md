# DefakerOne2 权重传输调查：2026-12-09

## 范围与结论

本文记录 v5 运行 `20261209T102034Z-37` 在权重下载阶段的只读调查。云端已通过环境与 CUDA 预检，下载于 **10:23:13 UTC（北京时间 18:23:13）** 开始。日志记录实际安装 `huggingface_hub==1.33.0`、`hf-xet==1.8.2`，选用 `https://hf-mirror.com`。实际入口为 `scripts/fetch_defaker_weights.py`。

**两次网盘 UI 观察证明同一个大权重临时文件在增长，不能仅凭 `Fetching 9 files: 8/9` 判定卡死。** 这不是全文件校验结果，也不是模型成功加载或视频推理结果；后续运行结果应另行记录。

## 已取得的证据

本地原始日志：`deployment_evidence/defaker_v5_first-baseline.log`（部署证据目录中的文件，不随本报告内嵌发布）。文件大小和修改时间由操作者通过网盘 UI 读取，未在实例内执行 `stat` 或读取网络计数。

| 同一个 `.incomplete` 文件 | UI 显示大小 | 文件修改时间（UTC） | 北京时间 |
|---|---:|---|---|
| 第一次观察 | 767.35 MB | 10:30:05 | 18:30:05 |
| 第二次观察 | 831.34 MB | 10:35:53 | 18:35:53 |

两次修改时间相差 348 秒，显示大小增长约 63.99 MB，表观持久落盘速度约 0.18 MB/s。UI 的 MB 口径、挂载缓存和分块写入均可能影响数值，不能把它当成实时网络速度，也不据此承诺剩余时间。

固定 revision 为 `00111bb17f534a42fa66ccd07bb82390a0019174`。官方元数据快照 `configs/defakerone2-preview.catalog.json` 列出 9 个目标文件，合计 4,446,564,964 字节，其中 `preview/model.safetensors` 为 4,426,558,864 字节。因此 `8/9` 表示八个文件完成，绝不等于约 89% 的字节已完成。

## 按实际版本核对的实现

1. **文件进度与字节进度独立。** Hub 1.33.0 分别维护网络传输、磁盘重建和文件计数。字节进度使用 `disable=None`，会在非 TTY 环境自动隐藏；`TQDM_POSITION=-1` 是源码支持的强制显示入口。当前日志缺少字节进度与这一行为一致，但不能由此反推具体下载速度。[S1][S2]

2. **镜像 endpoint 不等于所有存储请求只走镜像。** Hub 会将指定 endpoint 传入元数据处理，并可把官方 Xet refresh route 改为该 endpoint；因此不能认定 token 接口必定仍访问官方域名。但 token 响应中的 `X-Xet-Cas-Url` 直接决定后续 CAS endpoint，未统一重写为镜像。实际 CAS/CDN 主机需要当前 Xet 日志证明。`token=False` 禁止携带用户账户令牌，不等于禁止公开下载流程获取短期 Xet 读取令牌。[S3][S4]

3. **`HF_HOME` 在本地 SSD，不代表临时权重也在 SSD。** 当前 `cloud_job.sh` 将 `HF_HOME` 设为 `/root/ai-video-runtime/cache/huggingface`，但传给下载器的 `local_dir` 在 `/mnt`。Hub 的 `.incomplete` 位于目标目录的 `.cache/huggingface/download/` 内，网盘观察与此一致。FUSE/挂载写入是可能影响因素，尚未取得其导致故障或限速的证据。[S4][S5]

4. **不能承诺跨进程恢复未完成文件。** Hub 1.33.0 为每次下载创建带随机后缀的临时文件，普通失败退出时在 `finally` 清理；新进程不自动复用该临时文件。HTTP 函数在同一进程内的重试续传，与跨进程恢复不同。已完成文件可按缓存逻辑复用。本次仅修正项目中笼统的自动续传注释和重试提示，不改变下载实现。[S4]

## 尚未确认的原因

- 原始日志出现接近 egress quota 时的预警，但没有观察到 HTTP 429/403，也没有读取账户配额。**不能据此认定用户额度耗尽、受到限流，或把预警归为已确认根因。**
- 未取得云端 `/root` 下的 Xet 日志、连接目的地址、磁盘 I/O 或挂载错误记录。不能确认慢速来自 CAS、网络重试、服务器限速或 FUSE 写入。
- `831.34 MB` 只是临时文件的 UI 大小；完整性仍须等待固定 revision 的大小及 SHA-256 校验通过。

## 下一次部署的最小准备，尚未应用

- 在新下载进程启动前设置 `HF_XET_LOG_DEST` 指向持久运行目录，配合 `RUST_LOG=info`。hf-xet 1.8.2 默认日志在 `$HF_HOME/xet/logs/`；使用本版本的 `HF_XET_LOG_DEST`，不要照搬旧资料中的 `HF_XET_LOG_FILE`。[S6]
- 设置 `TQDM_POSITION=-1`，可配合 `TQDM_MININTERVAL=10`，让批处理日志保留字节进度。[S2]
- 若后续证据指向持久挂载写入瓶颈，再评估下载到本地 SSD、校验后复制至 `/mnt`、再次校验持久副本。先检查两处可用空间。当前没有更改下载目录。
- 如需判断传输实现是否适合当前网络，应先读取实际主机、状态码和重试记录。本次没有关闭 Xet、提高并发、重启进程或更改云端配置；不把任何替代传输方式用于规避服务配额。

当前已有增长证据时，优先继续观察同一临时文件及最终校验收据，不仅为补日志而中断下载。

## 官方源码与参考

- [S1：Hub v1.33.0 `_snapshot_download.py`](https://raw.githubusercontent.com/huggingface/huggingface_hub/v1.33.0/src/huggingface_hub/_snapshot_download.py)：独立的传输、重建字节进度与文件计数。
- [S2：Hub v1.33.0 `utils/tqdm.py`](https://raw.githubusercontent.com/huggingface/huggingface_hub/v1.33.0/src/huggingface_hub/utils/tqdm.py)：`is_tqdm_disabled` 与 `_create_progress_bar`。
- [S3：Hub v1.33.0 `utils/_xet.py`](https://raw.githubusercontent.com/huggingface/huggingface_hub/v1.33.0/src/huggingface_hub/utils/_xet.py)：refresh route、CAS 响应头及 token 请求处理。
- [S4：Hub v1.33.0 `file_download.py`](https://raw.githubusercontent.com/huggingface/huggingface_hub/v1.33.0/src/huggingface_hub/file_download.py)：`xet_get`、`http_get`、`_download_to_tmp_and_move`。
- [S5：Hub v1.33.0 `_local_folder.py`](https://raw.githubusercontent.com/huggingface/huggingface_hub/v1.33.0/src/huggingface_hub/_local_folder.py)：本地目录下载的临时文件路径。
- [S6：Xet v1.8.2 README](https://raw.githubusercontent.com/huggingface/xet-core/v1.8.2/README.md)：日志环境变量及诊断入口。
