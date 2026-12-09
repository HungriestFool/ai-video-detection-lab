# r4 状态读取与结果接续

当前最后已读回的云端证据是 **2026-12-09 22:19:42（北京时间）** 的 `running / film_tail_library`。后续页面读取被浏览器安全策略阻断。现有证据不能说明任务仍在下载、已经失败或已经完成。本文件是接续方法，不是新的云端执行记录。

## 先看一份状态

网盘项目目录 `AI_Video_Lab_20261209` 下，先读取 `resume-bootstrap-r4/status.json`。如果它进入 `expanded_evaluation`，再读取 `expanded-20261209-ms-03-r4/status.json`。

| 最新文件内容 | 能确认什么 | 接下来读取 |
| --- | --- | --- |
| bootstrap `stage=select_python` | 已结束可选尾部转存，开始环境检查 | `resume-bootstrap-r4/python-probe-attempts.json` |
| `stage=setup_defaker` 或 `setup_native` | 已进入该模型的环境安装 | 对应 `resume-bootstrap-r4/logs/` 阶段日志 |
| `stage=expanded_evaluation` | 已进入固定数据检查与评测总流程 | `expanded-20261209-ms-03-r4/status.json` |
| `state=failed` | 该启动流程报告失败 | `error` 字段与对应阶段日志；保留已经产出的结果 |
| `state=complete, stage=finished` | 启动器报告子流程成功 | 仍需核对原始清单、600 条预测与逐窗口复检输出 |

读取时须同时核对文件内更新时间和 run_id。旧的 `running`、没有退出记录、网页显示“运行中”，均不足以证明当前评测正在推进。`valid_rows_pending_evaluation` 只是运行进度计数，还未排除重复、超出清单的 ID 或其他一致性问题。

为了减少来回传文件，可一次提供以下四个文件；不存在的明确标为不存在，不创建空文件替代：

1. `resume-bootstrap-r4/status.json`
2. `expanded-20261209-ms-03-r4/status.json`
3. `film-tail-library.verified.json`
4. `resume-r4-launch-result.json`

## 打包已有证据

新增 `scripts/collect_run_evidence.py` 只读已存在的状态、清单、预测与逐窗口日志，按固定文件列表创建一个新 ZIP。它不连接云端、不重启任务、不下载模型，不修改原始文件。可对已挂载项目目录或用户手动下载的目录副本运行；它不是恢复被阻断浏览器访问的手段。

下面的示例用于已有目录可正常读取的环境：

```bash
python3 scripts/collect_run_evidence.py \
  --source-root /path/to/AI_Video_Lab_20261209 \
  --submission 20261209-ms-03 \
  --run-id r4 \
  --output /path/to/new-r4-evidence.zip
```

ZIP 必须输出在输入根目录之外，防止污染源状态目录。它保留原始字节和各文件 SHA256，便于复检来源校验；`COLLECTION.json` 列出缺失、拒绝复制和读取期间发生变化的文件。收集工具不递归打包网盘，不收集私有传输描述、视频、权重、环境变量或 SSH 凭据；不覆盖已存在的输出包。若状态更新恰好发生在收集过程中，快照只能用于诊断，不能直接当作最终完成证明。

该工具尚未部署或在云端运行；本地回归验证只检查收集行为，不是模型实验结果。

## 结果回来后

先校验 300 条固定清单和逐样本输出，再用 `scripts/summarize_expanded_results.py` 独立汇总。基线与全帧复检分别报告。FilmBench 全为 AI，应报告检出率和漏检数；误报率需要两个含真实视频的数据集。

不要因总流程失败就重跑已完成的基线；不要因总流程退出就假定实例停止计费。根据最新实际状态及持久化结果决定后续接续和实例释放。
