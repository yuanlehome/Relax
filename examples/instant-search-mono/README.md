# Instant Search v7 · Ascend 910C

这个示例用 Relax 在 QS 上训练 Qwen4-35B-A3B。Agent 和 v7 评分规则来自同级的 `instant-search-mono` 仓库。训练和评估都通过 Relax 的 SGLang Router 调用本地 DeepSeek V4.1 Flash W4A8。训练判分的 `reasoning_effort` 固定为 `0.25`。

训练前和每 4 个 rollout 评估一次 AIM173 和 Reference Replay 299。评估沿用 v7 的采样和评分参数，原先使用 Luna 的三个 Issue Lab 维度改用本地 DeepSeek。训练上下文上限为 45K，评估为 256K。评估判分由 8 个 worker 各并发处理 8 条样本。Summary Judge v1.2 的单次请求时限为 3,480 秒，首次请求与截断后的重试共用 3,540 秒的总时限。Issue Lab 和 Replay 的请求时限仍为 1,800 秒。AIM 原生评分的请求时限为 840 秒，低于其 900 秒进程时限。

## 启动前准备

在所有节点可见的共享目录下并列放置两个仓库、模型和数据。以下路径相对于共享目录。

```text
Relax/
instant-search-mono/
  integrations/relax-rl/configs/train/qwen4-vl5654-v4-v7-genrm160-025/
models/qwen4-vl5654-sft/
data/rl/
data/benchmarks/aim173-v1/
data/benchmarks/summary-hallucination-replay299-v2-20261207/cases.jsonl
```

- 使用包含 `qs_recipe.py`、支持 `LOCAL_GENRM_BASE_URL` 和本地判分超时配置的 Mono 版本。将原配方 `run.yaml` 的 `prompt_data` 所列文件放在 `data/rl/` 下，保留每个路径的最后三级，例如 `<数据集>/primary/train.vl.jsonl` 和 `<数据集>/additional/train.vl.jsonl`。
- 默认从 `models/qwen4-vl5654-sft/` 加载策略和参考模型。自定义路径时，在所有节点设置相同的绝对路径。`MODEL_DIR` 指向模型目录，`DATA_DIR` 指向 `rl/` 的上一级，`GENRM_DIR` 指向包含视觉权重的 DeepSeek W4A8 检查点。
- 每台机器使用 16 个逻辑 NPU。启动前确保各节点的 SGLang、sgl-kernel-npu 和 TransformerEngineNPU 已包含 [Relax NPU 补丁](../../docker/npu_patch/README.md)。沿用旧镜像时只需手动补齐差异，训练脚本不会自动应用补丁。
- 各节点需能访问搜索服务，并已配置 ClearML。启动前释放 NPU，确认各节点没有运行中的 Ray 集群。

## 启动训练

在 QS 所有节点从 Relax 根目录执行同一条命令。脚本使用平台提供的节点信息启动 Ray 和搜索网关。各节点完成搜索探测后，Rank 0 提交训练任务。

```bash
bash examples/instant-search-mono/scripts/run-qwen4-35b-a3b-v7-910c.sh
```

16 机时使用 2 机训练、2 机采样、12 机判分。机器数变化时，训练和采样各保留 2 机，其余每机运行一个 GenRM 引擎。脚本会为 Mono 设置 `LOCAL_GENRM_BASE_URL`。

默认训练 45 个 rollout 步。每步收集 128 组、每组 8 条有效轨迹，按全局批量 256 完成 4 次优化器更新。首次验证可用 `NUM_ROLLOUT` 缩短运行，并指定独立的 `RUN_ID`。

```bash
RUN_ID=v7-smoke-01 NUM_ROLLOUT=1 \
  bash examples/instant-search-mono/scripts/run-qwen4-35b-a3b-v7-910c.sh
```

## 查看结果与续训

输出写入 `${SAVE_DIR}/${RUN_ID}/`。`SAVE_DIR` 默认为共享目录下的 `outputs/instant-search-910c`，`RUN_ID` 默认为 `v7-<Trial 编号>`。同一 Trial 重跑时，为所有节点指定同一个新的 `RUN_ID`。

- 查看 `train.log` 跟踪训练进度。提交前的搜索探测失败时，检查 `search-0.log` 和对应节点的 `search-probe-<rank>.json`。
- `eval-inputs/` 保存冻结的评估集，`eval-records/` 保存逐条结果和汇总。在 ClearML 的 `eval/` 和 `eval_harness/` 下查看指标，例如 `eval_harness/aim_aio_175_text173/behavior/answer_chars/mean`。
- `reward-records/` 保存评分记录，`judge-io/` 保存判分请求与回复，`timeline/` 保存性能时间线。

脚本每 8 步保存一次检查点，最后一步也会保存。续训时，`LOAD_DIR` 指向上次运行中包含 `latest_checkpointed_iteration.txt` 的 `training/` 目录。例如，在默认输出目录下从 `v7-train-01` 继续训练到第 45 步。请将 `v7-train-01` 替换为实际的运行名。

```bash
LOAD_DIR="$PWD/../outputs/instant-search-910c/v7-train-01/training" \
  RUN_ID=v7-resume-01 NUM_ROLLOUT=45 \
  bash examples/instant-search-mono/scripts/run-qwen4-35b-a3b-v7-910c.sh
```
