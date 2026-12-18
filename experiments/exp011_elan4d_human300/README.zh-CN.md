# EXP-011 控制分支 · Human300 双组 75k 交接

在仓库根目录操作。两组各从干净的 `pi05_base` 训练 75,000 次更新。**优先跑 `ours_ELAN4D`（原 X4），对照组用 `ELAN4D`**。默认每组一台 8×H100 80 GB 节点，一个启动进程。只有一台节点就顺序运行，不能把两个八卡进程放在同一台机器上。两组代码、目标、统计和数据索引都随本仓库提供或在首次运行时从只读资源生成，不需要另一集群的 20k 断点或对象存储。

[训练入口](train.sh) · [配方](config.py) · [训练循环](worker.py) · [标签](../../runtimes/elan4d/targets.py) · [控制模块](../../runtimes/elan4d/control.py) · [评测适配器](../../runtimes/elan4d/adapter.py) · [历史单卡验证](validation.json) · [环境](../../HANDOFF.zh-CN.md) · [EXP-010 资源准备](../exp010_robonly_suffix_70k/README.zh-CN.md) · [旧 EXP-011 V1/Base](../exp011_v1_human300/README.zh-CN.md)

## 1. 训练节点准备

沿用 EXP-010/011 的 Linux 策略环境、OpenPI Transformers 补丁、PyTorch、FlashAttention-2、PyAV、Datasets 和 Arrow。以下路径改为目标集群的绝对路径。两次提交、重排和相应评测都使用同一版本源码和相同挂载路径。避免节点独有的路径或自动变化的作业号。建议把下列环境变量写入两份作业共同引用的脚本。

```bash
set -euo pipefail
export ROBOT_EXPERIMENTS_HOME=/absolute/shared/robot-data
export ROBOT_EXPERIMENTS_RUN_ROOT=/absolute/shared/elan4d-75k
export POLICY_PY=/absolute/envs/policy/bin/python
export SIM_PY=/absolute/envs/sim/bin/python
unset EXP011_ARCHIVE_ROOT PYTHONOPTIMIZE
X=experiments/exp011_elan4d_human300
H="$ROBOT_EXPERIMENTS_HOME"
E="$ROBOT_EXPERIMENTS_RUN_ROOT"
mkdir -p "$E"
git rev-parse HEAD
```

- H 只读。默认资源为 `models/pi05_base_pytorch/model.safetensors`、`models/robocasa_norm/norm_stats.json`、`cache/openpi/big_vision/paligemma_tokenizer.model`、`data/robocasa365`、`cache/arrow`。如需改路径，设置 `EXP011_RESOURCES` 指向 EXP-010 格式的 JSON，键分别为 `base_checkpoint`、`norm_stats`、`tokenizer`、`data_root`、`arrow_cache`。FA2 独立安装时，设置 `EXP010_EXTENSIONS` 为包含 `flash_attn` 的目录。
- 数据版本和示范选择按 [EXP-010](../exp010_robonly_suffix_70k/scope.py) 冻结，atomic 为 `d5eac857…`，composite 为 `4a5e4552…`。保留三个视角的原始 MP4，300 任务各 100 条示范，共 27,815,381 帧。Arrow 清单绑定绝对路径和时间戳。迁移后如有变动，先在可写的准备环境用 `"$POLICY_PY" scripts/prepare_arrow.py --home "$H"` 重建，再设为只读。
- E 与仓库及 H 独立。使用支持文件锁、mmap 和目录原子重命名的持久 POSIX 文件系统。原版完整状态约 53 GB，每臂建议为正式状态、Raw/EMA 导出、冷恢复测试及临时文件预留 1.5 TB 以上，评测另留空间。避免把 E 放在节点临时盘或对象存储挂载。八卡每节点共 32 个解码 worker，需预留相应 CPU、共享内存和读带宽。

### 首次资源核查与命令预览

深度校验在部署或换资源时做一次，常规热路径和重排无需扫描权重、源码和数据分片。预览会建立配置和运行用 tokenizer，正式与短测分目录。

```bash
sha256sum --quiet -c experiments/exp010_robonly_suffix_70k/SHA256SUMS
sha256sum --quiet -c "$X/SHA256SUMS"
"$POLICY_PY" -B -m experiments.exp011_elan4d_human300.preflight
export PYTHONPATH="${EXP010_EXTENSIONS:-$PWD}:${PYTHONPATH:-}"
"$POLICY_PY" -B -c 'import pyarrow, av, datasets, torch; from flash_attn import flash_attn_varlen_func; from transformers.models.siglip import check; assert check.check_whether_transformers_replace_is_installed_correctly(); print(torch.__version__,torch.cuda.device_count())'
opts=()
if [[ -n "${EXP011_RESOURCES:-}" ]]; then opts+=(--resources "$EXP011_RESOURCES"); fi
"$POLICY_PY" -B experiments/exp010_robonly_suffix_70k/prepare.py verify-resources --home "$H" "${opts[@]}" --deep
for arm in ours_ELAN4D ELAN4D; do
  bash "$X/train.sh" "$arm" --dry-run
done
```

预览应含 `--nproc_per_node=8`、`stop=75000`、`micro_batch=8`、`accumulation=1`、`global_batch=64`、`workers_per_rank=4`。脚本默认使用 torchrun 单节点。调度器只启动 **1 个 shell 进程**，不要外套八个 task 或第二层 torchrun。

## 2. 短测和正式命令

在目标环境先确认 NCCL 和写盘。每组 10 步短测只在 `-smoke8` 下写入。普通短测结束后可在原节点对每组额外执行一次 `check "$RUN" --cold`，会保留连续运行结果，再从 5 步重算 6–10 步，逐项检查模型、Adam、EMA、各 rank 的 RNG、学习率与游标。冷恢复需独立的初次短测目录，不能对正式目录运行。

```bash
for arm in ours_ELAN4D ELAN4D; do
  bash "$X/train.sh" "$arm" --smoke
  RUN="$E/human300-$arm-s42-smoke8"
  "$POLICY_PY" -B -m experiments.exp011_elan4d_human300.check "$RUN"
  # 可选，建议在首次迁移时执行
  "$POLICY_PY" -B -m experiments.exp011_elan4d_human300.check "$RUN" --cold
done
```

验收看 `isolation.json`、10 步指标、`CHECKED.json` 和执行冷恢复时的 `COLD.json`。要求游标 640、损失与梯度有限、隔离探针通过、Raw 与 EMA 各 921 键。正式训练从干净初始化开始，**不加载本地筛选或短测权重**。两个作业各选下列一条，在仓库根执行。

```bash
# 作业 1
bash experiments/exp011_elan4d_human300/train.sh ours_ELAN4D
```

```bash
# 作业 2
bash experiments/exp011_elan4d_human300/train.sh ELAN4D
```

| 配置 | 共同设置 |
|---|---|
| 训练 | seed 42，75,000 次更新，4,800,000 个采样槽，按原始 IID 采样顺序保留自然重复 |
| 默认拓扑 | 8×H100，每卡微批 8，累积 1，4 个数据 worker/rank，预取 4 |
| 其他支持的拓扑 | 显式 `--gpus 4`、`--gpus 2`、`--gpus 1`，分别累积 2、4、8。单卡用 8 个数据 worker，其余用 4 个。每个作业只暴露对应设备数。两臂保持同拓扑 |
| 优化器 | FP32 主权重和 AdamW，BF16 autocast，β=(0.9,0.95)，eps=1e−8，wd=1e−10，整体梯度范数裁剪 1，FP32 EMA 衰减 0.999 |
| 分组峰值 LR | 视觉及投影 3.75e−6，语言 6.25e−6，动作专家 2.5e−5，新增模块 2.5e−5 |
| 学习率时间轴 | warmup 1,000，沿用 100,000 步余弦日程，最低值为峰值 10%。在第 75,000 步停止 |
| 数据与图像 | 两组共享动作噪声和数据槽位。三视角各自做颜色、频率与噪声增强，非腕图另有裁剪与旋转。评测输入为原始 RGB |
| 持久化 | 首步保存。每 500 步滚动保存，保留最近两个非里程碑滚动断点，每 5,000 步永久保存。10k、20k、35k、50k、70k、75k 各导出 Raw 和 EMA |

## 3. 两组的实际区别

18 个动作专家层各有一个宽 256、4 头的控制模块。读取当前加噪动作的归一化隐藏状态时截断输入梯度。逐层传递控制状态，通过零初始化的投影把残差加回当前动作注意力输出。训练时点条件解码器读取当前四点和控制特征。几何损失仅对控制分支和解码器回传，动作损失仍可更新原策略和控制分支。有效监督标量总数按全局 batch 汇总，窗口越界的目标不计损失。

| 项目 | `ours_ELAN4D` | `ELAN4D` |
|---|---|---|
| 未来节点 | 5、10、15、20、25、30、40、50 | 1 到 50，每步一次 |
| 有效标签 | 8×16，机械臂 12D 和移动底盘 4D | 50×12，仅机械臂 |
| 机械臂 | 每时刻在各自底盘坐标下表达的四点减去当前四点 | 同一坐标定义，保留米制 |
| 底盘 | 底盘中心和前方 0.5 米参考点在起始底盘系的 XY 位移 | 无独立底盘目标 |
| 归一化与损失 | [冻结尺度](stats_v2.json) 除法，不裁剪，Smooth L1 的 β=0.1 | 米制，逐点三轴绝对误差求和后对有效点和时刻取均值 |
| 辅助系数 | 前 1k 线性升至 0.08，保持至 50k，随后余弦降至 75k 的 0.04 | 恒定 0.1 |

两组四点均为双指垫与两个掌部方向点。当前四点仅作为训练解码器条件。`stats_v2.json` 的首行是当前时刻，共用文件中的后八行用于 ours 的未来尺度。ELAN4D 仅复用数据身份，目标值不除以该尺度。它是针对 Human300 可用本体状态的 [ELAN4D 适配实现](https://arxiv.org/abs/2605.30484)，不代表作者原始训练代码。两组同时改变目标、时间采样、尺度和损失，组间差值反映整套配方。

## 4. 确认启动、续跑和导出

设置调度器失败后重排**同一命令**，保留相同的 commit、解释器路径、环境、可见卡数与 E。脚本加载最新可用完整断点，调度器负责重新分配节点。不要让两个作业同时写一个运行目录。训练结束后单独启动评测。

- `$E/human300-ours_ELAN4D-s42` 和 `$E/human300-ELAN4D-s42` 各有独立配置、锁、状态和导出。看 `last_start_rank0.json` 的实际起点，确认 `metrics.jsonl` 至少两条新 UPDATE 的 step 递增，`next_sample=64×step`。日志是记录步当前批损失。比较性能用 `interval_wall_s / interval_steps`，同时看取数等待及存档。
- 检查点通过临时目录写完再原子改名。八卡的 `COMPLETE.json` 清单应含模型、Adam、8 份 EMA 和 8 份 RNG。缺件或尺寸不符时跳过，存在历史运行声明但无可用断点时停下排查。配置、拓扑不一致会拒绝恢复。保存校验不覆盖任意等长位翻转。恢复跨过导出点时重用或补齐该步 Raw 和 EMA。
- 可选 CPU 回归命令为 `CUDA_VISIBLE_DEVICES="" "$POLICY_PY" -B -m experiments.exp011_elan4d_human300.ddp_check`。PyTorch 2.7 的八进程 CPU 小模型在自动重分桶时观察到恢复后 Adam 状态差异，当前 DDP 设置保留 `find_unused_parameters=True` 以稳定分桶。即使某次前向没有未使用参数，也可能看到对应的提示。GPU 数值一致性以目标集群冷恢复回执为准。

```bash
arm=ours_ELAN4D   # 对照组改为 ELAN4D
RUN="$E/human300-$arm-s42"
tail -n 3 "$RUN/metrics.jsonl"
"$POLICY_PY" -B -m experiments.exp011_elan4d_human300.check "$RUN"
```

最终核对 `FINISHED.json`、`checkpoints/step_0075000/COMPLETE.json`、`exports/step_0075000/COMPLETE.json`、`ema/exports/step_0075000/COMPLETE.json` 和 `CHECKED.json`，确认 step=75000、cursor=4800000。两组推理删除点解码器，保留 813 个原生张量和 108 个控制张量。加载时必须使用本次导出的 `model_spec.json`，由 `elan4d.adapter:create` 装配控制层并严格加载全部 921 键。原 EXP-011 的纯原生加载器不适用。

## 5. 评测交接

优先同一步 EMA 对 EMA。默认用一张 RTX 5090 做两任务各两局的短测，再用 4 张 RTX 5090 分配 [50 任务 × 50 局](../../docs/ASTRA_FIXED_SCENES.zh-CN.md)。评测节点复用相同的源码和挂载路径。按目标节点核对 CUDA 与 EGL 的实际设备映射、`$H/receipts/sim.freeze.txt` 和完整仿真资产。临时 XML 可见 [部署说明](../../deployment/exp010_sim_tmp/)。每 5 步重规划一次，输入三路原始 RGB，动作去噪 10 次。

```bash
MODEL_SPEC="$RUN/ema/exports/step_0075000/model_spec.json"
export SMOKE_EGL_DEVICE_ID=0
bash "$X/eval.sh" smoke "$MODEL_SPEC" "$RUN/render-smoke-75k-ema"
# 确认 921 键严格加载、三相机非黑、四局共 8 次重规划和所有 worker exit 0
export EVAL_GPU_IDS=0,1,2,3 EVAL_EGL_DEVICE_IDS=0,1,2,3
bash "$X/eval.sh" full "$MODEL_SPEC" "$RUN/eval-75k-ema" --dry-run
bash "$X/eval.sh" full "$MODEL_SPEC" "$RUN/eval-75k-ema"
```

评测 Raw 时去掉路径里的 `ema/` 并改用新的评测输出目录。分别汇报两组的正式终局数、各类任务结果及相同任务和场景种子上的得失。诊断短测不计入正式成绩。

## 6. 现有验证范围

本次移植用两个已锁定的数值数据分片对照原训练包。原子任务分片 004、复合任务分片 076，共 350 条示范，取首帧、中点、剩余 51 帧与 9 帧的位置和末帧，去掉重复帧号。合计 1,739 个窗口 × 两组，标签、有效掩码和当前四点逐元素相等。八进程 CPU/Gloo 小模型测试覆盖两种目标的全局梯度、残缺断点跳过和换进程恢复后第二步模型、优化器、EMA 及 RNG 一致。可用 `"$POLICY_PY" -B -m unittest discover -s tests -p test_exp011_elan4d.py -v` 重跑六项无数据单测。

[已归档的 H100 回执摘要](validation.json) 来自移植前的单卡版本。ours 和 ELAN4D 各完成 10 步，从第 5 步换进程重算至第 10 步，分别有 7,243 和 7,215 项状态一致。两组 Raw 和 EMA 都复载了 921 键。该回执只说明原配方的实测情况。新版的 CPU 测试覆盖两组入口、样本槽和噪声种子、运动学掩码、控制注入和断点恢复。目标节点的八卡吞吐、显存、NCCL 恢复及 75k 闭环分数仍须实测。
