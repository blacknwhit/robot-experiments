# EXP-002 · 五组实验交接

从仓库根目录执行，记录 `git rev-parse HEAD`。前三组是 π0.5 Human300 的 70k 训练对照。后两组用于检验同一个 G2 方法能否接入另外两种动作架构，当前只验到真实数据短测。请分别记录两类结果。

|组别|训练监督|动作路径|交付范围|
|---|---|---|---|
|pixel|t+25、t+50 三视角，共六张 RGB，逐像素 MSE|π0.5 原生动作流，128Q|[配置、训练、恢复和评测](CONTROLS.zh-CN.md)|
|sparse|两帧组成一个有序片段，V-JEPA 2.1 每视角 196 个 token|同上|同上|
|dense|t+1 至 t+50 全部帧，V-JEPA 2.1 每视角 4,900 个 token|同上|同上|
|alpha|64Q 外观 + 64Q 有符号 RGB 差分，冻结 SigLIP|StarVLA-α 残差 MLP|[模型、数据、单卡训练短测](../exp002_cross_vla/README.zh-CN.md)|
|groot|与 alpha 共用同一份 G2 监督|GR00T N1.5 DiT|同上|

## Astra 启动三组训练

1. 用 [基础环境与 Human300 数据交接](../../HANDOFF.zh-CN.md) 准备 `query_fixed` 的环境、模型和 Arrow 缓存。首次使用按 [教师准备](CONTROLS.zh-CN.md#准备与测试) 下载固定版 V-JEPA 源码和权重。pixel 跳过视频教师。原 [G2 双开](G2.zh-CN.md) 是参考实验，无需在三个命令中再传 `--g2`。
2. 每个独立节点分配一组，单节点启动一次。推荐 8×H100，global batch 64，微批 8，累积 1。2 卡和 4 卡分别累积 4 次和 2 次。先选定组名、初始化口径和卡数，执行配置检查与两个进程依次启动的冷恢复检查。

```bash
set -euo pipefail
export H=/absolute/path/to/robot-data
export ROBOT_EXPERIMENTS_HOME="$H"
export PY="$H/envs/policy/bin/python"
export ENTRY=experiments/exp002_query_fixed/controls.py
export MODE=pixel   # 其余两组分别用 sparse、dense
export N=8
export INIT=portable
"$PY" "$ENTRY" "$MODE" dry   --home "$H" --gpus "$N" --init "$INIT"
"$PY" "$ENTRY" "$MODE" smoke --home "$H" --gpus "$N" --init "$INIT"
```

3. 第一段保存到 step 2，第二段应打印 `FULL_STATE_RESUME` 并从 2 更新到 3，读取进度应对应 192 个窗口。检查 `$H/smoke_runs/query-$MODE-$INIT-s42-smoke/checkpoints/checkpoint-3/PORTABLE_COMPLETE.json`。短测使用独立目录，重复短测请换 `--tag`。在各自节点检查无误后运行对应一行。

```bash
"$PY" "$ENTRY" pixel  train --home "$H" --gpus "$N" --init "$INIT"
"$PY" "$ENTRY" sparse train --home "$H" --gpus "$N" --init "$INIT"
"$PY" "$ENTRY" dense  train --home "$H" --gpus "$N" --init "$INIT"
```

4. 新训练从干净 π0.5 开始，seed 42，学习率峰值 2.5e-5，100k 余弦日程取 70k，前 1,000 步辅助项从 0 升到 0.15。三个实验使用互相独立的目录。重启仍调用原 `train` 命令，保持源码、卡数、初始化、资源目录及标签一致。`train_or_resume.py` 只管单次启动时选择状态，平台重排由目标调度器负责。已有目录但找不到完整兼容状态时须查清原因。不要让两个进程同时写同一目录。
5. 配置位于 `resolved/query-$MODE-$INIT-s42-70000.yaml`，运行目录为 `$H/runs/query-$MODE-$INIT-s42`。交付最终权重 `checkpoints/steps_70000_model.safetensors`、配置、训练日志和存档用时。评测按[固定场景协议](../../docs/ASTRA_FIXED_SCENES.zh-CN.md)，保留两组 Query。教师和预测头只用于训练。不要把某一训练组的预测头载入另一组。共享存储需预留完整优化器状态空间，检查点保存策略沿用本仓库便携训练器。

## 初始化与证据边界

- 比较本仓库原生 `--g2` 时用默认 `portable`，第二组 Query 在原模型初始化完成后单独创建。在[小模型集成测试](check_controls.py)里，三组相对 G2 的初始动作速度、10 步动作解码、更新后严格重载并移除预测头的最大差均为 0。[实测回执](controls_cpu.json)使用真实 RGB、冻结 V-JEPA、缩小学生网络、模拟语言 token 及补零源动作。
- 如需沿用历史八卡版本的抽样顺序，所有阶段统一指定 `--init before-time-mlp`。它提前生成第二组 Query，按原顺序消耗三头解码器的初始化随机数，加载基础权重后再注册第二组。已复核三组该模式的两组 Query 和时间 MLP 初值相同。此选项不改变旧 G2 默认配置。
- 历史八卡使用定制 DDP、打包注意力、批内视频去重和独立噪声槽位。便携入口使用仓库的 Accelerate / DeepSpeed ZeRO-2 和标准数据加载器。两者训练状态格式、归约顺序及吞吐不同，不能混用断点或声称逐步数值相同。旧三组均已暂停，历史最高更新 / 最后完整存档依次为 pixel 3550 / 3100、sparse 3150 / 2100、dense 1100 / 1。它们没有完成 70k。
- 此次发布不启动训练。新集群需实测多卡稳定吞吐、跨进程恢复与最终闭环。两个跨架构版本的实测数据和复现限制见[验收记录](../exp002_cross_vla/RESULTS.md)。
