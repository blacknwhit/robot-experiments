# EXP-011 V1 / Base · Human300 单机八卡交接

**Astra 先跑 V1，再用同一配方跑 Base。** 每个作业一台 Linux 节点、8 张 H100 80 GB、一个启动进程。两条任务分别从干净的 `pi05_base` 初始化，彼此没有权重依赖。若同时跑，各用一台 8 卡节点。在本仓库根执行下面的命令。

本次发布的是全量版。Proxy40 的 8k 试验为 Base 105/300、V1 124/300，仅用于选型。Human300 的正式成绩待目标集群产出。旧集群 EXP-001 的 391/2500 不作为同种子配对结果。

[双卡回执](validation_dual.json) · [原单卡回执](validation.json) · [训练入口](train.sh) · [配置](config.py) · [模型](../../runtimes/vlm_traj_v1/training.py) · [标签](../../runtimes/vlm_traj_v1/kinematics.py) · [通用环境](../../HANDOFF.zh-CN.md) · [固定初态协议](../../docs/ASTRA_FIXED_SCENES.zh-CN.md)

**2026-12-12 双卡验收。** 精简版 `9ebbc21` 在同一台双 H100 80 GB 节点上依次完成 V1 和 Base 短测。每卡微批 8、累积 4，每步 64 个窗口。两臂首步动作损失均为 0.40211883。两次换进程冷恢复均从第 5 步的游标 320 接到第 10 步的 640。两个 rank 的 RNG、模型、Adam 和日程逐项相等，第 6–10 步损失、梯度范数及 LR 与连续运行相同。两份导出均通过 813 键签名与模型描述检查。

| 模型 | 第 2–10 步中位秒/步 | 窗口/秒 | rank 0 峰值分配 GiB | 一致状态项 |
|---|---:|---:|---:|---:|
| V1 | 2.086 | 30.68 | 70.18 | 6,189 |
| Base | 1.924 | 33.26 | 68.27 | 6,141 |

计时含取数与更新，不含存档。双卡短测未运行仿真，也不能用于推断八卡吞吐或相对旧代码的整步加速比。原单卡回执对应 `66ccca6`。若已使用旧提交创建正式运行目录，请固定旧提交恢复，避免跨版本混用断点。

## 1. 核对数据和环境

与 [EXP-010](../exp010_robonly_suffix_70k/README.zh-CN.md) 使用同一个 H、数据版本、Arrow 缓存、原始三路 MP4、OpenPI 补丁与 FlashAttention-2 环境。仓库、只读资源 H 和可写实验根 E 使用彼此独立的绝对路径。E 使用支持跨进程文件锁、mmap 和目录原子 rename 的持久 POSIX 存储，建议为两臂各预留约 1 TB，另留评测与临时空间。不要将 E 直接设为对象存储挂载或节点临时盘。

~~~bash
set -euo pipefail
export ROBOT_EXPERIMENTS_HOME=/absolute/shared/robot-data
export ROBOT_EXPERIMENTS_RUN_ROOT=/absolute/shared/exp011-human300
export POLICY_PY=/absolute/envs/policy/bin/python
export SIM_PY=/absolute/envs/sim/bin/python
# 如需独立的 FA2 源码运行目录，设置 EXP010_EXTENSIONS 为包含 flash_attn 的绝对目录。
# 如需自定义资源位置，设置 EXP011_RESOURCES 为与 EXP-010 格式相同的 JSON 绝对路径。
unset EXP011_ARCHIVE_ROOT PYTHONOPTIMIZE
X=experiments/exp011_v1_human300
H="$ROBOT_EXPERIMENTS_HOME"
E="$ROBOT_EXPERIMENTS_RUN_ROOT"
mkdir -p "$E"
git rev-parse HEAD
sha256sum --quiet -c "$X/SHA256SUMS"
sha256sum --quiet -c experiments/exp010_robonly_suffix_70k/SHA256SUMS
"$POLICY_PY" -B -m experiments.exp011_v1_human300.preflight
export PYTHONPATH="${EXP010_EXTENSIONS:-$PWD}:${PYTHONPATH:-}"
"$POLICY_PY" -B -c 'import pyarrow, av, datasets, torch; from flash_attn import flash_attn_varlen_func; from transformers.models.siglip import check; assert check.check_whether_transformers_replace_is_installed_correctly(); print(torch.__version__,torch.cuda.device_count())'
opts=()
if [[ -n "${EXP011_RESOURCES:-}" ]]; then opts+=(--resources "$EXP011_RESOURCES"); fi
"$POLICY_PY" -B experiments/exp010_robonly_suffix_70k/prepare.py verify-resources --home "$H" "${opts[@]}" --deep
# 两条预览只写各自的配置和 tokenizer 副本，不运行 torchrun
bash "$X/train.sh" v1 --dry-run
bash "$X/train.sh" base --dry-run
~~~

预览必须得到 `--nproc_per_node=8`、micro=8、accumulation=1、global_batch=64、workers_per_rank=4、stop=70000。预览后请固定本次 Git commit、资源位置、解释器和运行根。首次部署、切换 Git 版本或更换资源时，单独执行上面的校验。源码、统计、底座权重和 Arrow 分片的完整核查不进入训练命令，也不放到调度器的重排脚本里。训练时保留采样器原有的随机种子生成方式、首次建数据索引的示范匹配、rank 0 的轻量配置指纹和恢复检查。不要把旧版本的 config.json 或断点放入新版本的实验根；已有作业按原提交续训。

- 只读资源默认包括 H 下的 `models/pi05_base_pytorch/model.safetensors`、`models/robocasa_norm/norm_stats.json`、`cache/openpi/big_vision/paligemma_tokenizer.model`、`data/robocasa365` 和 `cache/arrow`。覆盖项依次为 `base_checkpoint`、`norm_stats`、`tokenizer`、`data_root`、`arrow_cache`。训练节点与评测节点需要相同挂载路径。
- 两个 LeRobot 聚合版本按 [EXP-010 的 scope](../exp010_robonly_suffix_70k/scope.py) 固定为 atomic `d5eac857…`、composite `4a5e4552…`。每任务 100 条、数据种子 0、共 30,000 条和 27,815,381 帧。沿用 IID 采样、任务权重指数 0.4、原始窗口顺序和动作重排。Arrow 清单绑定绝对路径和源文件时间。换挂载时请先在可写准备环境用 `scripts/prepare_arrow.py --home "$H"` 生成缓存，再只读共享，不能直接照搬旧路径的 manifest。
- [全量 16D 统计](stats_v1_300.json) 已随仓库提供。EXP-010 的 12D 文件只用于核对示范选择。若需要独立复算，使用相同数据和 NumPy 环境，传入真实数据路径及至少 16 GB 可用的本机临时目录。输出必须用新文件名。

~~~bash
"$POLICY_PY" -B -m experiments.exp011_v1_human300.stats \
  --data-root "$H/data/robocasa365" --scratch "${TMPDIR:-/tmp}" --out "$E/recomputed-v1.json"
cmp "$X/stats_v1_300.json" "$E/recomputed-v1.json"
~~~

## 2. 目标节点短测与正式训练

在目标节点先用同一套环境和文件系统跑短测。每个短测独占自己的 smoke 目录。每次提交只执行一个 launcher，调度器设为单进程分配整机，禁止再套八个进程的 torchrun 或 srun。建议为 32 个解码 worker 和 8 个训练进程预留足够 CPU、主存与共享内存，单节点优先把只读 MP4 和 Arrow 放在高速存储。

~~~bash
for arm in v1 base; do
  bash "$X/train.sh" "$arm" --smoke --gpus 8
  "$POLICY_PY" -B -m experiments.exp011_v1_human300.check "$E/human300-$arm-s42-smoke8"
done
~~~

通过条件为每臂 10 个真实优化步、cursor=640、有限梯度与损失、两次完整保存、末步 813 键导出、八份 rank RNG、`CHECKED.json` 的 accepted 为 true。两臂首步动作损失应核对。八卡冒烟验证本机 NCCL 和 I/O，吞吐以正式更新为准。无需先跑完整 Proxy40 或复刻旧 SCO 包。

单独的两个正式训练作业在上述相同环境变量下分别执行。只拿到一台节点时先 V1。使用目标集群自带的失败重排机制，重排时重用同一命令与持久目录，避免多写者。

~~~bash
# 作业一
bash experiments/exp011_v1_human300/train.sh v1

# 作业二
bash experiments/exp011_v1_human300/train.sh base
~~~

| 项目 | V1-300 与 Base-300 |
|---|---|
| DDP | 1 节点 × 8 H100，每卡微批 8，累积 1，全局 64 |
| 取数 | 每 rank 4 个 worker，各预取 4 批，整机 32 worker |
| 训练 | seed 42，70,000 次更新，4,480,000 槽，预热 1,000 步，cosine 总日程 100,000 步 |
| 优化 | FP32 主参数，BF16 autocast，单组 fused AdamW，β=(0.9, 0.95)，eps=1e−8，wd=1e−10，clip=1 |
| 学习率 | 峰值 2.5e−5，最低 2.5e−6，70k 停止时尚未退火到底，无 policy EMA |
| 快速路径 | 三视角合批、压紧有效前缀、FA2 varlen、激活重算、梯度桶视图、异步全局有效数归约 |
| 存档 | 首步完整保存，每 2,000 步滚动保留最近两份，每 5,000 步另存永久完整状态和原生导出 |

## 3. 训练状态、恢复和终验

每臂目录为 `$E/human300-v1-s42` 或 `$E/human300-base-s42`。先看 `last_start_rank0.json`、`metrics.jsonl` 和最新 `checkpoints/step_*/COMPLETE.json`。每条指标是记录步当批损失；`sec_per_step` 计该步取数与更新，不含随后的存档。不要将首步权重加载或写盘时间外推为稳定步时。V1 的 trajectory_loss 是加权前的有效标量均值，Base 为 null。

- 同一条命令会选最新封口、文件齐备且大小匹配的断点，严格加载模型、单组 Adam、LR、各 rank RNG 和槽位游标。未封口的更高步会跳过。配置、world、代码或数据统计不匹配时停止。已有运行记录但没有可用断点时也会停止，不自动从头覆盖。保存协议不检测任意同长度位翻转，存储侧应另保留可靠校验。
- 首个 step 1 应出现 next_sample=64，8 卡保存含 model.pt、adam.pt 与 8 份 RNG。恢复后的进度以加载步数和下一条真实更新为准。若出现 ENOMEM 或存档失败，先检查持久文件系统、主机内存和剩余空间，禁止仅据平台状态认定成功。
- 最终需要 `FINISHED.json`、`checkpoints/step_0070000/COMPLETE.json`、`exports/step_0070000/COMPLETE.json` 一致。完整状态保留训练期轨迹头，公开导出只含原生模型。

~~~bash
arm=v1   # Base 作业改为 base
RUN="$E/human300-$arm-s42"
"$POLICY_PY" -B -m experiments.exp011_v1_human300.check "$RUN"
# 可选，在一张空闲 GPU 上用真实观测做一次严格原生解码
"$POLICY_PY" -B -m experiments.exp011_v1_human300.probe "$RUN"
~~~

## 4. 冻结 50 任务评测

使用独立评测节点，默认 4 张 RTX 5090。先确认 `$H/receipts/sim.freeze.txt`、官方资产完整性、模拟器写临时 XML 的路径，以及 CUDA 与 EGL 的实际 UUID 对应关系。需要时使用仓库的 [临时 XML 兼容入口](../../deployment/exp010_sim_tmp/) 和对应仿真解释器包装。勿通过空的 CUDA_VISIBLE_DEVICES 启动 EGL。按实际设备填写下面的索引。

~~~bash
MODEL_SPEC="$RUN/exports/step_0070000/model_spec.json"
export SMOKE_EGL_DEVICE_ID=0
bash "$X/eval.sh" smoke "$MODEL_SPEC" "$RUN/render-smoke-70k"
# 核验两个任务 × 两个初态、三路图像非黑、8 次真实重规划和所有 worker 正常退出
export EVAL_GPU_IDS=0,1,2,3 EVAL_EGL_DEVICE_IDS=0,1,2,3
bash "$X/eval.sh" full "$MODEL_SPEC" "$RUN/eval-70k" --dry-run
bash "$X/eval.sh" full "$MODEL_SPEC" "$RUN/eval-70k"
~~~

使用仓库固定种子，每任务 50 个计分初态。两臂各 2,500 局。要求逐条配对任务、局号和种子，另报原子已见、复合已见、复合未见。不要把两次重规划的诊断局计入得分。每臂保存 Git SHA、配置、指标、断点和导出清单、逐局终局及失败日志。

## 5. 方法与复核

- 训练输入为 RGB、本体与语言，目标从已有本体状态按 FK 计算，不需要目标物标注、深度或外部视觉教师。节点为 0、1、2、3、4、5、10、25、50。手臂 12D 的 k=0 以两指垫中点为原点，未来用各帧瞬时底盘系四点相对起点的位移。底盘 4D 描述中心和前方 0.5 m 参考点在起始底盘系的 XY 位移。屏蔽 k=0 的底盘项及所有 EOF，逐节点逐通道除以尺度，零点不变，不裁剪。底盘尺度只用活跃样本拟合。
- V1 的九个 VLM 查询读取前缀与查询，原生动作只读前缀与动作。动作 RoPE 不移动。Smooth L1 的 β=0.1，全局按有效标量归一，权重从第 1 步 0.0001 升至第 1,000 步 0.1。Base 不建查询与辅助头。原生导出 813 键保留框架的共享嵌入别名，预训练输入文件为 812 个独立张量。
- 图片沿用 EXP-010 和 EXP-011 原生槽位增强，左外部镜头执行 95% 裁剪与小角度旋转，三视角均做颜色增强。不要套用 EXP-012 的教师或增强。轨迹预测质量须用完整训练断点诊断。
- 仓库版本已在单 H100 做两臂各 10 步、换进程恢复第 5 步再跑 6–10 步。八进程 Gloo 数值测试用小模型覆盖非均匀有效掩码、梯度、未封口回退与 RNG 恢复。未在本轮运行八张实体卡或 2,500 局。目标集群需用上面的八卡短测和渲染冒烟验收。

可选的冷恢复试验支持 1 或 2 张 H100。单卡为 8×8，双卡为每卡 8、累积 4，全局均为 64。只有同一拓扑下的恢复比较才要求随机数和更新逐位一致。每个新建的短测目录只执行一次 `--cold`，从第 5 步换进程恢复并核对全部 rank 的 RNG、模型、优化器、LR 与数据游标。连续运行产物另存到 continuous。每臂预留约 150 GB。训练不做模型逐叶哈希，只有专用的冷恢复验证才读取两份完整状态。

~~~bash
CUDA_VISIBLE_DEVICES="" "$POLICY_PY" -B -m experiments.exp011_v1_human300.ddp_check
N=2  # 只暴露 N 张 H100，单卡时改成 1
for arm in v1 base; do
  bash "$X/train.sh" "$arm" --smoke --gpus "$N"
  "$POLICY_PY" -B -m experiments.exp011_v1_human300.check "$E/human300-$arm-s42-smoke$N" --cold
done
~~~
