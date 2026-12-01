# EXP-010 · RobotOnly Sync 12D

[实验总览](../../EXPERIMENTS.md) · [机器可读验收记录](validation_20261201.json)

## 问题与对照

EXP-010 将六任务筛选出的机器人四点轨迹监督迁移到 EXP-001 的 300 个训练任务。策略接收左、腕、右 RGB、当前本体状态和指令。推理时动作与轨迹同步做十步 Euler 积分，每五个环境步重规划。六任务的 122/180 属于原先的 8k 模型。全量训练的成功率由目标集群上 70k 权重的固定 2,500 局评测给出。

## 资源引用

- 选择 `100_demos`、seed 0，atomic 的聚合版本为 `d5eac857ee9b07ff089e89c594c64493b8df6e41`，composite 为 `4a5e4552f8823b8c92944e08bba1ff268c51bef9`。两份 meta、选中演示行的 SHA、各节点的有效帧数和分位数随统计资产发布。NVIDIA 原始演示仓库的 `522e4ffa…` 用于核对模态和机器人模型来源。
- `H/models/pi05_base_pytorch/model.safetensors` 是干净底座，SHA-256 为 `9fd36e337832960bbfc122bd686dfc64b89551522d891c0d21ae586385de297e`。`H/models/robocasa_norm/norm_stats.json` 的 SHA-256 为 `4aed1af411bd0e0f49d2b0e6d6832b11b8682917231a07173fbc30fd493bbdee`。
- `H/cache/openpi/big_vision/paligemma_tokenizer.model` 的 SHA-256 为 `8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6`。已从 OpenPI 指定的公共源核对 4,264,023 字节。显式资源预检核验 SHA，训练启动和恢复核对文件大小。`H/data/robocasa365` 应包含上述两个同名聚合目录及三视角原 MP4。`H/cache/arrow` 应包含为这些数据路径建立的可读 manifest 和数值 Arrow 分片。训练以只读方式打开它们。OpenPI 的缓存初始化会尝试修改目录权限，EXP-010 将已校验的 tokenizer 复制到训练目录和各独立导出的小型运行缓存，使共享 H 保持只读。仿真环境须有对应的 `H/receipts/sim.freeze.txt`。
- 公共评测器读取本仓库 `assets/eval_scene_seeds_v1.json`，SHA-256 为 `b1c5243b89f4d6283f01cb950bb93911269e8b9068f334062a869d604dca1c9b`。50 个任务各有 50 个计分初态和一个额外 reset 哨兵。若 H 留存同名种子文件，先与仓库版本逐字比较。
- `experiments/exp010_robonly_suffix_70k/assets/stats_R_300.json` 的 SHA-256 为 `c18687c7bb102f691bda9f005c4cece5157579ac3f953c3c6c7076dcb5b02fc8`。300 任务每任务 100 条，共 27,815,381 帧。每个窗口从原始 16 维状态计算四个点，各时刻在窗口起点的基座轴与双指垫中点系下表示。k=0 使用绝对坐标，后续节点使用相对 k=0 的位移。

## 实现与配置

新增代码在 `runtimes/robonly_suffix/` 和本目录。训练复用 EXP-001 的图像与动作变换、EXP-006 的 rank 槽位划分和 EXP-008 的按需 MP4 解码器。四个 DataLoader worker 各预取四批、最多持有 16 个视频解码器和 64 MiB RGB 帧缓存。三路图像共用原生 ResizeImages。训练沿用 EXP-001 按模型槽位名选择增强的约定。物理左、腕、右分别映射到 `base_0_rgb`、`left_wrist_0_rgb`、`right_wrist_0_rgb`。只有物理左相机执行 95% 裁剪与 ±5° 旋转，三视角均有颜色扰动。评测调用 train=False。裁剪、角度和颜色参数由每个微批的私有 CPU 随机数生成器确定，图像运算仍在 GPU 上执行。动作噪声、Beta(1.5,1) 时间、轨迹噪声和分支采样通过绑定种子、优化步、rank 和微批的私有 CUDA 生成器向量化产生。与上一版相比，同种子的随机序列发生变化，分布和各分支可见性保持一致。

训练时 9 个轨迹 token 与 50 个动作 token 共用 Action Expert，动作保留原 RoPE 位置。全部 37 个自适应 Norm 按 token 选择时钟。20% 样本的动作无法读取轨迹，40% 同步，40% 轨迹领先。越过示范尾部的轨迹槽位输入纯噪声，其标量从损失分母剔除。完整 64 个样本、所有 rank 共计有效标量后计算轨迹均方误差，系数 0.5。四点无目标物或接触标签依赖。

训练时合批三视角 SigLIP，按原 RoPE 位置压紧有效前缀。FlashAttention-2 使用原生 8:1 GQA。前缀仅读前缀。未 drop 的 59 个后缀以及 drop 样本的 9 个轨迹查询可读所有有效前缀与后缀；drop 样本的 50 个动作查询只读有效前缀和动作。推理保留原生 eager 前缀 KV 缓存及十步 Sync 求解器。

rank 0 在可写实验根建立紧凑的只读示范与视频位置索引。DataLoader worker 对该索引和 Arrow 分片做内存映射，使用基线 OpenPI 变换完成缩放、归一化、分词、填充与堆叠，主进程异步传输固定内存张量。训练时 810 个参与反传的参数直接持有 FP32 主权重，由单个双参数组 fused AdamW 更新。7 个在旧版真实反传中无梯度的参数保留原生类型并冻结。导出恢复全部 818 个 state_dict 键的原生数据类型。

日志在前 3 步、每 50 步和结束步写入。每行含其覆盖的步数、时间与窗口数。多卡每个更新仍需一次异步有效标量归约来计算精确的全局轨迹损失分母，并保留 DDP 梯度通信及梯度非有限检查。其他损失、等待时间和显存的跨 rank 统计合并到日志边界。

配方位于 `configs/robonly_suffix_70k.json`。8 张 H100 每卡微批 8，accumulation 1，global batch 64，共 4,480,000 个样本槽位。BF16 前反向与 FP32 主权重 AdamW，裁剪范数 1.0。原参数与三个轨迹模块峰值 LR 分别为 2.5e-5 和 1.5e-4。1000 步 warmup，cosine 日程按 100,000 步计算，训练停在 70,000 步。最低 LR 分别为 2.5e-6 和 1.5e-5，在 70k 停止点尚未降到底。

## 执行

下列命令在目标集群的 Linux shell、解包后的仓库根目录运行。先设置只读共享根、可写实验根和两个实际解释器。策略环境需要基线使用的 OpenPI Transformers 补丁、PyAV、Hugging Face Datasets 和与本机 PyTorch/CUDA/系统 ABI 匹配的 FlashAttention-2。仿真解释器也可使用环境管理员提供的可执行包装脚本。基础环境的准备步骤见[便携仓库交接手册](../../HANDOFF.zh-CN.md)。

~~~bash
set -euo pipefail
: "${ROBOT_EXPERIMENTS_HOME:?设置只读共享资源根}"
: "${ROBOT_EXPERIMENTS_RUN_ROOT:?设置本实验产物根}"
: "${POLICY_PY:?设置已验证的 PyTorch/OpenPI Python}"
: "${SIM_PY:?设置 RoboCasa365 仿真解释器或包装脚本}"
H="$ROBOT_EXPERIMENTS_HOME"
E="$ROBOT_EXPERIMENTS_RUN_ROOT"
X=experiments/exp010_robonly_suffix_70k
sha256sum --quiet -c "$X/SHA256SUMS"
"$POLICY_PY" -c 'import av, datasets, pyarrow, torch; from flash_attn import flash_attn_varlen_func; from transformers.models.siglip import check; assert check.check_whether_transformers_replace_is_installed_correctly(); print(torch.__version__)'
"$POLICY_PY" "$X/prepare.py" verify-stats
"$POLICY_PY" "$X/prepare.py" verify-resources --home "$H" --deep
if test -f "$H/assets/eval_scene_seeds_v1.json"; then
  cmp assets/eval_scene_seeds_v1.json "$H/assets/eval_scene_seeds_v1.json"
fi
test -s "$H/receipts/sim.freeze.txt"
~~~

默认布局以外，可给 `verify-resources` 和 `configure` 传入同一 `--resources resources.json`。支持 `base_checkpoint`、`norm_stats`、`tokenizer`、`data_root`、`arrow_cache` 五个键，路径可相对 H。Arrow manifest 包含数据文件路径、大小及时间戳。搬迁后，若原 manifest 对应的路径变化，应由资源准备方在目标路径重建 Arrow 索引，再将其作为只读资源提供给训练。统计量可用下列命令独立复算，结果写入全新路径。计算需要约 4.1 GB 临时空间。

~~~bash
mkdir -p "$E/recheck"
"$POLICY_PY" "$X/prepare.py" build-stats --home "$H" --run-root "$E/recheck" --out "$E/recheck/stats_R_300.json"
cmp "$X/assets/stats_R_300.json" "$E/recheck/stats_R_300.json"
~~~

### 单节点 8 × H100 正式训练

在调度器中申请**一台配有 8 张 H100 80 GB 的 Linux 节点**，从节点运行一次启动命令。启动器内部调用单机 `torchrun --nproc_per_node=8`，每卡一个 DDP rank。调度器给作业分配的八张卡均应对该进程可见。

| 参数 | 八卡正式训练 | 单卡工程短测 |
|---|---:|---:|
| DDP rank 数 | 8 | 1 |
| 每卡微批 | 8 | 8 |
| 梯度累积 | **1** | 8 |
| 全局 batch | 64 | 64 |
| DataLoader worker / rank | **4** | 4 |
| 全节点 DataLoader worker | **32** | 4 |
| 每个 worker 预取批数 | 4 | 4 |

正式配方每个优化器步由八个 rank 各贡献 8 个窗口。每个训练 rank 的 `OMP_NUM_THREADS=4`，每个数据 worker 的 Torch 线程数为 1。主机需要容纳 8 个训练进程、32 个解码进程及最多 128 个预取微批。训练使用 `full` 激活检查点。评测命令中的 `--n-envs` 另行控制仿真并行度。

在全新的实验目录首次生成配置，随后用 `--dry-run` 查看实际 torchrun 命令和以上参数。中断后使用原实验目录和同一份配置，直接再次执行最后一行。建配时可用 `--gradient-checkpointing off`、`vision` 或 `full` 指定关闭、只对视觉塔或对视觉塔与双流主干重算激活。显存与吞吐实测口径在验收 JSON 中记录。

~~~bash
ID=exp010-r300-s42
"$POLICY_PY" "$X/prepare.py" configure --home "$H" --run-root "$E" --run-id "$ID" --mode formal --gpus 8
"$POLICY_PY" "$X/run.py" --config "$E/$ID/config.json" --dry-run
"$POLICY_PY" "$X/run.py" --config "$E/$ID/config.json"
~~~

两层写锁防并发训练。step 1 保存完整状态，随后每 2,000 步滚动保存，保留最近两个滚动点；每 5,000 步及 70,000 步永久保留完整断点和全键独立推理导出。断点记录模型、FP32 主权重、一二阶矩、各 rank RNG、学习率状态、已提交数据游标以及代码、配置和统计 SHA。启动及恢复核对冻结配置字段、文件清单和字节数。完整性哈希放在显式的 verify-resources 与发布核验中。保存和导出使用临时目录写完再原子封口，续训直接载入 FP32 模型和优化器。尺寸检查能识别缺失和截断，同字节数的静默内容损坏须另做离线内容校验。未封口或受损的最新断点产生告警并回退；不兼容或找不到任何完整点的既有目录会终止。恢复间隔的实际墙钟时间为 2,000 × 实测秒/步。70k 结束时检查 `FINISHED.json` 的 `step=70000`、`next_sample=4480000`。

**正式评测（目标集群）**。每张卡一个常驻模型服务，16 个仿真环境。评测器在输出目录写 `MODEL_MANIFEST.json`、逐任务终局及汇总。更换里程碑时同步更换评测目录。导出的权重自含基座和轨迹头，`model_spec.json` 和推理配置引用 configure 所在目标集群的解释器、源码和只读资产。

~~~bash
STEP=0070000
"$POLICY_PY" scripts/evaluate_parallel.py \
  --home "$H" --sim-python "$SIM_PY" --model-spec "$E/$ID/exports/step_$STEP/model_spec.json" \
  --all-tasks --gpu-ids 0,1,2,3,4,5,6,7 --egl-device-ids "${EVAL_EGL_DEVICE_IDS:-0,1,2,3,4,5,6,7}" --n-envs 16 --tasks-per-gpu 2 \
  --rgb-schedule final --initial-rgb deferred --timeout 172800 \
  --output "$E/$ID/eval-$STEP"
~~~

**有界单卡验收**使用独立的空临时根。它对比 B8 的三档激活检查点设置、连续 12 步更新、两次独立进程恢复、四个固定初态各两次真实重规划。训练控制组在步骤 2 记录模型与优化器全部逻辑叶的 SHA，分别与正常恢复及半截目录回退后的结果比对。此入口只接受单卡且只创建 smoke 配置。

~~~bash
"$POLICY_PY" "$X/engineering.py" --home "$H" --sim-python "$SIM_PY" \
  --egl-device-id "${SMOKE_EGL_DEVICE_ID:-0}" --run-root "$E/engineering-once"
~~~

有已导出的里程碑权重时，可以直接验证目标集群的 GPU 与 EGL 映射。这条命令与正式评测共用模型入口，控制步数限于每局两次重规划。

~~~bash
"$POLICY_PY" scripts/evaluate_parallel.py --home "$H" --sim-python "$SIM_PY" \
  --model-spec "$E/$ID/exports/step_$STEP/model_spec.json" --gpu-ids 0 \
  --egl-device-ids "${SMOKE_EGL_DEVICE_ID:-0}" --n-envs 4 --tasks-per-gpu 2 \
  --tasks CloseBlenderLid,CoffeeSetupMug --diagnostic-episodes 0,1 --diagnostic-max-replans 2 \
  --rgb-schedule final --initial-rgb deferred --output "$E/$ID/renderer-smoke-$STEP"
~~~

本次通过四环境短测的仿真解释器使用 Mesa EGL。在需要复现该条件的 Linux 节点，可将下面的脚本存成可执行包装器，供 `--sim-python` 使用。由环境管理员设置真实仿真解释器 `ROBOCASA_SIM_PY`、本机 Mesa EGL vendor JSON 与该 provider 暴露的有效设备索引。策略进程继续使用独立的 CUDA 解释器。在仓库根目录执行 `export EXP010_REPO="$PWD"`，包装器会将仿真器生成的临时 MJCF 放入可写的 `TMPDIR`，原资产可只读挂载。本次节点的软件设备索引为 1。目标集群的八卡正式配置要求八个有效且各不相同的 EGL 设备映射。

~~~sh
#!/bin/sh
set -eu
# 设置为当前 Git 检出的绝对路径，供仿真子进程从任意工作目录导入。
export PYTHONPATH="${EXP010_REPO:?repository root}/deployment/exp010_sim_tmp${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="${TMPDIR:-/tmp}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${MESA_EGL_VENDOR_JSON:?select installed Mesa vendor descriptor}"
export LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless LP_NUM_THREADS=4
exec "${ROBOCASA_SIM_PY:?set simulator executable}" "$@"
~~~

## 过程与结果

600 条示范对齐 137,786 帧，掩码与帧号均一致。4,720,296 个有效点的欧氏误差中位数、P99、P99.9 和最大值分别为 0.00008390、0.00041505、0.00048674、0.00065320 mm。四个短示范长度 49、47、45、49 帧，末帧均保留 12 个有限标量。CPU 小模型的十步缓存与整序列环境动作最大差为 1.19e-7，屏蔽后动作速度差为 0。真实 Gloo 双 rank 恢复通过。GPU 工程验收的实测状态、软硬件口径和原始回执摘要以同目录的验收 JSON 为准。

### 优化前封存的 fslgpu 单 H100 工程结果

- 在真实三视角 MP4 与 Arrow 上以微批 8、累积 8、global batch 64 连续训练 12 步。第 3–12 步平均 6.104 秒/步、10.485 窗/秒，供数等待平均 71.56 ms、最大 90.27 ms。计时覆盖取数、前反向和更新，写盘发生在步间。这个结果适用于单卡累积 8 次的配置。
- 每卡微批 8 关闭激活检查点出现 CUDA OOM。开启后，连续测试峰值已分配显存 60.90 GiB、峰值保留显存 65.22 GiB。正式模板默认采用开启档。
- 两个新进程分别完成正常恢复与残缺 step 2 回退，从 step 1 重算 step 2。两次均与连续运行的 8,062 项逻辑叶与结构元数据完全一致，包含模型张量、FP32 主权重、一二阶矩、学习率与 RNG。两次游标均为 128。
- 同一真实观测、固定噪声下，原生 FP32 缓存与拼接全序列十步动作的最大差为 0。BF16 缓存与无缓存逐层全序列、相同查询分块的最大差为 0。与原生单块 BF16 拼接的最大差为 0.01415（夹爪指令），均方根差为 0.00257。比较使用环境动作的各通道单位。
- step 12 独立导出由公共评测器严格全键加载，丢弃键数 0。四个环境同时运行 CloseBlenderLid 和 CoffeeSetupMug 的 000、001 初态，每局执行两次真实重规划，共 8 次模型请求、40 个控制步、12 次观测健康检查。四个 worker 退出码均为 0。初始 12 幅 RGB 的最低标准差为 47.29（uint8 像素单位）。返回的动作均为有限 float32[50,12]，TF32 关闭，确定性算法开启。
- 通过时，策略使用 H100 CUDA 与 cuDNN 9.7.1，四环境的 MuJoCo 相机使用 Mesa surfaceless EGL / llvmpipe（CPU 光栅化）。已核对运行中策略与仿真进程的库映射。一份公共 ACCEPTED 覆盖两项任务，逐任务结果内各含两条独立的回合记录。实际场景与模型回路使用 `--rgb-schedule final --initial-rgb deferred`。本节点的 NVIDIA EGL 在实时推理期间返回过全黑帧。一次实测 33 次读图中 8 次全黑，发送端与接收端相机位姿逐项一致；固定指令回放的 48 次读图均正常。NVIDIA EGL 在本节点未通过四环境验收。目标集群应在正式计分前以计划用于所有对照的渲染后端复验 2×2。
- 训练工程包 SHA-256 为 `e4c0929e71c2c90a755f4bc412507452510b8bd375e89527a2afb78b7f7f0bba`，评测工程包为 `b19ca17923c3f1d2f8814b758221e38d1e449a3501a00a0cc92e98caf5ec6332`。首次启动时，适配器误将 PyTorch 推理装饰器归入模型源码检查。修正解包后，复用了同一份 step 12 权重、推理配置和 model_spec。训练计算及公共评测源码一致。交付版增加了工程验收的 EGL 索引参数和四个 worker 的退出码校验。正式训练步数为 0，正式计分回合为 0。

### 同一张 H100 上的优化复测

两组均在同一张 NVIDIA H100 80GB HBM3上以真实三视角 MP4、Arrow、微批 8、累积 8、global batch 64 各完成独立的 12 次 `--profile-only` 参数更新。下面取第 3–12 步计时，覆盖取数、前反向和参数更新。优化版另跑带断点的 12 步控制组，提供后续恢复对照与 step 12 导出。显存为各自完整 12 步峰值，供数等待是每个优化器步取得八个微批时的平均等待和单步最大值。旧版取到原始样本后在主进程做缩放和分词，新版等待的是 worker 已完成这些变换的批次。端到端秒/步覆盖两版的预处理。

| 版本 | 秒/步 | 窗/秒 | 平均供数等待 ms | 最大供数等待 ms | 峰值 allocated GiB | 峰值 reserved GiB |
|---|---:|---:|---:|---:|---:|---:|
| 优化前封存版复跑 | 6.2380 | 10.260 | 64.475 | 67.716 | 60.892 | 65.221 |
| 优化版 | 3.9365 | 16.258 | 236.087 | 902.698 | 68.264 | 70.705 |

同卡加速比 **1.585×**，按旧版复跑秒/步除以优化版秒/步计算。本次复测前已独立封存一条优化前历史记录，为 6.104 秒/步。此次复测仍是单卡累积配置，八卡正式吞吐待实测。

激活检查点（GC）各档最多运行 3 步，完成档按第 2–3 步统计。`off` 关闭，`vision` 只重算视觉塔，`full` 同时重算视觉塔和双流主干。外部 GPU 进程栏是采样中命中的次数及采样总数。本次连续训练采用 `full` 档。

| GC | 结果 | 秒/步 | 窗/秒 | 平均供数等待 ms | 最大供数等待 ms | 峰值 allocated GiB | 峰值 reserved GiB | 外部 GPU 进程采样 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `off` | CUDA OOM | — | — | — | — | — | — | 0/74 |
| `vision` | CUDA OOM | — | — | — | — | — | — | 0/72 |
| `full` | 完成 | 3.9640 | 16.145 | 0.664 | 0.719 | 68.264 | 70.705 | 0/69 |

真实 B8 数值对照和三档 GC 沿用测量版 `b60b4b4447b9d4e979ac5cd5e92b5fc6bb4a20c66758b018e8f2c851f67428f9` 的回执，测量代码 SHA-256 为 `0b0e6c085e4a265a7ee29a05209b01c90279184d7ed11e981c40dd427ba6f5cf`。逐文件比对回执 `7238827454b99242a8f44984ddb1aee9f28845392ca3e504d492f33e6c424819` 确认计算源码字节一致。最终版的 `run.py` 将 `--profile-only` 的合法步数扩展至 3 或 12，并增加限定回执复用的工程核验。相关源码哈希清单随之更新。优化版 12 步计时、带断点控制组、冷恢复、截断回退和 2×2 均由最终版实际执行。

首个候选的真实 B8 动作损失相对误差为 0.001875407，超过 0.001 门槛。修订保留 FP32 主权重，并在 SigLIP 前向恢复原生 BF16 隐藏值的计算路径。首层 patch 卷积按输入原有内存格式分组，拼回视角顺序后，后续 27 层视觉编码仍只对 3B 合批调用一次。诊断探针中，三个视角与原生路径的首层输出最大差均为 0。训练的常规 Python 手写同步和逐微批标量读取已移出，梯度裁剪仍执行 `clip_grad_norm_(error_if_nonfinite=True)`，PyTorch 内部检查非有限范数时可能同步。

通过门禁的真实 B8 FlashAttention-2 / eager 比对固定本批样本、噪声与分支。动作与轨迹损失相对误差分别为 0.000748876421 与 1.24204975e-06，要求各自小于 0.001。比较了 810 个实际有梯度的参数张量（3,248,607,004 个梯度标量），全梯度余弦 0.999707767，要求大于 0.999。屏蔽条件下改变轨迹值和时钟，动作速度最大差为 0。训练开启 TF32，策略推理关闭 TF32 并开启确定性算法。600 条旧演示的 137,786 个窗口复核通过，归一化标签最大差和掩码差异均为 0。

正常冷恢复和截断 `model.pt` 后的回退分别在新进程从 step 1 重算 step 2，数据游标均为 128。rank 0 选定完整断点后，在写锁内先原子归档超前指标，再原子替换活动日志。正常恢复和截断回退完成后的活动日志均恰好两行，分别对应 step 1、step 2。本地逐行复核了两个日志快照的进程 PID、游标和保留的 step 1。产出端逐项比较形状、类型、字节 SHA 和结构元数据，两次各有 5,549 项一致。比较覆盖模型和其中的 FP32 主权重、各 810 份 Adam 一二阶矩、学习率与 RNG。两次逻辑指纹均为 `5fb4f88f473fc973ff398f5597cdcf93c192428869d4b3308fb8aa2dedde47b0`。

step 12 导出由公共评测器严格加载 818 个键，丢弃 0 个，加载值在模型 dtype 下完全一致。`CloseBlenderLid` 和 `CoffeeSetupMug` 各运行初态 000、001。四个独立仿真进程均以 0 退出，合计 8 次真实重规划、40 个控制步、12 次观测健康检查。每局首批从三路有效 RGB 返回有限的 `[50,12]` 动作，初始 RGB 最小标准差为 47.29。策略服务在 H100 CUDA 12.8 上运行，仿真采用 Mesa Project EGL 索引 1 的 `llvmpipe (LLVM 12.0.0, 256 bits)`。本轮四局为工程短测，正式训练更新和正式计分均为 0。

实际运行训练代码 SHA-256 为 `915bf38bb2c4ad55f325c8a6ead00fd7a301d2d564ea3224410d428429b5c632`，候选修订为 `f82a103c138a287a15df79b78e59c1f8f4d80a98e6ee242ac791f6506f3ab066`，小回执包为 `ea5967397302e24a81fac7c1f5ce751b4ab3f2803d14e4683c8176ef98223992`。本地重新计算训练代码、公用评测源码和小回执 SHA。`MODEL_MANIFEST` 和 `POLICY_READY` 对应同一权重、配置及模型规格，权重 SHA 为 `f0bffcf74062bb03eb76d4df236488dc95bbae56280f291b5dc70dad4e57e9c7`。优化版导出 `COMPLETE` 记录 step、键数与文件字节数，评测权重 SHA 来自运行端回执。大权重、原始梯度和完整断点未重新下载，逐梯度和断点逻辑叶核对由运行端完成。

## 交接

本目录随 Git 发布训练代码、300 任务统计、配置和验收摘要。目标集群提供权重、数据、Arrow 缓存、环境和可写的实验根。公共仓库保留已有的共享基线；其两个与 EXP-010 执行无关的历史路径文本与便携包存在差异。Git 入口额外打印实际累积与数据进程数，两种版本的代码指纹分别记录在验收 JSON。目标集群上从干净 `pi05_base` 开始生成该提交自己的 run 配置，之后固定提交与配置续训。

单卡实测对应本文“同一张 H100 上的优化复测”。Git 发布核对了八卡配置、64 个训练槽位与 50 任务 × 50 初态评测计划。八卡 NCCL 更新、实际吞吐及 2,500 局成功率待目标集群测量。
