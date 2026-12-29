# EXP-014 · RoboCasa365 同源图像配对训练

**要回答的问题是，训练时看过 H.264 压缩图像，会让模型在评测时更依赖同类图像吗？** 固定一份 Human300 数据和一个种子，训练两份 π₀.₅。只评第 30,000 步。

[单卡验收记录](validation.json) · [启动脚本](run.sh) · [冻结的 1,000 个初态](panel.csv) · [统计代码](panel.py) · [文件摘要](SHA256SUMS) · [实验总览](../../EXPERIMENTS.md)

**2026-12-29 交接状态**　已完成全量数值索引、四条示范的同源图像制作、单 H100 真权重短训与恢复、同一预检初态的四格闭环。正式训练 0 步，正式评测 0 局。目标集群仍需验证四卡实跑、共享盘吞吐和全量场景。短测损失不能用来判断哪组成功率更高。

## 1. 唯一主指标

| 训练时只改变三路相机像素 | 原图推理 | Long 推理 |
|---|---:|---:|
| U · 同源无损 RGB | A，1,000 局 | B，1,000 局 |
| C · 同源整条 H.264 编码后解码 | C，1,000 局 | D，1,000 局 |

- **主指标 Δ = (D − C) − (B − A)**，单位为成功率百分点。每个初态四格跑齐。按任务整体配对重采样 20,000 次，报告 95% 百分位区间。下限大于 0 支持这套训练编码放大 Long 增益。区间跨 0 时保留不确定性。
- 同时报 A − C、D − B、各自的 Long 增益。只有 C 落后 A 且 B、D 接近时，才更支持原图失配。若两个模型在两种输入上都接近零成功，无法有效判断。单一训练种子只能反映本次两次训练的差别。
- 用 A、C 各自的前 10 次请求，在相同状态和噪声上计算其余三种预测，仅执行原定动作。按第 1–10、11–25、26–50 步汇总平移指令模长、方向和底座模式差异。模长按指令前三维逐维裁到 [−1,1] 后计算。这里测的是指令，不能直接当作机械臂实际位移。

每条示范按记录的物理状态回放一次。左、腕、右三路各 256×256，20 Hz。U 直接取 RGB。C 在每条示范内逐相机连续编码全部帧，libx264、YUV420P、CRF 23、medium、4 线程、4 切片，再按时间戳解码。两路只将抽中的帧以相同 PNG 格式存进同一个 ZIP，读取时只换成员前缀。该对照包括颜色转换、色度抽样和有损编码，不能单独归因于某一项，也不声称与公开 MP4 逐字节相同。

每次预测 50 个动作、执行前 5 个。Long 取最多 10 帧真实历史、当前帧和 6 份当前帧副本，编码后只给策略当前时刻。无未来观测。50 项任务包括 18 项已见原子任务、16 项已见组合任务和 16 项未见组合任务。各 20 个场景，四种运行顺序平衡。每组锁定物理状态、本体状态、语言和噪声，共用本组第一次重置得到的原始首帧。保留每格的原生首帧摘要，另报自然一致子集。后续图像均由各自实际执行产生。

## 2. 已实测的部分

| 单 H100 80 GB，真权重，B64 | 无损 U | H.264 解码 C |
|---|---:|---:|
| 连续更新 + 独立进程重放 | 10 + 5 步 | 10 + 5 步 |
| 第 2–10 步中位耗时，剔除写盘 | 3.869 秒 | 3.873 秒 |
| 峰值已分配显存 | 68.27 GiB | 68.27 GiB |
| 第 5 步恢复后与连续训练相同的最终状态项 | 5,503 / 5,503 | 5,503 / 5,503 |
| 原生模型严格加载 | 813 / 813 键 | 813 / 813 键 |

1. 全量数值索引核对了 82 个分片、300 项任务、30,000 条示范、27,815,381 个时刻。每组 1,920,000 个训练窗口，覆盖 1,838,392 个不同时间点。已核对 90,000 个源文件的清单和非空长度，未逐条回放全量示范。
2. H100 EGL 回放 TurnOnMicrowave、OpenCabinet、KettleBoiling、PrepareCoffee 共 1,928 个时刻，物理状态恢复最大误差 0。保存 538 个时刻共 3,228 张 PNG，四个 ZIP 合计 188,841,201 字节。640 个窗口与 EXP-011 Base 读法逐个一致，包含 83 个尾部补齐窗口。1,920 对相机图的 RGB 均方差为 13.089，状态、动作、语言完全一致。
3. 两组零更新时同一输入的预测完全一致。另起进程从第 5 步、游标 320 恢复至第 10 步、游标 640。第 6–10 步逐步核对损失、梯度范数、学习率和游标，最终比对模型、Adam、随机状态和日程。
4. 用正式交接脚本完成独立复核，两组导出文件与首轮各自的 SHA-256 一致。在预检场景 CloseBlenderLid 上，四格都跑通 15 步，36 个完整动作块与原生推理逐元素相同，4 组执行动作摘要与首轮一致，重复运行命中原记录。相同场景延长至每格 900 步，含前 50 步的辅助预测，共 780 次模型调用。原生耗时 527.2 秒，CUDA Graph 耗时 348.2 秒，节约 33.9%，均不含权重加载。逐元素检查覆盖短测的 36 个动作块。长程测试用于核速。

Gymnasium 提示部分观测超出声明范围。逐字段复查该场景的重置和一步执行，只有 `state.base_position` 越界，实际约 −2.27 至 2.62，声明范围为 ±1。按原生接口复核三路 RGB 和 16 维状态，字节一致，12 维动作切片也一致。保留原值，不做额外裁剪。

## 3. 目标集群准备

在仓库根目录执行。使用同一提交、相同绝对路径和共享文件系统。资源 H、可写实验目录 E、代码仓库三者分开。E 需支持 mmap、文件锁、硬链接和原子 rename。已验证的节点为 Linux + H100 80GB。正式训练分两组，每组单机四卡，各启动一个父进程。

~~~bash
set -euo pipefail
export ROBOT_EXPERIMENTS_HOME=/absolute/shared/robot-data
export ROBOT_EXPERIMENTS_RUN_ROOT=/absolute/shared/exp014
export POLICY_PY=/absolute/envs/policy/bin/python
export SIM_PY=/absolute/envs/sim/bin/python
export EXP014_SOURCE=/absolute/shared/kitchen-demos
H="$ROBOT_EXPERIMENTS_HOME"
E="$ROBOT_EXPERIMENTS_RUN_ROOT"
X=experiments/exp014_codec_pair
M=experiments.exp014_codec_pair
mkdir -p "$E"
if [[ -d .git || -f .git ]]; then git rev-parse HEAD; fi
sha256sum --quiet -c "$X/SHA256SUMS"
"$POLICY_PY" -B scripts/runtime_overlay.py --variant baseline
"$POLICY_PY" -B -m unittest discover -s tests -p test_exp014_pair.py -v
~~~

- 策略环境沿用 [EXP-011 Base](../exp011_v1_human300/README.zh-CN.md)。本次使用 Python 3.11、PyTorch 2.7.1+cu128、Transformers 4.53.2、PyArrow 25、NumPy 1.26.4、Pillow 12.3.0、FlashAttention-2。独立 FA2 目录可设 `EXP010_EXTENSIONS`。仿真使用独立 Python 3.11、MuJoCo 3.3.1、NumPy 2.2.5、RoboCasa365、robosuite、厨房资产及 NVIDIA EGL。两个环境都需要可用的 PyAV 18.0.0 / libx264 和 Pillow。仓库旧版 [策略安装](../../scripts/setup_policy.sh) 与 [模拟器安装](../../scripts/setup_sim.sh) 固定了较早的 PyAV，建新环境时要相应调整。可用 `EXP014_SIM_PATH` 指定仿真包搜索路径，`EXP014_SIM_PRELOAD` 只给仿真解释器使用。
- H 下复用 `models/pi05_base_pytorch/model.safetensors`、`models/robocasa_norm/norm_stats.json`、`cache/openpi/big_vision/paligemma_tokenizer.model`。三项均校验摘要。从通用底座起训，禁止用已完成 RoboCasa 训练的权重初始化。缺资源时参照[通用交接](../../HANDOFF.zh-CN.md)和下方命令。
- `H/data/robocasa365` 下是 pretrain-atomic 和 pretrain-composite 两个版本的数值 Parquet 与元数据。仅需这两类文件。`EXP014_SOURCE` 指向包含 `pretrain/` 的原始场景目录，每条需要 `ep_meta.json`、`model.xml.gz`、`states.npz`。旧 MP4 无法恢复无损原图。

<details>
<summary>集群没有现成资源时的补齐命令</summary>

先在已获数据访问权限且可联网的准备环境执行。只做缺少的步骤。已有转换后的底座时跳过下载与转换。

~~~bash
"$POLICY_PY" scripts/download.py --home "$H" --component small
"$POLICY_PY" scripts/download.py --home "$H" --component base
"$POLICY_PY" scripts/convert_base.py --home "$H"
"$POLICY_PY" -B - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
from experiments.exp010_robonly_suffix_70k.scope import REVISIONS
for name, rev in REVISIONS.items():
    snapshot_download(repo_id='ember-lab-berkeley/'+name, repo_type='dataset',
        revision=rev, local_dir=Path(os.environ['ROBOT_EXPERIMENTS_HOME'])/'data/robocasa365'/name,
        allow_patterns=['meta/tasks.parquet','meta/episodes/*/*.parquet','data/*/*.parquet'])
PY
"$POLICY_PY" -B -m "$M.plan" --data "$H/data/robocasa365" --cache "$E/smoke" --smoke
"$POLICY_PY" -B -m "$M.source" --cache "$E/smoke" --source "$EXP014_SOURCE" --fetch-missing
~~~

四卡验收后，将上面最后两条中的 `$E/smoke` 改为 `$E/full`，去掉 `--smoke`，补齐全量源数据。也可用 `--list-only` 生成对象清单交给已有下载器。源版本固定在 [source.py](source.py)。不在 Git 中存放权重、示范、图像、集群密钥或机房路径。

</details>

## 4. 先做目标端四卡验收

下列命令分阶段运行。每个作业都需要继承第 3 节变量。回放或闭环每进程一张可见 GPU，同时指定分配给这个进程的 EGL 设备编号。下例的 0 仅适用于作业只看到设备 0 的情况。不要把多个分片都绑到同一张卡。

~~~bash
# 单卡作业
export CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0
bash "$X/run.sh" smoke-data
~~~

~~~bash
# 四卡作业。不要沿用上一段的单卡可见性设置
export CUDA_VISIBLE_DEVICES=0,1,2,3 EXP014_SMOKE_GPUS=4
bash "$X/run.sh" smoke-train U
bash "$X/run.sh" smoke-train C
bash "$X/run.sh" smoke-check
~~~

~~~bash
# 单卡评测作业。EXP014_SMOKE_GPUS 指训练时的卡数
export CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 EXP014_SMOKE_GPUS=4
bash "$X/run.sh" smoke-eval
~~~

应依次得到 `INPUT_OK`、`PAIR_REPORT` 中 `accepted=true`、四次 `CELL_COMPLETE` 和 `ACCEPTED smoke-only`。重跑最后一条应打印相同摘要的 `REUSED`。单卡复核把所有短测阶段的 `EXP014_SMOKE_GPUS` 设为 1。短测训练含独立进程冷恢复，在干净目录运行一次。已通过时可直接重复检查，避免覆盖对照。四卡与单卡的随机状态文件数不同，以同一拓扑内逐项一致为准。

评测使用仓库的 [CheckedCudaGraphPolicy](../../scripts/cuda_graph_policy.py)。短测对每次完整的 50 × 12 动作输出进行逐元素相等检查，正式评测对每个进程中两份策略的首次输出进行同样检查。任何不一致都会中止。四格的首次执行指令还要分别与 A、C 在共同初态上预测的对应指令完全相同。

如果需要复核集群吞吐，可用同一短测初态和第 10 步模型跑到任务时限。该命令只输出时间，不写计分回执。默认使用 CUDA Graph，追加 `--native` 可复核原生耗时。

~~~bash
"$POLICY_PY" -Bu -m "$M.timing" --root "$E" --gpus "$EXP014_SMOKE_GPUS" \
  --sim-python "$SIM_PY" --sim-path "${EXP014_SIM_PATH:-}"
~~~

## 5. 正式运行

**1. 生成一次索引和配对缓存。** `plan` 是单进程。`replay` 每个进程传全局编号 `I=0…N-1` 和全局进程数 `N`。调度器按每卡一个进程分配 CUDA 与 EGL。任一分片失败，可重跑同一命令检查并复用合格的 ZIP。所有分片成功后，单进程 `seal` 校验目录、条目、版本、哈希并固定清单，再抽查 256 对训练窗口。封存后两组共享只读内容。

~~~bash
bash "$X/run.sh" plan
# 以下一行由调度器在 N 个单卡进程中分别运行，I 和 N 由作业设置
bash "$X/run.sh" replay "$I" "$N"
# 全部分片完成后执行一次
bash "$X/run.sh" seal
~~~

**2. 同时启动两个四卡作业。** 每个作业仅暴露分配的四张卡。可分两台机器，也可在一台八卡机分别给两组分配四卡。脚本内部调用 torchrun。固定 seed 42、微批 8、累积 2、全局批量 64、纯动作损失。继承 [Base 日程](../exp011_v1_human300/config.py)，预热 1,000 步、日程长度 100,000 步，实际在 30,000 步停止。按同一顺序采样，重复的窗口仍参与更新。每 500 步保留滚动状态。正式作业中断后以原路径和同一提交重发原训练命令。完整状态与日志游标不符时先核查，勿手工改步数。

~~~bash
# 作业 U
bash "$X/run.sh" train U
# 作业 C
bash "$X/run.sh" train C
# 两组都完成后单进程验收
bash "$X/run.sh" check
~~~

**3. 通过检查后只评估两组的第 30,000 步。** 每个分片独占一张卡，两份模型常驻，每个初态四格全跑齐后原子写入 `$E/eval`。中断可原命令重跑。首帧、模型、代码、种子或长度不符会报错。汇总只接受 1,000 份正式回执，预检目录不能计分。

~~~bash
# 每个单卡进程执行一次
bash "$X/run.sh" eval "$I" "$N"
# 全部分片完成后执行一次。成功后再发布结果
bash "$X/run.sh" report > "$E/report.tmp.json"
mv -n "$E/report.tmp.json" "$E/report.json"
~~~

先看 `estimate_ci95_pp.interaction` 的点估计和区间，再看 `percent`、`raw_U_minus_C`、`gain_C`、`gain_U`、`long_C_minus_U`、`shadow` 及 `natural_equal`。保留四格成功数与 `receipts_sha`。不挑中间最优断点，不补独立种子，不把单一基准的结果外推为所有机器人任务的结论。

## 6. 预算与现场核速

**建议用 16 卡做数据，8 卡同时训练两组。若要在 48 小时内交付，只把评测加到 24 卡，预计共 34.9–44.1 小时。** 全程最多能用 16 卡时，预计 38.6–48.4 小时。以下估算从环境与资源就绪算起，未计排队、跨集群搬运和故障重试。

先预留 **1.5 TB** 可写空间，基础模型、原始数据和仿真资产另计。两路帧缓存按此前 40 条示范的平均大小估算共约 722 GB。单卡每份完整训练状态实测 39.72 GB。四卡验收的中间状态、滚动检查点、最终导出及临时写入也占空间。

下表假定数据制作和评测的卡数相同。两组训练合计固定用 8 卡。

| 回放与评测并行度 | 同源数据制作 | 两组训练并行 | 四格评测 | 合计，含核验 |
|---|---:|---:|---:|---:|
| 8 卡 | 22.5–25.0 小时 | 14.2–20.0 小时 | 22.5–25.8 小时 | **61.1–73.8 小时** |
| 16 卡 | 11.2–12.5 小时 | 14.2–20.0 小时 | 11.2–12.9 小时 | **38.6–48.4 小时** |
| 24 卡 | 7.5–8.3 小时 | 14.2–20.0 小时 | 7.5–8.6 小时 | **31.2–39.9 小时** |
| 32 卡 | 5.6–6.2 小时 | 14.2–20.0 小时 | 5.6–6.5 小时 | **27.4–35.7 小时** |

此次实测中，原生模型调用累计 245.7 秒，加速后 66.8 秒。其余耗时约 281.5 秒，包含环境重置、仿真、渲染、编解码和通信。本轮预算已替代早期按旧评测程序估算的 70–110 评测卡时。

1. 数据阶段按 180–200 H100 卡时规划，来自回放、整段编解码、抽帧和写盘外推。训练按每个四卡作业 1.7–2.4 秒/步预估，参考相近配方，尚无本轮四卡实测。另计环境校验与汇总 2–3 小时。
2. 冻结面板平均时限 1,809 步，若没有提前成功，最多执行 7,236,000 个环境步、1,447,200 次主策略请求，另有最多 60,000 次同状态辅助预测。用 900 步四格实测总时间，加上每格额外 909 步按其稳定请求间隔折算的时间，乘以 1,000 个场景。原生约 276.8 卡时，CUDA Graph 约 179.7 卡时。表中采用后者并给出再加 15% 余量的情景。**只实测了一个任务，这个区间没有统计置信含义。** 任务复杂度、提前成功、共享盘和 CPU 争用都会改变耗时。
3. 按阶段释放空闲卡，估计合计 **481–579 H100 卡时**，含核验预留 8–12 卡时。若从头到尾占满 16 卡，按总小时数乘 16，约 618–775 卡时。
4. 现场用首批真实回放、训练前 100 步和首批完整场景的墙钟时间复算。训练同时计入取数、保存和同步。评测按不同任务时限的实际耗时核对。只调整并行度，固定两组配方、种子和 4,000 局分母。
