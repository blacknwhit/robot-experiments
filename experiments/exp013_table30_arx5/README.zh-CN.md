# EXP-013 · RoboChallenge Table30 V2 · ARX5 七任务

**交给 Astra 的任务是准备一次全量数据，在目标节点验证八卡训练和恢复，然后从同一份干净的 π0.5 分别训练 G2 和 G2-ChangeOnly。** 优先双开和仅差分，纯动作与仅外观提供独立对照入口。每组一台 8×H100 80GB Linux 节点、一个 JAX 进程。不要把一组启动八次。此处没有提交真机评测或历史 SCO 任务的必要。

[实验总览](../../EXPERIMENTS.md) · [启动器](launch.py) · [方法、单卡测试与推理](../../runtimes/table30_arx5/overlay/TABLE30_G2.zh-CN.md) · [模型补丁](../../runtimes/table30_arx5/rtc.patch) · [训练实现](../../runtimes/table30_arx5/overlay/scripts/train_table30.py) · [单卡实测](validation.json)

| 组名 | 方法 | 外观 / 差分 Query 数 | 监督权重上限 |
|---|---|---:|---:|
| `both` | G2 | 64 / 64 | 0.10 / 0.05 |
| `change` | G2-ChangeOnly | 0 / 64 | 0 / 0.05 |
| `base` | 官方 ARX5 RTC 动作基线 | 0 / 0 | 0 / 0 |
| `appearance` | 仅外观，沿用 G8-FIXED 的目标 | 64 / 0 | 0.10 / 0 |

冻结初始 SigLIP 作为教师。全局、腕部、侧视各预测 t+25 和 t+50 的外观，以及同一视角 RGB50 减 RGB25 的有符号差分特征。先在像素域相减，再编码。两分支共享当前观测，彼此不可见，都不能读取动作。动作可读取已启用的 Query。推理时保留 Query 的 KV，教师与预测头不执行。

## 1. 固定版本和公共路径

在 `robot-experiments` 仓库根目录执行。首次取代码时记下 `git rev-parse HEAD`，后续所有作业在同一提交的独立 checkout 运行。不要切换正在使用的工作树。以下路径换成目标集群的实际路径，目录应为持久 POSIX 存储，支持 mmap、文件锁与目录原子重命名。只在登录节点做一次安装和数据准备。

```bash
set -euo pipefail
export X="$PWD/experiments/exp013_table30_arx5"
export E=/shared/experiments/exp013
export RAW=/shared/datasets/Table30v2
export PARTS=/shared/downloads/Table30v2
export BASE=/shared/models/pi05_base/params
export CACHE="$E/cache" OPENPI_DATA_HOME="$E/assets"
export N=8 WORKERS=8 RUN=arx7-s42
mkdir -p "$E/logs" "$OPENPI_DATA_HOME/big_vision"
git rev-parse HEAD
sha256sum -c "$X/SHA256SUMS"
python3.11 "$X/materialize.py" "$E/openpi"
```

[固定的官方源码](https://github.com/RoboChallenge/openpi/tree/dd5c5ca93ce229017477a75fdda9f16654ab91ef) 会被检出到全新的 `$E/openpi`，再应用本仓库维护的 [变更清单](../../runtimes/table30_arx5/source.json)。如已缓存含该提交的官方 Git 仓库，安装时可加 `--upstream /path/to/openpi` 离线还原。已有目录仅核验，不在原地覆盖旧版本。上游 Apache-2.0 和 Gemma 许可保留在检出目录。

复用兼容的 Python 3.11、CUDA 12 和 JAX 0.5.3 环境。缺环境时可在登录节点安装下列依赖。Torch 只用于载入数据。不会用到 RoboCasa 的 PyTorch 模型或 LeRobot 转换示例。

```bash
python3.11 -m venv "$E/venv"
export PYTHON="$E/venv/bin/python"
"$PYTHON" -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
"$PYTHON" -m pip install -r "$X/requirements.txt"
"$PYTHON" -m pip check
"$PYTHON" -m pip freeze > "$E/logs/environment.txt"
export PYTHONPATH="$E/openpi/src:$E/openpi/packages/openpi-client/src:$E/openpi"
```

`BASE` 必须指向官方 JAX / Orbax 的 `pi05_base/params`，含 `_METADATA` 和 OCDBT 分片。若只有 PyTorch safetensors，请另准备 [原版 OpenPI 基座](https://github.com/Physical-Intelligence/openpi)。已有相同资源时直接复用，不重复下载。新环境可在联网节点用以下命令准备。首次下载时确保上级目录存在且目标路径没有旧残片。

```bash
# 仅缺权重时运行。保持 BASE 指向下载后含 _METADATA 的 params 目录
mkdir -p "$BASE"
gcloud storage rsync --recursive gs://openpi-assets/checkpoints/pi05_base/params "$BASE"
test -s "$BASE/_METADATA"
# 仅缺分词器时运行
curl -fL --retry 3 https://storage.googleapis.com/big_vision/paligemma_tokenizer.model \
  -o "$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model"
```

## 2. 一次性准备七任务

[训练数据](https://huggingface.co/datasets/RoboChallenge/Table30v2/tree/c58ad2cc76ce722ea54de51f9fae03012a698f47) 仅使用 ARX5 七任务。固定 [42 个分卷](dataset.json)，共 410,628,075,520 字节。另需解包空间和每帧 451,584 字节的 224 RGB 缓存。断点每份约 45 GiB，默认每 1,000 步滚动、每 5,000 步保留，每组建议预留 1.2 TiB 及临时空间。

```bash
# 已拥有同一版本的完整解包数据时跳过这一行。已有分卷时可加 --offline
"$PYTHON" "$X/fetch.py" --parts "$PARTS" --raw "$RAW" --verify
# 在同一个 CPU 作业内完成缓存，数据目录只允许一个写入者
(cd "$E/openpi" && "$PYTHON" -u "$X/cache.py" --raw "$RAW" --cache "$CACHE" --workers 4) \
  2>&1 | tee "$E/logs/prepare.log"
```

使用 `<task>/meta/task_info.json`、`<task>/data/episode_*/` 下的元数据、三路视频与关节状态。分卷流式解包，只落盘需要的文件。已完成的任务可重用。若解包中断，保留原有分卷，将该任务的 `.partial` 移到单独位置后再续。缓存阶段按示范写完成标记，失败时复用已完成示范，按固定顺序重算统计。四组使用同一目录，不重复生成。

**长训前先检查时间对齐。** 缓存按等长帧序取样，记录三路视频 PTS 与关节时钟。查看 index.json 的最大漂移、最大状态间隔和异常示范的 clocks.npy，抽检七项各自的运动起止与夹爪开合。动作目标采用未来 1–50 帧实测关节相对当前的增量、绝对夹爪宽度，这是对示教目标的重建。硬件指令与状态的延迟未被公开样本直接证明。帧缺失、时序异常或明显错位先报告，不能静默丢掉示范或切成两路图。全量缓存默认不留出。开发样本与正式缓存分开。

## 3. 先在目标集群过门禁

将上面的 X、E、BASE、CACHE、OPENPI_DATA_HOME、PYTHON、N、WORKERS、RUN 导出到每个作业。使用独立的持久实验根，按平台申请一台八卡节点，每台只执行一个进程。不要用 torchrun 或每卡各起一个 Python。JAX 以可见设备建立 FSDP 网格。参数为全局 64、每卡 8 个窗口、无梯度累积，每个窗口 5 份 RTC 前缀，动作张量为 `[64,5,50,32]`。保留默认 seed 42、AdamW、EMA 0.99，峰值学习率 2.5e−5，warmup 1,000，cosine 的 decay_steps 30,000，最终学习率 2.5e−6，训练到 100,000 个优化步。

```bash
# 登录节点只预览，不占 GPU
bash "$X/run.sh" both train --dry-run
# 以下命令在已分配的八卡节点运行，先跑最重的双开
set -euo pipefail
bash "$X/run.sh" both gate 2>&1 | tee "$E/logs/both-gate.log"
bash "$X/run.sh" both gate-resume 2>&1 | tee "$E/logs/both-gate-resume.log"
(cd "$E/openpi" && "$PYTHON" "$X/check_export.py" both --gate --root "$E" --cache "$CACHE" --run "$RUN")
```

核对实际 GPU 类型和数量，首进程必须到 step 2 / next_slot 128，第二进程从 2 恢复到 3 / 192。检查每步损失、梯度、RTC 和有效监督数，记录峰值显存与耗时。门禁留在 `$E/gate`，独立于正式目录。对准备运行的其他配置替换组名重复同一门禁。显存不足时保留日志，不私自降低全局 batch、删除 EMA 或修改模型。仅完成门禁不能报告为正式开训。

## 4. 正式训练和恢复

每条命令是一个独立作业。优先前两条，可以在不同节点并行。四组均从同一干净权重开始，不接上一组或短测的断点。

```bash
set -euo pipefail
bash "$X/run.sh" both train       2>&1 | tee "$E/logs/both.log"
bash "$X/run.sh" change train     2>&1 | tee "$E/logs/change.log"
# 两个对照组按分配的预算独立执行
bash "$X/run.sh" base train       2>&1 | tee "$E/logs/base.log"
bash "$X/run.sh" appearance train 2>&1 | tee "$E/logs/appearance.log"
```

发生中断后确认旧进程退出并核实最后完整断点，保持同一 checkout、拓扑、环境与缓存。将原命令的 `train` 换成 `resume`，例如 `bash "$X/run.sh" both resume 2>&1 | tee -a "$E/logs/both.log"`。恢复必须出现正确的 START 游标和新的有效步。无兼容断点时不会静默从 0 开始。若需重新从头跑，使用新的 RUN。作业调度与回收重试由远端平台管理，脚本本身不创建守护进程。

每组实际运行参数与版本保存在 `$E/records/<配置名>/$RUN/`。训练状态、推理参数和统计资产位于 `$E/train/<配置名>/$RUN/<step>/`。完成条件是 100000 / 6400000、完整 Orbax 封口、同配置官方策略可重新加载并得到有限的 50×7 动作。记录两次递增的更新、首个完整断点、8 卡显存及稳定步耗时，结束后交回每组权重路径和曲线。训练交接不包含向真机发送命令。

以双开为例，完训后执行以下离线检查。其他组替换 `both`，每项应打印一条第一帧推理回执。该检查没有闭环分数。

```bash
(cd "$E/openpi" && "$PYTHON" "$X/check_export.py" both --root "$E" --cache "$CACHE" --run "$RUN")
```

## 已验收与边界

- [单 H100 记录](validation.json) 来自 ARX5 开灯 188 和 SDK 挂杯录像。四组 B1 真实前后向、保存重载与推理通过。双关与原版的损失和 10 步动作最大差均为 0。开启 XLA 确定性后双开跨进程恢复 269 项训练状态、81 项导出参数一致。默认 BFC 曾显存不足，短测改为 platform 分配器后峰值约 68.5 GiB。远端脚本默认采用实测短测设置，未根据 B1 外推 B64 的峰值。
- 新交接版保持单卡验收时的模型和训练数学。额外用 int64 计算分片字节数，避免 Windows 32 位整数溢出。两条样本并行制备的缓存和统计与原版匹配。八个 CPU 虚拟设备上四组 B64 训练图均通过 JAX lowering。真实八卡、全量数据吞吐和真机效果待验证。
- 开发人员可在已准备的环境中执行 `(cd "$E/openpi" && python -m pytest -q tests/test_table30.py)`。用 `(cd "$E/openpi" && JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=8 "$PYTHON" "$X/trace_mesh.py" "$CACHE")` 复核八设备计算图。

## 附录 · RoboCasa365 图像编码与动作预测

**同一种图像处理，在无损渲染图上降低了动作误差，在已经压缩过的图像上却增大了误差。** 这项离线对照使用 RoboCasa365 官方 π0.5 权重，考察图像进入策略前的处理过程。下表不计入 ARX5 七任务的真机成绩，也不改变 EXP-013 的训练配置。

从 40 个任务各取一条人类示范，每条等距选取 20 个互不重叠的五步窗口，共 800 个窗口。逐帧恢复仿真状态，固定语言指令、本体状态和每个窗口的两组动作噪声，只改变三路图像。模型输出不推进仿真，所有条件都与同一段示范动作比较。

**按行看图像来源，按列看推理前追加的处理。** 表中数值越小，预测的机械臂平移指令越接近示范。每行加粗该来源下误差最小的输入方式。

| 图像来源 | 原样输入 | Resize95 | Long History + Repeat |
|---|---:|---:|---:|
| 无损重新渲染（Raw） | 0.21085 | 0.17832 | **0.15437** |
| 同源整段 H.264（FullClip） | **0.14690** | 0.20083 | 0.20643 |
| 官方 MP4 解码（Recorded） | **0.13382** | 0.17665 | 0.17572 |

- 前两行共用完全相同的渲染帧。FullClip 对每个视角的整条序列做一次 H.264 编解码（libx264，20 fps，CRF 23，medium，YUV420P）。第三行直接解码公开示范视频，可能还包含渲染差异，仅作复核。
- **原样输入**保留该来源的像素。**Resize95** 用双线性插值将整帧从 256×256 缩至 243×243，再放回 256×256。**Long** 将最多 10 帧历史、当前帧及其 6 份副本一起做 H.264 编解码，取当前帧。三组都按模型原有流程缩至 224×224。后两行使用 Long 时，图像会经历二次压缩。
- **动作误差**取预测与示范在三个平移轴上的指令差的平方和，先在任务内对每个窗口的前五步、20 个窗口和两组噪声取平均，再对 40 个任务等权平均。计算指标时将各轴指令截断至 [−1, 1]，预测或示范处于底盘模式时，仅将对应一侧的平移指令置零。

**只增加一次整段 H.264 编解码**，误差就从 0.21085 降至 0.14690，降低 **30.3%**。以各行原样输入为基准，Resize95 和 Long 在无损图上分别降低误差 **15.4% 和 26.8%**，在同源 H.264 图上却分别增加 **36.7% 和 40.5%**。官方 MP4 上也分别增加了 32.0% 和 31.3%。

将原样误差减去处理后误差，得到每个任务的改善量。**全部 40 个任务**中，两种处理在无损图上的改善量都大于在同源 H.264 图上的改善量。若要求同一任务同时满足“无损图改善、同源 H.264 图变差”，Resize95 有 32/40，Long 有 33/40。

整段视频编码可能参考未来帧，仅用于离线分析。该结果支持在评测中记录输入的编码历史，尚不能单独证明训练压缩是唯一原因，也不能据此推断 ARX5 的闭环收益。
