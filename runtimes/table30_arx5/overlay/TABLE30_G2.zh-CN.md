# Table30 V2 · ARX5 的外观和差分 Query

基于 [RoboChallenge/openpi 的 table30v2_multitask_baseline](https://github.com/RoboChallenge/openpi/tree/dd5c5ca93ce229017477a75fdda9f16654ab91ef) 的 JAX / Flax `openpi_rtc`，沿用 `cvpr_multitask_arx5_rtc`。四组共用一个准备好的 ARX5 数据目录，分别从同一个干净的 JAX π0.5 初始化。新增开关默认全关。

| 在训练命令末尾追加 | 训练与推理的 Query 数 | 推理配置名 |
|---|---:|---|
| 不追加 | 0 | `cvpr_multitask_arx5_rtc` |
| `--appearance` | 64 | `cvpr_multitask_arx5_rtc_appearance` |
| `--change` | 64 | `cvpr_multitask_arx5_rtc_change` |
| `--appearance --change` | 128 | `cvpr_multitask_arx5_rtc_appearance_change` |

可显式传 `--no-appearance` 或 `--no-change`。仅差分时不会创建外观参数。每个配置独占自己的 checkpoint 路径。通用的 `scripts/train.py` 走另一套配置，本实验用下文的 RTC 训练入口。

## 数据与环境

在仓库根目录执行。使用官方 Linux GPU 环境，按原仓库安装依赖，确认有 PyAV 和 pytest。PaliGemma 的 tokenizer 需已缓存或允许 OpenPI 下载。将官方 Table30v2 的 ARX5 任务解包到 `$RAW/<task>/meta/task_info.json` 和 `$RAW/<task>/data/episode_*/`。首次调试可只传一个任务。缓存使用完整帧序的 uint8 RGB，每帧三路共约 452 kB，按帧数预留本地空间。

```bash
export PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src:$PWD"
export RAW=/data/Table30v2
export CACHE=/data/table30_arx5_cache
export BASE=/data/pi05_base/params
export OUT=/data/table30_runs
python -m scripts.prepare_table30 "$RAW" "$CACHE" --tasks \
  arrange_flowers hang_the_cup pick_out_the_green_blocks press_the_button \
  turn_on_the_light_switch water_the_flowers wipe_the_table
```

若需要留出，在准备命令末尾加 `--heldout split.json`。文件内容形如 `["hang_the_cup/episode_000188"]`。默认使用所选任务所有示范。按示范排除留出后统计，动作分位数只用有效未来动作。四组保持相同的清单、统计和缓存内容。不要在已有缓存原地更改拆分。

- 以全局、腕部、侧视顺序读取 `cam_global / cam_arm / cam_side`。检查状态行数、相机帧数、三路 PTS 和 30 Hz，再采用 OpenPI 等比例缩放补边至 224。保存每条示范的状态时钟和三路视频时间。帧缺失、时序不合法或视角缺失会报错。
- 训练采用明确的重建约定。第 t 帧使用本帧状态，动作取后续 1–50 帧的实测六关节与夹爪宽度，关节减当前值，夹爪取绝对值。关节状态是示教目标的代理，未确认原始下发指令或私有管线的延迟补偿。按帧序配对不能证明硬件物理同步。正式长训前复核 index.json 的漂移和异常示范。不要套用 RoboCasa 的半帧时间戳过滤。
- 沿用官方 RTC 五份动作前缀，每份预填长度在 0–15 内独立抽样。按 slot 固定前缀采样，按 epoch 洗牌，按 step 派生 JAX 随机数。四组模型的输入顺序、动作噪声和增强一致。
- 同一相机的 t、t+25、t+50 共享原生增强。外观预测两个未来时刻三视角，差分预测同相机 `0.5 × (rgb50 − rgb25)`，RGB 在 [−1,1] 范围。先在像素域相减，再以初始化时冻结的 SigLIP 提取投影前特征。两路均使用有效图上的平均 patch 余弦损失，前 1000 步分别升至 0.10 和 0.05。单路损失无有效图时为零。动作填充、已有前缀、未来图越界的掩码各自独立。
- 当前观测不能读 Query，Query 不读动作或另一组 Query。动作可读两组。开启任一组后，保留 G2 的逻辑位置，外观为 0–63，动作为 64–113，差分为 114–177，均相对于有效观测尾部。关闭两组恢复官方原始位置。关闭单组不会留下空 token。

## 短测和验收

```bash
python -m pytest -q tests/test_table30.py
python -m scripts.check_table30 --mode trace --cache "$CACHE" --output "$OUT/trace"
python -m scripts.check_table30 --mode small --cache "$CACHE" --output "$OUT/mini" --steps 2
python -m scripts.check_table30 --mode small --cache "$CACHE" --output "$OUT/mini" --steps 3 --resume --branches both
```

trace 为原尺寸抽象计算图。small 用官方 dummy Gemma 和 mu/14 SigLIP 随机初始化，保留真实张量格式及完整时域。用已完成的 small 基线对照原版源码，复核双关等价、动作对 Query 隔离和纯动作断点初始化两组 Query。

```bash
git show dd5c5ca93ce229017477a75fdda9f16654ab91ef:src/openpi_rtc/models/pi0.py > "$OUT/upstream_pi0.py"
python tests/table30_parity.py "$OUT/upstream_pi0.py" "$CACHE" \
  "$OUT/mini/cvpr_multitask_arx5_rtc/check_small/2/params"
```

完整 GPU 短测另用独立输出。可加 `--branches both` 先测最重的一组。四组全测需留足多个完整训练断点的空间。每次检查会经过官方策略加载和 10 步推理，不连接机器人。

```bash
export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_exclude_nondeterministic_ops=true"
python -m scripts.check_table30 --mode full --cache "$CACHE" \
  --output "$OUT/full-smoke" --base-params "$BASE" --steps 2
python tests/table30_gpu_parity.py "$OUT/upstream_pi0.py" "$CACHE" "$OUT/full-smoke"
```

上面的 GPU 比较复用第 2 步的纯动作权重，给未改版和双关版输入同一批 RTC 窗口，检查动作损失和 10 步解码。另读双开权重，检查动作扰动对两组 Query 的影响，以及每组 Query 扰动对另一组和动作的影响。使用 git show 的命令见上节。

需要逐叶验证恢复时，在同一卡和相同 XLA 设置下另做以下三步。第一条命令建立连续运行的参照，第二条命令只从第 2 步复制出的独立目录接续。最后一条使用 CPU 比对两份完整断点，需要充足主机内存。本机验证使用 240 GiB 主机内存。full-smoke 的第 2 步需与参照使用同一版代码、数据、种子及确定性设置。

```bash
python -m scripts.check_table30 --mode full --cache "$CACHE" --branches both \
  --output "$OUT/continuous" --base-params "$BASE" --steps 3
S=cvpr_multitask_arx5_rtc_appearance_change/check_full
mkdir -p "$OUT/resumed/$S"
cp -a "$OUT/full-smoke/$S/run.json" "$OUT/full-smoke/$S/2" "$OUT/resumed/$S/"
python -m scripts.check_table30 --mode full --cache "$CACHE" --branches both \
  --output "$OUT/resumed" --base-params "$BASE" --steps 3 --resume
JAX_PLATFORMS=cpu python tests/table30_cold_equal.py \
  "$OUT/continuous/$S/3" "$OUT/resumed/$S/3" "$OUT/full-smoke/$S/2"
```

显存与确定性选项只用于短测，建议使用独立 shell。JAX 0.5.3 默认 BFC 分配器在本次单 H100 测试中申请 15.82 GiB 临时空间失败。按需分配通过，速度不可外推到多卡。生产训练另开 shell 并确认可见卡数。

## 正式训练与加载

```bash
python -m scripts.train_table30 --cache "$CACHE" --base-params "$BASE" \
  --output "$OUT" --exp-name arx5-s42 --appearance --change
```

默认继承公开配置的 batch 64、seed 42、100000 步、5 份 RTC、AdamW、EMA 0.99 和原学习率日程（默认 warmup 1000、峰值 2.5e−5、decay_steps 30000）。这些值来自公开配置，未声称官方发布权重实跑了这些步数。可设置 `--num-workers`、`--fsdp-devices`、`--batch-size`、`--save-interval` 和 `--num-train-steps`。单机使用可见设备，全局 batch 须整除设备数，正式吞吐和显存需另测。

同一任务恢复只加 `--resume`，保持原数据、开关、初始化源、并行拓扑和超参。不能把另一组的训练状态作本组续训。断点目录为 `$OUT/<配置名>/<实验名>/<完成步数>`，包括训练状态、冻结教师（启用时）、推理参数和归一化资产。

```python
from openpi_rtc.training import config
from openpi_rtc.policies import policy_config

cfg = config.table30_arx5(appearance=True, change=True)
policy = policy_config.create_trained_policy(cfg, checkpoint_dir, sample_kwargs={"num_steps": 10})
```

使用 RoboChallengeInference 时在 ARX5 的 OpenpiPolicy 初始化中传表中对应配置名，确保导入此 checkout 的 openpi_rtc。模型只用当前三路图、状态及指令，Query 参与前缀 KV，教师与解码器不执行。经官方反归一化和动作还原后输出 50×7，客户端取前 30 步。所有短测输出仅供离线核验，不向真机下发。

## 本次已验范围

- 在本机 CPU 用 Table30v2 开灯示范 188 和 SDK 挂杯录像做工程检查。任务提示来自七任务清单。共 1058 个可用当前帧，960 个完整双目标窗口。未以两条样本拟合的统计作为正式统计。
- 四种模式的缩小模型各更新两步，保存、重载并推理通过。双关与原代码训练损失及 10 步动作最大差均为 0。双开恢复第 2 步后再跑第 3 步，与连续运行相比 269 项训练状态和 81 项导出参数逐项一致。冻结教师 23 项保持相同。
- 单 H100 80 GB 使用干净 JAX pi05_base。四组原尺寸各真实更新 2 步，均经 Orbax 保存、官方策略重载及 10 步推理。单样本、5 份 RTC 的四组联合测试期间，按 250 ms 采样的设备显存峰值 70,145 MiB。未验证全局批量 64 的显存、吞吐、七任务长训或真机成绩。
- 双关对官方源码的训练损失和解码动作最大差均为 0。动作扰动 +10 对两组 Query 最大影响 0。分别扰动外观和差分 Query，另一组输出变化严格为 0，前 30×7 动作通道的归一化最大变化 0.80491 / 0.49722。只证明模型使用了相应通路。
- 第一个窗口辅助权重仍为 0，四组的动作损失为纯动作 0.05329、仅外观 0.27191、仅差分 0.21143、双开 0.38203。新 Query 和对应位置改变了动作输入，辅助损失预热不会屏蔽这种影响。须在正式训练中监测早期梯度与动作恢复，不用两步短测给方法排名。
- 首次单 H100 双开冷恢复，第三步损失与 81 项导出参数一致，269 项训练状态中词嵌入 Adam 一阶、二阶矩分别出现最大 2.91e−11、5.68e−14 的差异。用上文 XLA 确定性选项重新跑 1–3 步，并在另一进程从完整第 2 步恢复到 3。269 项训练状态和 81 项导出参数逐值完全一致，23 项冻结教师张量不变。验证限于此单卡软硬件及这次窗口序列。Orbax 恢复时提示可选 metrics 文件缺失，不影响以上逐项核对。
