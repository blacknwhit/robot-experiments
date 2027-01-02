# EXP-002 · 128Q 未来监督效率对照

[五组交接和推荐启动命令](FIVE.zh-CN.md) · [CPU 集成回执](controls_cpu.json)

本实验使用 RoboCasa365 Human300 的 [G2](G2.zh-CN.md) 训练和动作读取路径。独立配置开关为 `--future-control pixel`、`--future-control sparse`、`--future-control dense`，不叠加 `--g2` 或 `--g2-change-only`。每组都从干净的 π0.5 权重开始。原版三个入口继续保留。

## 实验定义

|组名|每个视角的监督来源|每窗最多未来图数|训练损失|
|---|---|---:|---|
|pixel|t+25、t+50 的增强后 RGB|6|按有效图求平均的逐像素 MSE|
|sparse|t+25、t+50 组成一段有序双帧视频|6|按有效相机片段求平均的时空特征余弦距离|
|dense|t+1 到 t+50 的全部 50 帧|150|同 sparse，保留所有时间单元|
|G2 参考|两帧各自的 SigLIP 特征及有符号像素差的 SigLIP 特征|6，额外生成三张差分图|外观与差分两个余弦损失|

1. 三个对照都复用 G2 的 64+64 查询、遮罩及 RoPE。每组只能读取当前观测和自己组内的 token，动作读取两组。两个查询组的最终隐藏状态按 8×8 对应位置拼接，单个训练头联合读出。没有额外的差分损失。推理严格加载完整权重后，公开服务端删除训练头，保留 128 个查询和 10 步动作采样。无需未来视频或教师文件。
2. Pixel 将 64 个位置各自还原为六个 28×28 RGB 块，拼成 2×3 张 224×224 图，范围按 [-1,1] 监督。没有视频教师。两个视频对照都使用 [Meta V-JEPA 2.1 ViT-B/16](https://github.com/facebookresearch/vjepa2/tree/204698b45b3712590f06245fbfba32d3be539812)，加载官方 384 预训练版的 `ema_encoder`，冻结并设为 eval。每个相机独立编码，直接使用 224×224 同步增强后的 RGB，经官方均值和标准差归一化。位置编码采用官方 RoPE 空间插值。只读取最后一个 Transformer block 输出经 LayerNorm 后的完整时空特征，不加载 predictor 或分类器，不做全局池化。视频目标用余弦距离，先对完整片段内的 token 等权取平均，再按有效视角片段全局归一化。
3. 采用 G2 的时间戳、相机顺序和时限。Pixel 逐图检查有效性；视频组只监督时间上完整的相机片段，缺帧或跨示范都不补最后一帧。辅助无效时保留动作学习，分母按各卡和累积步的实际有效单位计数。密集帧以 uint8 传输，读取相邻帧不重复 seek。密集配置将单卡装载进程设为 4、预取设为 1，降低主机内存压力。相同数据分组规则，耗时对照时另列数据等待。
4. 三组辅助项系数均由 0 线性预热至 0.15，前 1,000 步完成。该系数取自 G2 两项上限之和，MSE 与余弦的梯度尺度仍可能不同。其他参数沿用原版，包括 seed 42、global batch 64、峰值学习率 2.5e-5、100k 日程取 70k。与 G2 对比时教师架构、损失类型、预测头和有效样本数都有差别。不能将所有变化单独归因于差分。只比较 sparse 与 dense 时也要考虑时间覆盖范围和有效片段数。

## 取帧与监督

两组均使用[官方视频分支](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/app/vjepa_2_1/models/vision_transformer.py#L252-L340)。[3D patch 投影](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/app/vjepa_2_1/models/utils/patch_embed.py) 的时间核与步幅均为 2，空间核与步幅均为 16。直接提供 2 或 50 张有序图，不补帧，不抽帧，不读 t+51。CUDA 教师用 BF16 autocast，CPU 验证用 FP32。

|组|每视角真实采样|每视角目标 [T,H,W,C]|三视角总目标 token|
|---|---|---|---:|
|sparse|t+25、t+50|1×14×14×768|588|
|dense|t+1 至 t+50|25×14×14×768|14,700|

稀疏组的两张真实图合成一个时间单元，帧序由三维卷积区分，不能解释为两个独立的时间位置。密集组对每个视角做一次完整的时空注意力，片段内的未来帧可以互读。教师特征只进入训练损失。每个 7×7 粗网格位置预测 2×2 个 768 维 patch。两组都保留 Deployment 侧的 128 Query，训练头的时间嵌入分别为 1 行和 25 行。不要用任何此前对照组的旧目录恢复。

## 准备与测试

在仓库根目录按 [原环境与数据说明](../../HANDOFF.zh-CN.md) 准备 Human300、归一化、π0.5 以及 query_fixed 的 Transformers 4.53.2 覆盖版本。用下列变量选择一组，修改 MODE 后用新目录运行。多卡需在同一节点，取 2、4 或 8 张，启动入口只执行一次。

```bash
set -euo pipefail
export H=/absolute/path/to/robot-data
export ROBOT_EXPERIMENTS_HOME="$H"
export PY="$H/envs/policy/bin/python"
export N=8 MODE=dense  # pixel / sparse / dense
export RUN="query-control-vjepa21-${MODE}-s42"
export CFG="resolved/${RUN}.yaml"
if [[ "$MODE" != pixel ]]; then
  # 共享盘只准备一次。正式训练入口会把 $H/models/vjepa2 加入工作进程的导入路径。
  mkdir -p "$H/models"
  export VJEPA_WEIGHTS="$H/models/vjepa2_1_vitb_dist_vitG_384.pt"
  export JEPA_SRC="$H/models/vjepa2"
  export JEPA_REV=204698b45b3712590f06245fbfba32d3be539812
  "$PY" -m pip install --no-deps timm==1.0.19
  if [[ ! -d "$JEPA_SRC" ]]; then
    git clone --filter=blob:none --no-checkout https://github.com/facebookresearch/vjepa2.git "$JEPA_SRC"
    git -C "$JEPA_SRC" checkout --detach "$JEPA_REV"
  fi
  test "$(git -C "$JEPA_SRC" rev-parse HEAD)" = "$JEPA_REV"
  export PYTHONPATH="$JEPA_SRC${PYTHONPATH:+:$PYTHONPATH}"
  if [[ ! -f "$VJEPA_WEIGHTS" ]]; then
    curl -fL --retry 3 https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt -o "$VJEPA_WEIGHTS.tmp"
    mv "$VJEPA_WEIGHTS.tmp" "$VJEPA_WEIGHTS"
  fi
else
  unset VJEPA_WEIGHTS
fi
"$PY" -B -m unittest discover -s tests -p test_future_controls.py -v
"$PY" -B -m unittest discover -s tests -p test_g2.py -v
```

教师在启动时验证 158 个 EMA 张量的名称与内容指纹，只映射官方权重的编码器部分。CPU 单测会检查真实末帧扰动、双帧反转响应和无效片段屏蔽。

可选的 CPU 集成检查使用从第 0 帧开始的 20 Hz 示范。至少有 51 个有效帧。在已准备好视频教师的环境运行。下方命令取与仓库回执一致的 NVIDIA 示范，需 pyarrow 和 huggingface_hub。若使用解出的 `ema.safetensors` 做 CPU 检查，可以把 `--weights` 指向它。正式入口使用上方指定的完整官方 .pt。

```bash
"$PY" -B experiments/exp002_cross_vla/prepare_smoke.py --home "$H/fixtures/g2" --controls
"$PY" -B experiments/exp002_query_fixed/check_controls.py \
  --prefix "$H/fixtures/g2/original/6664" --metadata "$H/fixtures/g2/controls_6664.json" \
  --weights "$VJEPA_WEIGHTS" --output /tmp/controls-cpu.json
```

该检查使用小型随机初始化的 Gemma、SigLIP 学生，固定模拟指令 token 和零填充的原始动作。验证两帧取样、真实冻结教师、动作初始一致性、辅助梯度、一次 AdamW 更新、safetensors 严格重载与移除头后推理。没有使用完整的预训练策略，不能推断正式性能。

## 多卡门禁与正式训练

每组先完成两次独立启动。要求第二次从 step 2 恢复到 3，且在日志看到 next sample 对应 192 个窗口。监督形式不同，禁止三组交叉续训。视频教师为固定外部权重，恢复时重新加载同一文件并核对身份；三组都不使用旧 G8 的教师 EMA 断点。

```bash
for STEP in 2 3; do
  "$PY" scripts/configure.py --variant query_fixed --future-control "$MODE" \
    --home "$H" --gpus "$N" --run-id "${RUN}-smoke" --smoke --stop "$STEP" \
    --out "resolved/${RUN}-smoke${STEP}.yaml"
done
"$PY" scripts/train.py --config "resolved/${RUN}-smoke2.yaml"
"$PY" scripts/train.py --config "resolved/${RUN}-smoke3.yaml" --resume
```

确认门禁通过后，另用干净的正式目录。已生成配置时跳过生成步骤。恢复复用原配置和相同的卡数。每卡微批固定 8，2 / 4 / 8 卡分别累积 4 / 2 / 1 次。若采用旧八卡的第二组 Query 初始化顺序，所有 configure 命令统一加 `--control-init before-time-mlp` 并换 run-id。下方手工流程和五组交接中的封装入口二选一，避免重复提交。

```bash
"$PY" scripts/configure.py --variant query_fixed --future-control "$MODE" \
  --home "$H" --gpus "$N" --run-id "$RUN" --out "$CFG"
"$PY" scripts/train.py --config "$CFG" --dry-run
"$PY" scripts/train_or_resume.py --config "$CFG"
```

## 效率统计与评测

- 使用同一硬件、数据源、global batch 和前缀长度。对照原版双开使用本分支的 `--g2`，不换成只有 64 个查询的 G8。每组在 `$H/runs/$RUN/foresight_metrics.jsonl` 记录动作损失、辅助项、有效比例、数据等待和显存。视频组计数单位是完整视角片段，Pixel 的单位是图像。
- 使用预热后完整的日志区间。以总窗口数除以各段 `interval_wall_s` 之和计算吞吐。分开报告 `interval_data_s`、`peak_allocated_gib`、`peak_reserved_gib` 和存档耗时。区间在保存时重置，峰值是日志进程截至当时的累计峰值。每个窗口最多 6/150 张真实未来图，在日志步记录实际用于教师的真实图数 `teacher_frames` 与视频 token 数 `video_tokens`。不要用帧数直接推算 FLOPs 或耗时。
- 推理使用仓库原 `query_fixed` 的 [固定场景评测入口](../../docs/ASTRA_FIXED_SCENES.zh-CN.md)，传各自训练配置和 `$H/runs/$RUN/checkpoints/steps_70000_model.safetensors`。相同输入协议下比较成功率和重规划 P50/P95。模型内部只保留 Query，未来监督相关的计算量仅用于训练。
