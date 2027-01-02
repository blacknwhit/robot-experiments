# 128Q + G2 跨 VLA 调试版

目标是把同一种监督接到两种不同动作解码器上。只实现双开版，在开发机做有界工程短测。结果见 [RESULTS.md](RESULTS.md)。

[五组实验交接](../exp002_query_fixed/FIVE.zh-CN.md) · [已验收的 Alpha 回执](validation/alpha_smoke.json) · [GR00T 回执](validation/groot_smoke.json)

## Astra 单卡复现

使用 Linux 和一张空闲 H100 80GB。两个进程依次运行。源码、权重和输入都先准备在本地，运行时离线。此处的 4 步训练用于检查前向、反向、更新和推理。没有 Human300 全量多卡训练、续训或闭环调度入口。

### 1. 环境

准备两个独立的 Python 3.11 环境，使用 PyTorch 2.7.1+cu128、torchvision 0.22.1 和对应 cuDNN 9.7.1。公共包包括 numpy、Pillow、safetensors、pyarrow、opencv-python-headless、accelerate、huggingface_hub。Alpha 用 Transformers 4.57.1。GR00T 用 Transformers 4.51.3、peft 0.17.0、diffusers 0.30.2 及下列固定版仓库的依赖，包含与当前 Torch 匹配的 flash-attn 扩展。请保留同版 torch / torchvision，避免直接装上游 base extra 降级。不要在这两个环境中打 π0.5 的 Transformers 覆盖补丁。

以下命令从仓库根目录执行。替换路径，`CROSS_HOME` 使用单独目录。下载前按上游条款准备数据访问权限，离线集群可在联网机上准备后复制。

```bash
set -euo pipefail
export CROSS_HOME=/absolute/path/to/cross-g2
export H=/absolute/path/to/robot-data
export CROSS_RESULTS="$CROSS_HOME/results-01"
export A=/absolute/path/to/env-alpha/bin/python
export G=/absolute/path/to/env-groot/bin/python
export E=experiments/exp002_cross_vla
export GROOT_SRC="$CROSS_HOME/Isaac-GR00T"
mkdir -p "$CROSS_HOME"
git clone --filter=blob:none --no-checkout https://github.com/robocasa-benchmark/Isaac-GR00T.git "$GROOT_SRC"
git -C "$GROOT_SRC" checkout --detach 9d7d7a9eb7ad30bd8ce30448d9ab53a918b45b10
for py in "$A" "$G"; do
  "$py" -c 'import torch, transformers; print(torch.__version__,torch.backends.cudnn.version(),transformers.__version__,torch.cuda.get_device_name())'
done
```

若系统优先加载了旧 cuDNN，在执行 Python 前把该环境的 `site-packages/nvidia/cudnn/lib` 放在进程的 `LD_LIBRARY_PATH` 首位。使用由源代码目录提供的额外依赖时，设置 `CROSS_EXTRA_PATH`，不要指向其它 VLA 的 Transformers 补丁目录。

### 2. 模型和输入

- `$CROSS_HOME/teacher/model.safetensors` 使用 [原版 G2](../exp002_query_fixed/G2.zh-CN.md) 的干净 `pi05_base_pytorch`，只加载视觉塔。此处可用只读软链接。
- `$CROSS_HOME/alpha/` 放 [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) 完整快照。原调试环境没有记录此快照的提交号，请在目标集群记录实际 revision。残差 MLP 取自 [StarVLA-α 360f591](https://github.com/starVLA/starVLA-alpha/tree/360f591b746dd500ceeb5bf34fe8779b5f30c889)，[源码及许可](vendor/alpha/)随仓库提供。
- `$CROSS_HOME/groot/` 直接放 [PandaOmron checkpoint-120000](https://huggingface.co/robocasa/robocasa365_checkpoints/tree/c484448aba1a9b60a04c9b0ca117241518ea69f3/gr00t_n1-5/multitask_learning/checkpoint-120000) 目录下的内容，保留 `experiment_cfg/metadata.json`。动作宽度为 12。

```bash
# 在已按基础手册准备 π0.5 的目标机，先指定 H 为资源根目录。
ln -s "$H/models/pi05_base_pytorch" "$CROSS_HOME/teacher"
"$A" - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download, model_info
home=Path(os.environ["CROSS_HOME"])
name="Qwen/Qwen3-VL-4B-Instruct"
rev=model_info(name).sha
print("Qwen snapshot",rev)
snapshot_download(name,revision=rev,local_dir=home/"alpha")
sub="gr00t_n1-5/multitask_learning/checkpoint-120000"
base=snapshot_download("robocasa/robocasa365_checkpoints",
    revision="c484448aba1a9b60a04c9b0ca117241518ea69f3",
    allow_patterns=[sub+"/config.json",sub+"/model*.safetensors*",
                    sub+"/experiment_cfg/metadata.json"])
(home/"groot").symlink_to(Path(base)/sub,target_is_directory=True)
PY
"$A" "$E/prepare_smoke.py" --home "$CROSS_HOME"
CROSS_HOME="$CROSS_HOME" "$A" -B "$E/check_cpu.py"
```

[样本清单](sources.json)只含相对来源和摘要。脚本从 NVIDIA 公开仓库取得 4 条真实示范的三路视频与数值表，按 [panel.json](panel.json) 选取固定窗口。已有相同命名和内容的扁平样本目录可加 `--local /path/to/files`。可另加 `--controls` 单独取 6664 示例，供 π0.5 小模型集成测试使用。CPU 检查只用缩小的注意力和 MLP，不能替代下列 H100 验收。

### 3. 训练短测

```bash
PY="$A" bash "$E/run.sh" alpha
PY="$G" bash "$E/run.sh" groot
"$A" "$E/check_pair.py" "$CROSS_RESULTS"
```

要求两个命令都退出 0，两个 `*_smoke.json` 均记录 `accepted=true`，联合检查打印 `PAIR_ACCEPTED`。重测请选新的 `CROSS_RESULTS`。如果教师摘要不同，先核查输入图像、动作、视觉塔指纹和实际加载的 cuDNN，再比较目标。首步两项辅助权重都为零，另有满系数梯度检查。输出和训练步骤见 [smoke.py](smoke.py)。

## 共同实现

- [human300.py](human300.py) 直接调用原 G2 的 `resolve_targets`、`read_video_targets`、`resize_with_pad` 和 `preprocess_pair`。对同一相机，当前和两个未来时刻共享几何、颜色参数。相机顺序固定为左、腕、右。输入是 20 Hz Human300 示范，按实际时间戳和有效位读取。动作取 t 起 16 步，原始列重排为 [5…11,0…4]。
- [g2.py](g2.py) 共用两组连续的可学习向量，各 64 个、正态初始化标准差 0.02，直接插入视觉与文本嵌入之后，不通过 tokenizer。保留当前观测原生因果掩码，每组可读观测和整组自身，不能读取另一组或动作。
- 监督来自动作头之前的语言主干输出。原 G2 的训练专用 FutureDecoder 在每组 64 个输出上独立做 LayerNorm、Linear、GELU 和多头投影，再把 8×8 网格双线性上采样到 16×16。外观用六个头预测 t+25 与 t+50 的三视角特征，变化用三个头预测相同视角的有符号图像差特征。RGB 归一为 [−1,1] 后先取 0.5×(RGB50−RGB25) 再编码。每次只给学生当前图和指令，GR00T 的状态另走动作头。
- 教师复用干净 π0.5 初始 SigLIP，权重冻结，patch 特征为 256×1152。按原 OpenPI 逻辑以 FP32 计算 patch 和位置嵌入，在第一层前转 BF16。两个学生的 Transformers 版本不同，原验收统一使用 cuDNN 9.7.1。便携入口继承本机动态库，请先检查实际加载版本。
- 以有效图为单位计算 patch 平均余弦距离。差分需要两帧都有效。总损失为原生动作损失 + min(完整优化步数 / 1000, 1) × (0.10 × 外观损失 + 0.05 × 差分损失)。若使用多微批累积，调用方应传入整个优化步全 rank 的两个有效图总数 counts，以及累积次数 accumulation，并对累积梯度取平均。
- `model.eval().predict(current, language, state)` 只接收当前观测。保留两组 Query，跳过两个未来解码器，教师对象在模型外。current 为 uint8 NumPy 数组 [B,3,224,224,3]，language 为 B 条文本，state 为原始 [B,16] Tensor。输出指令 [B,16,12]，这里不包含仿真控制限幅或闭环执行。

## 两处架构适配

| | [StarVLA-α](alpha.py) | [GR00T N1.5](n1.py) |
|---|---|---|
| 初始化 | Qwen3-VL-4B-Instruct 加新建原生残差 MLP | RoboCasa365 多任务 checkpoint-120000 |
| 原生读取 | 16 个动作占位符读取两组 Query，再经上游 MLP 预测动作，masked L1 | Eagle 第 12 层将 128 个输出并入 DiT 条件序列，沿用自己的状态编码、原有 future tokens、动作流匹配和 4 步采样 |
| 位置 | 物理顺序为观测、外观、差分、动作。相对观测末尾，RoPE 编号依次给外观 0–63、动作 64–79、差分 80–143 | 语言流尾部连续两组 Query，动作有独立 DiT 位置体系 |
| 训练 | VLM 和 MLP 都更新，Qwen 保留 DeepStack | 保留 checkpoint 的训练范围，冻结语言层权重，允许梯度穿过它，更新视觉侧与动作专家。Beta 采样器用 FP32，分布参数取原配置 |

两边采用 SDPA 支持四维可见性掩码，注入只在当前前向的 embedding 边界生效。GR00T 先按相机名恢复其视频顺序，用共享增强代替原生前五个视频变换，保留其余原生状态和动作处理。不同初始化、动作损失及预训练经历使两个数值不可直接比较。
