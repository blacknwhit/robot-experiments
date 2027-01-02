# 实验总览

本文件是全仓库实验入口。**按一次研究实验管理；一次实验可以包含多组对照。** 下面的EXP编号是本仓库的管理编号，历史训练名称、原始记录编号和证据身份继续保留。

| 编号 | 实验问题 / 内容 | 内部配置 | 状态与实际结果 | 独立文档 |
|---|---|---|---|---|
| EXP-001 | 原PI0.5 RoboCasa基线 | `baseline` | 历史70k：391/2500，15.64% | [PI0.5基线](experiments/exp001_pi05_baseline/README.zh-CN.md) |
| EXP-002 | Query-FIXED未来视觉辅助监督 | `query_fixed` | 历史70k：559/2500，22.36%；当前这里记录的最佳FIXED | [Query-FIXED](experiments/exp002_query_fixed/README.zh-CN.md) |
| EXP-002 扩展 | 128Q 监督效率与跨架构迁移 | `pixel`、`sparse`、`dense`、`alpha`、`groot` | 前三组有正式训练入口，后两组仅工程短测。五组均无最终闭环分数 | [五组交接](experiments/exp002_query_fixed/FIVE.zh-CN.md) |
| EXP-003 | 3D轨迹v2：比较Query与Embedding | `query3d_v2`、`embedding3d_v2` | 历史70k：Query 373/2500（14.92%），Embedding 443/2500（17.72%） | [轨迹v2](experiments/exp003_trajectory_v2/README.zh-CN.md) |
| **EXP-004** | **本轮3D位置轨迹：监督与结构对照** | **A：`embedding3d_pos_a`；B：`embedding3d_temporal_b`；C：`query3d_temporal_c`** | **A/B已有有界GPU工程证据；C仅CPU结构/接线检查。三组尚无正式70k成绩，不宣称效果提升** | **[本次实验：资源复用→GT→三组训练→测试](experiments/exp004_trajectory_v3_abc/README.zh-CN.md)** |
| EXP-005 | PI0.5 + Pri4R论文方法迁移到RoboCasa365 | `pri4r_paper` | 单H100工程验收；8卡B8/acc1/70k远端配方已准备，未正式训练 | [8卡训练与测试](docs/ASTRA_PRI4R_8GPU_70K.zh-CN.md) · [实验记录](experiments/exp005_pri4r_paper/README.zh-CN.md) |
| EXP-007 | StreamPI 官方代码迁移至 RoboCasa365 | `streampi_official_fixed5_flush` | global128 输入逐元素一致，8 worker 供数 3.20 秒/批，实体多卡训练与恢复待验收 | [8/16 卡训练手册](experiments/exp007_streampi/TRAINING.zh-CN.md) · [方法与状态](experiments/exp007_streampi/README.zh-CN.md) |
| EXP-008 | FOCAL-VLA 子任务几何/未来运动蒸馏与语义监督 | `focalvla_robocasa365_8gpu_70k` | 两卡50步工程链路已验证；改为按需视频预取，单H100/B8完整训练A/B平均慢1.84%；全量8卡/global64/70k配方已准备，正式训练待执行 | [训练手册](docs/FOCALVLA_8GPU_TRAINING.zh-CN.md) · [实验记录](experiments/exp008_focalvla/README.zh-CN.md) |
| EXP-010 | RoboCasa365 300 任务机器人四点后缀联合去噪 | `robonly_suffix_70k` | 单 H100 同卡吞吐 1.585×，冷恢复及 2×2 工程短测通过；正式 8 卡 B8/acc1、70k 步和 2,500 局待执行 | [八卡训练与评测交接](experiments/exp010_robonly_suffix_70k/README.zh-CN.md) |
| EXP-011 | Human300 瞬时底盘系手臂四点与独立底盘位移监督 | `v1`、`base` | 单卡 10 步工程短测，8×H100 正式训练与 50 任务评测由目标集群执行 | [Astra 交接与命令](experiments/exp011_v1_human300/README.zh-CN.md) |
| EXP-011 控制分支 | Human300 动作专家逐层残差控制，手臂与底盘解耦监督对比手臂密集监督 | `ours_ELAN4D`、`ELAN4D` | 初版单 H100 短测。独立 75k 配方，目标集群验收八卡训练与 921 键评测 | [75k 训练与评测交接](experiments/exp011_elan4d_human300/README.zh-CN.md) |
| EXP-013 | RoboChallenge Table30 V2 的 ARX5 七任务，独立开关控制未来外观与 RGB 差分监督 | `both`、`change`、`base`、`appearance` | 单 H100 实权短测、确定性冷恢复通过。七任务数据、八卡 B64 与 100k 训练由目标集群验收 | [Astra 交接与启动](experiments/exp013_table30_arx5/README.zh-CN.md) |
| EXP-014 | RoboCasa365 Human300 同源图像训练对照，检验训练压缩是否放大 Long 增益 | 无损 U、整段 H.264 解码 C | 单 H100 配对训练、断点恢复和四格闭环短测通过。正式 2 × 30k 与 4,000 局待跑 | [H100 启动与验收](experiments/exp014_codec_pair/README.zh-CN.md) |

历史分数来自旧集群原协议，不是本公开代码在新集群重跑的分数；新的固定场景集合不能直接冒充旧逐场景对照。新评测须记录实际checkpoint/config/source/scene身份和每任务原始结果。

## 管理约定

1. 每次新研究实验新增`experiments/expNNN_name/`，维护自己的README、方法说明、运行状态、配置映射与结果出处，再在本表新增一行。本轮A/B/C是EXP-004的三组，不拆成三个无关联实验，也不改写EXP-001/002的结论。
2. 数据、**原始OpenPI `pi05_base`预训练权重**、norm、tokenizer、已验证环境、兼容GT和统一任务/episode种子定义按身份复用。当前评测无需PLANS。新实验不意味着重新下载/安装；“从base开始”是预训练模型微调，不是全模型随机初始化，更不是拿历史70k权重续训。
3. 各实验配置、日志、checkpoint、评测输出和发布记录独立。EXP-004使用`--home H --experiment-root E`：H是已有公共资源，E是本次实验产物根；E内部各对照组再使用独立run-id。旧实验产物保留原路径和原release，不通过文档整理搬动。
4. 公共实现仍放在`runtimes/`、`scripts/`，科学配置模板放在`configs/`，各实验文档显式映射所用版本。逻辑分离不要求复制多套相同脚本，更不能隐式改变旧模型。
5. 每次实际运行保存code commit、source manifest、解析后的完整配置、环境freeze、数据/GT/场景身份和任务/原生monitor标识。新代码不冒充旧运行release；恢复继续使用原封存组合。
6. 结果明确区分CPU检查、GPU工程验收、短训和正式benchmark。实验记录模板见[模板](experiments/TEMPLATE.zh-CN.md)。

## 公共资料

- [历史PI0.5/FIXED/v2部署参考](HANDOFF.zh-CN.md)：资源来源、旧配方和空白集群准备；不会替代各实验的独立手册。
- [固定2500回合高吞吐评测](docs/ASTRA_FIXED_SCENES.zh-CN.md)：每卡一份常驻模型，多task共用并行环境；具体checkpoint与输出目录由各实验指定。
- [多版本模型接入与选择](docs/EVALUATION_MODELS.zh-CN.md)：已登记版本、配置/权重映射、模型侧适配及各版本验证边界。
- [第三方许可证](THIRD_PARTY_NOTICES.md)、[来源记录](provenance/PORTABILITY.md)。GitHub不保存大数据、GT数组或模型权重。

本总览的评测操作说明更新于2026-10-28；实验历史结果仍保留各自日期。这不是SCO实时任务看板。


## EXP-006：C3动作条件轨迹辅助全量70k

执行入口：[ASTRA_C3_70K.zh-CN.md](docs/ASTRA_C3_70K.zh-CN.md)。复用旧armobj GT；原π0.5动作路径＋辅助GRU动作条件，8×H100 B8/acc1/global64，保留100k cosine、1000warmup并在70k停止。与原2000步8任务缓存初筛的数据范围/采样不同；不复用工程权重。当前portable版本CPU验证与实际GPU验收边界见该文档。

