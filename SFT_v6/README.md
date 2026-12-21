# SFT_v6 · Event 数据、训练、推理与离线回放

[研究计划](plan/README.md) 的 P2 已完成短窗口、实例采样和边界标签生成。已用 CPU 核对 8 条训练录像和 2 条验证录像。这里的 E00、E02 等名称表示窗口参数，未运行这些模型实验。P3 已在 gput063 用两张 L40S 加载真实 32B 并进行固定窗训练，见 [GPU 验收](plan/p3.md)。P4 已完成代码和 CPU 检查，仍待正式 32B Event checkpoint 验收。[P5](plan/p5.md) 已接入离线评估、校准、难负样本挖掘、选模和合并导出。

## 第六版第一批修复

[修复计划](plan/v6_1_repair_plan.md)与[复查结果及使用说明](plan/v6_1_repair_report.md)记录 R1–R4 的行为变化。下方各步的旧日志保留为历史对照。当前统一时间网格、整轮损失归一化、嵌套分折和来源检查以修复报告为准。

## P5 · Event 离线评估与选模

[运行命令、指标定义和验收范围](plan/p5.md) · [评估配置](configs/p5_evaluation.yaml) · [阈值搜索配置](configs/p5_calibration.yaml) · [难负样本配置](configs/p5_mining.yaml)

已有下方 P4 示例的 `RESULTS/validation` 原始存档后，在仓库根目录运行以下命令。每轮使用独立的输出目录。评估会核对清单、模型来源和视频时间戳，不会重新运行模型。

```bash
.venv/bin/python -B -m SFT_v6.evaluate --input "$RESULTS/validation" \
  --out "$RUN/evaluation/epoch-$EPOCH"
.venv/bin/python -B -m SFT_v6.select_best --reports "$RUN"/evaluation/epoch-* \
  --out "$RUN/selection"
```

- [评估](evaluate.py)按录像、手和 Event 类别匹配。结果目录中先看 `report.md`、`metrics.json`、`false_positives.csv` 和 `false_negatives.csv`。
- [选模](select_best.py)比较同一运行中各轮完整验证结果，按交并比至少 0.5 时的微平均 F1（精确率与召回率的调和平均数）优先排序。保留 `selection/best_event.json`、解码配置和同目录的 `decoder_provenance.json`（解码配置来源记录）。选模前重新核对配置、提示词和所有推理权重。
- [正式校准](calibrate.py)使用训练集内的 Event 折外预测。验证集扫描仅供诊断。[挖掘](mine.py)只使用训练录像，难负样本采样默认关闭。[合并导出](export.py)必须有匹配的 Stage 预测。
- [测试记录](../output/joint_sft_v6/p5_cpu/unittest.log)共 114 项通过。[理想输入检查](../output/joint_sft_v6/p5_cpu/verified/inspection.json)验证真实时间轴上的区间还原。正式 32B Event 模型成绩尚待实测。

## P4 · Event 推理与离线回放

[实施和验收记录](plan/p4.md)包含原始字段、解码规则与测试范围。P4 读取 P3 Event checkpoint（模型检查点），按训练配置扫描整条录像。默认局部窗 2 秒、每秒 60 帧、每 0.1 秒查询一次。推理不读取 Event 标注，不使用补样、重复采样、Stage 随机丢弃或随机偏移。

在仓库根目录运行。以下命令中的 `RUN`、`EPOCH`、`VIDEO` 分别指已有 P3 运行目录、轮次编号和视频路径。P3 运行目录需要保留 `config.json`、`prompt.yaml` 和 `checkpoints/epoch-轮次`。每次指定新的输出目录。

```bash
CHECKPOINT="$RUN/checkpoints/epoch-$EPOCH"
RESULTS="output/joint_sft_v6/predictions/$(basename "$RUN")/epoch-$EPOCH"

# 单条录像。对 left.mp4 默认取父目录名作为录像编号，可用 --recording-id 指定。
.venv/bin/python -B -m SFT_v6.predict --checkpoint "$CHECKPOINT" \
  --video "$VIDEO" --out "$RESULTS/single"

# 验证集。使用 Stage 输入的模型需同时传入 --stage-cache "$STAGE_CACHE"。
.venv/bin/python -B -m SFT_v6.predict --checkpoint "$CHECKPOINT" \
  --manifest output/joint_sft_v6/manifest.json --split val --out "$RESULTS/validation"

# 复核默认解码的存档，随后在 CPU（中央处理器）上运行中点基线。
.venv/bin/python -B -m SFT_v6.inspect_p4 --input "$RESULTS/validation"
.venv/bin/python -B -m SFT_v6.replay --input "$RESULTS/validation" \
  --decoder SFT_v6/configs/p4_baseline.yaml --out "$RESULTS/midpoint"
```

- **Stage 来源**　`stage.mode: none` 可直接推理。此时额外传入的 Stage 缓存只提供诊断信息。`predicted` 和 `shuffled` 要求通过 `--stage-cache` 指定 P1 缓存根目录，可重复传入。每条录像恰好匹配一个缓存。单视频及验证、测试录像要求留出预测（`held_out`），训练录像通过 `--manifest ... --split train` 使用折外预测（`oof`）。检查录像编号、视频摘要、帧率和源时间轴。P1 构建器默认只处理训练和验证录像。只有显式指定 `--final-test --splits test` 才处理测试录像。按折训练的 P3 模型在其外折验证时使用对应折的 Stage 缓存。
- **解码**　[默认配置](configs/p4_decoder.yaml)使用 0.50/0.30 双阈值，保留单峰，结合跨窗状态、边界热图和距离回归。[基线配置](configs/p4_baseline.yaml)使用 0.50 单阈值和中点边界。两者均可独立回放。阈值尚未在 P5 校准。
- **输出**　每条录像一个子目录。`events.json` 为双手 Event 标注格式，`event_segments.json` 给出命名区间的置信度、端点依据及窗口来源。`query_predictions.npz` 保存全部模型分数。回放支持单条录像目录或它的直接父目录，输出放在原目录之外。只需原始存档、NumPy 和 PyYAML，无需模型、视频、Stage 缓存或真实标注。

## P3 实施和验收

**真实 32B 双卡验收**　[逐项状态](plan/p3.md)和[训练记录](../output/joint_sft_v6/p3_gpu_4451285/train/training.log)覆盖固定窗口诊断。固定窗检查点只用于验收，不参与正式选模。下表保留早期 CPU 验证记录。

|已执行的检查|结果和范围|
|---|---|
|[自动测试日志](../output/joint_sft_v6/p3_cpu/unittest.log)|58 项通过，包含原有 35 项。新测试覆盖 Event 输出、可见端点掩码、空监督、双手方向、Stage 缺失与扰动、缓存、训练及续训|
|[真实数据预处理](../output/joint_sft_v6/p3_cpu/report.json)|录像 `35892_1` 的 8 个固定窗中有 4 个正窗、4 个背景窗。每窗 120 帧，10 个查询，30 个读出位置。使用本地 32B 分词器和视频处理器，核对 384 个 Stage LoRA（低秩适配）张量的名称和形状|
|[缩小模型](test/tiny.py)及[训练测试](test/test_train.py)|用本地 SALMONN 模型类构建随机初始化的两层语言模型。真实视频集成测试用 64×64、每秒 4 帧，跑完 8 窗、两次优化器更新、固定窗指标、日志及临时存档。另测恢复模型、优化器、调度器和随机数状态|
|[双进程测试](../output/joint_sft_v6/p3_cpu/ddp.log)|两个 CPU 进程通过 Gloo 通信后端执行两次更新。两边的方向分类头均发生变化且权重完全一致。这项检查只覆盖 CPU 数据并行|

### 复核 CPU 结果

在仓库根目录运行。测试使用本地 Python 环境、模型配置、分词器和视频处理器，真实数据检查还需要训练录像和现有 Stage adapter（适配器）。`inspect_p3` 不写入模型目录。省略 `--out` 只打印报告，指定时要求新目录。

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python -B -m unittest discover -s SFT_v6/test -v
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python -B -m SFT_v6.inspect_p3
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo .venv/bin/python -B -m SFT_v6.test.check_ddp_cpu
```

### 模型和输入

- [视频处理](video_processor.py)直接读取 P2 选择的源帧，关闭二次采样。每路单独补齐双帧，给每个视觉块标出视图、源帧号和秒数。单次前向使用一个完整窗口，查询数量可变。数据集为时间损失补充 `queries.frame_seconds`，为旧回归补充 `window.frame_count`。时间交并比使用查询处一帧时长计入闭区间末帧，对变帧率视频为近似。
- [默认配置](configs/p3_event_32b.yaml)的局部窗口为 2 秒、60 FPS（每秒 60 帧）、1 秒核心区、每 0.1 秒查询一次。局部参数由 `window` 控制。[其他视图](multiscale.py)可分别开启 `visual_context.temporal`、`historical` 和 `global` 的 `enabled`。全局视图按整条录像时间均匀取最多 16 个不同源帧，历史视图在片头按可用时长截断。
- [模型](event_model.py)每个时间点读出左右手和双手三个状态。[预测头](event_heads.py)返回按 `EVENTS` 排序的 `probabilities[查询, 手, 9]`。七类独立预测，`handover_l_r` 与 `handover_r_l` 共享方向。未配对或冲突时仅对相关位置启用单手备用监督。推理策略由全局配置决定，`independent_handover: true` 会在整次训练和推理中使用单手分支，需独立训练。
- [损失](event_loss.py)包含独立分类和方向分类，以及权重分别为 0.5、0.5、0.25、0.25 的边界热图、可见距离、跨窗状态、时间交并比损失。距离单位为秒。Stage 不参与损失。[旧版对照](legacy_event.py)通过 `legacy: true` 启用，配套旧采样、N/Y（未发生／发生）词表投影和源帧回归，只用局部视频。对照实验需另行对齐更新数。
- [Stage 融合](context_encoder.py)默认 `stage.mode: none`。设为 `predicted` 时，在 `stage.caches` 列出覆盖训练录像的四个折外预测缓存目录。`text` 和 `numeric` 可分别开启。两路共享整窗随机丢弃和时间偏移，缺失时门控贡献为零。`shuffled` 把 Stage 查询在同一录像内循环平移半条录像做时间错配对照。真实折外预测尚未生成，当前用模拟上下文验证。Stage 初始化和 Stage 上下文是两个独立开关。
- [视觉缓存](visual_cache.py)默认关闭。配置 `cache.ram_mb` 控制内存上限，`cache.directory` 开启磁盘缓存。只保存冻结视觉特征及多层特征。磁盘目录没有自动清理，启用前需核算空间。

### 双卡训练与推理

32B 默认使用 `model_parallel_gpus: 2`。分配两张可见 GPU 后，用一个 Python 进程启动。单个模型的前 29 层在逻辑 GPU 0，后 35 层在 GPU 1。视觉编码器、最终归一化和预测头留在 GPU 0。每个窗口依次经过两卡，梯度沿相反方向传播。两卡分担同一窗口，有效批量仍按单进程计算。

[验证和测试](predict.py)从训练配置读取卡数，沿用同一加载函数，入口设备为 `cuda:0`。双卡模式会拒绝设备数不符或多进程启动。需要单卡或传统 DDP（每卡完整模型）时显式设置 `model_parallel_gpus: 1`，每卡须能容纳完整基座和激活。使用 Slurm 时保留分配的设备映射。

以下命令在新目录复核第一条训练录像的 8 个固定窗口，可用 `--recording` 选择其他训练录像。缓存上限 2048 MiB，分配在主机内存。

```bash
.venv/bin/python -B -m SFT_v6.train --config SFT_v6/configs/p3_smoke.yaml \
  --out output/joint_sft_v6/p3_smoke_32b --epochs 5
```

查看 `training.log` 的梯度、显存和缓存计数，`timing-N.json` 的训练吞吐，以及 `fixed-N.json` 的同窗正负概率、端点误差和跨窗判断准确率。固定窗检查独立于正式实例采样预算。

[训练入口](train.py)支持 `--base` 原始基座或 `--init-adapter` 指定 Stage LoRA。主清单默认解析 32B（约 320 亿参数）、8 FPS（每秒 8 帧）Stage 的最佳检查点，本次核对为第 4 轮。折内运行使用 `--base`，或配置 `stage_init_epoch` 并直接指定本折对应的轮次目录。双卡模型并行时同一检查点保存两张卡的随机数状态。每轮写入 [Event 检查点](checkpoint.py)。`--resume` 从同目录最近完整轮次恢复，要求配置、目标总轮数、数据清单和进程数一致。Stage 仅记录引用。P4 负责解码，P5 负责正式评估和选模。


## P2 检查结果

[完整报告](../output/joint_sft_v6/p2/report.md) · [六组配置](../output/joint_sft_v6/p2/comparison.csv) · [逐窗口](../output/joint_sft_v6/p2/window_statistics.csv) · [逐事件](../output/joint_sft_v6/p2/event_coverage.csv) · [端点可见性](../output/joint_sft_v6/p2/boundary_visibility.csv)

|时间网格|训练覆盖（按手）|验证覆盖（按手）|训练查询数|验证查询数|
|---|---:|---:|---:|---:|
|每 0.25 秒一次|191 / 192|99 / 99|10,676|3,080|
|每 0.1 秒一次|192 / 192|99 / 99|26,685|7,698|

覆盖指至少一个规则查询落入标注段，无补样。0.25 秒网格漏掉训练录像 `23252_0` 右手第 17366–17377 帧的 `PSM hit ECM`，约 0.20 秒。验证集两种网格均覆盖全部事件，单凭覆盖无法推断模型召回率。

- 2 秒 × 60 FPS、0.1 秒查询时，规则网格训练集有 5,801 个正查询位置（按手和类计）。其中 669 个看见两端，1,003 个只看见起点，1,089 个只看见终点，3,040 个均不可见。P3 计算距离损失时须分别使用两端掩码。
- [修复前采样模拟](../output/joint_sft_v6/p2/sampling_summary.json) 使用种子 2025、第 0 轮。2,671 窗中 1,202 正窗、1,469 背景窗，覆盖全部 177 个训练物理实例。实际正分类位置为 12,664 / 480,330（2.64%）。[逐实例次数](../output/joint_sft_v6/p2/instance_sampling.csv)同时列出主采样次数和连带出现次数。
- [双手配对](../output/joint_sft_v6/p2/handover_pairs.csv)在训练和验证中各有 15 次交接，无未配对标注。每条录像抽取中间一个窗口，对比批量解码与单帧读取在首、中、末三个位置上的像素，30 次一致。[帧号及查询样例](../output/joint_sft_v6/p2/examples.json)
- 单独以 `legacy=True` 核对旧训练策略。4 秒、60 FPS、查询间隔 0.25 秒、正窗比例 50% 时得到 4,246 窗，其中 2,123 个正窗，与历史计数一致。改为 45% 正窗后，0.1 秒查询得到 3,810 窗，0.25 秒查询得到 3,860 窗。E02d 对照需要控制训练更新数。

### 如何复核

在仓库根目录执行，输出路径需为新目录。检查脚本从清单选择 train、val，读取真实 PTS（源帧显示时间戳），不解码测试录像，不加载模型。P2 完成时共有 35 项测试，包括原有 14 项。

```bash
.venv/bin/python -B -m unittest discover -s SFT_v6/test -v
.venv/bin/python -B -m SFT_v6.inspect_p2 --out output/joint_sft_v6/p2_recheck --seed 2025
```

### 数据接口

[windows.py](windows.py) 只接收时间轴和配置。[event_dataset.py](event_dataset.py) 分离模型输入 `inputs`、监督 `targets` 与训练采样记录 `sampling`。调用方只向模型提供输入。视频帧按需解码，默认宽 256、高 192。可复用同一录像的 reader 和已核验的时间轴，避免逐窗打开文件。

```python
from SFT_v6.event_dataset import EventDataset, open_video
from SFT_v6.joint_data import OUTPUT, load_manifest
from SFT_v6.sampler import SamplingConfig
from SFT_v6.windows import WindowConfig

rows = load_manifest(OUTPUT / 'manifest.json')['recordings']
train = [r for r in rows if r['split'] == 'train']
config = WindowConfig(window_seconds=2, visual_fps=60, core_seconds=1, prediction_stride=.1)
ds = EventDataset(train, 'train', config, seed=2025, epoch=0)
item = ds[0]
reader = open_video(ds.videos[item['recording_id']])
rgb = ds.decode(0, reader)  # [frames, height, width, 3]
targets = item['targets']
assert targets['is_query_inside_event'].shape[1:] == (2, 9)

# E02 旧策略对照，复用上面读取的时间轴
control = EventDataset(train, 'train', config, times_by_id=ds.times,
                       legacy=True, sampling=SamplingConfig(positive_fraction=.45))
# 无标注推理只需 id、video
video = next(r for r in rows if r['split'] == 'val')
inference = EventDataset([dict(id=video['id'], video=video['video'])], 'inference', config)
```

|模式|数据来源|窗口与标签|
|---|---|---|
|`train`|训练集|固定预算，统一网格实例采样，默认关闭时间抖动，仅为漏采实例补监督|
|`grid`|训练集|规则网格，生成监督供检查|
|`validation`|验证集|先生成规则窗口，再独立生成评估标签|
|`inference`|无须标注|仅输入和录像 ID，不读取真实标签|

- 默认 `legacy=False`。E02 模型对照可用 `legacy=True` 复用 [旧采样](joint_windows.py)、按源帧序号均匀取帧和完整源帧边界标签。对照仅接受正窗口比例配置，原策略保留所有规则窗，实际总窗数会变化。训练时仍需单独对齐更新预算。检查报告中的六组均使用 P2 规则网格，未切换成旧采样策略。
- Stage 默认关闭。可传入按录像 ID 索引的 `stage_contexts`，要求 ID 和时间轴一致。训练使用 `oof`，验证使用 `held_out`。接口返回局部时间线和查询处双手预测，P3 在此基础上实现了 Stage 融合层，真实数据训练待验证。
- 源帧从 1 开始，标注含首尾帧，时间范围左闭右开。规则查询取每个时间格的中点并映射到当时显示的源帧，重复帧只归属一次。首尾移动视觉窗，核心区归属不变。末尾短格和低帧率可减少实际查询数。
- 视觉采样优先保留原生帧。若恰好多出一个边缘帧，舍去展示时间较短的边缘帧。降采样按 PTS 等时取样并去重。奇数帧重复末帧补齐双帧编码，`visual.valid_mask` 标为无效。查询在单窗内不补齐，后续组批需要屏蔽额外填充。

### 监督字段

[targets.py](targets.py) 沿用 [TRACKS](timeline.py) 和 [EVENTS](joint_data.py) 的顺序。前七个字段均为 `[查询数, 2, 9]`。完整默认窗通常为 120 个有效视觉帧、10 个查询。端点距离按起止帧和查询帧各自的 PTS 计算。

|字段|含义|何时监督|
|---|---|---|
|`is_query_inside_event`|查询帧是否落在同手同类事件的闭区间内|所有有效查询|
|`event_start_proximity_score`|查询时刻与事件起点的接近程度，0–1|含边界附近的负查询|
|`event_end_proximity_score`|查询时刻与事件终点的接近程度，0–1|同上|
|`seconds_since_event_start`|从事件起点到当前查询已经过去多少秒|正查询且起点可见|
|`seconds_until_event_end`|从当前查询到事件终点还剩多少秒|正查询且终点可见|
|`event_start_in_visual_window`|所属事件的起点帧是否在视觉窗覆盖的源帧范围内|正查询|
|`event_end_in_visual_window`|所属事件的终点帧是否在视觉窗覆盖的源帧范围内|正查询|

- 窗内可见只描述时间范围。实际有没有抽到该帧另见逐事件表。距离无效时填 0，须使用 `loss_mask.start_distance` 和 `loss_mask.end_distance` 区分无效值与真实零距离。两端都可见时才启用 `temporal_iou`。
- `event_continues_before_window`、`event_continues_after_window` 分别表示事件延伸到视觉窗之前、之后。两项只在正查询上有效。
- 两张边界热图分别在最近的查询达峰，等距选较早位置，使用标准差 0.05 秒的高斯软标签，在三倍标准差外截断尾部。同手同类多个边界取最大值。相邻核心区通过网格邻点共享峰值归属。
- `handover_direction` 为单独的 `[查询数]`，0 为无交接，1 为左到右，2 为右到左。仅合并同录像、同方向、同起止的两手交接。未配对或方向冲突时关闭共享方向监督，保留单手标签。`instance_id` 在每条录像内从 1 开始，0 表示背景。

### 训练采样决策

[sampler.py](sampler.py) 默认按一遍规则窗口数设置预算，正窗取 45% 四舍五入，其余从核心区与任一事件无交集的窗口中抽取。每个物理实例至少一个主采样名额。按类别实例数的平方根分配额度，类内打乱后循环抽取，支持 `natural`、`sqrt`、`uniform`。同一实例轮换取覆盖该实例的首窗、中间窗、末窗和随机窗。默认关闭抖动。启用 `sampling.jitter` 后正窗、背景窗和难负窗共用该轮的时间偏移。仅当整条录像的网格漏掉某个实例时，训练才替换最近查询以覆盖它。

单实例每轮主采样上限先取 16 次，约为这次平均 6.8 次的 2.4 倍。训练中右到左交接仅 4 个物理实例，因此总计最多 64 个主采样名额。上限不限制其他窗口中自然出现的 Event。`instance_positive_weight` 保留为采样诊断值。正式损失由[整轮归一化](loss_normalization.py)根据每项有效监督分别计数，计入连带出现的实例。每轮检查 `normalization-轮次.json`。预算不足、重复上限无法满足配额或缺少背景池时明确报错，可用 `--budget` 和 `--max-anchors` 调整。难负例默认关闭。

---

## P1 基线与 Stage 上下文（历史快照）

[研究计划](plan/README.md) 中的 P1 包含 Event 基线审计、按录像分折、Stage 预测检查和上下文接口。**P1 仅检查已有预测，未创建 Stage 缓存，未训练或调用模型。** 三种帧率通过参数显式选择，没有默认的 Stage checkpoint（模型检查点）。

### P1 当时的结果

|Stage 采样帧率|检查结果|报告|
|---|---|---|
|8 FPS（每秒 8 帧）|训练 8 条、验证 2 条均通过|[8 FPS](../output/joint_sft_v6/checks/stage_8fps.json)|
|12 FPS|训练 8 条、验证 2 条均通过|[12 FPS](../output/joint_sft_v6/checks/stage_12fps.json)|
|16 FPS|接口已支持，尚无完整预测可核验|[16 FPS](../output/joint_sft_v6/checks/stage_16fps.json)|

|Event 验证结果|命中 / 预测 / 标注|F1（精确率与召回率的调和平均数）|
|---|---:|---:|
|[v4-A](../output/joint_sft_v6/audit/v4a/epoch-3/original/report.md)|7 / 98 / 99|7.11%|
|[v4-B](../output/joint_sft_v6/audit/v4b/epoch-2/original/report.md)|3 / 59 / 99|3.80%|
|[v5 8B（约 80 亿参数），原解码](../output/joint_sft_v6/audit/v5_event_8b/epoch-3/original/report.md)|3 / 78 / 99|3.39%|
|[v5 8B，时序解码](../output/joint_sft_v6/audit/v5_event_8b/epoch-3/temporal/report.md)|3 / 38 / 99|4.38%|
|[v5 32B（约 320 亿参数），24 FPS](../output/joint_sft_v6/audit/v5_event_32b/status.json)|等待首份完整验证结果|pending（待验证）|

报告是运行当时的快照。32B Event 的初始化来自 8 FPS Stage 第 4 轮。历史表格中使用 8 FPS Stage 预测标记误报所在的 Stage，以便与 P0 对比，未向历史 Event 模型追加输入。

### P1 复核命令

使用项目 Python 3.11 环境。各模块直接复用复制到本目录的 v5 代码。保留 [v5_32b](prompts/v5_32b/) 和 [v5_8b](prompts/v5_8b/) 下的六个原始 prompt（提示词）。已有 Stage 预测使用训练时保存的旧 prompt，校验时按实际 checkpoint 的快照和哈希核对。当前 Event 32B 的配置与 [event.yaml](prompts/v5_32b/event.yaml) 一致。

### 数据清单和分折

本地已准备好 [manifest.json](../output/joint_sft_v6/manifest.json) 和[四折清单](../output/joint_sft_v6/folds/)。在新的工作区中可执行以下初始化命令。生成工具只接受尚不存在的折目录。

```bash
mkdir -p output/joint_sft_v6
cp -n output/joint_sft_v5/manifest.json output/joint_sft_v6/manifest.json
.venv/bin/python -m SFT_v6.make_folds --count 4
```

8 条训练录像按完整录像分为 4 折，另 2 条验证和 2 条测试录像不进入折。校验要求每条训练录像恰好留出一次，除划分角色外的字段全部与原始清单相同。分折清单本身不含折外预测。

### 只读检查 Stage 数据

```bash
for fps in 8 12 16; do
  .venv/bin/python -m SFT_v6.check_stage_context --fps "$fps" \
    --report "output/joint_sft_v6/checks/stage_${fps}fps.json"
done
```

只指定帧率时自动读取 `output/joint_sft_v5/p02a_32b_<fps>fps/`。可用 `--stage-run` 指定同结构的实验目录。读取视频的 PTS（Presentation Timestamp，帧显示时间戳），不解码画面。逐录像核对源帧数、查询网格、左右手类别概率、时间线覆盖、解码配置、checkpoint、prompt 和划分。省略 `--report` 只向终端输出。若训练仍在进行且尚无预测状态文件，报告为 `pending`。缺少已声明完成的预测、帧率错误或混用模型会报错。

### Event 审计

```bash
.venv/bin/python -m SFT_v6.audit \
  --run output/joint_sft_v5/event_v1_32b_24fps \
  --epoch best --split val --decoder both --stage-fps 8 \
  --out output/joint_sft_v6/audit/v5_event_32b
```

- `--epoch` 接受 `best`（读取 best_event.json）、`all` 或轮次编号。`--decoder` 接受 `original`、`temporal`、`both`。v4 仅导出原始解码。P1 仅评估验证集。
- `--stage-fps` 可选，指定后从已有 Stage 预测补充分析列，不创建缓存。缺省仅按人工标注 Stage 分析误报。
- 未生成验证结果时只写 `status.json`。训练产生结果后重新运行同一命令即可更新。无后台轮询。完整结果按轮次和解码方式分目录写入，保留各自的报告、指标和七张明细表。
- 按录像、手、类别做一对一匹配。主阈值为 IoU（Intersection over Union，时间交并比）≥ 0.5。另报告 0.1、0.3、0.7 的结果。分类 AP（Average Precision，平均精确率）按未平滑查询概率计算，同分合并。触发指真实区间内至少一个同手同类查询达到 0.5。
- 误差单位为毫秒，按录像平均源帧率换算。逐实例表的起止误差为预测减标注，汇总表为成功匹配样本的绝对误差中位数。`fragments` 统计同手同类相交预测数。每分钟误报数以录像时长为分母，两手误报相加。时长分桶先全局匹配再按标注时长统计。回放表中的 0 表示原解码，6、15、30 为允许合并的间隙帧数。

### Stage 上下文接口

[build_stage_context.py](build_stage_context.py) 是显式构建入口。仅在后续确定要保存缓存时使用，必须提供 `--fps` 和指向新目录的 `--out`。读取、审计和检查入口均不会触发构建。每个目录对应一个帧率和一套 checkpoint，保存逐录像时间线、切换点、源时间轴、查询帧号和两手的类别概率。构建时只取预测字段，真实 Stage 和 Event 标签不写入上下文。已有缓存可用检查入口的 `--cache` 参数复核。

|来源|使用条件|
|---|---|
|`none`|关闭 Stage 上下文，直接返回空值|
|`in_sample`|Stage 训练时见过的训练录像，报告中需注明可能偏乐观|
|`held_out`|Stage 训练未见的验证或测试录像。验证录像可能参与过选模|
|`oof`（Out-of-Fold，折外预测）|指定 `--splits train --fold N --stage-run <该折的checkpoints目录> --stage-epoch K`。轮次 K 需事先固定，读取该轮的验证预测，只处理第 N 折留出的录像。每折独立目录|

```python
from SFT_v6.stage_context import StageContext

# 仅演示已有缓存的查询接口
ctx = StageContext.load(cache_dir, recording_id, fps=12, source="held_out")
state = ctx.at_frame(frame=16068, hand="both")
local = ctx.get_window(start_seconds=38, end_seconds=42)
history = ctx.get_history(time_seconds=40, history_seconds=30)
changes = ctx.get_transitions(time_seconds=40, radius_seconds=2)
timeline = ctx.get_global()
```

源帧编号从 1 开始，区间含首尾。按秒查询使用左闭右开区间，越界部分裁到本录像边界。每手的 `all` 和 `combined` 分别返回当前类别、前后类别、持续时间、距最近切换点时间、类别概率和概率熵。离散类别取解码后的区间，概率按源时间线性插值，两端延用最近值。置信度为当前区间所选类别的概率。历史查询截断返回的区间，但 Stage 预测本身由离线模型生成，允许利用后续画面。

### 测试

```bash
.venv/bin/python -B -m unittest discover -s SFT_v6/test -v
```

测试用模拟数据在内存中验证三种帧率、变帧率时间轴、区间边界、读写和损坏输入。历史回归测试在临时目录中复核已有验证预测，不调用模型。
