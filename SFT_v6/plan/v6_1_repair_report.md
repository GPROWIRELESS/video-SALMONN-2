# SFT_v6.1 第一批修复与复查结果

SFT（Supervised Fine-Tuning，监督微调）第六版的 [R1–R4 修复计划](v6_1_repair_plan.md) 对应 [CPU 审查](CPU_REVIEW.md) 中的采样、损失、来源隔离和流程错误。**133 项测试通过，真实训练录像的 177 个 Event 实例连续三轮全部覆盖。** 本轮只用 CPU（中央处理器），屏蔽 GPU（图形处理器）。保留 Stage 模型、九类 Event、原数据划分和旧版对照。R5–R7 留待后续。

没有加载 32B（约 320 亿参数）基座权重、启动正式训练或使用真实测试集。尚无真实折外模型和缓存。以下计数验证数据与代码行为，无法据此估计模型精确率、召回率或每分钟误报数。

## R1　消除由正窗生成方式造成的时间偏移

[采样器](../sampler.py)先按录像生成规则查询网格，再为每个物理实例选择覆盖它的首窗、中间窗、末窗或随机窗。保留 45% 正窗预算、类别分配和每实例上限。两手同时标注的同方向、同起止交接算一个物理实例。

- 默认局部窗 2 秒、每秒 60 帧，核心区 1 秒、查询间隔 0.1 秒。验证和推理网格未变。
- 默认关闭 `sampling.jitter`。启用时每轮产生一个公共查询相位。若偏移改变核心区编号或漏掉原本覆盖的实例，该录像的全部类别共同回到原网格。难负例仍按原网格核对来源帧，并在实际窗口上复核安全距离。
- 仅整条录像网格均未覆盖某实例时，训练才把其所在窗最近的查询替换为实例内帧，保持查询数。极慢视频若该核心区没有独立查询，则单独补一个查询。背景窗始终排除与任一标注相交的核心区。

按审查脚本的规则，若首查询时间在当前秒内偏离 50 毫秒超过 20 毫秒，就猜测该窗为正。种子为 2025，正负依据实际查询标签划分。

|集合|修复前被识别的正窗|修复后被识别的正窗|修复后背景误判|补查询窗|
|---|---:|---:|---:|---:|
|训练第 1 轮|1,145 / 1,202|0 / 1,202|0 / 1,469|0|
|训练第 2 轮|1,156 / 1,202|0 / 1,202|0 / 1,469|0|
|训练第 3 轮|1,164 / 1,202|0 / 1,202|0 / 1,469|0|
|验证|0 / 234|0 / 234|0 / 536|0|

[无画面诊断](../../output/joint_sft_v6/v6_1_cpu_review/p2/query_features.json)还比较正负窗的特征分布。总变差距离为两个归一化直方图逐项绝对差之和的一半，0 表示相同，1 表示完全分离。首轮首查询毫秒数、首帧号在一秒内的余数、查询数分别为 0.10479、0.02178、0.00272，验证集分别为 0.17454、0.00187、0.00373。原先的偏移规则已失效，个别特征仍有分布差异，不能断言所有时间线索均已消除。

## R2　按整轮有效监督分配实例权重

[归一化](../loss_normalization.py)在进程分片、尾部补齐之前遍历本轮样本标签。按录像编号和实例编号共同计数。每项损失分别统计有监督的实例数及各实例的有效位置数。正位置的权重等于该项正样本份额除以有监督的实例数，再除以该实例的有效位置数。背景位置平分剩余份额。缺少一组时，另一组使用全部份额。无有效监督的项贡献为零。

|监督项|处理方法|
|---|---|
|独立分类、共享交接方向、回退分类|分别统计。共享方向每个查询只算一次。方向冲突或未配对时转为单手监督。|
|起点和终点热图|分别记录软标签所属实例。区间外的非零尾部也归入该实例。多个边界重叠时归给得分最高者。|
|起点距离、终点距离|只使用对应端点在视觉窗内的正查询。|
|跨窗状态、时间交并比|前者使用全部正查询，后者要求两个端点都可见。首轮分别有 177 和 91 个合格实例。|

[训练配置](../configs/p3_event_32b.yaml)中 `loss_positive_fraction` 控制损失份额，和 45% 正窗比例分开。独立分类 `single` 暂取 0.024，共享方向 `direction` 暂取 0.054，依据是首轮实际位置占比 8,867 / 373,702 和 1,445 / 26,693。此选择用于保持原有数量级，尚未验证其对误报的影响。回退分类和两张热图默认使用当轮有效位置的正样本占比，也可分别配置 `fallback`、`start_heat` 和 `end_heat`。

[训练循环](../train.py)按优化器更新次数和进程数补偿平均操作。末尾用于同步的重复样本权重为零。每轮输出 `normalization-轮次.json`。旧版对照保留原损失。

- [首轮实测](../../output/joint_sft_v6/v6_1_cpu_review/epochs/weights-1.json)中，跨窗状态项每实例累计系数从 3.08–13.75 变为 0.0056497166–0.0056497181，约等于 1/177。最大值与最小值之比从 4.46 降至约 1.00。系数相等不保证各实例的实际梯度相等。
- [回归测试](../test/test_loss_normalization.py)比较同一输入复制 1、5、10 次的损失和梯度，并检查可见端点、同编号不同录像、补齐及不完整累积批次。[双进程检查](../../output/joint_sft_v6/v6_1_cpu_review/ddp.log)用 Gloo（进程通信后端）完成两次更新，两边方向头权重逐值一致。

## R3　阻止留出数据回流

[共同预检](../preflight.py)由训练和 `inspect_p3` 共用，在构造模型前检查 Stage 初始化、缓存、视频、训练清单和难负例。主清单的 8 条训练录像可以复用原 Stage 初始化。[真实外折 1 的预检](../../output/joint_sft_v6/v6_1_cpu_review/outer-preflight/report.json)用 `--base` 从 6 条训练录像构造 2,084 个窗口，并完成一个窗口的预处理。[全训练集 Stage 初始化被提前拒绝](../../output/joint_sft_v6/v6_1_cpu_review/weights.log)。

|用途|Stage 来源|
|---|---|
|主清单 Event 训练上下文|Stage 只用每个外折的训练录像训练，预测该折留出的录像。|
|外折 Event 训练上下文|在该外折训练集内再分折。Stage 排除外折留出录像和本条录像所属内折留出组。|
|外折 Event 留出预测|使用相应外折的 Stage 留出预测。|
|主清单验证或最终测试|使用主清单的留出预测，沿用既有测试锁定要求。|

OOF（Out-of-Fold，折外预测）Stage 缓存必须指定预先确定的 `--stage-epoch`，直接读取 `checkpoints/epoch-K/validation`，无需读取 `best`。缓存记录父折、当前折、Stage 训练录像编号和清单摘要。折内若采用 Stage 初始化，配置 `stage_init_epoch` 并给 `--init-adapter` 传入同一折对应的轮次目录。自动选出的指针文件不能用于折内初始化。程序核对固定轮次及来源，实验负责人仍需在查看留出结果前确定轮次。

以下命令使用外折 1 的训练录像构造三个内折，每折训练 4 条、留出 2 条。使用新的工作目录。第二条命令可独立检查无 Stage 输入的基础模型配置。

```bash
work=$(mktemp -d)
outer=output/joint_sft_v6/folds/fold-1.json
.venv/bin/python -B -m SFT_v6.make_folds --manifest "$outer" --count 3 --out "$work/inner"
.venv/bin/python -B -m SFT_v6.inspect_p3 --manifest "$outer" --base \
  --config SFT_v6/configs/p3_event_32b.yaml --out "$work/outer-preflight"
```

已有内折 Stage 模型后，以下示例读取内折 1。变量 `STAGE_CHECKPOINTS` 指向该内折的 checkpoints 目录，`STAGE_EPOCH` 指预先固定的轮次。其他内折分别构建，训练配置 `stage.caches` 列出各缓存目录。外折内挖掘难负例时，`mine` 使用同一 `--manifest "$outer"` 和 `--folds-dir "$work/inner"`，输入为各内折的 Event 留出预测。

```bash
.venv/bin/python -B -m SFT_v6.build_stage_context --manifest "$outer" \
  --folds-dir "$work/inner" --fold 1 --splits train --fps 8 \
  --stage-run "$STAGE_CHECKPOINTS" --stage-epoch "$STAGE_EPOCH" --out "$work/cache-1"
```

[解码配置来源](../provenance.py)从仓库内两个内容固定的初始配置开始。正式校准、难负例挖掘、选模和锁定测试只接受这两个配置或从它们经同一训练清单的折外校准得到的配置。每一步保留父记录摘要、分区、搜索范围和输入来源摘要。验证集搜索产生的结果即使阈值未变，也只可作探索性评估。评估、选模和导出目录保留 `decoder_provenance.json`，校准目录保留 `calibration_metadata.json`。不要只复制解码配置。

## R4　修复解码、预检、选模和导出的一致性

|反例|修复及验证|
|---|---|
|跨窗误拆|[解码](../decode.py)只将先结束后开始的局部峰对作为分段证据。同一查询上的双峰还需相邻有效查询给出可见且有序的回归端点。反序、无峰及缺乏支持的同点峰均保留 `wrong spikes` 第 35–514 帧。|
|难负例检查缺少摘要|[预检](../inspect_p3.py)和训练走相同准备流程。用合成预测挖掘并读取有效难负例，替换清单后拒绝训练。|
|评估后权重被移除|[选模](../select_best.py)重新校验所有候选的推理权重、训练配置、清单和提示词。删除 `event_heads.pt` 会阻止写入最佳结果。|
|外置 Stage 丢失区间详情|[导出](../export.py)先把时间线、查询帧和概率附到临时预测副本，再解码。内嵌与外置产生相同的 Stage、置信度、切换标记和区间文件。|
|跨折设置混用|[评估入口](../evaluation_io.py)比较轮次、初始化、分辨率、多尺度配置、更新预算、采样和上游输入策略。不同折的文件路径与权重允许不同。|
|录像或提示词变化|训练缓存核对清单和视频内容摘要。同编号、同时间轴、同大小的替换录像被拒绝。训练、推理、评估和选模统一使用解析后的提示词摘要，纯排版变化通过。|

**兼容性**　旧的提示词字节摘要、缺少轮次和训练编号的折外缓存、无来源记录的旧校准或难负例文件，均无法直接证明满足新检查。正式使用前须从可核验的源文件重新生成相应产物。保留原始实验目录及审查记录。

## 复查入口

[全量测试日志](../../output/joint_sft_v6/v6_1_cpu_review/unittest.log)及[本地检查产物](../../output/joint_sft_v6/v6_1_cpu_review/)位于本工作区。Stage 每秒 8 帧与 12 帧的已有预测各通过 10 条录像。[每秒 16 帧的现有任务](../../output/joint_sft_v6/v6_1_cpu_review/check-16.json)尚未生成完整预测，未影响其他检查。真实输入预处理核对 8 个窗口、384 个低秩适配张量。理想输入在训练、验证分别精确还原 192/192、99/99 个按手统计的区间。折外来源检查使用真实清单与合成存档，未训练内外折模型。

```bash
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=none HIP_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo
work=$(mktemp -d)
.venv/bin/python -B -m unittest discover -s SFT_v6/test -v
.venv/bin/python -B -m SFT_v6.test.check_ddp_cpu
.venv/bin/python -B -m SFT_v6.check_stage_context --fps 8
.venv/bin/python -B -m SFT_v6.check_stage_context --fps 12
.venv/bin/python -B -m SFT_v6.check_stage_context --fps 16
.venv/bin/python -B -m SFT_v6.inspect_p2 --out "$work/p2" --seed 2025
.venv/bin/python -B -m SFT_v6.sampling_diagnostics --epochs 3 --out "$work/epochs"
.venv/bin/python -B -m SFT_v6.inspect_p3 --out "$work/p3"
.venv/bin/python -B -m SFT_v6.inspect_p4 --ideal-manifest output/joint_sft_v6/manifest.json
.venv/bin/python -B -m SFT_v6.inspect_p5 --out "$work/p5"
```
