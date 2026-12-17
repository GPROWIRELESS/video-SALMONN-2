# Video-SALMONN 2 Pro 双手时间线 SFT 技术报告 v3

**2026-12-16 · 代码与实验快照**　本文解释 [SFT 目录](README.md) 中的源帧训练流程，重点是 v3 怎样把[第二版](SFT_REPORT_v2.md)的联合任务拆成可独立训练、评估和导出的 Stage 与 Event。第 3 节用一个真实交接窗口跟踪输入、分类标签和边界，第 8 节给出 Pro-8B 的阶段性验证结果，第 9 节列出复现命令。文中 `../output/` 链接指向本机实验产物。

## 1. v3 改变了什么

给定一条移环视频，Stage 描述左右器械各自正在做的动作，Event 描述该帧同时发生的具名事件。两类任务都要定位起止帧。v3 增加了 `--task-mode`，可以让同一套代码训练三种模型。默认仍是 `joint`。本次 [Pro-8B 对照实验](../output/joint_sft_v3/README.md)分别从同一个预训练基座开始训练 Stage 和 Event，各自保存 LoRA、回归头和验证集选出的 checkpoint。两次训练互不依赖，推理时也没有把 Stage 预测传给 Event 的步骤。

| `--task-mode` | `--stage-mode` | 每个查询帧每只手的问题 | 完整窗口的分类位置数 | 启用的边界回归头 |
| --- | --- | --- | ---: | --- |
| `joint` | `both` | 2 道阶段题 + 9 道事件题 | 88 | `all`、`combined`、`events` |
| `joint` | `all` 或 `combined` | 1 道阶段题 + 9 道事件题 | 80 | 所选阶段头、`events` |
| `stage` | `both` | 2 道阶段题 | 16 | `all`、`combined` |
| `stage` | `all` 或 `combined` | 1 道阶段题 | 8 | 所选阶段头 |
| `event` | 忽略 | 9 道独立 Y/N 题 | 72 | 共享的 `events` |

表中按默认的 4 个查询帧、2 只手计算。`--stage-mode all` 只指定阶段粒度，单独使用仍会训练 Event。只训练细粒度阶段要同时传入 `--task-mode stage --stage-mode all`。

### 一个开关怎样影响整个流程

[Settings](joint_windows.py) 根据任务生成三个序列。`stages` 列出启用的阶段粒度，`events` 列出具名事件，`tasks` 列出输出轨道。Event 有九个类别，在 `tasks` 中只占一个 `events` 条目。各模块都读取这份设置。

| 环节 | 代码入口 | 任务设置决定什么 |
| --- | --- | --- |
| 构造输入 | [Settings.prompt](joint_windows.py)、[FrameQueries.encode](joint_frames.py) | 提示词、问题顺序、候选 token 与分类位置 |
| 安排训练 | [training_schedule、targets](joint_windows.py) | 是否补充和重复窗口，生成哪些标签、端点与掩码 |
| 更新参数 | [FrameHeads、losses、make_optimizer](joint_frames.py) | 创建哪些回归头、累加哪些损失、注册哪些优化器参数组 |
| 预测时间线 | [observations、assemble、prediction_files](joint_decode.py) | 按哪些轨道融合区间，写哪些文件 |
| 评估与选模 | [frame_metrics](evaluate.py)、[save_best](train.py) | 计算哪些指标，以及用什么分数选 checkpoint |

因此，单任务会同时改变模型读到的文本、接收监督的位置和可训练参数。Stage 单任务还改变了每轮看到的窗口分布。比较三种模式时要一起看这些差异。

## 2. 输入数据和实验划分

### 2.1 所有模式共用一份完整标注

[prepare_data.py](prepare_data.py) 在每个录制目录读取 `left.mp4`、`stage_vlm_all.json` 和 `stage_vlm_combined.json`。视频只有一个视角，`left` 和 `right` 表示画面中的两只器械。每行有一个 `frame_number` 闭区间和一个 `stage` 或 `events` 数组。源帧从 1 开始，区间 `[a,b]` 有 `b−a+1` 帧。

| 轨道 | 分类词表 | 标注与监督规则 |
| --- | --- | --- |
| All Stage | A 为 `reach ring`，B 为 `grab ring`，C 为 `transfer ring`，D 为 `place ring`，E 为 `unknown` | 每帧恰有一个类别，包含 `unknown` 的完整边界 |
| Combined Stage | A 为 `reach and grab ring`，B 为 `transfer and place ring`，C 为 `unknown` | 单独读取、监督和预测，保留与 All 标注的差异 |
| Event | `drop ring`、`handover_l_r`、`handover_r_l`、`PSM out of view`、`PSM hit spikes`、`PSM hit PSM`、`PSM hit ECM`、`wrong spikes`、`ring bounce` | 每类独立判断，同帧可有多个 Y。无具名事件时九题均为 N |

[joint_data.py](joint_data.py) 校验同一只手的每条轨道是否有序、覆盖全片且端点合法。两份文件的 Event 拆成单标签实例后必须一致。不同的具名事件允许重叠，同类事件不能重叠。Event 的 `unknown` 只填补空档。两条 Stage 之间的映射差异写入 `stage_differences`，不改动原始标签。

v3 继续使用 `schema_version=2` 的 manifest。载入时会检查完整的三条轨道，之后才按任务取监督。单独导出的 `events.json` 或只含阶段的 JSON 无法直接替代配对训练数据。训练读的是 manifest 里的标注快照，修改源标注后要重新生成清单。

### 2.2 本次 8B 对照用了哪些录制

两个 v3 实验的 [Stage 清单](../output/joint_sft_v3/stage_only_sft_8b_train/checkpoints/manifest.json)、[Event 清单](../output/joint_sft_v3/event_only_sft_8b_train/checkpoints/manifest.json)与 [v2 联合实验清单](../output/joint_sft_v2/joint_sft_8b_train/checkpoints/manifest.json) 的 SHA-256 一致。**划分种子为 `838265108`，训练种子为 `2025`**。直接用 `prepare_data` 的默认种子重新划分会改变留出录制。

| 集合 | 录制数 | 源帧数 | All 区间 | Combined 区间 | 具名 Event 区间 | 常规窗口 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 8 | 160,081 | 738 | 462 | 192 | 1,337 |
| val | 2 | 46,185 | 294 | 187 | 99 | 386 |
| test | 2 | 44,286 | 278 | 183 | 78 | 370 |

每条视频的源帧数只计一次，区间数合计左右手，阶段数包含 `unknown`。同一录制的左右手、两份标注及所有派生窗口始终在同一集合。另有 3 条视频仅用于导出预测，详见[录制列表](../output/joint_sft_v3/event_only_sft_8b_train/splits.json)。这批标注来自同一操作者，当前划分只能检验同一操作者在其他录制上的表现。

## 3. 跟踪一个真实窗口

以训练录制 `recording_20261204T042210309Z_35892_1` 为例。本节使用本地 8B tokenizer 和视频处理器复核了窗口、输入长度及目标张量。这个窗口也用于[单窗口拟合检查](../output/joint_sft_v3/checks/window_fit.sh)。

### 3.1 看哪些帧，问哪些帧

[windows](joint_windows.py) 读取逐帧时间戳，把视频起点归零。默认每 0.5 秒取一个时间段的中点，再按 2 秒分组。第一个完整区段的查询时间为 0.25、0.75、1.25 和 1.75 秒。最后的不足 0.5 秒部分也取中点。程序用帧开始时间定位源帧，去掉重复帧号，再为每组取 4 秒上下文。首尾窗口向视频内部移动，尽量保留上下文。

本例 Decord 读取零基半开范围 `[5820,6060)`，对应源帧 **[5821,6060]**，共 240 帧。查询帧为 **5895、5925、5955、5985**。窗口决定上下文，查询帧决定在哪些位置计算监督，10 FPS 决定输入多少张图。查询点可以落在两张采样图之间。

[VideoInput.encode_frames](timeline_data.py) 按实际时长乘抽帧率并取整，在首尾帧之间等距取索引，最多取全部源帧。这里约 4 秒，得到 40 张 256 × 192 的 RGB 图像。处理器每两帧组成一个时间块，空间 patch 边长为 16，得到 `video_grid_thw = [[20,12,16]]`。合并每个 2 × 2 空间邻域后，共有 `20 × 12 × 16 / 4 = 960` 个视觉 token。每块前写入全局源帧号。帧数无法整除时间块长度时，末帧与编号一起复制补齐。

### 3.2 一次前向怎样回答多道题

[Settings.prompt](joint_windows.py) 根据启用的任务写出选项说明。训练实际使用这段动态生成的文本，checkpoint 将其保存在 `input_config.json`。系统消息为 `You are a helpful assistant.`，用户消息包含视觉块和任务说明。[FrameQueries](joint_frames.py) 在聊天模板的 assistant 起始标记后追加固定问题，按查询帧、左手、右手排列。以下节选展示联合模式在最后一个查询点的开头。

```text
Source frame 5985:
left All Stage? Answer:
left Combined Stage? Answer:
left drop ring? Answer:
left handover_l_r? Answer:
left handover_r_l? Answer:
left PSM out of view? Answer:
Does the left PSM make a spike bend or wobble? Answer:
```

最后一行对应 `PSM hit spikes`，标签名保持原样。每道题都记录 `Answer:` 最后一个 token 的位置。训练时不会在问题之间填入真值，推理时也无需逐个生成答案。一次前向后，程序从上述位置取最后一层隐藏状态，分别送入语言模型输出层和边界回归头。问题共享视频上下文，后面的题可以看到前面的题干。

令 `Q` 是查询帧数，`K` 是每只手的问题数。Pro-8B 的隐藏状态重排为 `[Q, 2, K, 4096]`，分类 logits 为 `[Q, 2, K, 151936]`，边界为 `[Q, 2, K, 2]`。下表给出这个窗口的实测输入和有效监督数量。每个有效回归位置都有起点、终点两个数。

| 模式 | 前缀 token（含视觉） | 加上题干后的总 token | 分类位置 | 有效回归位置 |
| --- | ---: | ---: | ---: | ---: |
| `stage / both` | 1,323 | 1,471 | 16 | 16 |
| `event` | 1,310 | 2,018 | 72 | 2 |
| `joint / both` | 1,366 | 2,186 | 88 | 18 |

### 3.3 第 5985 帧的真值怎样落入张量

[targets](joint_windows.py) 对每只手查找满足 `a ≤ q ≤ b` 的标注，把类别索引写入 `labels`，完整区间写入 `bounds`，并以 `bounds[...,0] > 0` 生成回归掩码。下表列出最后一个查询帧的全部监督。

| 问题 | 左手答案与区间 | 右手答案与区间 |
| --- | --- | --- |
| All Stage | C，`transfer ring`，[5688,6141] | E，`unknown`，[1,6189] |
| Combined Stage | B，`transfer and place ring`，[5688,6141] | C，`unknown`，[1,6189] |
| `handover_l_r` | Y，[5960,6142] | Y，[5960,6142] |
| 其余八种事件 | 全部 N，跳过回归 | 全部 N，跳过回归 |

交接从第 5960 帧开始，前三个查询点都在它之前。因此整个窗口的 72 个 Event 分类位置只有 **2 个 Y、70 个 N**。右手的阶段是 `unknown`，交接仍然为 Y。这里也能看到为什么使用全局源帧坐标，交接结束帧 6142 已经超出观察窗口末帧 6060，训练仍保留完整终点。

## 4. 一轮训练如何安排窗口

[train.py](train.py) 用 `random.Random(seed + epoch)` 打乱训练录制，再调用 [training_schedule](joint_windows.py) 建立本轮窗口列表。顺序在每条录制内部打乱，训练按录制依次进行。每个窗口执行一次优化器更新，包含 1 个查询的补充窗口也占一步。

**Stage 单任务**保留所有常规窗口。第 1 轮共 1,337 个窗口、5,339 个查询帧，在 `both` 下提供 `5,339 × 2 × 2 = 21,356` 个分类位置。Stage 不为短区间补查询。[阶段覆盖统计](../output/joint_sft_v3/checks/data_stage.json)显示训练集的常规查询覆盖了 738 个 All 区间中的 734 个，以及全部 462 个 Combined 区间。

**Event 单任务和联合模式**依次执行三步。

1. **补充漏掉的事件。** 若具名事件内没有常规查询，也没有已选的补充查询，就在闭区间内随机抽一帧，构造单查询窗口。对当前训练集，常规网格覆盖 189/192 个事件，遗漏两次 `PSM hit ECM` 和一次 `drop ring`。增加 3 个窗口后覆盖全部 192 个实例。验证和测试始终使用常规网格，覆盖分别为 97/99 和 78/78。见[事件覆盖统计](../output/joint_sft_v3/checks/data_event.json)。
2. **重复含正例的窗口。** 只要任一查询、任一手、任一事件为 Y，该窗口就进入正例池。设初始正、负窗口数为 `P、N`，目标比例为 `f`，追加数量为 `max(0, ceil(f × N / (1−f)) − P)`。每遍打乱正例池，遍历完再开始下一遍。池为空时不重复。`--event-positive-fraction 0` 只关闭重复抽样，补充窗口仍然保留。
3. **根据最终列表计算类别权重。** 对每类独立统计所有查询帧和两只手，包括重复窗口。N 的权重为 1，Y 的权重为 `min(10, sqrt(负例数 / 正例数))`。某类没有正例时记录权重 1，继续训练该类负例。每轮重新统计，验证和测试都不参与。

以 [Event 第 1 轮](../output/joint_sft_v3/event_only_sft_8b_train/checkpoints/epoch-1/sampling.json)为例，1,337 个常规窗口加 3 个补充窗口，其中 317 个为正，1,023 个为负。目标比例为 0.5，需再取 `1023 − 317 = 706` 个正窗口，最终 **2,046 次更新中有 1,023 个正窗口**。这只保证窗口比例。该轮实际有 8,142 个查询帧，每类有 16,284 道题，其中 `drop ring` 的 Y 只有 338 个，正例权重约 6.87。`ring bounce` 只有 112 个 Y，权重达到上限 10。

联合训练会在这些补充和重复窗口上同时监督 Stage。切换到 Stage 单任务后，阶段题的出现频率、每轮更新次数以及 LoRA 收到的梯度都会改变。即使训练轮数相同，两种设置的计算量也不同。

## 5. 分类、边界和梯度

### 5.1 同一个隐藏状态产生两种输出

[FrameQueries.losses](joint_frames.py) 使用两种分类目标。每个候选字母必须能编码为单个 token。Stage 将正确字母的 token ID 作为目标，对**完整词表**计算交叉熵，每种阶段粒度分别求均值。解码时只在该题的合法字母中做 softmax。Event 在训练和解码时都只取 N、Y 两个 logits，使用 `p(Y) = exp(zY) / (exp(zN) + exp(zY))`。

Event 分类损失按窗口内全部事件题的权重之和归一化。第 3 节中的两个正例都使用本轮 `handover_l_r` 的权重，其余 70 题权重均为 1。令第 i 题的权重为 `wᵢ`，则 `CE_event = Σ(wᵢ × CEᵢ) / max(1, Σwᵢ)`。全负窗口仍有分类损失。

[FrameHeads.forward](joint_frames.py) 将同一批隐藏状态转成 FP32，送入 `LayerNorm → Linear(H,128) → GELU → Linear(128,2)`。两种 Stage 各有独立的头，Event 的九道题共用一套参数。每道事件题都有自己的隐藏状态，所以同帧的两种事件可以预测不同边界。

设查询源帧为 `q`，窗口源帧数为 `W = stop − first`，输出为 `u、v`。Stage 对两个输出应用 Softplus，当前 Event 保留线性输出。记变换结果为 `d₁、d₂`。

```text
预测起点 = q − W × d₁
预测终点 = q + W × d₂
```

第 5985 帧的交接真值是 [5960,6142]，左右距离为 25 帧和 157 帧。`W = 240`，对应的理想输出为 `25/240 ≈ 0.1042` 和 `157/240 ≈ 0.6542`。训练直接比较换算后的源帧端点。距离允许超过一个窗口。Event 在训练时可以输出负距离，错误方向的输出仍能收到梯度，解码才强制区间包含查询帧。

### 5.2 哪些位置参与损失

对端点误差 `e`，Smooth L1 的 `β = 1` 帧。当绝对误差小于 1 帧时损失为 `0.5 × e²`，其余为 `abs(e) − 0.5`。代码先平均一对起止端点的损失，再对该轨道的有效位置求均值，最后除以窗口源帧数 `W`。例如预测为 [5957,6147]，真值为 [5960,6142]，两端误差绝对值为 3 和 5。这一对归一化后贡献 `(2.5 + 4.5) / (2 × 240) ≈ 0.01458`。

- Stage 每题都回归，包括 `unknown`。当启用两种粒度时，分别对两种 CE 和两种帧损失取算术平均，得到 `CE_stage` 和 `F_stage`。
- Event 只对**真值为 Y** 的位置回归，不依赖当前分类是否正确。九类正例一起求平均得到 `F_event`。全负窗口的 `F_event` 为 0。正例类别权重仅用于分类。

| 模式 | 单窗口总损失 |
| --- | --- |
| `stage` | `CE_stage + λs × F_stage` |
| `event` | `λc × CE_event + λe × F_event` |
| `joint` | `CE_stage + λc × CE_event + λs × F_stage + λe × F_event` |

`λs` 是 `--timing-weight` 与 `--stage-frame-weight` 的乘积，`λe` 是 `--timing-weight` 与 `--event-frame-weight` 的乘积，`λc` 来自 `--event-ce-weight`。默认均为 1。联合选模时使用的 80% 和 20% 只用于验证评分。由于各模式的损失项和分类词表不同，总 loss 适合跟踪同一配置的训练趋势，不能直接用来排列三种模式的效果。

### 5.3 一步更新改了哪些参数

[model_runtime.py](model_runtime.py) 以 BF16、SDPA 加载基座，冻结原始权重，视觉编码器保持 eval 模式。输入只有视频和文本。语言模型使用梯度检查点并关闭 KV cache。多张可见 GPU 下由单进程分配模型层，每个窗口仍只做一次更新。

| 参数组 | 更新范围 | 默认学习率 |
| --- | --- | ---: |
| LoRA | 语言模型各层自注意力 `q_proj`、`k_proj`、`v_proj`，rank 16，alpha 32，dropout 0.05 | `2e-5` |
| Stage 头 | 已启用的 `all` 和/或 `combined`，共用一个优化器参数组 | `1e-3` |
| Event 头 | 启用事件时的一个 `events` 头 | `1e-4` |

以 8B 为例，36 层共有 108 个投影加入 LoRA。每个投影增加低秩更新 `(α/r) BA`，Q 输出宽度为 4096，K、V 各为 1024。按保存的适配器张量形状计算，LoRA 共 `36 × 16 × (8192 + 5120 + 5120) = 10,616,832` 个参数。每个边界头再增加 532,866 个参数。三个模式分别训练自己的 LoRA，联合模式下多个损失共同更新同一套 LoRA。

[train_window](joint_frames.py) 清空梯度、构造真值、前向、检查损失有限性并反向传播，随后对全部可训练参数统一裁剪梯度范数，默认上限为 1，再执行 AdamW 更新，权重衰减为 0。`steps.json` 按录制记录裁剪前平均范数、发生裁剪的步数比例及各头裁剪后的梯度范数中位数。Event 头的中位数只统计含正例的窗口。

## 6. 从查询答案到整条时间线

[predict_frames](joint_decode.py) 恢复 checkpoint 的窗口设置，对整段视频按常规网格前向。每个查询保存原始浮点边界、Stage 置信度或 Event 的 Y 概率。随后按手、阶段粒度和事件类别分别执行下列步骤。

1. **选择类别。** Stage 取合法候选中的最高分。每个 Event 独立用 `p(Y) ≥ 0.5` 判正。多个事件可以同时成立，交接方向分别保留。
2. **约束单次提议。** 端点用 Python 的 `round` 取最近整数帧（恰好居中时取偶数），限制在视频范围内，并保证 `1 ≤ start ≤ q ≤ end ≤ 视频总帧数`。没有截断到观察窗口。
3. **决定实例是否连续。** 相邻查询同类且当前提议与前一提议相交时进入同一组。阶段切换、事件负查询或提议分离都会切断当前组。例如同类事件连续两次为 Y，但提议是 [100,115] 与 [120,145]，仍保留两次实例。
4. **融合边界。** 组内起止帧分别按置信度加权平均，再保证覆盖组内首末查询，并受组外相邻查询约束。同轨道相邻结果仍重叠时，在重叠处取中间切点分开。
5. **补齐空档。** [complete](joint_decode.py) 为每条阶段轨道填补 `unknown`。事件先按类别独立解码，再对所有具名区间的并集补空档，保留跨类别重叠。最后只校验当前模式启用的轨道。

例如两个正查询分别在 100 和 110 帧，提议为 [90,120]、[94,126]，置信度为 0.75 和 0.60。若组外查询不限制端点，加权后得到 [92,123]。若两次正查询之间另有一次 N，即使两边提议重叠，也会拆成两个实例。

| checkpoint | 每条视频的标注文件 | 内容 |
| --- | --- | --- |
| `stage` | `stage_vlm_all.json` 和/或 `stage_vlm_combined.json` | 只含对应 Stage |
| `event` | `events.json` | 只含 Event，左右手各自有一个区间列表 |
| `joint` | 每个启用粒度一份 `stage_vlm_*.json` | 对应 Stage 与同一份 Event |

[predict](predict.py) 还写入 `window_answers.json`、`generation.json` 和 `input_config.json`。排查某个漏检时，先看真实区间内是否有查询，再看对应手和类别的 Y 概率，最后对照原始边界与融合区间。[test](predict_timeline.py) 只导出标注，`--output -` 时标准输出按 `all`、`combined` 或 `events` 分组。两个单任务适配器要分别推理，程序不会自动合成联合文件。

## 7. 评估、选模与恢复

### 7.1 查询正确和区间命中是两项指标

[evaluate.py](evaluate.py) 在每条录制内按手和类别分开匹配。两段闭区间 `[a,b]`、`[x,y]` 的交集长度为 `I = max(0, min(b,y) − max(a,x) + 1)`，时间 IoU 为 `I / ((b−a+1) + (y−x+1) − I)`。有序动态规划先最大化达到阈值的一对一匹配数量，再最大化这些匹配的 IoU 总和。同一个真值最多贡献一个 TP。

程序先跨录制和双手汇总 TP、预测数和真值数，再计算 `F1 = 2 × TP / (预测数 + 真值数)`。分母为零时该指标写成 `null`。起点、终点及持续长度的绝对误差中位数只统计匹配成功的区间，单位为源帧。

- **Stage** 的主 F1 包含 `unknown`。`named` 排除它，`frame_accuracy` 统计标签正确的帧数比例。长段大致正确、短段被切碎时，帧准确率可以明显高于区间 F1。
- **Event** 独立匹配九类具名事件，无需阶段命中。主指标是 IoU ≥ 0.5 的 micro-F1，另报各类结果、有定义类别的 macro-F1 和 IoU 0.1、0.3 的结果。`handover_consistency` 比较左右手预测的同方向交接，双方同时出错也可能一致。
- **Event 查询诊断**保存在每条录制的 `event_queries`。分类统计在融合前按 Y 概率阈值计算，边界诊断使用所有真实正查询的原始预测，包括被判为 N 的位置。它可帮助区分分类漏检和定位误差。

### 7.2 如何选 checkpoint

[validation_rank](evaluate.py) 优先选择无效录制更少的轮次，再按以下分数取最大值。设 `S` 为启用的 Stage 区间 F1 平均值，`E` 为 Event micro-F1，均取 IoU ≥ 0.5。只启用一种阶段粒度时，`S` 等于该粒度的 F1。

| 模式 | `best.json` 的分数 | 有验证集时另存 |
| --- | --- | --- |
| `joint` | `0.8 × S + 0.2 × E` | `best_stage.json` 和 `best_event.json` |
| `stage` | `S` | `best_stage.json` |
| `event` | `E` | `best_event.json` |

每轮验证后会更新最佳指针，整个训练循环结束后 `final.json` 指向最后一轮。没有验证集时，训练结束后按各录制平均训练损失的算术平均值取最小，不提供独立验证分数。`--overfit-id` 则用同一条训练录制评估，适合检查能否拟合。

### 7.3 保存与兼容

[train.py](train.py) 在运行根目录保存 `config.json` 与 `manifest.json`。每轮先写入临时目录，完成验证和状态保存后才发布为 `epoch-N/`。

| 文件 | 用途 |
| --- | --- |
| `adapter_model.safetensors`、`adapter_config.json` | 恢复语言模型的 LoRA |
| `joint_frames.pt`、`input_config.json` | 恢复启用的回归头、任务、基座、采样参数、提示词和标签顺序 |
| `sampling.json`、`steps.json` | 核对窗口构成、正例权重、每条录制的损失、梯度与累计步数 |
| `validation/metrics.json` | 查看该轮验证集结果及选模分数 |
| `state.pt` | 继续训练所需的优化器、CPU 与 CUDA 随机数状态 |

续训沿用原命令和输出目录并加 `--resume`，`--epochs` 表示目标总轮数。从最后完整轮次继续，运行配置、manifest 哈希和可见 GPU 数量须匹配。更改任务要新建实验。推理时传实际的 `epoch-N` 目录，程序从 checkpoint 恢复任务和输入配置。

[Settings.from_config](joint_windows.py) 对缺少 `task_mode` 的 v2 源帧 checkpoint 按 `joint` 加载。更早的配置若缺少事件变换或问题模板，则回退到 Softplus 和 `{hand} PSM hit spikes?`，已保存的字段优先。历史整段生成或按秒回归的适配器有各自推理路径，不能用于恢复源帧训练。`--joint-timing` 仅保留旧命令兼容性。

## 8. 本机 Pro-8B 实验快照

**截至 2026-12-16 15:20（美国东部时间），Stage 已完成 7/10 轮，Event 已完成 4/10 轮。下表是验证集快照，尚无本次 v3 的最终测试集成绩。** 两个单任务实验各用一张 L40S，v2 联合实验使用两张 H100 NVL。模型、训练种子、视频采样、LoRA 和启用的学习率可在 [Stage 对照配置](../output/joint_sft_v3/stage_only_sft_8b_train/comparison_8b.json)与 [Event 对照配置](../output/joint_sft_v3/event_only_sft_8b_train/comparison_8b.json)中核对。

### 8.1 同一验证集上的结果

下表按任务列出已完成轮次的 IoU ≥ 0.5 区间 F1。每行的两次训练彼此独立，所有已列轮次的无效录制数均为 0。破折号表示快照时尚未完成。

| 轮次 | Stage 单任务 All | Stage 单任务 Combined | Stage 均值 S | Event 单任务 micro-F1 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.2615 | 0.3579 | 0.3097 | 0.0135 |
| 2 | 0.3033 | 0.4118 | 0.3575 | 0.0265 |
| 3 | 0.2822 | 0.4044 | 0.3433 | **0.0694** |
| 4 | 0.3343 | 0.4384 | 0.3864 | 0.0265 |
| 5 | 0.3095 | 0.4043 | 0.3569 | — |
| 6 | 0.2815 | 0.3497 | 0.3156 | — |
| 7 | 0.3314 | 0.4632 | **0.3973** | — |

**Stage 对照。** [v3 第 7 轮](../output/joint_sft_v3/stage_only_sft_8b_train/checkpoints/epoch-7/validation/metrics.json) 的 All 匹配 112 个区间，预测 382 个，真值 294 个。Combined 匹配 107 个，预测 275 个，真值 187 个。两项平均为 0.3973，高于按 Stage 选出的 [v2 第 7 轮](../output/joint_sft_v2/joint_sft_8b_train/checkpoints/epoch-7/validation/metrics.json) 的 0.3483。v2 联合总分最高的是第 8 轮，做阶段对照时应使用 `best_stage.json` 对应的第 7 轮。

**Event 对照。** [v3 第 3 轮](../output/joint_sft_v3/event_only_sft_8b_train/checkpoints/epoch-3/validation/metrics.json) 在 99 个真值区间上预测 74 个，匹配 6 个，得到 `2 × 6 / (74 + 99) = 0.0694`。按 Event 选出的 [v2 第 8 轮](../output/joint_sft_v2/joint_sft_8b_train/checkpoints/epoch-8/validation/metrics.json) 匹配 14 个，预测 201 个，F1 为 0.0933。v3 这一轮在 IoU 0.1、0.3、0.5 下的 F1 依次为 0.1272、0.0925、0.0694。两条验证录制合计 507 个真实正查询，分类命中 56 个，查询召回率约 11.0%。因此，排查时既要看边界偏差，也要看正查询漏检。

目前 Stage 和 Event 的验证差异方向不同。验证集只有两条录制，轮次尚未跑完，且 Stage 的采样分布与联合基线不同。现有数据不足以把差异归因于任务拆分，也不能从两个独立 checkpoint 的分数推算一个联合模型的测试成绩。

### 8.2 已经验证的实现行为

- 使用本次 manifest 运行 [test_joint_frames.py](test_joint_frames.py)，17 项测试全部通过，包括真实标注端点往返、任务掩码、全负窗口、类别加权、兼容加载和输出文件检查。端点往返使用理想输入，检查解码器能否还原标注。
- 已保存的 [Stage](../output/joint_sft_v3/checks/smoke_stage.json)、[Event](../output/joint_sft_v3/checks/smoke_event.json) 和 [Joint](../output/joint_sft_v3/checks/smoke_joint.json) 单步检查均记录了非零 LoRA 与启用头梯度，并通过临时保存和重载后的输出比较。三份检查使用两张 GPU。
- 第 3 节的同一窗口重复更新 32 步后，[Stage 损失](../output/joint_sft_v3/checks/window_fit_stage.json)从 23.6037 降到 7.1388，[Event 损失](../output/joint_sft_v3/checks/window_fit_event.json)从 3.5916 降到 0.3435，[Joint 损失](../output/joint_sft_v3/checks/window_fit_joint.json)从 32.0319 降到 9.4420。此时 Joint 的两道真实 Event 正题仍未命中，说明仅看总损失下降无法判断稀有事件学得怎样。
- [兼容性回放](../output/joint_sft_v3/checks/v2_compatibility.log)使用保存的 v2 查询答案重新组装时间线，复核了 8B 和 32B 的验证结果。按原种子重建 10 轮训练日程后，Event 与 Joint 窗口列表一致。回放不涉及重新训练基座。

## 9. 复现与检查

以下命令从仓库根目录运行，使用本地模型和 [Python 依赖](requirements.txt)。模型前向和训练需要支持 BF16 的 CUDA GPU。使用新的输出目录，避免与第 8 节的实验混在一起。

### 9.1 固定数据并检查输入

```bash
manifest=output/joint_sft_v3/manifest.json
run=output/joint_sft_v3/reproduce_8b
mkdir -p "$run"
SFT_TEST_MANIFEST="$manifest" .venv/bin/python SFT/test_joint_frames.py -v

for task in stage event joint; do
  bash SFT/run.sh check_data --manifest "$manifest" --task-mode "$task" \
    --output "$run/check_$task.json"
  bash SFT/run.sh smoke --manifest "$manifest" --task-mode "$task" \
    --model 8B --output "$run/smoke_$task.json"
done
```

若本机没有保存的清单，但具备相同的原始配对数据，可先运行 `bash SFT/run.sh prepare_data --seed 838265108 --output output/joint_sft_v3/manifest.json` 并核对第 2 节的划分。`check_data` 默认检查网格、标签覆盖和 token 预算，加 `--decode` 会实际解码所有被检查窗口。`smoke` 做一次更新和重载验证，临时权重会自动清理。

### 9.2 独立训练

```bash
common=(--model 8B --manifest "$manifest" --seed 2025 --epochs 10
        --fps 10 --resolution 256 192 --window-seconds 4 --window-step 2
        --prediction-stride 0.5 --rank 16 --alpha 32 --lr 2e-5 --grad-clip 1
        --test-video test.mp4)

bash SFT/run.sh train "${common[@]}" --task-mode stage --stage-mode both \
  --frame-lr 1e-3 --out "$run/stage"
bash SFT/run.sh train "${common[@]}" --task-mode event \
  --event-frame-lr 1e-4 --event-positive-fraction 0.5 --out "$run/event"
```

两条命令可按需单独运行。若需在相同硬件上补做联合对照，使用 `bash SFT/run.sh train "${common[@]}" --task-mode joint --stage-mode both --out "$run/joint"`。不指定 `--out` 时使用 `output/joint_sft/` 下的默认目录。[run.sh](run.sh) 的 `train` 会在训练结束后对一个外部视频执行推理，上例明确指定仓库根目录的 `test.mp4`。该步骤不计算 manifest 中的 test 指标。

### 9.3 用验证集选出的模型评估和导出

```bash
for task in stage event; do
  best=$(.venv/bin/python -c 'import json, sys; print(json.load(open(sys.argv[1]))["checkpoint"])' \
    "$run/$task/best.json")
  bash SFT/run.sh evaluate --adapter "$best" --manifest "$manifest" \
    --split test --out "$run/${task}_test"
  bash SFT/run.sh predict --adapter "$best" --video test.mp4 \
    --out "$run/${task}_prediction"
done
```

这里的测试指标分别写入 `stage_test/metrics.json` 和 `event_test/metrics.json`。若只训练了一个任务，把循环列表改成对应任务。推理时不需要再指定 `--task-mode`、`--fps` 或 `--model`。

本机第 8 节的两个实验另有[专用启动脚本](../output/joint_sft_v3/event_only_sft_8b_train/run.sh)和[批量导出程序](../output/joint_sft_v3/event_only_sft_8b_train/predict_all.py)。它们各自从 `checkpoints/best.json` 读取验证胜出的适配器，逐一导出并校验 15 条视频，再把 12 条有标注录制按集合分别计分。最终留出结果应读取各运行目录 `metrics_by_split.json` 中的 `scores.test`。`export_test.log` 记录的是导出流程回放，不能作为 v3 测试成绩。
