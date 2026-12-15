# Video-SALMONN 2 Pro 双手时间线 SFT 技术报告

**第二版 · 2026-12-15**　本文沿用[第一版](SFT_REPORT_ZH.md)的章节结构，依据当前工作区的 [SFT 代码](README.md)编写。工作区包含基于 `7119e54` 的未提交改动。第 5 章解释历史整段训练，第 6 章给出当前联合训练的目标。文中 `output/` 下的链接指向本机实验文件。

## 1. 当前实现了什么

给定一条机器人移环视频，模型要回答三个问题。左、右器械各自在做什么动作？哪些事件正在发生？每个动作或事件从哪一帧开始、到哪一帧结束？两只器械可以同时动作，同一只器械也可以同时发生多个事件。

当前 [训练入口](train.py#L100)只运行按源帧定位的联合训练（`joint_frames`）。默认用 Pro-8B 观察 4 秒视频，每次推进 2 秒，每隔 0.5 秒选一个查询点。在一个完整区段内，模型一次前向回答 **4 个查询点 × 2 只手 × 11 道题 = 88 道题**，并为每道题预测一对边界。程序再把整条录制的预测合成时间线。训练也支持 Pro-32B。

| 任务 | 每只手在一个查询点回答什么 | 如何得到区间 |
| --- | --- | --- |
| All Stage（细粒度阶段） | 接近、抓取、转移、放置或 `unknown`，五选一 | 独立的 All Stage 回归头 |
| Combined Stage（合并阶段） | 接近并抓取、转移并放置或 `unknown`，三选一 | 独立的 Combined Stage 回归头 |
| Event（事件） | 九种事件逐一回答 Y 或 N，可同时为 Y | 九道题共用一个 Event 回归头，每道题使用自己的隐藏状态 |

默认 `--stage-mode both` 同时训练两种阶段，也可选择 `all` 或 `combined`，两种单粒度模式都保留九道事件题。基座冻结，可训练部分为语言自注意力的 Q/K/V LoRA 和启用的回归头。`--joint-timing` 仅为兼容旧命令保留。历史整段适配器和以秒回归的适配器仍有推理入口，不能用来恢复本版训练。见[训练选项](train.py#L26)、[模型加载](model_runtime.py#L34)和[问题与回归头](joint_frames.py#L17)。

**本机结果的适用范围。** 第 10 章分别报告同一录制上的拟合实验和独立留出实验。多录制训练按验证分数选中第 8 轮，在两条留出测试录制上的 All Stage、Combined Stage 和 Event 区间 F1 分别为 **0.2907、0.4297 和 0.0870**。两次实验使用相同的提示词和任务系数，事件正例权重随训练数据和轮次变化。

## 2. 数据配对、标注契约与划分

### 2.1 源文件与 manifest

[prepare_data.py](prepare_data.py#L37) 在 `Error_dataset/recording_*/` 下查找含任一新版标注文件的目录。每条样本需要同目录的 `left.mp4`、`stage_vlm_all.json` 和 `stage_vlm_combined.json`。两份标注中的 `left` 和 `right` 指同一画面中的两只器械。准备阶段以 64×64 打开视频读取帧数和平均帧率，训练分辨率单独设置。

两份 JSON 的顶层都只有 `left`、`right`。每只手对应一个数组，每行包含 `frame_number`，并在 `stage` 与 `events` 中选一个字段。以下是录制 `recording_20261204T042210309Z_35892_1` 的 All 文件中覆盖第 2565 帧的两条左手标注。

```json
[
  {"frame_number": [2464, 3059], "stage": ["transfer ring"]},
  {"frame_number": [2555, 2646], "events": ["PSM out of view"]}
]
```

同一帧在 Combined 文件中属于 `transfer and place ring`，对应 [2464, 3860]，事件记录与上例相同。[解析与校验](joint_data.py#L34)按手和轨道分别进行。帧号是从 1 开始的全局整数闭区间，满足 `1 ≤ start ≤ end ≤ F`，其中 `F` 为视频总帧数。上例的事件长 `2646 − 2555 + 1 = 92` 帧。

| 轨道 | 允许的标签（按程序顺序） | 区间规则 |
| --- | --- | --- |
| `all` | `reach ring`、`grab ring`、`transfer ring`、`place ring`、`unknown` | 每行一个标签，每帧恰有一个阶段 |
| `combined` | `reach and grab ring`、`transfer and place ring`、`unknown` | 独立覆盖全片，同一轨道不能共用端点 |
| `events` | `drop ring`、`handover_l_r`、`handover_r_l`、`PSM out of view`、`PSM hit spikes`、`PSM hit PSM`、`PSM hit ECM`、`wrong spikes`、`ring bounce`，另有空档标签 `unknown` | 不同具名事件可重叠、嵌套、跨阶段或发生于未知阶段。同类事件不能重叠，空档由独立的 `unknown` 区间覆盖 |

每条轨道按起始帧非降序排列，完整覆盖视频。解析器把多标签事件拆成多个实例，再逐项核对两份文件的事件列表。两种阶段直接读入，另用[映射比较](joint_data.py#L118)记录不一致的交集，不改写标签。当前 12 条录制有两处差异，均为 All 的 `grab ring` 对应 Combined 的 `unknown`，分别位于 `051608097Z_23252_0` 右手的 [4873, 5045] 和 `052343810Z_23252_1` 左手的 [2756, 3039]。

清单（manifest）使用 `schema_version=2`。每条录制保存 `id`、`group`、视频绝对路径、`frames`、`source_fps`、`split`、`stage_differences` 和标准化后的 `target`。例如 `target.left.events` 保存由 `label` 和 `frame_number` 组成的区间列表。训练读取清单中的标注快照，重新打开视频时核对帧数。修改源 JSON 后需重新生成清单才能用于新实验。见[清单校验](joint_data.py#L137)和[帧数检查](joint_windows.py#L86)。

### 2.2 按录制分组划分

[划分函数](prepare_data.py#L11)默认一条录制为一组。两只手、两份标注及所有派生窗口都随录制进入同一集合。程序先打乱[三条指定录制](joint_data.py#L15)所在的组，依次分配给 train、test、val，再打乱其余组，给 test 和 val 各补到 `max(1, round(组数 × 0.125))` 组。其余组用于训练。`--group-map` 可改变分组，三条指定录制必须分属不同组。

本次以当前代码和默认种子 `2025` 重新生成清单。阶段数合计左右手且包含 `unknown`，事件数只计具名实例，源帧数每条视频只算一次。

| 集合 | 录制 | 源帧 | All 区间 | Combined 区间 | 具名事件 | 三条指定录制的去向（ID 后缀） |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| train | 8 | 157,635 | 758 | 480 | 199 | `060040506Z_26856_2` |
| val | 2 | 46,732 | 258 | 165 | 71 | `061715161Z_16404_0` |
| test | 2 | 46,185 | 294 | 187 | 99 | `055153422Z_26856_1` |
| 合计 | 12 | 250,552 | 1,310 | 832 | 369 | — |

**复现时优先使用实验保存的清单。** [早期清单](../output/joint_sft_v2/manifest.json)也标有种子 `2025`。与本次重建结果逐条比较，12 条录制的标注一致，有 6 条的 `split` 不同。[另一次 8B 训练](../output/joint_sft_v2/joint_sft_8b_train/splits.json)使用划分种子 `838265108` 和训练种子 `2025`，用当前脚本重建的清单与该次保存文件的 SHA-256 一致。三份清单的训练、验证、测试录制数均为 8/2/2，仅凭数量无法判断实验是否可比。

据[数据说明](README.md)，这批录制来自同一操作者。留出录制可考察同一操作者在新录制上的表现，跨操作者泛化仍需其他操作者的数据。`--all-train` 会把所有录制纳入训练，默认另存为 `manifest_all12.json`，此时没有留出集。

## 3. 视频怎样变成模型输入

### 3.1 抽帧、时间戳与坐标

联合训练要区分三个量。**窗口时长**决定一次能看多长的视频，**抽帧率**决定实际看到多少张图，**查询间隔**决定在哪些位置要求模型作答。默认值分别为 4 秒、10 FPS 和 0.5 秒。程序依据源视频逐帧时间戳安排窗口和查询，标注、提示中的帧号和回归目标始终沿用原视频坐标。

沿用第 2 章的录制，本次实际解码了包含第 2565 帧的窗口。Decord 使用零基半开范围 `[2460, 2700)`，对应标注的一基闭区间 `[2461, 2700]`。两者都包含 240 帧，实测时长约 4.0007 秒。

- [抽帧函数](timeline_data.py#L52)用末帧结束时间减首帧开始时间得到时长 `D`。给定源帧数 `W` 和目标采样率 `f`，抽取数量为 `min(W, max(min(2, W), round(D × f)))`。随后在首、末源帧索引之间用整数 `linspace` 均匀取样。本例抽取 40 帧，开头为 2461、2467、2473，末尾为 2687、2693、2700。
- [查询网格](joint_windows.py#L104)给本窗口分配 2535、2565、2595、2625 四个查询帧。其中 2535 位于两张采样图 2534 和 2540 之间。模型仍要回答第 2535 帧的问题。回归得到的端点也可以落在两张采样图之间，甚至超出观察窗口。
- [联合编码](joint_frames.py#L65)传入 `global_ids=True`，视觉块前写入 `frames 2461,2467` 这样的全局帧号，省略片段内秒数。这样，同一画面即使落入相邻两个窗口，也有相同的源帧编号。

### 3.2 从 RGB 到视觉 token

Decord 按宽 256、高 192 解码 RGB，数组从 `[T,H,W,C]` 转为 `[T,C,H,W]`。本地 Pro-8B 的[视频处理器配置](../model/models--tsinghua-ee--video-SALMONN-2-Pro-8B/snapshots/89319a9934169266b8d5da3d7d4850e9f714870f/video_preprocessor_config.json)指定空间块边长 16、时间块长度 2、空间合并边长 2。每个颜色通道的归一化均值和标准差均为 0.5。调用 processor 时关闭二次抽帧和缩放，若帧数为奇数，复制最后一帧及其编号以补齐时间块。

| 步骤 | 本例计算 | 结果 |
| --- | --- | ---: |
| 把采样帧两两成组 | 40 ÷ 2 | 20 个时间块 |
| 每个时间块划分空间 patch | (192 ÷ 16) × (256 ÷ 16) | 192 个 patch |
| 展平一个时空 patch | 3 个通道 × 2 帧 × 16 × 16 | 1,536 个分量 |
| 汇总整个窗口的 patch | 20 × 192 | 3,840 个 patch |
| 每组 2×2 空间 patch 合并为一个视觉 token | 20 × 6 × 8 | 960 个视觉 token |

每个时间块的文本中有 48 个 `<|video_pad|>`，由 `<|vision_start|>` 和 `<|vision_end|>` 包围。[输入构造](timeline_data.py#L71)会验证占位符总数。[解码过程](timeline_data.py#L119)每批最多处理 32 个采样帧，分别核对网格后把像素 patch 转为 BF16 并拼接。分批仅发生在预处理阶段，模型仍一次读取整个窗口。

### 3.3 Token、聊天模板和输入张量

**两次实验实际使用的完整提示词。** [单条实验第 5 轮](../output/joint_sft_v2/joint_sft_overfit_spike_prompt/epoch-5/input_config.json)和[多录制实验第 8 轮](../output/joint_sft_v2/joint_sft_8b_train/checkpoints/epoch-8/input_config.json)均为 `both`，两次训练共 15 轮的主提示词、题目顺序和尖柱问题一致。训练、验证和加载这两个 checkpoint 推理时都使用同一套问法。

模型每个窗口只接收一条序列。[聊天模板](timeline_data.py#L78)先放 system、user 消息与 assistant 起始符，再由 [FrameQueries](joint_frames.py#L49)逐帧追加题目。配置文件中的 `prompt` 只保存 user 消息里视频之后的任务说明。要还原所有问题，还要读取阶段词表、事件顺序和 `spike_question`，并执行[题干拼接](joint_windows.py#L36)。

下面按真实输入顺序列出系统消息、任务说明和第一个查询帧的 **全部 22 道题**。为便于阅读，`{visual_blocks}` 代表 20 个视觉块，模型不会读到这个变量名。其余文字、大小写、问号和换行取自 Pro-8B tokenizer 对该窗口 `input_ids` 的解码。

```text
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
{visual_blocks}
Track both instruments at each requested global source frame (1-based). All Stage choices: A = reach ring, B = grab ring, C = transfer ring, D = place ring, E = unknown. Combined Stage choices: A = reach and grab ring, B = transfer and place ring, C = unknown. For each event separately answer Y if active at that frame, otherwise N. Events may overlap and may occur during any stage. handover_l_r means left to right, handover_r_l means right to left.<|im_end|>
<|im_start|>assistant

Source frame 2535:
left All Stage? Answer:
left Combined Stage? Answer:
left drop ring? Answer:
left handover_l_r? Answer:
left handover_r_l? Answer:
left PSM out of view? Answer:
Does the left PSM make a spike bend or wobble? Answer:
left PSM hit PSM? Answer:
left PSM hit ECM? Answer:
left wrong spikes? Answer:
left ring bounce? Answer:
right All Stage? Answer:
right Combined Stage? Answer:
right drop ring? Answer:
right handover_l_r? Answer:
right handover_r_l? Answer:
right PSM out of view? Answer:
Does the right PSM make a spike bend or wobble? Answer:
right PSM hit PSM? Answer:
right PSM hit ECM? Answer:
right wrong spikes? Answer:
right ring bounce? Answer:
```

- 每个查询块以 `Source frame {q}:` 开头，`q` 替换成一基全局源帧号。上面的 22 道题在 2535、2565、2595、2625 四个帧号下各出现一次。系统消息、视频和任务说明只出现一次。
- 每题从换行符开始，结束于 `Answer:` 的冒号。模型在该位置预测下一个 token，训练输入里不填入真实答案。All 题选 A–E，Combined 题选 A–C，事件题各选 N 或 Y。回归头直接读取同一位置的隐藏状态，无需追加询问起止帧的问题。
- 事件词表的第 5 项 `PSM hit spikes` 对应两道 `Does the … PSM make a spike bend or wobble?`。其他事件直接使用标签原文。左右手独立作答，交接方向由任务说明定义。

<details>
<summary>展开实测窗口 [2461, 2700] 的 20 个视觉块、全部 4 个查询帧和 88 道题</summary>

以下按解码顺序保留全部帧号、特殊标记和问题。唯一的压缩是把每块中连续 48 个 `<|video_pad|>` 写作 `{PAD48}`。将它替换为 `"<|video_pad|>" * 48` 即可还原该窗口的完整文本。相邻视觉块之间没有换行。原程序分段编码前缀和题干，逐 token 复现时应沿用 [FrameQueries.encode](joint_frames.py#L65)。

```text
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
frames 2461,2467 <|vision_start|>{PAD48}<|vision_end|>frames 2473,2479 <|vision_start|>{PAD48}<|vision_end|>frames 2485,2491 <|vision_start|>{PAD48}<|vision_end|>frames 2497,2503 <|vision_start|>{PAD48}<|vision_end|>frames 2510,2516 <|vision_start|>{PAD48}<|vision_end|>frames 2522,2528 <|vision_start|>{PAD48}<|vision_end|>frames 2534,2540 <|vision_start|>{PAD48}<|vision_end|>frames 2546,2552 <|vision_start|>{PAD48}<|vision_end|>frames 2559,2565 <|vision_start|>{PAD48}<|vision_end|>frames 2571,2577 <|vision_start|>{PAD48}<|vision_end|>frames 2583,2589 <|vision_start|>{PAD48}<|vision_end|>frames 2595,2601 <|vision_start|>{PAD48}<|vision_end|>frames 2608,2614 <|vision_start|>{PAD48}<|vision_end|>frames 2620,2626 <|vision_start|>{PAD48}<|vision_end|>frames 2632,2638 <|vision_start|>{PAD48}<|vision_end|>frames 2644,2650 <|vision_start|>{PAD48}<|vision_end|>frames 2657,2663 <|vision_start|>{PAD48}<|vision_end|>frames 2669,2675 <|vision_start|>{PAD48}<|vision_end|>frames 2681,2687 <|vision_start|>{PAD48}<|vision_end|>frames 2693,2700 <|vision_start|>{PAD48}<|vision_end|>
Track both instruments at each requested global source frame (1-based). All Stage choices: A = reach ring, B = grab ring, C = transfer ring, D = place ring, E = unknown. Combined Stage choices: A = reach and grab ring, B = transfer and place ring, C = unknown. For each event separately answer Y if active at that frame, otherwise N. Events may overlap and may occur during any stage. handover_l_r means left to right, handover_r_l means right to left.<|im_end|>
<|im_start|>assistant

Source frame 2535:
left All Stage? Answer:
left Combined Stage? Answer:
left drop ring? Answer:
left handover_l_r? Answer:
left handover_r_l? Answer:
left PSM out of view? Answer:
Does the left PSM make a spike bend or wobble? Answer:
left PSM hit PSM? Answer:
left PSM hit ECM? Answer:
left wrong spikes? Answer:
left ring bounce? Answer:
right All Stage? Answer:
right Combined Stage? Answer:
right drop ring? Answer:
right handover_l_r? Answer:
right handover_r_l? Answer:
right PSM out of view? Answer:
Does the right PSM make a spike bend or wobble? Answer:
right PSM hit PSM? Answer:
right PSM hit ECM? Answer:
right wrong spikes? Answer:
right ring bounce? Answer:
Source frame 2565:
left All Stage? Answer:
left Combined Stage? Answer:
left drop ring? Answer:
left handover_l_r? Answer:
left handover_r_l? Answer:
left PSM out of view? Answer:
Does the left PSM make a spike bend or wobble? Answer:
left PSM hit PSM? Answer:
left PSM hit ECM? Answer:
left wrong spikes? Answer:
left ring bounce? Answer:
right All Stage? Answer:
right Combined Stage? Answer:
right drop ring? Answer:
right handover_l_r? Answer:
right handover_r_l? Answer:
right PSM out of view? Answer:
Does the right PSM make a spike bend or wobble? Answer:
right PSM hit PSM? Answer:
right PSM hit ECM? Answer:
right wrong spikes? Answer:
right ring bounce? Answer:
Source frame 2595:
left All Stage? Answer:
left Combined Stage? Answer:
left drop ring? Answer:
left handover_l_r? Answer:
left handover_r_l? Answer:
left PSM out of view? Answer:
Does the left PSM make a spike bend or wobble? Answer:
left PSM hit PSM? Answer:
left PSM hit ECM? Answer:
left wrong spikes? Answer:
left ring bounce? Answer:
right All Stage? Answer:
right Combined Stage? Answer:
right drop ring? Answer:
right handover_l_r? Answer:
right handover_r_l? Answer:
right PSM out of view? Answer:
Does the right PSM make a spike bend or wobble? Answer:
right PSM hit PSM? Answer:
right PSM hit ECM? Answer:
right wrong spikes? Answer:
right ring bounce? Answer:
Source frame 2625:
left All Stage? Answer:
left Combined Stage? Answer:
left drop ring? Answer:
left handover_l_r? Answer:
left handover_r_l? Answer:
left PSM out of view? Answer:
Does the left PSM make a spike bend or wobble? Answer:
left PSM hit PSM? Answer:
left PSM hit ECM? Answer:
left wrong spikes? Answer:
left ring bounce? Answer:
right All Stage? Answer:
right Combined Stage? Answer:
right drop ring? Answer:
right handover_l_r? Answer:
right handover_r_l? Answer:
right PSM out of view? Answer:
Does the right PSM make a spike bend or wobble? Answer:
right PSM hit PSM? Answer:
right PSM hit ECM? Answer:
right wrong spikes? Answer:
right ring bounce? Answer:
```

</details>

<details>
<summary>展开单粒度 all、combined 的任务说明和早期 checkpoint 的问法</summary>

两项单粒度设置供消融实验使用。这里列出用同一窗口和 tokenizer 验证过的变体，第 10 章的两次训练均使用上面的 `both`。

**`--stage-mode all`** 使用下面的任务说明。每只手移除 `Combined Stage?` 题，保留 All 题和九道事件题。四个查询点共 80 题，本例输入 2,108 个 token。

```text
Track both instruments at each requested global source frame (1-based). All Stage choices: A = reach ring, B = grab ring, C = transfer ring, D = place ring, E = unknown. For each event separately answer Y if active at that frame, otherwise N. Events may overlap and may occur during any stage. handover_l_r means left to right, handover_r_l means right to left.
```

**`--stage-mode combined`** 使用下面的任务说明。每只手移除 `All Stage?` 题，保留 Combined 题和九道事件题。四个查询点共 80 题，本例输入 2,102 个 token。

```text
Track both instruments at each requested global source frame (1-based). Combined Stage choices: A = reach and grab ring, B = transfer and place ring, C = unknown. For each event separately answer Y if active at that frame, otherwise N. Events may overlap and may occur during any stage. handover_l_r means left to right, handover_r_l means right to left.
```

**早期源帧适配器。** 若保存在 [input_config.json](../output/joint_sft_v2/joint_sft_overfit_event_fix/epoch-5/input_config.json) 中的设置没有 `spike_question` 字段，[兼容代码](joint_windows.py#L59)恢复以下两道旧题，分别替换当前左右手的尖柱问题。

```text
left PSM hit spikes? Answer:
right PSM hit spikes? Answer:
```

</details>

**输入张量。** 本例实测前缀为 1,366 个 token，其中已包含 960 个视觉占位符。追加 820 个题干及查询标记 token 后，总长度为 **2,186**。`supervised_tokens=88` 统计读出位置数，已包含在序列内。下表用 `Q=4` 表示查询帧数，用 `K=11` 表示每手题数。

| 名称 | 本例形状或值 | 用途 |
| --- | --- | --- |
| `input_ids` | `[1, 2186]`，int64 | 词表 ID，含占位符、控制符及题干 |
| `attention_mask` | `[1, 2186]`，全 1 | 单个无填充样本，因果限制由模型另行构造 |
| `video_grid_thw` | `[[20, 12, 16]]` | 合并前的时间块数、空间网格高和宽 |
| `pixel_values_videos` | `[3840, 1536]`，BF16 | 给视觉塔的原始 patch |
| `positions` | 88 个零基索引，首个 1381、末个 2185 | 从最终隐藏状态中选出每道题的读出位置 |
| `labels`、`mask` | 各为 `[Q, 2, K]` | 独立构造的类别索引和回归有效位 |
| `bounds` | `[Q, 2, K, 2]` | 每道题对应的源帧起点和终点 |

最后两行是[损失函数的监督数据](joint_windows.py#L140)，不随视频送入语言主干。编码时检查前缀加问题后缀是否超过快照的上下文上限。本地 Pro-8B 的上限为 262,144 个位置。联合路径不逐字生成答案，`--max-tokens` 不控制查询数量。

## 4. 模型怎样读取视频和文本

一条问题怎样得到与具体画面相关的答案，可以沿着第 2565 帧的 `left PSM out of view?` 追踪。

1. **视觉塔编码画面。** [Conv3D](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L55)把每个时空 patch 投影为视觉向量。当前 SDPA 路径按[时间块长度](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L723)拆分[视觉自注意力](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L219)。空间合并器将特征映射到语言模型的隐藏宽度，本例得到 960 个 4,096 维向量。
2. **把画面放进序列。** 模型先查表得到文本嵌入，再用[视频掩码和 masked_scatter](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L1164)把视觉向量放到占位符所在位置。相同的占位 ID 此时承载不同图像内容。帧号和问题仍用文本嵌入。本任务没有提供 `audio_feature`，音频分支不参与前向。
3. **让题干看到上下文。** [多模态 RoPE](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L926)将视频网格拆成单时间块，编码视觉块的时间和空间位置。[语言因果掩码](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L830)允许题末位置读取它之前的所有视频块与题干。由于视频整体排在问题之前，预测第 2565 帧时也能看到该帧之后的窗口画面。这种推理使用了未来上下文，不能直接据此声称具备实时因果预测能力。
4. **补充中间层视觉特征。** Pro-8B 在视觉层索引 8、16、24 取出 [DeepStack 特征](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L733)，分别在前三个语言层之后加到[对应视觉位置](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L858)。后面的语言层可据此整合多个时间块。
5. **从相同位置读出两种结果。** [联合前向](joint_frames.py#L81)抽取全部题末状态，重排为 `[4, 2, 11, 4096]`。冻结的 `lm_head` 计算词表分数，回归头给出起止帧。对这一道事件题，N、Y 的相对分数回答“是否出画”，该题的两个连续输出回答“何时出画、何时结束”。

## 5. 整段 SFT 的标签和损失

**本章保留历史整段方法，便于解释旧权重。** 当前 `train.py` 即使省略 `--joint-timing` 也会调用联合训练。下文的 JSON 序列监督对应[保留的整段编码函数](timeline_data.py#L95)和[模型内部的损失分支](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L1397)。

### 5.1 JSON 标注如何成为监督标签

历史格式把一只手同一区间的 `frame_number`、字符串 `stage` 和数组 `events` 放在同一行。编码时按 `left`、`right` 排序，固定行内字段顺序，序列化为紧凑 JSON，检查 tokenizer 编解码后能逐字符还原，再附加 `<|im_end|>`。这种[旧格式](timeline.py#L64)和第 2 章独立的三条轨道使用不同的解析器。

整段训练采用教师强制（teacher forcing）。模型一次读入前缀和正确答案，按因果顺序用当前位置预测下一个 token。设前缀为 `p0, p1`，答案为 `a0, a1`，结束符为 `EOS`。

| 序列位置 | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| 输入 | p0 | p1 | a0 | a1 | EOS |
| 传入的标签 | −100 | −100 | a0 | a1 | EOS |
| 移位后该位置要预测的内容 | 忽略 | a0 | a1 | EOS | 忽略 |

`−100` 表示该标签不直接计入交叉熵。最后一个前缀位置负责预测答案开头，最后一个内容位置负责预测停止。视频和提示仍通过注意力影响答案及梯度。

### 5.2 交叉熵的数值和梯度

设某个有效位置的词表分数为 `z`，正确 token 为 `y`，则 `CE = logsumexp(z) − z[y] = −log p(y)`。当正确 token 的概率从 0.1 增加到 0.9，损失从约 2.303 降至 0.105。对第 `j` 个分数的导数为 `p(j) − 𝟙[j=y]`。即使词表输出头冻结，梯度仍能经输出头传回隐藏状态和语言层的 LoRA。

整段损失对全部有效答案位置取均值。训练态下，模型把隐藏状态、输出头权重和标签交给 Liger 的融合线性交叉熵函数。JSON 标点、类别、帧号数字和结束符都会贡献损失。把终点 2646 写成 2645 或 2640 时，交叉熵取决于相应 token 的预测概率，无法直接表达相差 1 帧和 6 帧的区别。当前联合训练在分类之外单独计算源帧误差。

## 6. 联合训练的标签和损失

### 6.1 窗口及中心标签

当前实现将“中心”细化到每个查询小区间的中点。整段视频先建立一条连续的[查询时间网格](joint_windows.py#L86)，再将查询分配给观察窗口。

1. 读取每个源帧的起止时间，减去首帧开始时间，检查时间戳有限、起点非降序且每帧终点不早于起点。
2. 按 `prediction_stride` 划出小区间，最后一段截到视频末尾。每段取中点，在源帧开始时间中用 `searchsorted(..., side="right")` 得到一基帧号。相邻中点若落到同一源帧，只保留一次。
3. 按 `window_step` 把查询分组。默认每个完整的 2 秒区段在相对时间 0.25、0.75、1.25、1.75 秒查询。围绕该区段中心取 4 秒上下文，遇到视频首尾时向内平移。相邻窗口共享部分画面，常规查询点只分配一次。
4. 对每个查询帧 `q`，按 `start ≤ q ≤ end` 分别查找两只手的阶段和事件。[targets](joint_windows.py#L140)返回类别索引、绝对起止帧和有效掩码。阶段包括 `unknown` 都有边界，事件仅在该类别为 Y 时参与回归。

下表把第 2565 帧的标注转为监督信号。All 的 A–E 和 Combined 的 A–C 分别依第 2 章词表顺序编码。字母只在本题内解释。

| 手和问题 | 目标答案 | 监督区间 | 相对 2565 的左右距离（帧） |
| --- | --- | --- | --- |
| 左手 All Stage | C，`transfer ring` | [2464, 3059] | 101，494 |
| 左手 Combined Stage | B，`transfer and place ring` | [2464, 3860] | 101，1295 |
| 左手 `PSM out of view` | Y | [2555, 2646] | 10，81 |
| 左手其余八类事件 | 各为 N | 不回归 | — |
| 右手 All / Combined | E / C，均为 `unknown` | 两者均为 [1, 6189] | 2564，3624 |
| 右手九类事件 | 各为 N | 不回归 | — |

同一窗口内，左手出画事件在第 2535 帧为 N，在 2565、2595、2625 帧均为 Y。一个阶段里只有部分查询命中事件。若不同事件在同一帧重叠，可以同时为 Y，分别有各自的端点。

**短事件与正例抽样。** [补充查询](joint_windows.py#L128)只使用训练集标注。对于常规网格没有命中的具名事件，程序在闭区间内随机选一帧，建立单查询窗口。若已有补充点落入另一漏采事件，复用该点。随后[每轮采样器](joint_windows.py#L189)保留所有窗口，在含至少一个事件正例的窗口中打乱、循环抽取，直到正例窗口比例达到 `--event-positive-fraction`，默认 0.5。没有正例或已达到目标时不重复。设为 0 只关闭重复抽样，仍会补充漏采事件。

按当前默认清单和训练种子 2025 在 CPU 上重建第 1 轮，得到 **1,316 个常规窗口 + 3 个补充窗口 + 681 个重复窗口 = 2,000 步**，其中 1,000 个窗口含正例。这里的 50% 指窗口占比。一个窗口最多有 72 道事件题，即使只出现一个 Y，也计作正例窗口。验证、测试和外部视频推理均只使用常规网格。

### 6.2 同一前向产生分类与回归

[固定题干](joint_windows.py#L36)为每个启用阶段和事件保留独立位置。例如 `PSM hit spikes` 的题干是 `Does the {hand} PSM make a spike bend or wobble?`，标注名仍为 `PSM hit spikes`。本机 Pro-8B 的 A–E 单 token ID 为 32–36，N 和 Y 分别为 45、56。初始化会逐一检查候选字母能否编码为单个 token。

[分类与回归损失](joint_frames.py#L89)都在一个窗口内计算。令 `S` 为启用的阶段任务集合，`W = stop − first` 为窗口包含的源帧数。下文将阶段任务的损失在集合 `S` 内取平均。

- **阶段分类。** 对每种阶段，把标签索引映射为正确字母的 token ID，在完整词表上计算交叉熵，先在查询和手之间取均值，再对启用的阶段任务等权平均，得到 `C_stage`。推理只比较合法字母。
- **事件分类。** 对每道事件题只选 N、Y 两个分数做 softmax。对类别 `c`，按实际训练列表统计正负题数 `P_c` 和 `N_c`，包括补充和重复窗口。[正例权重](joint_windows.py#L172)为 `min(10, √(N_c / P_c))`，无正例时记 1。所有负例权重为 1。窗口损失 `C_event = Σ(wᵢ × CEᵢ) / max(1, Σwᵢ)`。例如用当前默认清单在 CPU 上重建第 1 轮时，`drop ring` 有 372 道正例和 15,560 道负例，正例权重约为 6.47。
- **边界预测。** 每个[回归头](joint_frames.py#L17)都采用 `LayerNorm(H) → Linear(H,128) → GELU → Linear(128,2)`，以 FP32 计算。阶段输出经 Softplus 得到非负偏移，当前事件输出保持线性，训练时允许负值。若两个偏移为 `u, v`，则预测全局端点为 `(q − W × u, q + W × v)`。偏移没有一窗长度的上限。例如本例 Combined 终点要求 `v = 1295 / 240 ≈ 5.396`。
- **边界损失。** 每个端点的误差 `e` 以源帧计。Smooth L1 的 β 为 1 帧，绝对误差小于 1 时损失为 `0.5 × e²`，其余为 `abs(e) − 0.5`。先平均两个端点，再平均该任务所有有效题，最后除以 `W`。阶段的结果跨粒度取均值得到 `R_stage`，事件正例汇总得到 `R_event`。窗口没有事件正例时，`R_event=0`，N 类分类仍受监督。

总损失由[训练参数](train.py#L116)控制。以下通式适用于三种阶段模式，下一段给出实际训练使用的数字。

```text
L = C_stage + event_ce_weight × C_event
    + timing_weight × (stage_frame_weight × R_stage + event_frame_weight × R_event)
```

**第一层权重决定六个损失项如何相加。** 第 10 章的[多录制训练](../output/joint_sft_v2/joint_sft_8b_train/checkpoints/config.json)和[单条训练](../output/joint_sft_v2/joint_sft_overfit_spike_prompt/config.json)都使用 `both`。阶段分类、事件分类、阶段回归、事件回归四项的系数依次为 **1.0、1.0、1.0、1.0**。其中两项阶段损失各自对 All 和 Combined 取平均。按 [losses 返回的六个字段](joint_frames.py#L113)展开，实际优化的目标为

```text
L = 0.5 × all_ce         + 0.5 × combined_ce         + 1.0 × events_ce
  + 0.5 × all_frame_loss + 0.5 × combined_frame_loss + 1.0 × events_frame_loss
```

[命令行参数](train.py#L40)中 `--event-ce-weight`、`--timing-weight`、`--stage-frame-weight`、`--event-frame-weight` 默认均为 1.0。阶段分类系数固定为 1.0。[训练器](train.py#L116)将 `timing_weight` 分别乘到两种回归系数上，因此配置文件的 `loss_weights` 只保存三项有效系数 `event_ce`、`stage_frame`、`event_frame`。若只启用 `all` 或 `combined`，该阶段的分类和回归在默认配置下各乘 1.0。第 9.2 节的 0.4、0.4、0.2 只用于验证选模。

**用训练日志复算一次总损失。** 下表取[单条实验第 5 轮的 steps.json](../output/joint_sft_v2/joint_sft_overfit_spike_prompt/epoch-5/steps.json)，各字段都是该条录制 260 次更新的均值。`events_ce` 已在窗口内按事件题加权，`*_frame_loss` 已按窗口源帧数归一化。

| 日志字段 | 总损失中的系数 | 日志均值 | 乘系数后的贡献 |
| --- | ---: | ---: | ---: |
| `all_ce` | 0.5 | 0.229509 | 0.114754 |
| `combined_ce` | 0.5 | 0.107721 | 0.053861 |
| `events_ce` | 1.0 | 0.030701 | 0.030701 |
| `all_frame_loss` | 0.5 | 1.725870 | 0.862935 |
| `combined_frame_loss` | 0.5 | 2.037782 | 1.018891 |
| `events_frame_loss` | 1.0 | 0.100562 | 0.100562 |
| **合计** | — | — | **2.181705** |

用未舍入值求和与日志 `loss=2.1817046611` 一致到小数点后六位。其中两个阶段回归项合计 1.881826，占总损失约 86.25%。可见系数相同也可能产生很不同的数值贡献。这个占比只描述损失值，不能据此推算各任务的梯度占比。

**第二层权重只用于事件分类中的 Y 样本。** 所有 N 题权重均为 **1.0**。每轮按实际训练题数计算九个 Y 权重，供两只手共用。它们不参与事件边界回归，也不改变推理时的 0.5 判定阈值。下表保留四位小数。多录制列来自[选中轮次的采样记录](../output/joint_sft_v2/joint_sft_8b_train/checkpoints/epoch-8/sampling.json)，单条列来自[第 5 轮采样记录](../output/joint_sft_v2/joint_sft_overfit_spike_prompt/epoch-5/sampling.json)。末列按第 2.2 节当前默认划分在 CPU 上重建，便于核对前文的 `drop ring` 算例。

| 事件题 | 多录制第 8 轮 Y / N 题数 | 该轮 Y 权重 | 单条第 5 轮 Y 权重 | 默认划分第 1 轮 Y 权重（重建） |
| --- | ---: | ---: | ---: | ---: |
| `drop ring` | 355 / 15,941 | 6.7011 | 9.4570 | 6.4675 |
| `handover_l_r` | 526 / 15,770 | 5.4755 | 5.3586 | 4.9613 |
| `handover_r_l` | 134 / 16,162 | 10.0000 | 1.0000 | 9.0542 |
| `PSM out of view` | 311 / 15,985 | 7.1693 | 6.5064 | 7.0641 |
| `PSM hit spikes` | 1,278 / 15,018 | 3.4280 | 3.5365 | 3.5293 |
| `PSM hit PSM` | 509 / 15,787 | 5.5692 | 1.0000 | 5.6677 |
| `PSM hit ECM` | 145 / 16,151 | 10.0000 | 1.0000 | 10.0000 |
| `wrong spikes` | 328 / 15,968 | 6.9773 | 4.2731 | 6.9737 |
| `ring bounce` | 115 / 16,181 | 10.0000 | 1.0000 | 10.0000 |

例如，多录制第 8 轮的 `drop ring` 权重为 `√(15941 / 355) ≈ 6.7011`，`handover_r_l` 的比值开平方超过 10，按上限取 10.0。单条第 5 轮有四类事件没有正例，表中对应的 1.0000 是程序保留的默认值，这四类只提供 N 题监督。

回到第 3 章的窗口。4 个查询帧共给出 72 道事件题，其中 3 道 Y 都是左手 `PSM out of view`，其余 69 道为 N。用单条实验第 5 轮的权重，`events_ce` 的分母为 `69 × 1.0 + 3 × 6.506407 ≈ 88.5192`。分子中每道出画正例的交叉熵乘 6.506407，每道负例乘 1.0。

<details>
<summary>展开两次训练全部 15 轮的事件正例权重</summary>

**多录制训练，划分种子 838265108，训练种子 2025。** [第 8 轮](../output/joint_sft_v2/joint_sft_8b_train/checkpoints/epoch-8/input_config.json)是验证选中的 checkpoint。其他轮次的完整数值可在各自 `epoch-N/input_config.json` 的 `event_positive_weights` 字段中查到。

| Event 正例 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 | 第 5 轮 | 第 6 轮 | 第 7 轮 | 第 8 轮 | 第 9 轮 | 第 10 轮 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `drop ring` | 6.8686 | 6.7770 | 6.8699 | 6.7400 | 6.8084 | 6.9118 | 6.9450 | 6.7011 | 6.8097 | 6.8084 |
| `handover_l_r` | 5.5841 | 5.5390 | 5.4744 | 5.4755 | 5.6080 | 5.5401 | 5.4120 | 5.4755 | 5.3506 | 5.4744 |
| `handover_r_l` | 10.0000 | 10.0000 | 10.0000 | 10.0000 | 10.0000 | 10.0000 | 10.0000 | 10.0000 | 10.0000 | 10.0000 |
| `PSM out of view` | 7.1784 | 7.1432 | 7.1916 | 7.1576 | 7.2638 | 7.1330 | 7.1811 | 7.1693 | 7.4554 | 7.3508 |
| `PSM hit spikes` | 3.3865 | 3.3993 | 3.3718 | 3.4021 | 3.3858 | 3.3788 | 3.3879 | 3.4280 | 3.3273 | 3.3429 |
| `PSM hit PSM` | 5.4950 | 5.4680 | 5.4744 | 5.5245 | 5.5513 | 5.6080 | 5.4809 | 5.5692 | 5.6034 | 5.5290 |
| `PSM hit ECM` | 10.0000 | 10.0000 | 10.0000 | 10.0000 | 10.0000 | 10.0000 | 10.0000 | 10.0000 | 10.0000 | 10.0000 |
| `wrong spikes` | 7.0971 | 7.1086 | 7.0757 | 7.0211 | 6.9437 | 6.8803 | 7.0322 | 6.9773 | 7.1227 | 7.0871 |
| `ring bounce` | 10.0000 | 10.0000 | 10.0000 | 10.0000 | 10.0000 | 10.0000 | 10.0000 | 10.0000 | 10.0000 | 10.0000 |

**单条训练，录制 042210309Z_35892_1。** 该表对应第 10.1 节的[五轮实验](../output/joint_sft_v2/joint_sft_overfit_spike_prompt/overfit_report.json)。每轮重复抽样的窗口组合可能变化，因此即使录制相同，正例权重也可能变化。

| Event 正例 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 | 第 5 轮 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `drop ring` | 10.0000 | 10.0000 | 9.4570 | 10.0000 | 9.4570 |
| `handover_l_r` | 5.3586 | 5.8023 | 5.2810 | 5.7051 | 5.3586 |
| `handover_r_l` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `PSM out of view` | 6.4381 | 6.5064 | 6.5769 | 6.6496 | 6.5064 |
| `PSM hit spikes` | 3.6531 | 3.4998 | 3.7083 | 3.5615 | 3.5365 |
| `PSM hit PSM` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `PSM hit ECM` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `wrong spikes` | 4.2319 | 4.1147 | 4.0061 | 4.1528 | 4.2731 |
| `ring bounce` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

</details>

**边界损失算例。** 单条实验第 5 轮在第 2565 帧为左手出画事件给出连续端点 [2526.28, 2671.75]，相对真值的绝对误差约为 28.72 和 25.75 帧。若按训练公式计算，这一道正例的归一化回归误差约为 `(28.22 + 25.25) / (2 × 240) = 0.1114`。正式计算还要对窗口内其他有效事件题取平均。第 9 章继续追踪这对端点如何进入最终区间。

## 7. LoRA 为什么能学，以及训练和保存怎么做

### 7.1 实际被改动的投影

[模型加载器](model_runtime.py#L32)先冻结基座，再通过 PEFT 为每个语言层的 `self_attn.q_proj`、`k_proj`、`v_proj` 安装 LoRA。Q、K 决定某个位置从哪些上下文位置读取信息，V 提供被聚合的内容。改变这些投影，可以改变模型如何利用视频块、手别和查询帧号。[注意力输出投影、MLP](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L381)、视觉塔、音频塔、词嵌入、归一化层和词表头的基座权重都保持冻结。程序检查语言 LoRA 白名单后，另行挂载可训练的帧回归头。

对原权重 `W₀`，LoRA 的前向为 `W₀x + (α/r) × B(A(dropout(x)))`。默认秩 `r=16`、`α=32`、dropout 为 0.05。评估时增量为 `2BA`，秩最多为 16。默认初始化使 A 随机、B 为零，因此初始增量为零。首步 A 的梯度会被零矩阵 B 阻断，B 仍可更新。判断训练是否生效时应同时查看 A、B 和多个更新步。

用[本地 8B 配置](../model/models--tsinghua-ee--video-SALMONN-2-Pro-8B/snapshots/89319a9934169266b8d5da3d7d4850e9f714870f/config.json)计算，36 层的输入宽度均为 4,096，Q 输出宽度为 4,096，K、V 各为 1,024。每层每个投影增加 `r × (输入宽度 + 输出宽度)` 个参数。

| 参数组 | 保存的张量数 | 可训练标量数 | 默认学习率 |
| --- | ---: | ---: | ---: |
| 语言 Q/K/V LoRA | 216 | 10,616,832 | `2e-5` |
| All、Combined 两个阶段头 | 12 | 1,065,732 | `1e-3` |
| 共享事件头 | 6 | 532,866 | `1e-4` |
| Pro-8B，`both` 合计 | 234 | 12,215,430 | — |

每个头有 LayerNorm 和两个线性层，各含权重与偏置。上表对应第 8 章核对的 FP32 可训练张量。基座以 BF16 加载。切换单粒度时减少一个阶段头，改变秩或模型规模也会改变参数量。

### 7.2 一步更新、资源和断点

**更新单位。** [训练循环](train.py#L152)默认运行 10 轮。每轮用 `seed + epoch` 初始化随机数生成器，打乱录制，生成该轮窗口和事件权重，再逐条处理录制。[每个窗口](joint_frames.py#L131)清空梯度、前向、检查损失有限性、反向传播、把所有可训练参数的联合梯度范数裁剪到默认上限 1.0，最后执行一次 [AdamW](joint_frames.py#L122) 更新。三组参数使用不同学习率，权重衰减为 0。当前循环不做梯度累积。

**设备和显存。** [设备分配](model_runtime.py#L18)要求支持 BF16 的 CUDA GPU。单进程按连续语言层跨卡放置，逻辑 GPU 0 还放置视觉塔、音频塔、嵌入、末端归一化和词表头。多卡时 GPU 0 分配较少的语言层。训练关闭 KV cache，启用非重入式梯度检查点，视觉塔保持评估模式。上下文长度检查通过后，仍需真实前向和反向才能核实显存需求。

**保存和恢复。** [训练器](train.py#L122)要求新实验使用新目录。根目录保存 `config.json` 和 `manifest.json`。每轮先写临时目录，完成验证及优化器状态保存后，再[重命名为正式目录](train.py#L169) `epoch-N/`。

| 文件 | 回答的问题 |
| --- | --- |
| `adapter_config.json`、`adapter_model.safetensors`、`joint_frames.pt` | LoRA 采用何种配置，LoRA 与各回归头的权重是什么 |
| `input_config.json` | 用哪个模型、采样设置、问题模板、类别顺序和回归变换推理 |
| `sampling.json` | 该轮实际使用多少窗口，每类事件有多少正负题、正例权重多大 |
| `steps.json` | 每条录制更新几步，平均损失、裁剪前范数、裁剪比例和裁剪后各头梯度中位数是多少 |
| `validation/metrics.json` 及逐录制输出 | 该轮的区间指标、查询诊断和选模分数是多少，有验证集时生成 |
| `state.pt` | AdamW 状态、PyTorch CPU 和各 GPU 随机数状态 |

恢复时在原命令上加 `--resume`，`--epochs` 表示目标总轮数。[配置比较](train.py#L125)涵盖输入和训练设置、清单文件的 SHA-256 及 GPU 数量。恢复从最后一个完整轮次开始，未发布的轮次重新执行。训练结束时 `final.json` 记录最后一轮，`best.json` 按第 9 章规则选择。

## 8. 怎样检查具体哪些 LoRA 权重更新了

`requires_grad` 表示允许求导，优化器参数组表示哪些参数会被处理，`grad` 记录这一步反向传播的结果。要确认权重实际发生变化，需要比较更新前后的参数值。任务效果还要用独立指标衡量。

### 8.1 训练进程内检查

[smoke.py](smoke.py#L26)从训练集选一个有事件正例的窗口，完成一次更新，分别检查语言 LoRA 和各回归头的梯度范数，再临时保存、重载模型，比较重载前后的分类分数和预测帧号。临时权重会被清理。单次检查可发现梯度缺失、非有限值和保存不完整等问题。

若要精确到每个张量，可在一次独立诊断中，用下面片段替换 [train_record 内的一次 train_window 调用](joint_frames.py#L160)。片段沿用函数已有的局部变量，仅执行一次更新。正式长训练无需逐步复制全部参数到 CPU。

```python
trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
optimizer_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
assert optimizer_ids == {id(p) for p in trainable.values()}
before = {name: p.detach().to("cpu", copy=True) for name, p in trainable.items()}

values = train_window(model, optimizer, queries, data, reader, window,
                      row["target"], weights, grad_clip)

for name, p in trainable.items():
    grad = None if p.grad is None else p.grad.detach().float().norm().item()
    delta = (p.detach().cpu().float() - before[name].float()).norm().item()
    print(name, tuple(p.shape), p.dtype, p.device, "grad_l2", grad, "delta_l2", delta)
```

这里看到的是裁剪后保留下来的梯度。要检查原始梯度，应在 [backward 与裁剪之间](joint_frames.py#L138)读取。`grad is None`、梯度为零和更新量为零有不同含义。除了 LoRA 初始化的影响，AdamW 也会使用历史动量。事件回归头的梯度中位数只汇总含正例的窗口，详见[按录制汇总](joint_frames.py#L152)。

### 8.2 无 GPU 时比较两个 checkpoint

以下命令在仓库根目录运行，读取同一条录制、同一次训练的两个完整轮次。代码先核对名称、形状和数据类型，再列出有变化的每个张量和差值的 L2 范数。

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import torch
from safetensors.torch import load_file

run = Path("output/joint_sft_v2/joint_sft_overfit_spike_prompt")

def weights(epoch):
    directory = run / f"epoch-{epoch}"
    lora = load_file(directory / "adapter_model.safetensors", device="cpu")
    heads = torch.load(directory / "joint_frames.pt", map_location="cpu", weights_only=True)
    return {"LoRA": lora, "heads": heads}

early, late = weights(1), weights(5)
for group, a in early.items():
    b = late[group]
    assert a.keys() == b.keys()
    changed = 0
    for name in sorted(a):
        x, y = a[name], b[name]
        assert x.shape == y.shape and x.dtype == y.dtype
        if not torch.equal(x, y):
            changed += 1
            print(name, tuple(x.shape), "delta_l2", (y.float() - x.float()).norm().item())
    print(group, changed, "/", len(a), "scalars", sum(x.numel() for x in a.values()))
PY
```

本机比较[第 1 轮](../output/joint_sft_v2/joint_sft_overfit_spike_prompt/epoch-1/)与[第 5 轮](../output/joint_sft_v2/joint_sft_overfit_spike_prompt/epoch-5/)，**216/216 个 LoRA 张量、18/18 个回归头张量**至少有一个元素变化。第 0 层 `q_proj.lora_A.weight` 和 `q_proj.lora_B.weight` 的差值范数分别约为 0.1444 和 0.1284。事件头最后一层 `heads.events.3.weight` 的差值范数约为 0.0269。

若要衡量某个投影在评估态下的有效权重变化，可计算 `(α/r) × (B₅A₅ − B₁A₁)`。单独比较 A、B 不能量化这个乘积的变化，跨不同随机初始化的比较还会混入初值差异。上述文件只包含适配器和回归头，无法据此逐项核验冻结的基座权重。

## 9. 推理、评估与模型选择

### 9.1 三条推理路径

[预测分发](predict.py#L63)根据 checkpoint 中的头和输入配置确定解码方法。下表按边界的来源区分三类，历史窗口推理含两种实现。

| 路径 | 适用模型和操作 | 边界来源 |
| --- | --- | --- |
| 当前联合源帧推理 | 带 `joint_frames.pt` 的适配器，使用[保存的窗口设置](predict.py#L113) | 每个查询、每只手、每个任务各自回归源帧，按轨道合并 |
| 历史窗口推理 | 基座或普通旧适配器默认走[窗口分类和事件补全](window_prediction.py#L87)。带 `joint_timing.pt` 的旧适配器走[秒级联合推理](joint_timing.py#L131) | 前者采用窗口首末帧，后者用窗口中心加减预测秒数，再按源帧时间戳映射回帧号 |
| 历史整段 JSON 生成 | 基座或普通旧适配器显式指定 `--whole-video` | [贪心解码](predict.py#L39)在[状态机](timeline_decoder.py#L13)限制下逐 token 写出帧号和标签，再解析并校验 JSON |

当前适配器从 `input_config.json` 读取基座、分辨率、采样率、提示词、问题设置和回归变换。传入 `--whole-video` 或不同的窗口长度会报错。对早期源帧 checkpoint，[兼容逻辑](joint_windows.py#L59)在相应字段缺失时恢复旧问法和 Softplus 事件偏移。

<details>
<summary>查看历史推理分支的提示词，供复查旧模型使用</summary>

第 10 章的两次联合训练和对应推理都用第 3.3 节的问法。以下仅列出其他分支。它们沿用相同的系统消息，视觉块前还可带相对秒数。加载普通旧适配器时，[推理入口](predict.py#L20)优先恢复其保存的任务说明。

**整段 JSON 生成。** 以下为当前仓库的[默认任务模板](timeline_prompt.txt)。`{frames}` 替换为视频源帧数。该模板要求生成 JSON，第 3.3 节的联合模型由程序导出 JSON。

```text
Watch the complete robotic ring grab-transfer-place exercise. Track the left PSM and right PSM independently. The video has {frames} original source frames. Each visual block is tagged with its sampled source frame IDs. Use these IDs to estimate inclusive, 1-based [start, end] boundaries for the observed action. The two hands may act simultaneously.

For each hand, report one interval per observed stage of each ring attempt, in chronological order. Use the exact stage labels below.
- "reach and grab ring" starts when the PSM moves toward a particular ring and includes grasp attempts until the ring is secured or the attempt is abandoned.
- "transfer and place ring" starts when the PSM moves the secured ring and includes carrying, handover, positioning and release until placement, drop or abandonment.
- "unknown" covers periods when neither named stage can be identified.

Include partial stages when visible. Start a new interval when the stage changes or a new attempt begins. Determine boundaries from the visible action, even when a stage lasts many sampled frames.

In each stage interval, list all distinct visible events affecting that hand during the interval. Named event labels are "drop ring", "handover ring", "PSM out of view", "PSM hit spikes", "PSM hit PSM", "PSM hit ECM", "wrong spikes", and "ring bounce". If no named event is visible, use ["unknown"] alone. Include periods with stage "unknown" for each hand, including idle periods. If a named event occurs outside both named stages, report the event's own frame range with stage "unknown".

Return only one JSON object with exactly the keys "left" and "right". Each value is an array. Each interval has exactly the keys "frame_number", "stage", and "events". Use double quotes, integer frame numbers, and a nonempty array of event labels for each interval. Omit Markdown fences and commentary.

Example of the format (frame numbers and observations are illustrative):
{"left":[{"frame_number":[1,17],"stage":"unknown","events":["unknown"]},{"frame_number":[18,47],"stage":"reach and grab ring","events":["unknown"]},{"frame_number":[48,75],"stage":"transfer and place ring","events":["drop ring"]}],"right":[{"frame_number":[1,60],"stage":"unknown","events":["unknown"]},{"frame_number":[61,75],"stage":"unknown","events":["PSM out of view"]}]}
```

**普通旧适配器或基座的窗口分类。** [场景题和双手阶段题](window_prediction.py#L14)首次询问的完整文本如下。场景题共用两种选项顺序 AB、BA。画面可见时，两只手的阶段题各按 ABC、BCA、CAB 轮换三次。这里的字母顺序指选项内容的排列，每次重新从 A 标号，见[轮换代码](window_prediction.py#L42)。

```text
Which scene is visible?
A. The scene shows the robotic ring-transfer task and instruments.
B. Only a menu, instructions, results screen, or other scene is visible.
Answer with the letter.
```

```text
Look only at the robotic gripper entering from the left side of the image. What best describes its action in this short clip?
A. Approaching or grasping a loose ring.
B. Carrying a grasped ring, positioning it on a spike, handing it over, or releasing it.
C. Idle, out of view, or no visible ring-directed action by this gripper.
Answer with the letter.
```

```text
Look only at the robotic gripper entering from the right side of the image. What best describes its action in this short clip?
A. Approaching or grasping a loose ring.
B. Carrying a grasped ring, positioning it on a spike, handing it over, or releasing it.
C. Idle, out of view, or no visible ring-directed action by this gripper.
Answer with the letter.
```

[事件列表补全](window_prediction.py#L61)使用整段任务模板，将 `{frames}` 换为窗口内的源帧数。若窗口只占视频的一部分，另起一行追加以下文字。

```text
This is a clip from a longer recording. Use only this clip and its local frame numbers.
```

在 assistant 起始符之后，左、右手分别使用下面两个 JSON 前缀中的一个。`{W}` 为窗口帧数，`{stage}` 为该手的阶段名。前缀故意停在 `events` 的最后一个字母，由模型继续补全。

```text
{"left":[{"frame_number":[1,{W}],"stage":"{stage}","events
{"left":[],"right":[{"frame_number":[1,{W}],"stage":"{stage}","events
```

**历史秒级联合适配器。** [中心窗口任务说明](joint_timing.py#L12)和[固定后缀](joint_timing.py#L67)分别如下。每窗只问一次，共 18 道题，两个方向的交接共用旧标签 `handover ring`。

```text
Watch the center of this clip. For each instrument, identify its stage: A = reaching for or grasping a ring, B = transferring or placing a ring, C = neither. For each named event answer Y if it belongs to that hand's current interval, N otherwise.
```

```text
left stage? Answer:
left drop ring? Answer:
left handover ring? Answer:
left PSM out of view? Answer:
left PSM hit spikes? Answer:
left PSM hit PSM? Answer:
left PSM hit ECM? Answer:
left wrong spikes? Answer:
left ring bounce? Answer:
right stage? Answer:
right drop ring? Answer:
right handover ring? Answer:
right PSM out of view? Answer:
right PSM hit spikes? Answer:
right PSM hit PSM? Answer:
right PSM hit ECM? Answer:
right wrong spikes? Answer:
right ring bounce? Answer:
```

</details>

当前的[区间合并过程](joint_decode.py#L32)可用第 2565 帧的例子逐步复核。

1. **从查询得到候选。** 每个阶段取合法字母中分数最高者，置信度为候选集内的 softmax 概率。每种事件只比较 N、Y，`P(Y) ≥ 0.5` 才保留提议。[第 5 轮原始输出](../output/joint_sft_v2/joint_sft_overfit_spike_prompt/epoch-5/validation/recording_20261204T042210309Z_35892_1/window_answers.json)中，左手出画在 2535、2565、2595、2625、2655 帧的 Y 概率依次约为 0.002、0.988、0.967、0.798、0.009。
2. **限定端点并分段。** 把连续预测端点取整，限制在视频范围内并确保包含查询帧。相邻提议标签相同且区间相交时归入同一个实例。负查询、标签变化或相邻提议分离会切断实例。三次连续的出画正预测归为一组。
3. **汇总边界。** 用置信度分别对起点和终点加权平均，保证区间包含本组首末查询，且不越过相邻组的查询点。本例两侧负查询为 2535 和 2655，因此边界只能落在 [2536, 2654] 内。若同一轨道相邻实例仍有重叠，在重叠处截分。
4. **补齐并校验。** 每只手、每个阶段粒度和每种事件独立处理。不同事件合并到同一事件轨道后允许重叠，按并集补齐 `unknown` 空档。[导出结果](../output/joint_sft_v2/joint_sft_overfit_spike_prompt/epoch-5/validation/recording_20261204T042210309Z_35892_1/stage_vlm_all.json)中，该事件最终为 [2536, 2654]，与人工标注 [2555, 2646] 的 IoU 为 `92 / 119 ≈ 0.7731`。

[predict](predict.py#L135)写出启用粒度的 `stage_vlm_all.json`、`stage_vlm_combined.json`，并保留 `window_answers.json`、`generation.json` 和 `input_config.json`。[test](predict_timeline.py#L31)仅导出标注文件，`--output -` 时向标准输出写按模式索引的 JSON。计算留出测试集分数要使用 `evaluate --split test`。

### 9.2 评估公式

[区间匹配](evaluate.py#L13)限定在同一录制、同一只手、同一任务和同一类别内。设真值为 `[a,b]`、预测为 `[x,y]`，交集帧数为 `I = max(0, min(b,y) − max(a,x) + 1)`，则 `IoU = I / ((b−a+1) + (y−x+1) − I)`。动态规划在达到阈值的候选中保持时间顺序，一对一匹配，先最大化配对数，再最大化总 IoU。

设匹配数为 `TP`、预测区间数为 `P`、真值区间数为 `T`，则 `Precision = TP / P`，`Recall = TP / T`，`F1 = 2TP / (P + T)`。分母为零的指标保存为 `null`。跨录制汇总时先累加计数，再计算整体 F1。

| 指标 | 统计对象与解释 |
| --- | --- |
| 阶段区间 F1 | 默认 IoU ≥ 0.5，主指标包含 `unknown`，`named` 另计具名阶段。帧准确率按同手同类重叠的帧数占总标注帧数计算 |
| 事件区间 F1 | 只计九类具名事件，独立于阶段匹配。micro-F1 汇总各类计数，macro-F1 平均有定义的各类 F1。主阈值为 0.5，另报 0.1、0.3 |
| 边界和时长误差 | 只在匹配对上，分别取起点、终点、区间长度绝对误差的中位数，单位均为源帧 |
| `event_queries` | 每条录制在合并前对每帧查询、每只手、每类事件计分。原始端点误差覆盖所有真实正例，包括分类漏判的正例 |
| `handover_consistency` | 比较左右手预测的同方向交接区间，单独衡量预测一致性。两手均预测错误时也可能一致 |

[评估器](evaluate.py#L200)将捕获到的无效预测计入 `invalid_recordings`，该条按空预测参与区间计分。[选模](train.py#L194)优先选择无效录制较少的轮次，数量相同时再按下式比较，式中 F1 均取 IoU 0.5，事件使用 micro-F1。

| 模式 | `best.json` 的验证分数 |
| --- | --- |
| `both` | 0.4 × All F1 + 0.4 × Combined F1 + 0.2 × Event F1 |
| `all` 或 `combined` | 0.8 × 启用的阶段 F1 + 0.2 × Event F1 |

[计算分数](evaluate.py#L137)时缺失的 F1 按 0 处理。有验证数据时还分别保存 `best_stage.json` 和 `best_event.json`。没有验证数据时，`best.json` 选择逐录制平均训练损失最低的一轮。每条录制内部先平均窗口损失，各录制再等权平均。

## 10. 本机复核结果与复现路径

### 10.1 已核实的运行证据

**本次重新执行的检查。** 使用仓库 Python 3.11 环境从原始文件重建清单，运行 [check_data](check_data.py#L28) 和[联合训练测试](test_joint_frames.py#L24)。指定重建后的清单后，14 项测试全部通过，包括真实标注端点往返、事件独立计分、加权交叉熵、回归梯度及小模型断点恢复。端点往返测试向解码器提供理想答案，用来验证区间能否还原。

默认配置下，12 条录制共有 2,093 个常规窗口。编码检查中最长窗口为 2,230 个 token。下表统计至少包含一个查询帧的标注区间，分母为该集合标注总数。阶段列均计入 `unknown`。

| 默认清单 | 常规窗口 | All 常规覆盖 | Combined 常规覆盖 | 具名事件常规覆盖 | 补充后事件覆盖 |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 1,316 | 754 / 758 | 480 / 480 | 196 / 199 | 199 / 199 |
| val | 391 | 257 / 258 | 164 / 165 | 71 / 71 | 不补充 |
| test | 386 | 290 / 294 | 187 / 187 | 97 / 99 | 不补充 |

训练集漏采的三个事件为两次 `PSM hit ECM` 和一次 `drop ring`。测试集漏采的两次 `PSM hit spikes` 各持续 25 帧，约 0.42 秒。它们在常规网格上没有对应的正查询。覆盖率只衡量查询位置与标注的关系，与分类是否答对、预测区间的 IoU 是否达标是三个不同问题。

本次对全部窗口做了编码预算检查，对第 3 章的一个真实窗口额外做了像素解码和张量检查。另在 CPU 上比较了第 8 章的权重，并用第 5 轮保存的 `window_answers.json` 重新执行区间组装、区间评估和事件查询评估，结果与[原指标文件](../output/joint_sft_v2/joint_sft_overfit_spike_prompt/epoch-5/validation/metrics.json)一致。本次没有重新启动 GPU 训练或全量推理。

**已保存的单条录制实验。** [实验配置](../output/joint_sft_v2/joint_sft_overfit_spike_prompt/config.json)指定 `overfit_id=recording_20261204T042210309Z_35892_1`，训练和评估都用这条 18,470 帧的视频。每轮有 154 个常规窗口、0 个补充窗口、106 个重复窗口，共更新 260 步。评估只用 154 个常规窗口中的 616 个查询帧。以下数据来自[五轮实验记录](../output/joint_sft_v2/joint_sft_overfit_spike_prompt/overfit_report.json)和[训练日志](../output/joint_sft_v2/joint_sft_overfit_spike_prompt/run.log)。

| 轮次 | 累计更新 | 平均训练损失 | All 区间 F1 | Combined 区间 F1 | Event 查询 F1 | Event 区间 micro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 260 | 7.7956 | 0.0241 | 0.1240 | 0.0542 | 0.0084 |
| 2 | 520 | 4.3005 | 0.1533 | 0.2121 | 0.2437 | 0.1135 |
| 3 | 780 | 3.5292 | 0.3429 | 0.3494 | 0.4942 | 0.1835 |
| 4 | 1,040 | 2.7428 | 0.4352 | 0.5197 | 0.5489 | 0.2037 |
| 5 | 1,300 | 2.1817 | 0.5028 | 0.7407 | 0.6449 | 0.3111 |

[第 5 轮](../output/joint_sft_v2/joint_sft_overfit_spike_prompt/best.json)的综合分数为 0.5596，无效录制数为 0。以下误差只统计 IoU ≥ 0.5 的匹配对，单位为源帧。

| 任务 | 命中 / 预测 / 标注 | 精确率 | 召回率 | 起点误差中位数 | 终点误差中位数 | 时长误差中位数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All Stage | 45 / 105 / 74 | 0.4286 | 0.6081 | 26 | 19 | 44 |
| Combined Stage | 40 / 64 / 44 | 0.6250 | 0.9091 | 22.5 | 22.5 | 47.5 |
| Event | 14 / 74 / 16 | 0.1892 | 0.8750 | 7.5 | 14.5 | 19 |

[单条过拟合检查](joint_overfit.py#L12)默认要求每项任务都有标注、F1 至少 0.9、起点和终点误差中位数各不超过 60 帧，且没有无效录制。第 5 轮三项边界误差均在阈值内，但三项区间 F1 都低于 0.9，五轮中没有一轮通过全部条件。

**独立的多录制实验。** [8B 训练配置](../output/joint_sft_v2/joint_sft_8b_train/checkpoints/config.json)采用第 2 章所述的另一份划分。按该清单重建第 1 轮采样，得到 1,337 个常规窗口、3 个补充窗口、706 个重复窗口，共 2,046 步，与[该次日志](../output/joint_sft_v2/joint_sft_8b_train/run.log)一致。[训练与导出](../output/joint_sft_v2/joint_sft_8b_train/status.txt)于 2026-12-15 10:29（纽约时间）完成。10 轮中，[第 8 轮](../output/joint_sft_v2/joint_sft_8b_train/checkpoints/best.json)以验证综合分数 0.2945 入选。以下为该 checkpoint 的[分集合结果](../output/joint_sft_v2/joint_sft_8b_train/metrics_by_split.json)，均按 IoU ≥ 0.5 统计。第 6.2 节多录制权重表也取自该轮。

| 集合 | 录制数 | All Stage F1 | Combined Stage F1 | Event micro-F1 |
| --- | ---: | ---: | ---: | ---: |
| train | 8 | 0.5816 | 0.6983 | 0.3274 |
| val | 2 | 0.2713 | 0.4183 | 0.0933 |
| test | 2 | 0.2907 | 0.4297 | 0.0870 |

### 10.2 当前数据的复现条件

从仓库根目录运行，使用[项目依赖](requirements.txt)和本地 Pro-8B 快照。准备数据需要能访问 `Error_dataset/` 下的源视频和两份标注。以下命令使用一个新的结果目录，避免覆盖已保存的实验。后续命令沿用同一 Bash 会话中的变量。

```bash
work=$(mktemp -d "$PWD/output/report-v2-XXXXXXXX")
manifest="$work/manifest.json"
bash SFT/run.sh prepare_data --seed 2025 --output "$manifest"
sha256sum "$manifest"
SFT_TEST_MANIFEST="$manifest" .venv/bin/python SFT/test_joint_frames.py -v
bash SFT/run.sh check_data --manifest "$manifest" --output "$work/check.json"
```

第 2 章默认清单在本机的 SHA-256 为 `2f6817697c143a2e2ea1e2319914179ebcbf3e93af7cac9298ed7ab9889f1ff9`。清单包含视频绝对路径，迁移机器后路径变化也会改变哈希。需要逐窗验证像素解码时运行下条命令。

```bash
bash SFT/run.sh check_data --decode --manifest "$manifest" --output "$work/decode.json"
```

复现第 10.1 节的**单条录制实验**时，使用该次保存的清单并显式指定录制。单条训练不指定 ID 时，[脚本](joint_overfit.py#L40)会自动选训练集中具名事件最多的一条。下列训练、单步检查和模型推理均需 BF16 CUDA 资源。

```bash
saved=output/joint_sft_v2/joint_sft_overfit_spike_prompt
bash SFT/run.sh joint_overfit --manifest "$saved/manifest.json" \
  --recording-id recording_20261204T042210309Z_35892_1 \
  --model 8B --epochs 5 --out "$work/overfit"
```

复现**多录制训练**时，先用划分种子 `838265108` 生成清单，训练种子仍用 `2025`。下面直接调用 `train.py`，将训练、留出测试和外部视频推理分开执行。要使用第 2 章的默认划分，可将 `multi` 设为上面的 `"$manifest"` 并跳过重新划分。

```bash
multi="$work/manifest_8b.json"
bash SFT/run.sh prepare_data --seed 838265108 --output "$multi"
bash SFT/run.sh smoke --manifest "$multi" --output "$work/smoke.json"

run="$work/pro8b"
.venv/bin/python -u SFT/train.py --manifest "$multi" --out "$run" \
  --model 8B --seed 2025 --epochs 10 --stage-mode both \
  --fps 10 --resolution 256 192 --window-seconds 4 --window-step 2 \
  --prediction-stride 0.5 --rank 16 --alpha 32 --lr 2e-5 \
  --frame-lr 1e-3 --event-frame-lr 1e-4 --event-positive-fraction 0.5 --grad-clip 1 \
  --event-ce-weight 1.0 --timing-weight 1.0 --stage-frame-weight 1.0 --event-frame-weight 1.0

best=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$run/best.json")
bash SFT/run.sh evaluate --adapter "$best" --manifest "$run/manifest.json" \
  --split test --out "$work/test_metrics"
bash SFT/run.sh predict --adapter "$best" --video test.mp4 --out "$work/prediction"
bash SFT/run.sh test --adapter "$best" --video test.mp4 --output "$work/annotations"
```

若改用 [run.sh train](run.sh#L13)，启动器会默认传入仓库上一级的 `../test/test.mp4`。训练完成后另用最佳 checkpoint 预测该视频，结果位于 `output/joint_sft/logs/` 下与日志同名的 `.prediction` 目录。可用 `--test-video` 替换输入。参数搜索可先运行 `bash SFT/run.sh joint_search --manifest "$multi" --test-video test.mp4 --ablation --dry-run`，查看[五组消融配置](joint_search.py#L100)，确认阶段粒度、抽帧率和查询间隔。

### 10.3 读实验结果时应区分的问题

- **短事件有没有被问到？** 先看 `check_data` 的 `regular` 与 `with_supplements`。训练补充点需要真值，部署时无法照搬。验证网格漏掉短事件时，可在相同划分上比较 0.5 秒和 0.25 秒的查询间隔，同时记录每窗题数、token 数和训练步数。
- **模型把事件分错了，还是区间没有匹配上？** 第 5 轮有 11,088 道事件题，真实正例 74 道，预测为 Y 的有 140 道，答对其中 69 道。合并后有 74 个预测区间，匹配 14 个。两个“74”分别代表真实正例题数和预测区间数。把区间 IoU 阈值从 0.5 放宽到 0.1，事件 F1 只从 0.3111 增至 0.3333。60 个未匹配预测中，`PSM hit spikes` 占 36 个，`PSM out of view` 占 16 个。优先检查这两类的误报和重复分段最有依据。
- **高帧准确率是否意味着动作分段可靠？** 同一轮 All Stage 帧准确率为 91.84%，却预测了 105 段，只有 45 段与真值匹配。一个长动作即使大部分帧分类正确，被切成多段后也可能只匹配一次。阅读结果时应并列查看帧准确率、区间 F1、预测段数和边界误差。
- **结果能推广到哪些视频？** 单条实验检验拟合能力，验证集用于选模，留出测试集用于评估选定模型。在本批同操作者数据上，应同时标明清单、checkpoint、查询间隔、采样率、事件问法和解码规则。比较新旧版本时，还需说明阶段是否计入 `unknown`、事件是否独立匹配、误差单位是源帧还是秒。
