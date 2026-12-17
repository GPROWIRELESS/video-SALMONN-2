# Video-SALMONN 2 Pro 双手时间线 SFT 技术报告

本文对应提交 `1f76b2e0ed9de507bf29e31113d72c5061cc35b2` 的 `SFT/` 实现。仓库还保留了上游的原版和 Plus、Pro 训练代码。这里的入口是 [SFT/run.sh 第 12–19 行](run.sh#L12) 和 [SFT/train.py 第 92 行](train.py#L92)，模型来自 [Pro 的 Qwen3-VL 实现](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L1301)。代码链接指向仓库文件，实验产物链接指向本机 `output/`。

## 1. 当前实现了什么

任务是从机器人抓环、移环和放环的视频中，分别预测左侧与右侧器械的动作阶段、起止帧和相关事件，并输出双轨 JSON 时间线。两条轨道共享同一个相机画面和原视频的帧坐标，左右器械可以同时动作。SFT（监督微调）用人工标注构造训练目标，从本地 Pro-8B 或 Pro-32B 快照出发更新语言解码器的 LoRA。Pro 主干提供已有的视觉和语言表征，预处理、训练目标与解码规则共同决定微调能学到什么。见 [任务提示词](timeline_prompt.txt#L1)、[数据配对](prepare_data.py#L45) 和 [LoRA 安装](model_runtime.py#L16)。

| 训练路径 | 一次优化器更新看到的数据 | 监督信号 | 可训练参数 |
| --- | --- | --- | --- |
| 默认整段视频 SFT | 一条录制视频中均匀抽取的帧 | 完整 JSON 答案及结束符的下一 token 交叉熵 | 语言自注意力 Q/K/V 的 LoRA A、B |
| `--joint-timing` 联合训练 | 录制视频中一个按时间戳划分的窗口 | 两只手的阶段及事件 token 交叉熵，加起止边界距离的 Smooth L1 | 同一组 LoRA A、B，加独立边界回归头 |

两条路径共用清单、视频编码器、语言主干和训练框架。整段路径让语言模型在视频上下文中直接写原始帧号。联合路径让模型先在窗口中心判别阶段和事件，再以秒为单位回归边界，由程序拼成整段时间线。见 [训练分支](train.py#L150)、[整段更新](model_runtime.py#L69) 和 [联合更新](joint_timing.py#L99)。

## 2. 数据配对、标注契约与划分

### 2.1 源文件与 manifest

`prepare_data.py` 默认在 `Error_dataset/` 中按字典序查找 `recording_*/stage_vlm.json`，并读取每个目录的 `left.mp4`。Decord 读取原始帧数及平均帧率，JSON 作为参考答案存入 manifest。准备阶段的 `64×64` 是打开视频读取元数据时传给 Decord 的尺寸，训练分辨率由 `VideoInput` 单独设置。每条记录包含 `id`、`group`、视频绝对路径、`target`、`frames`、`source_fps`、`shared_endpoints` 和 `split`。manifest 同时保存随机种子、分组方式及按 split 统计的区间、阶段、事件计数。训练从这个固定的标注快照直接取 `row['target']`，每次编码仍会打开视频，并检查源帧数是否改变。manifest 的哈希进入训练配置，用于续训配置校验。见 [数据准备第 45–59、86–111 行](prepare_data.py#L45)、[统计与输出](prepare_data.py#L86)、[训练读取](train.py#L92) 和 [帧数检查](train.py#L157)。

一个简化的目标如下。左手两段在第 47 帧共用端点，右手事件与左手动作有时间重叠。

```json
{"left":[{"frame_number":[18,47],"stage":"reach and grab ring","events":["none"]},{"frame_number":[47,103],"stage":"transfer and place ring","events":["drop ring"]}],"right":[{"frame_number":[61,75],"stage":"none","events":["PSM out of view"]}]}
```

- 顶层必须恰好有 `left`、`right`。各轨道是数组，允许为空。区间字段必须恰好为 `frame_number`、`stage`、`events`。帧号是从 1 开始的整数闭区间 `[start,end]`，满足 `1 ≤ start ≤ end ≤ 原视频帧数`。同一手的区间按时间排列，允许空隙及相邻区间共用一个端点，禁止更大的重叠和完全重复的区间。共用端点会记录到 `shared_endpoints`。JSON 读取拒绝重复键。见 [JSON 读取](timeline.py#L16) 和 [结构校验](timeline.py#L38)。
- 两个命名阶段是 `reach and grab ring`（接近并抓取环）和 `transfer and place ring`（转移并放置环）。八个实际事件是 `drop ring`、`handover ring`、`PSM out of view`、`PSM hit spikes`、`PSM hit PSM`、`PSM hit ECM`、`wrong spikes`、`ring bounce`。事件数组非空且无重复，`none` 或 `unknown` 若出现必须独占数组。阶段外仍可有事件，例如 `stage:"none"` 搭配 `["PSM out of view"]`。在联合训练中，该区间仍可提供边界回归监督。见 [词表](timeline.py#L10)、[事件校验](timeline.py#L60)、[提示词中的阶段与事件定义](timeline_prompt.txt#L3) 和 [联合目标](joint_timing.py#L50)。
- 旧数据约定省略无阶段且无事件的区间。整段编码会再次过滤恰好为 `stage="none", events=["none"]` 的行。只要任一原始区间出现 `unknown`，准备程序就全局启用该约定，把旧的 `none` 阶段或单元素事件数组转换成对应的 `unknown`，并为每只手的前、中、后空隙添加 `unknown` 区间。存在待填空隙时，它要求 `stage.csv` 的 `Frame_Number` 逐帧连续、总行数匹配，并验证该手空隙中的 `stage_l/r` 与 `event_l/r` 原值均为 `none`。这项核对只覆盖待填的空隙。见 [补齐逻辑第 11–42 行](prepare_data.py#L11)、[启用条件](prepare_data.py#L65) 和 [整段答案过滤](timeline_data.py#L94)。

### 2.2 按录制分组划分

默认一条录制作为一个组。若有操作者 ID，可以用 `--group-map` 指定每条录制所在的组，使同组的录制只能进入同一个 split。程序先按种子打乱组，再按稀有事件覆盖择组。默认验证、测试各取 `max(1, round(组数 × 0.125))` 个组，先选 test，后选 val，其余 train。每轮优先留出包含较少「目前只剩一个组仍含该事件」的组。这是启发式覆盖策略。常规划分至少需要三个组。`--all-train` 使验证和测试都为空。窗口训练在读取训练 split 后才切窗，因此每个窗口继承其录制视频的 split。见 [分组、留出与统计第 57–97 行](prepare_data.py#L57)、[训练集选择](train.py#L95) 和 [联合切窗](joint_timing.py#L99)。

本机旧版默认 manifest 包含八条录制，train/val/test 为 **6/1/1** 条和 **257/27/34** 个双手区间，平均源帧率均约为 60 FPS。使用默认组只能衡量留出录制表现，操作者级泛化需要知道每条录制所属的操作者并重新分组。全量训练 manifest 包含八条、474 个区间，启用了 `unknown`，区间数量受空隙补齐影响。见 [默认 manifest](../output/whole_video_sft/manifest.json) 和 [全量 manifest](../output/whole_video_sft/manifest_all.json)。

## 3. 视频怎样变成模型输入

### 3.1 抽帧、时间戳与坐标

`VideoInput` 用同一本地快照加载慢版 tokenizer（`use_fast=False`）和 Transformers `AutoVideoProcessor`。快照也提供最大上下文长度。默认目标采样率 4 FPS，解码宽高 256×192。宽高须为 `patch_size × merge_size` 的正整数倍。整个录制走 `encode_frames(reader, 0, len(reader))`，窗口则传入原视频的零基半开范围 `[start, stop)`。代码以末帧结束时间减首帧开始时间得到片段时长，设帧数为 `F`、时长为 `D`、采样率为 `f`，样本数为 `min(F, max(min(2,F), round(D × f)))`。随后用整数 `np.linspace(start, stop-1, N)` 均匀取源帧索引，读取这些帧的实际开始时间并减去片段起始时间。采样间隔由源帧索引决定，具体时间戳由视频提供。见 [快照与处理器](timeline_data.py#L13)、[尺寸与读取](timeline_data.py#L24) 和 [抽帧第 54–74 行](timeline_data.py#L54)。

整段记录的首帧编号为 1，所有答案帧号保留原始坐标。例如模型看见第 1、16、31 帧，答案仍可写第 23 帧。它必须根据有限观测做时间定位，23 这个坐标仍然合法。默认片段提示使用片段内的一基源帧号，例如从原视频零基第 120 帧开始的片段把原始第 121 帧标作本段第 1 帧。`sampled_ids=True` 是可选编码方式，提供连续的一基采样序号，并在元数据中保留与原始帧号的映射。它禁止同时传入训练目标。整段和联合训练均使用默认源帧编号模式。见 [编号计算](timeline_data.py#L54)、[片段提示](timeline_data.py#L79) 和 [采样映射](timeline_data.py#L130)。

### 3.2 从 RGB 到视觉 token

以本地 Pro-8B 快照为例，`patch_size=16`、`temporal_patch_size=2`、`merge_size=2`。不足一个时间块时复制最后一个采样帧的索引、帧号和时间戳。由此保持像素、帧号及提示块一一对齐。对 256×192 输入，单个时间块的合并前网格为高 12、宽 16，共 192 个时空 patch。每个 patch 对应 `3×2×16×16=1536` 个像素分量。视觉编码器合并每个空间 `2×2` 组，得到高 6、宽 8 的 **48 个视觉 token**。若恰好采样 8 帧，则有 4 个时间块、768 个原始 patch 和 192 个视觉 token。每个块的提示串形如 `<0.13 seconds> frames 1,16 <|vision_start|>…<|vision_end|>`，中间恰有 48 个 `<|video_pad|>`。时间标签取同块采样帧开始时间的平均值，小数显示两位。见 [补齐、网格和提示块第 70–92 行](timeline_data.py#L70)、[视觉 3D 卷积](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L55) 和 [空间合并器](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L89)。

解码按 `temporal_patch_size × 16` 帧分块。Decord 按目标宽高返回 RGB，转置由 `[T,H,W,C]` 变为 `[T,C,H,W]`。processor 在此基础上缩放像素数值、归一化并打包成 patch，传参关闭额外空间 resize 与二次抽帧。本地快照的均值和标准差各通道均为 0.5，像素以 `1/255` 缩放后归一化到约 `[-1,1]`。训练校验每块的 `video_grid_thw` 与预期一致，再将各块的 `pixel_values_videos` 转 BF16 后沿 patch 维拼接。分块解决读取及 CPU 处理时的峰值大小，拼接后整个训练样本仍作为一个序列进入模型。实际调用的是快照经 Transformers 自动解析出的 processor。见 [处理器加载](timeline_data.py#L24)、[解码及校验第 117–129 行](timeline_data.py#L117) 和 [仓库内对应的 Qwen3-VL patch 打包实现](../video_SALMONN2_pro/qwenvl/data/video_processing_qwen3_vl.py#L229)。

### 3.3 Token、聊天模板和输入张量

文本 token 是 tokenizer 词表中的一个单位，token ID 是它的整数索引。词、标点和数字都可以被切成多个或合并的单位，JSON 的相邻标点也可能共享一个 token。Pro 的数字解码器按十个数字各能单独编码成一个 token 的条件构造。特定快照的 `<|video_pad|>` 是专用 ID，标记视觉向量要填入的位置。`<|vision_start|>` 和 `<|vision_end|>` 标出块边界，时间和帧号标签仍由 tokenizer 编成普通文本 token。系统消息为 `You are a helpful assistant.`，用户消息先放所有视频块和时间标签，再放任务说明。聊天模板添加角色控制符及 assistant 的生成起始部分，形成 `prefix`。给定标注后，代码把紧凑答案接到这个前缀。见 [聊天模板与前缀](timeline_data.py#L78)、[答案编码](timeline_data.py#L94) 和 [约束解码中的 token 切分](timeline_decoder.py#L13)。

| 张量 | 形状或类型 | 含义 |
| --- | --- | --- |
| `input_ids` | `[1,L]`，整型 | 聊天前缀和视频占位符。整段训练还追加完整答案及结束符，联合训练追加固定问题后缀。 |
| `attention_mask` | `[1,L]`，全 1 | 记录里所有位置都是有效上下文，单样本无序列补齐。因果可见性由语言模型另行构造。 |
| `video_grid_thw` | `[1,3]`，整型 | `[Tg,Hg,Wg]`，合并前时间块数、空间 patch 高与宽。 |
| `pixel_values_videos` | `[Tg×Hg×Wg, 3×temporal_patch_size×patch_size²]`，BF16 | 展平后的像素 patch，从视觉编码器入口读入。 |
| `labels` | `[1,L]`，整型 | 仅整段训练传入。前缀位置为 `-100`，答案位置保存正确的 token ID。联合目标由独立函数返回。 |

编码显式检查视觉占位符数量，并要求 `len(prefix) + max(reserve,len(answer)) ≤ 上下文上限`。整段训练放入真实答案，生成时为 `max_new_tokens` 留空间，联合训练为问题后缀留空间。超出预算会报错。CLI 的 `--max-tokens` 是验证和测试的生成预算。整段答案在训练时完整编码。全部 token 数与显存都取决于采样帧数和分辨率，视觉 token 增长也会增加后续语言注意力的计算量。见 [输入构造和预算检查第 89–138 行](timeline_data.py#L89)、[联合后缀](joint_timing.py#L83) 和 [整段生成预算](predict.py#L28)。

## 4. 模型怎样读取视频和文本

1. **放置设备和取词嵌入。** `load_model` 使用仓库里的 `Qwen3VLForConditionalGeneration`，以 BF16 加载主干并选用 PyTorch SDPA。单个进程用 `device_map` 分配连续语言层，视觉塔、音频塔、词嵌入、末端 norm 和输出头放在逻辑 GPU 0。GPU 0 在多卡时承担较少语言层以给视觉塔留空间。每个样本的张量先搬到词嵌入所在设备。模型把词表 ID 查成形状约为 `[1,L,H]` 的向量。这里运行的是模型层切分，训练循环一次处理一条录制或一个窗口。见 [加载与设备分配第 16–33 行](model_runtime.py#L16)、[输入上卡](model_runtime.py#L64) 和 [词嵌入入口](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L1147)。
2. **把占位符换成真实视觉表征。** 视觉塔用 Conv3D 把每个展平时空 patch 变成视觉向量，加入位置表征并经视觉 Transformer，最后由 merger 得到与语言隐藏宽度相同的向量。模型根据 `config.video_token_id` 生成掩码，检查占位位置的元素数与视觉特征相符，再用 `masked_scatter` 替换这些位置的词嵌入。文本 token 和边界 token 保留其正常嵌入。由此，重复的占位 ID 在不同位置可对应不同画面内容。SFT 批次提供视频 patch 和文本，Pro 的音频分支只有收到 `audio_feature` 才执行。见 [视觉塔前向](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L699)、[视频特征合并](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L1041)、[占位符校验](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L1109) 和 [视频与音频分支](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L1164)。
3. **给视觉与文本赋位置并做因果注意力。** 多模态 RoPE 将视频网格拆成各时间块的 `Tg=1` 子网格。每个块的视觉位置有时间、高、宽三个轴，宽高采用合并后的网格，块内相对时间轴值为 0。不同块在序列中有先后次序，显式秒数及帧号还由文本标签提供。文本位置通常沿序列递增。全 1 的输入掩码明确给出单个完整样本，避免重复视觉位置在上游掩码推断中被当作打包样本的边界。模型依然构造因果掩码，使当前位置只读取本人及之前的位置。因此输出 token 的预测可以依赖前面的视觉 token 和问题文字。见 [RoPE 网格切分](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L915)、[位置索引生成](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L986)、[输入掩码说明](timeline_data.py#L110) 和 [因果掩码](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L818)。
4. **将视觉细节继续送到语言层。** 视觉塔额外取若干中间层特征，经各自的 DeepStack merger，传给语言解码器前几个层。语言层结束后，只在对应的视觉位置执行加法。最后一层以 RMSNorm 得到隐藏状态，词表输出头 `lm_head` 将每个需要预测的位置从隐藏维度 `H` 映射到词表大小 `V`。联合训练只拿固定问句末尾位置的状态，同时将两个阶段问题的位置送给边界头。见 [视觉 DeepStack](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L733)、[视频 DeepStack 路由](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L1202)、[语言 DeepStack 加法](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L844)、[词表输出头](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L1308) 和 [联合读出](joint_timing.py#L83)。

在当前 SDPA 路径中，视觉自注意力按时间块分组运算。Conv3D 先在一个 patch 内联合编码两帧，语言解码器对整条序列建模，由答案位置整合不同时间块的表征。解码时，第一步做含视频的前缀计算，后续步骤复用 KV cache，模型的生成接口会移除像素输入。见 [视觉分组长度](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L723)、[视觉 SDPA 切分](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L219) 和 [生成时的像素输入管理](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L1455)。

## 5. 整段 SFT 的标签和损失

### 5.1 JSON 标注如何成为监督标签

整段编码先校验目标，固定手的顺序为 `left`、`right`，固定行字段顺序为 `frame_number`、`stage`、`events`，删除旧版稀疏约定下的纯空闲行。用 `json.dumps(..., separators=(',', ':'))` 得到紧凑 JSON，然后用相同 tokenizer 编码。代码检查这些 token 解码后逐字符还原原答案，并手动附加 `<|im_end|>`，使模型也学习在 JSON 结束后停止。整段前缀包含视频与提示，标注 JSON 只作为 assistant 答案追加。见 [目标构造第 93–116 行](timeline_data.py#L93) 和 [双轨顺序](timeline.py#L10)。

训练使用 teacher forcing（教师强制）。模型一次接收前缀及真实答案序列，每个目标 token 由它前一个位置的隐藏状态预测。假设 `p0,p1` 是两个前缀 token，`a0,a1` 是答案 token，标签对齐如下。

| 位置 | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| `input_ids` | p0 | p1 | a0 | a1 | EOS |
| 传入 `labels` | -100 | -100 | a0 | a1 | EOS |
| 内部对齐的下一 token 目标 `shift_labels` | -100 | a0 | a1 | EOS | -100 |

最后一个前缀位置预测首个答案 token，最后一个答案内容 token 预测 EOS。模型内部先在 labels 末尾补一个 `-100`，再取 `labels[...,1:]` 对齐同长度的隐藏状态，所以自建 labels 时只需按输入位置复制答案 ID。因果掩码保证该预测位置看不见更晚的答案。标签掩码只决定直接参与交叉熵的位置，视频、系统文字、用户提示继续影响答案预测，也能通过这些依赖影响语言 LoRA 的梯度。见 [传入 labels](timeline_data.py#L110)、[模型中的 Liger 调用](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L1395)、[本地 Liger 标签对齐第 62–95 行](../.venv/lib/python3.11/site-packages/liger_kernel/transformers/model/loss_utils.py#L62) 和 [语言因果掩码](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L830)。

### 5.2 交叉熵的数值和梯度

设位置 `t` 的最终隐藏状态为 `h_t`，词表 logits 为 `z_t = W_lm h_t`，正确的下一 token 为 `y`。单位置损失是 `−log softmax(z_t)[y] = logsumexp(z_t) − z_t[y]`。例如正确 token 的概率从 0.1 上升到 0.9，损失就从约 2.303 降到 0.105。整段损失对本条录制所有有效答案位置求平均。前缀标签和最后一个无后继的位置被 `ignore_index=-100` 排除。词表输出头的权重冻结，交叉熵对其输入仍可求导，梯度因此可以回到语言层中的 LoRA。见 [输出头](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L1308)、[训练损失分支](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L1390) 和 [本地 Liger 平均与 ignore index](../.venv/lib/python3.11/site-packages/liger_kernel/transformers/model/loss_utils.py#L27)。

训练态且传入 labels 时，模型把最后的隐藏状态和 `lm_head.weight` 交给 Liger 的 fused linear cross-entropy。实现分块计算词表线性投影及交叉熵，避免同时物化整个 `[1,L,V]` 的 logits，训练分支返回 `.loss`，`.logits` 保持为 `None`。评估/生成的普通分支可只计算末尾 logits，提供 labels 时也能计算普通 loss。见 [两种输出分支](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L1392) 和 [本地 Liger 分块实现第 40–53、90–100 行](../.venv/lib/python3.11/site-packages/liger_kernel/ops/fused_linear_cross_entropy.py#L40)。

这种训练把任务变成「给定视频与问题，写有正确语义与坐标的结构化答案」。JSON 结构、左右次序、阶段名、事件名、数字和结束符都分别产生监督。数字错误按 token 罚，损失没有直接使用「预测端点差了几帧」或区间 IoU。短事件和长事件在这一路径中的贡献取决于它们用到的答案 token，并且生成时早期错误可影响后续内容。见 [整段答案编码](timeline_data.py#L94)、[损失](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L1395) 和 [自回归生成](predict.py#L37)。

## 6. 联合训练的标签和损失

### 6.1 窗口及中心标签

`windows()` 获取每一帧的开始和结束播放时间，减去首帧的开始时间，并检查它们有限且有序。它从当前首帧开始，通过 `searchsorted` 找到起始时间达到 `首帧开始秒数 + window_seconds` 的位置作为下一窗口开头。窗口是连续、无重叠的零基半开范围，最后一窗可较短。默认窗口 2 秒。训练在一条录制内随机打乱窗口。对每个窗口，用首帧开始与末帧结束的平均值作为中心时间。对所有帧的开始时间执行 `searchsorted(..., side='right')`，得到中心对应的一基源帧号。每手取覆盖此帧的标注行。如果两行恰好共享该端点，循环中的后一行获胜。见 [窗口定义](joint_timing.py#L36)、[监督构造](joint_timing.py#L50) 和 [训练循环](joint_timing.py#L99)。

- 每手有一题阶段分类。`A` 表示抓环，`B` 表示转移和放置，`C` 表示其余情况，包括无覆盖区间和 `unknown`。
- 每手对八个实际事件各有一题。`Y` 表示该事件出现在中心所命中区间的事件数组，`N` 表示缺席。这是区间级事件归属监督。一个瞬时事件可以让同一个长区间内多个窗口均具有正标签。
- 边界目标是两个非负秒数 `[center - 标注起始帧的开始时间, 标注结束帧的结束时间 - center]`，每方向裁到 `[0,window_seconds]`。只要中心处于命名阶段或命中含真实事件的区间，该手就参加回归。纯空闲时只学语言标签。一个窗口的两个边界目标可以落到该窗口可见时间之外，最大距离受窗口长度参数约束。见 [标签、有效回归掩码和裁剪第 50–65 行](joint_timing.py#L50)。

例如窗口长度 2 秒、中心在 9 秒，左手动作标注覆盖 8.2–12.1 秒，那么左手时间回归目标为 `[0.8,2.0]` 秒。如果该区间标注 `drop ring`，该事件题为 `Y`，即使真正掉落的瞬间离中心较远。一段短动作能否被训练采到，取决于是否罩住任一窗口中心。见 [中心目标计算](joint_timing.py#L50) 和 [窗口中心](joint_timing.py#L110)。

### 6.2 同一前向产生分类与回归

`WindowQueries` 把每只手的 `stage` 和八个事件依次编成题干，追加在用联合提示词生成的聊天前缀后。题干形如 `left stage? Answer:`。代码记录 18 个 `Answer:` 末尾在序列中的位置，并验证每个候选字母在当前 tokenizer 都恰好一个 token。前向选取这 18 个位置的最终隐藏状态。每个位置经过同一个冻结的 `lm_head` 产生词表 logits。模型在因果顺序上可读前面已经放进上下文的题干，训练序列中只有题干，正确的 A/B/C 或 N/Y 一律保存在监督目标里。这个写法使两手的 18 个答案在一次主干前向里求出，也避免用前一个问题的预测作为下一个问题的输入。见 [固定提示词](joint_timing.py#L11) 和 [问句拼接与读出第 68–96 行](joint_timing.py#L68)。

边界头取每只手阶段题的隐藏状态。网络是 `LayerNorm(H) → Linear(H,128) → GELU → Linear(128,2)`，以 FP32 运算，再通过 sigmoid 乘窗口秒数，把两个预测距离约束到该量级。直接调用 `base.model` 仍然会执行 PEFT 已安装在语言自注意力里的 LoRA。前向保留从边界头及词表头到同一批隐藏状态的计算图。见 [边界头与加载](joint_timing.py#L19) 和 [共享隐藏状态](joint_timing.py#L90)。

每个窗口的计算顺序如下。

1. 选择正确答案字母的 token ID，对 18 组 **全词表** logits 求逐位置的交叉熵。`L_stage` 是两道阶段题的平均，`L_event` 是 16 道事件题的平均。`L_lang = (L_stage + L_event) / 2`，使阶段和事件各占一半语言损失。事件内部仍按题平均，稀有事件没有单独加权。
2. 针对有效手的两个距离取 `SmoothL1(beta=0.5)` 的平均。如果误差为 `e` 秒，`|e|<0.5` 时，每个标量的损失是 `0.5×e²/0.5`，其余是 `|e|−0.25`。小误差下梯度平滑，大误差下梯度大小受限。无有效手时用 `distances.sum() * 0` 产生零时间损失。
3. `L_total = L_lang + timing_weight × L_timing`，默认权重 1.0。一次 `backward()` 将语言梯度传到 LoRA，将回归梯度传到边界头与共享的 LoRA。裁剪这两组参数的联合梯度范数，再执行一次 AdamW 更新。见 [交叉熵、回归、反向和统计第 110–128 行](joint_timing.py#L110) 和 [优化器参数组](train.py#L135)。

这条路径用连续秒数直接表达时间误差，用较短上下文处理长录制。相应的监督与推理粒度取决于窗口中心、帧采样密度及距离上限。窗口越长，每条录制的优化步通常越少、单步视觉 token 越多，短阶段也越依赖切窗位置。具体效果应结合阶段、事件与边界三个指标看。见 [切窗](joint_timing.py#L36)、[边界裁剪](joint_timing.py#L50) 和 [评估统计](evaluate.py#L39)。

## 7. LoRA 为什么能学，以及训练和保存怎么做

### 7.1 实际被改动的投影

加载主干后，代码先 `model.requires_grad_(False)`，再由 PEFT 安装 adapter 或加载现有 adapter。正则 `model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj)` 只匹配语言解码器每层的三个线性投影。Q 产生当前 token 的查询，K 产生用于与查询比较的键，V 产生被注意力加权读出的内容。Q/K 归一化后应用 RoPE，SDPA 利用 Q 和 K 算注意力权重并聚合 V。LoRA 因此能微调模型如何从视频及文本的相关位置取信息，以及读取的内容如何表达。冻结参数包括主干投影的原权重、`o_proj`、MLP、视觉塔和 merger、音频塔、词嵌入、归一化层及词表输出头。视觉塔保持 `eval()`。联合路径会在 LoRA 白名单检查之后再注册可训练边界头。见 [LoRA 安装和白名单第 31–56 行](model_runtime.py#L31)、[Q/K/V 定义及使用](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L381) 和 [边界头安装](joint_timing.py#L28)。

对于某个线性层，设输入向量为 `x`，原权重为 `W₀`，`A` 形状为 `[r,d_in]`，`B` 为 `[d_out,r]`。训练前向是 `W₀x + (alpha/r) × B(A(dropout(x)))`，忽略原层可能存在的偏置。评估时 adapter dropout 关闭，此时等效增量为 `ΔW = (alpha/r)BA`，矩阵秩至多为 `r`。默认 `r=16`、`alpha=32`，因此缩放为 2，dropout 为 0.05，`bias='none'`。默认初始化是 A 随机、B 为零，起点 `ΔW=0`。B 初始为零时，A 的首步梯度通常为零，B 可以先从已有的 A 投影获得梯度。B 更新后，A 之后也可获得梯度。见 [仓库 LoRA 配置](model_runtime.py#L34)、[本地 PEFT 的矩阵和缩放](../.venv/lib/python3.11/site-packages/peft/tuners/lora/layer.py#L209)、[初始化](../.venv/lib/python3.11/site-packages/peft/tuners/lora/layer.py#L256) 和 [LoRA 前向](../.venv/lib/python3.11/site-packages/peft/tuners/lora/layer.py#L757)。

本地 Pro-8B 有 36 个语言层，隐藏宽度为 4096，Q 的输出宽度 4096，K/V 的输出宽度各为 1024。默认秩下，每层每种投影各保存两个张量。Q 是 `A[16,4096]`、`B[4096,16]`，K/V 均为 `A[16,4096]`、`B[1024,16]`。共 **216 个 LoRA 张量、10,616,832 个标量**。BF16 是主干的加载 dtype，现有 Pro-8B adapter 文件中这 216 个张量都是 FP32。边界头另存，模型规模或秩变化会改变 LoRA 数量或形状。见 [Pro-8B 快照配置](../model/models--tsinghua-ee--video-SALMONN-2-Pro-8B/snapshots/89319a9934169266b8d5da3d7d4850e9f714870f/config.json) 和 [投影维度计算](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L388)。

### 7.2 一步更新、资源和断点

- 默认整段训练学习率为 `2e-5`，默认 3 个 epoch，使用 AdamW 且 `weight_decay=0.0`。循环每个 epoch 用 `seed + epoch` 重排录制，默认种子为 2025。整段模式一次录制一更新，清梯度、前向、有限损失检查、反向传播、梯度范数裁剪到 1.0、检查范数非零，再 `optimizer.step()`。日志中的 `grad_norm` 是裁剪前范数，`peak_gpu_gib` 是各卡自上次峰值重置以来的最大已分配显存，当前训练循环没有逐步重置。联合模式每窗口执行相同步骤中的清梯度、反向、裁剪与更新，边界头默认学习率 `1e-3`，裁剪阈值由 `--grad-clip` 设置。一条录制的日志包含该条录制的窗口总更新数及窗口均值。训练未使用学习率调度或梯度累积。见 [参数默认值](train.py#L23)、[优化器与循环](train.py#L135)、[整段更新](model_runtime.py#L69) 和 [联合更新](joint_timing.py#L110)。
- 主干用支持 BF16 的 CUDA GPU。梯度检查点以 non-reentrant 模式启用，通过反向重算部分前向来减少保存的激活。训练禁用 KV cache。冻结主干减少参数梯度与优化器状态，但还需要主干权重、视觉与语言前向、能够把梯度传回 LoRA 的激活及计算。因此上下文上限通过并不等价于当前 GPU 能装下。例行 `check_data` 只检查整段编码和元数据，`--decode` 才实际解码并验证网格。`smoke` 对 token 最长的录制做一次可丢弃的前向、反向和更新，并写出 loss、范数、显存。见 [设备要求与训练配置](model_runtime.py#L16)、[梯度检查点](model_runtime.py#L46)、[数据检查](check_data.py#L9) 和 [smoke](smoke.py#L21)。
- 每个完成的 epoch 写一个 `epoch-N/`。其中有 `adapter_config.json` 和 `adapter_model.safetensors`、`input_config.json`、`steps.json`、含 AdamW 与 CPU/GPU 随机状态的 `state.pt`，有验证集时还有 `validation/`，联合路径另有 `joint_timing.pt`。训练把这些先写到临时目录，评估和状态保存完成后才重命名发布。新训练要求新的输出目录。恢复会校验原输入和训练设置及 manifest 哈希，从最后发布的 epoch 恢复 adapter、可选边界头、优化器和随机状态。新 `--epochs` 是训练的目标总轮数。未发布的一轮从头重跑。见 [续训配置校验](train.py#L108)、[加载训练状态](train.py#L130)、[保存与发布](train.py#L171) 和 [恢复边界头](model_runtime.py#L41)。
- `final.json` 指向最后一个完成轮次。`best.json` 优先最少无效录制，接着比较验证阶段 F1，最后比较事件 micro-F1。缺少验证集时，按各 epoch 的逐录制 loss 算术均值选最低者。联合模式的录制 loss 又是该录制内各窗口的均值。每次启动都写新的训练日志。通过 `run.sh train` 时，包装器默认传入仓库旁边的 `../test/test.mp4`，训练结束后用 `os.execv` 替换进程，用本轮 best checkpoint 追加一次 JSON 推理；可显式传入 `--test-video`。见 [日志和最终推理第 59–89 行](train.py#L59)、[checkpoint 选择](train.py#L190)、[排名规则](evaluate.py#L65) 和 [启动脚本](run.sh#L12)。

## 8. 怎样检查具体哪些 LoRA 权重更新了

建议依次检查可训练名单、梯度、参数差值和任务表现。四项对应不同证据：参数被允许更新、反向传播抵达参数、优化器实际改变参数、这些变化在指定数据上产生怎样的输出。

### 8.1 训练进程内检查

加载模型后，`model.print_trainable_parameters()` 可查看参数总量。逐项枚举 `model.named_parameters()`，按 `requires_grad` 过滤，并记录名称、形状、dtype 和设备。运行时名称通常含 adapter 名 `.default.`，例如 `…q_proj.lora_A.default.weight`。检查优化器参数组的对象 ID 可以确认 Tensor 确实交给优化器。在 `backward()` 与 `optimizer.step()` 之间看 `p.grad`，区分 `None`、全零及有有限非零值三种情况。要看未裁剪的逐张量梯度，探针放在 `clip_grad_norm_` 之前。跨设备的每个范数可先在各参数所在设备计算，再用 `.item()` 汇总。见 [可训练参数检查](model_runtime.py#L46)、[优化器创建](train.py#L135)、[整段反向与更新](model_runtime.py#L69) 和 [联合反向与更新](joint_timing.py#L110)。

在整段路径中，以下探针可临时替换对 `train_step` 的单次调用，用同一组 `model`、`optimizer` 和 `inputs` 观察变化。应在一次性诊断运行中使用。联合路径的梯度要在 `train_record` 的窗口循环中读取，逻辑相同，梯度范数还包含边界头。

```python
trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
optimizer_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
assert optimizer_ids == {id(p) for p in trainable.values()}

before = {name: p.detach().to(device="cpu", copy=True) for name, p in trainable.items()}
metrics = train_step(model, optimizer, inputs)
for name, p in trainable.items():
    after = p.detach().cpu()
    delta_norm = (after.float() - before[name].float()).norm().item()
    grad_norm = None if p.grad is None else p.grad.detach().float().norm().item()
    print(name, tuple(p.shape), p.dtype, p.device, grad_norm, delta_norm)
```

这段探针读取的是更新后仍保留的已裁剪梯度。若要核对某个冻结层，可另外对一个命名的主干张量做相同的前后快照，并检查 `torch.equal`。若要证明所有主干权重均未变化，需要逐个比较或校验全部主干张量，仅检查梯度范数、adapter 文件或其中一个冻结层提供的是部分证据。单步检查宜同时观察 A 和 B，零初始化下首步只见部分张量变化是预期现象。见 [模型冻结](model_runtime.py#L31) 和 [PEFT 初始化](../.venv/lib/python3.11/site-packages/peft/tuners/lora/layer.py#L256)。

### 8.2 无 GPU 时比较两个 checkpoint

每个保存目录的 `adapter_config.json` 给出 rank、缩放和目标模块。`adapter_model.safetensors` 列出保存下来的 LoRA 张量。比较同一次运行的两个 epoch，或比较同一次运行的训练前快照和训练后 adapter，可以确认逐张量变化。同一基模和配置下，也可对指定投影比较 `(alpha/r) × (B_after @ A_after − B_before @ A_before)`，它衡量评估态有效权重的增量变化。比较不同随机初始化的 adapter 时，A/B 的差值同时包含初始化区别。联合边界头单独存放在 `joint_timing.pt`。见 [两类权重的保存](train.py#L171) 和 [边界头恢复](joint_timing.py#L28)。

以下命令在仓库根目录用 CPU 读取当前实验的第 1 和第 10 轮，路径可换成自己的同一运行。

```bash
.venv/bin/python - <<'PY'
from pathlib import Path

import torch
from safetensors.torch import load_file

run = Path("output/whole_video_sft/joint_search_window_size/trial-001")
early, late = (run / "epoch-1", run / "epoch-10")

before = load_file(early / "adapter_model.safetensors", device="cpu")
after = load_file(late / "adapter_model.safetensors", device="cpu")
assert before.keys() == after.keys()
assert all(before[k].shape == after[k].shape and before[k].dtype == after[k].dtype for k in before)

changed = [name for name in sorted(before) if not torch.equal(before[name], after[name])]
for name in changed:
    delta = after[name].float() - before[name].float()
    print(name, tuple(delta.shape), "delta_l2", delta.norm().item())

print("changed LoRA tensors", len(changed), "/", len(before))
print("LoRA scalars", sum(t.numel() for t in before.values()))

if (early / "joint_timing.pt").is_file() and (late / "joint_timing.pt").is_file():
    old_head = torch.load(early / "joint_timing.pt", weights_only=True, map_location="cpu")
    new_head = torch.load(late / "joint_timing.pt", weights_only=True, map_location="cpu")
    assert old_head.keys() == new_head.keys()
    print("changed timing tensors", [k for k in old_head if not torch.equal(old_head[k], new_head[k])])
PY
```

实际读取显示，两轮之间 **216/216 个 LoRA 张量有变化**，边界头 **6/6 个张量有变化**。例如语言层 0 的 `q_proj.lora_A.weight` 差值 L2 范数约为 **0.6184**，`q_proj.lora_B.weight` 约为 **0.8167**。这里的计数是有至少一个元素变化的张量数。相同 checkpoint 的任务质量请另外看验证指标。见 [第 1 轮 adapter](../output/whole_video_sft/joint_search_window_size/trial-001/epoch-1/adapter_model.safetensors) 和 [第 10 轮 adapter](../output/whole_video_sft/joint_search_window_size/trial-001/epoch-10/adapter_model.safetensors)。

## 9. 推理、评估与模型选择

### 9.1 三条推理路径

| 路径 | 输出边界如何得到 | 关键代码 |
| --- | --- | --- |
| 整段 JSON 生成 | 贪心自回归直接输出源帧号，状态机限制合法 JSON token、类别词、事件组合、数字范围、单轨顺序和结束符。之后解析 JSON 并调用标注校验。 | [生成与解析](predict.py#L28)、[数字约束](timeline_decoder.py#L43)、[JSON 状态机](timeline_decoder.py#L65) |
| 主干或整段 adapter 的窗口推理 | 默认 2 秒。先判断任务画面是否可见，再逐手做阶段选项题，轮换字母与类别的对应关系并汇总对齐后的 logits，减弱字母偏好。使用指定手、窗口局部帧范围和当前阶段的 JSON 前缀，受约束地生成事件列表。返回窗口在原视频中的帧边界，合并相邻同类区间。 | [选项评分](window_prediction.py#L43)、[事件补全](window_prediction.py#L62)、[窗口循环](window_prediction.py#L88)、[合并规则](window_prediction.py#L30) |
| 联合 checkpoint 的窗口推理 | 使用保存的窗口秒数，每问只在合法字母中取最高 logit。每手以窗口中心减/加预测距离得到秒级边界。合并连续同阶段窗口并汇总事件，若相邻不同区间的时间预测重叠，就在两侧中心约束下截分。最后对原始帧的中点时间做二分查找，投回一基闭区间并验证。 | [加载窗口设置](model_runtime.py#L41)、[联合推理](joint_timing.py#L164)、[组装及秒到帧](joint_timing.py#L131) |

整段训练的 epoch 验证直接调用整段生成。独立 `predict`、`evaluate`、`test` 对普通 adapter 默认走窗口推理，显式 `--whole-video` 可复现整段验证的解码方式。若 checkpoint 带边界头，分发优先使用联合推理，即使指定 `--whole-video` 也会走联合窗口路径。对比实验需要同时记录采样设置、checkpoint 与解码路径。联合模式选项来自同一词表输出头，训练使用全词表交叉熵，推理约束仅在候选字母中比较。见 [epoch 验证入口](train.py#L179)、[预测分发](predict.py#L61)、[默认推理路径](predict.py#L93) 和 [JSON-only 推理](predict_timeline.py#L17)。

输出格式正确只表明解码通过结构检查。区间仍可能错过动作，或在切窗时把相邻的同阶段尝试并成一个长段。窗口事件补全最多生成 `min(--max-tokens,128)` 个 token，超过预算会登记失败。整段路径也会记录输出预算耗尽和解析失败。联合路径的纯空闲结果对旧 `none` 格式会被省略，对 `unknown` 格式会保留符合合并规则的空闲区间。`test/infer_ring_timeline.py` 另有切长视频的评估脚本，其 `video_clips.py` 采用超过 90 秒才按 60 秒边界切片的策略。两秒窗口 LoRA 训练由 `SFT/joint_timing.py` 实现。见 [整段错误记录](predict.py#L80)、[窗口事件预算](window_prediction.py#L69)、[联合空闲与合并](joint_timing.py#L131)、[长视频推理](../test/infer_ring_timeline.py#L237) 和 [长视频切片规则](../video_clips.py#L5)。

### 9.2 评估公式

- 每手、每个阶段分别做区间匹配。闭区间交集长度是 `max(0,min(end₁,end₂)−max(start₁,start₂)+1)`，IoU 是交集长度除以并集长度。动态规划在 `IoU ≥ 0.5` 的候选里做一对一、时间顺序一致的匹配。先最大化匹配数，再最大化匹配的总 IoU。见 [IoU 和匹配第 10–36 行](evaluate.py#L10)。
- 阶段 F1 只统计两个命名阶段。Precision = TP / 预测段数，Recall = TP / 标注段数，F1 = 2×TP / (预测段数 + 标注段数)。分母为零时相关指标写作 JSON `null`。起止边界误差只在已匹配的命名阶段上计算，为绝对帧差除以平均源 FPS，再分别取中位数。这个秒数换算在可变帧率视频上是近似值。边界中位误差应和匹配率一起读。见 [计数与边界误差](evaluate.py#L39)、[指标公式与汇总](evaluate.py#L70)。
- 事件计数以区间中出现的命名事件为单位，包含阶段外的事件区间。一个事件要成为 TP，必须属于已匹配、同手、同阶段的区间，并同时出现在预测和参考事件数组。漏段与多余预测都会影响事件指标。micro-F1 是先对事件汇总 TP、预测数和支持数，再计算 F1。验证中解析失败的录制会增加 `invalid_recordings`，计数时按空预测处理。见 [事件匹配](evaluate.py#L52)、[micro 汇总](evaluate.py#L75) 和 [逐录制评估](evaluate.py#L85)。

## 10. 本机复核结果与复现路径

### 10.1 已核实的运行证据

- 用本地 Pro-8B tokenizer 对旧 manifest 的八条视频运行 `check_data`，均通过帧数、前缀和答案编码检查。4 FPS、256×192 下总序列长度为 **37,740–65,434 token**。以验证视频 `recording_20261204T045302939Z_21444_1` 为例，15,597 个源帧抽取 1,040 帧，得到 24,960 个视觉占位 token、37,494 个前缀 token、695 个受监督 token（含结束符）和 38,189 个总 token。核对了前缀 labels 全为 `-100`，答案 labels 与对应 `input_ids` 一致。同一录制开头 120 个源帧的真实解码得到 `video_grid_thw=[[4,12,16]]`、192 个视觉 token，以及形状 `[768,1536]` 的 BF16 patch 张量。见 [录制清单](../output/whole_video_sft/manifest.json)、[数据检查](check_data.py#L9) 和 [编码统计字段](timeline_data.py#L130)。
- 实测此快照的 `<|video_pad|>`、`<|vision_start|>`、`<|vision_end|>`、`<|im_end|>` 分别为 151656、151652、151653、151645。单独编码 `120` 得到 `[16,17,15]`，`{"left":[` 得到 `[4913,2359,8899]`，联合答案 `A/B/C/N/Y` 分别为 32/33/34/45/56。换快照时应以其实际 tokenizer 为准。见 [tokenizer 加载](timeline_data.py#L24)、[数字约束](timeline_decoder.py#L20) 和 [联合候选检查](joint_timing.py#L76)。
- 现有 2 秒联合搜索中，保存的最佳验证阶段 F1 为 0.6032，事件 micro-F1 为 0。窗口长度搜索的 4 秒 trial 使用 4 FPS、LoRA 学习率 `5e-5`、回归头学习率 `1e-3`、裁剪阈值 0.5、两张 GPU。其第 8 轮在单条验证录制中命中 19/25 个标注阶段，预测 27 个阶段，F1 为 **0.7308**，起止中位误差约 **0.683 秒、0.567 秒**。事件有 3 个参考、8 个预测、0 个匹配，micro-F1 为 **0**。第 10 轮阶段 F1 为 0.68，因而 `final` 和 `best` 指向不同轮次。该配置的日志完成了 10 轮共 4,800 次窗口更新。本报告使用已存在的 checkpoint 和验证输出，阶段结果属于这条验证录制。见 [原搜索胜出项](../output/whole_video_sft/joint_search/winner.json)、[4 秒 trial 配置](../output/whole_video_sft/joint_search_window_size/trial-001/config.json)、[第 8 轮指标](../output/whole_video_sft/joint_search_window_size/trial-001/epoch-8/validation/metrics.json)、[第 10 轮指标](../output/whole_video_sft/joint_search_window_size/trial-001/epoch-10/validation/metrics.json) 和 [训练日志](../output/train-trial-001-20261211-191623-67gpillu.log)。

### 10.2 当前数据的复现条件

用当前 `Error_dataset/` 在内存中重跑 `prepare()`，得到 `include_unknown=True`，新清单的 train/val/test 区间数为 **381/43/50**。当前 checkout 缺少 `SFT/timeline_prompt_unknown.txt`，实测以该清单初始化默认 `VideoInput` 会抛出 `FileNotFoundError`。这影响新清单的整段训练、`check_data`、`smoke`，以及读取该标志、又未从 adapter 恢复提示词的基础模型评估。联合训练显式传入自己的 `PROMPT`，已保存的 adapter 从 `input_config.json` 恢复提示词。旧默认 manifest 走已存在的 `timeline_prompt.txt`。复现时需把所选 manifest 和提示词版本配对。见 [缺失文件的引用处](timeline_data.py#L36)、[训练选择提示词](train.py#L95)、[数据检查入口](check_data.py#L29)、[基础模型评估入口](evaluate.py#L115) 和 [adapter 推理恢复](predict.py#L17)。

从仓库根目录使用项目虚拟环境。以下命令将示例结果写进新的目录，整段诊断使用当前可读取的旧 manifest，训练命令都需要 BF16 CUDA 资源。`smoke` 需要前向与反向，先用 `check_data` 就能发现 token 预算或数据契约问题。见 [依赖版本](requirements.txt#L1)、[集群启动器](run.sh#L1) 和 [smoke 命令参数](smoke.py#L11)。

```bash
manifest=output/whole_video_sft/manifest.json
run=output/whole_video_sft/report_example_joint

bash SFT/run.sh check_data --manifest "$manifest" \
  --output output/whole_video_sft/report_data_check.json
bash SFT/run.sh smoke --manifest "$manifest" \
  --output output/whole_video_sft/report_smoke.json

# 直接调用 train.py 时，训练后的视频推理是可选项。
.venv/bin/python -u SFT/train.py --joint-timing --manifest "$manifest" \
  --window-seconds 4 --epochs 3 --out "$run"

best=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$run/best.json")
bash SFT/run.sh evaluate --adapter "$best" --manifest "$manifest" \
  --split test --out output/whole_video_sft/report_example_joint_test
```

同样的 `train.py` 在省略 `--joint-timing` 和 `--window-seconds` 时执行整段 SFT。可以使用 `--overfit-id` 把训练和验证都限制在一条训练录制，检查模型能否记住该例。专门的 `joint_overfit` 汇总每轮 loss、阶段及事件 F1 和起止误差，默认阈值是 F1 至少 0.9、两个中位边界误差至多 1 秒。`joint_search` 用固定 manifest 和随机种子构造参数网格，按验证指标排名并保存最优轮次。网格中的不同窗口长度每轮更新步数不同，比较时同时记录步数、窗口长度、FPS 和解码器。见 [单条录制选择](train.py#L98)、[过拟合检查](joint_overfit.py#L10)、[网格搜索](joint_search.py#L25) 和 [搜索参数](joint_search.py#L74)。

### 10.3 读实验结果时应区分的问题

- **数据接通。** 检查录制、标签、帧坐标和视频网格是否配对。抽帧 FPS 决定模型实际看到的时间信息，原始 60 FPS 帧号只是标注坐标。较低 FPS 或空间分辨率可能丢掉短事件及小物体细节。见 [抽帧](timeline_data.py#L60) 和 [模型占位校验](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L1109)。
- **梯度接通。** 一次成功更新可以验证形状、损失及优化器链路。每轮 LoRA 差值可证明参数发生更新。单录制过拟合检查可以进一步验证所选目标和解码能否拟合这条录制。见 [单次更新](model_runtime.py#L69)、[联合训练更新](joint_timing.py#L110) 和 [过拟合检查结果](joint_overfit.py#L20)。
- **学到了哪个任务。** 交叉熵下降表示对训练答案给出更高条件概率，结构状态机也会提高输出合规率。阶段识别、精确边界、稀有事件分类以及新操作者上的泛化各有自己的证据。在当前 4 秒试验的验证记录里，阶段 F1 与事件 F1 的差距正好展示了分开报告的必要。对新模型的泛化结论应来自留出数据，并记录比较所用的 prompt、采样密度、split、checkpoint 和解码设置。见 [阶段与事件分开汇总](evaluate.py#L75)、[4 秒验证结果](../output/whole_video_sft/joint_search_window_size/trial-001/epoch-8/validation/metrics.json) 和 [分组划分](prepare_data.py#L60)。
