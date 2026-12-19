# SFT v5 训练与时序预测

v5 用 **video-SALMONN 2 Pro 8B** 在指定源帧上判断左右手的动作阶段（Stage）和事件（Event），同时估计所在区间的起止帧。**模型能利用窗口内的动作顺序，整条视频的时间线由离线解码器拼出。** v5 [保存每次查询的原始输出](predict.py#L54-L67)，可以用同一次推理比较两种解码方式，也可以在 [CPU 上回放](replay.py#L84-L116)。

## 1. 当前实验与结果

代码默认用 `joint` 联合训练，窗口 4 秒、步长 2 秒、采样 10 FPS。当前工作区完成了下面两组**单任务训练**，都用 256×192 画面，每 0.25 秒查询一次。[任务和窗口默认值](joint_windows.py#L13-L46) · [训练参数](train.py#L35-L51)

| 本地实验 | 窗长 / 步长 | 采样率 | 最佳轮 / 总轮数 | 验证区间 F1（原解码 → 时序解码） |
|---|---|---|---|---|
| [Stage · P02a](../output/joint_sft_v5/p02a/stage_15s_8fps_retry/checkpoints/config.json) | 15 秒 / 2 秒 | 8 FPS | [4 / 5](../output/joint_sft_v5/p02a/stage_15s_8fps_retry/checkpoints/final.json) | [38.45% → **49.32%**](../output/joint_sft_v5/p02a/stage_15s_8fps_retry/checkpoints/epoch-4/validation/metrics.json#L696-L758) |
| [Event · v5_0_event_ddp](../output/joint_sft_v5/v5_0_event_ddp/checkpoints/config.json) | 4 秒 / 1 秒 | 60 FPS | [3 / 3](../output/joint_sft_v5/v5_0_event_ddp/checkpoints/final.json) | [3.39% → **4.38%**](../output/joint_sft_v5/v5_0_event_ddp/checkpoints/epoch-3/validation/metrics.json#L1679-L1717) |

每行固定同一轮权重，在两条验证录像上按手、类别和 IoU ≥ 0.5 匹配。Stage 取两种粒度的 F1 均值，含 `unknown`。Event 取九类 micro-F1，排除 `unknown`。Event 预测从 78 段降至 38 段，命中仍为 3/99，提升来自误报减少。[匹配](metrics.py#L19-L39) · [指标与选模](metrics.py#L105-L154)

## 2. 从录像和标注生成训练样本

1. **按录像配对。** [`prepare_data`](prepare_data.py#L37-L77) 扫描 `Error_dataset/recording_*/`，读取同目录的 `left.mp4`、`stage_vlm_all.json` 和 `stage_vlm_combined.json`。只读一路视频，JSON 中的 `left/right` 指左右两把器械。[解析标注](joint_data.py#L79-L106)时独立保留两套 Stage，两份 Event 必须一致。区间 `[a,b]` 使用从 1 开始的源帧号，包含首尾。
2. **按时间切窗。** 训练从 [output/joint_sft_v5/manifest.json](../output/joint_sft_v5/manifest.json#L1-L95) [加载视频路径、标签和划分](train.py#L166-L190)（训练 8 条、验证 2 条、测试 2 条）。程序按时间戳把每个 0.25 秒区间的中点映射成查询帧 `q`，再按步长分组，为每组取一个[上下文窗口](joint_windows.py#L125-L156)。采样率决定看多少画面，查询间隔决定在哪些帧答题。
3. **按帧查标签。** 对每只手，[查找包含查询帧的区间](joint_windows.py#L181-L204)（`a ≤ q ≤ b`），得到类别、起止帧和边界监督掩码。[All 和 Combined](joint_data.py#L9-L14) 各选一类，分别有 5 类和 3 类，均含 `unknown`。九种 Event 独立判定 Y/N，可重叠，`unknown` 表示全部为 N。仅在训练 Event 时，对漏采事件[补一个正样本查询](joint_windows.py#L167-L178)，再[重复采样](joint_windows.py#L230-L273)使含事件的窗口占比至少达到 50%。

例如清单首条录像左手的第 758 帧，监督目标是 [All 的 reach ring，687–1033 帧](../output/joint_sft_v5/manifest.json#L105-L111)、[Combined 的 reach and grab ring，687–1091 帧](../output/joint_sft_v5/manifest.json#L648-L654)，[九个事件均为 N](../output/joint_sft_v5/manifest.json#L505-L512)。

## 3. 从画面和文本得到预测

- **视频解码与预处理。** Decord 的 `VideoReader` 按目标尺寸解码，窗口内均匀抽帧，奇数帧时重复末帧补齐。`AutoVideoProcessor` 加载 `Qwen3VLVideoProcessor`，关闭二次缩放和抽帧，归一化并分块，得到 BF16 像素张量和时空网格。此流程只输入视频和文本。[读取与预处理](timeline_data.py#L30-L99)
- **视觉编码。** 冻结的 Qwen3-VL 视觉编码器用 [3D 卷积](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L55-L72)将[每 2 帧的 16×16 像素块](../video_SALMONN2_pro/qwenvl/model/configuration_qwen3_vl.py#L197-L210)投影为特征，经[视觉 Transformer](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L724-L765) 后合并 2×2 个空间块。256×192 下每两帧产生 48 个视觉 token，[填入视频占位符](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L1181-L1192)。[DeepStack](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L873-L895) 将中间层特征加到语言模型前几层。开启[视觉缓存](visual_cache.py#L184-L194)后可复用同一窗口的特征。
- **Text prompt。** [`prompts/v5/stage.yaml`](prompts/v5/stage.yaml)、[`event.yaml`](prompts/v5/event.yaml)、[`joint.yaml`](prompts/v5/joint.yaml) 分别对应三种任务，可用 [`--prompt-file`](joint_windows.py#L84-L115) 覆盖。先放带源帧号的视觉块和任务说明，再为每个查询帧追加左右手问题。标注答案不拼入输入。[问题构造](joint_frames.py#L55-L88)
- **语言解码。** [Qwen3-VL 语言解码器](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L846-L886)每窗做一次前向。取各题 `Answer:` 末尾的[隐藏状态](joint_frames.py#L90-L111)，一路经 `lm_head` 得到[候选答案概率](joint_decode.py#L9-L30)，另一路经回归头预测起止帧。没有图像重建解码器，也无需逐字生成 JSON。

**有局部时序信息，模型没有看到整条录像的动作序列。** [视觉注意力](../video_SALMONN2_pro/qwenvl/model/modeling_qwen3_vl.py#L202-L213)按双帧时间块独立计算。语言解码器能看到[按时间排列的整个窗口和全局帧号](timeline_data.py#L62-L75)，可利用查询前后的动作。[窗口间不传递隐藏状态或 KV 缓存](joint_frames.py#L98-L111)，训练也没有整段动作排序损失。[离线解码](temporal_decode.py#L196-L216)只对相邻查询做平滑和分段，不强制阶段按固定顺序出现。

## 4. SFT 更新哪些参数，如何学习边界

先冻结全部基座权重，包括视觉编码器、语言模型原权重和 `lm_head`。AdamW 只更新语言模型各层自注意力 [`q_proj/k_proj/v_proj` 上的 LoRA](model_runtime.py#L16-L20)（秩 16，α=32，初始学习率 2e-5）及启用的回归头。All、Combined 各有一个头（1e-3），九类 Event 共享一个头（1e-4），左右手共用。当前 Event 实验[从 v3 Stage 第 10 轮初始化 LoRA](../output/joint_sft_v5/v5_0_event_ddp/checkpoints/config.json#L89-L94)，回归头重新初始化。[冻结与挂载](model_runtime.py#L74-L109) · [初始化](train.py#L257-L263) · [优化器与反传](joint_frames.py#L154-L196)

每个回归头输出两个偏移量 `d左、d右`。设 `W` 为窗口覆盖的**源帧数**，预测区间为 `[q − W × d左, q + W × d右]`。Stage 用 Softplus 保证偏移非负，Event 用线性输出。监督用完整标注区间，即使端点落在窗口外也保留。[回归头](joint_frames.py#L22-L44) · [真值区间](joint_windows.py#L181-L204)

### 当前 loss

每个任务的 **loss = 分类交叉熵 + 边界回归损失**。当前[各项系数](train.py#L198-L208)均为 1。[联合模式](joint_frames.py#L138-L151)将 Stage 和 Event 两项 loss 相加，单任务只计算对应项。

- [Stage 分类](joint_frames.py#L117-L120)用全词表下一 token 交叉熵，目标为 All 的 A–E 或 Combined 的 A–C。分类和边界损失分别对启用的粒度取均值。
- [Event 分类](joint_frames.py#L122-L130)只对 N/Y 两个 logits 算加权交叉熵，再除以总权重。N 权重为 1，Y 按[每轮实际采样后的各类统计](joint_windows.py#L213-L227)取 `min(10, √(负例数/正例数))`。
- [边界回归](joint_frames.py#L131-L136)用 Smooth L1（β=1 帧），对起止误差和有效问题取均值，再除以 `W`。Stage 所有查询都参与，包括 `unknown`。Event 只有 Y 参与。

## 5. 推理如何确定最终起止帧

推理将每个查询的类别概率和回归区间写入 `window_answers.json`，按录像、手和任务独立处理。以下为 [默认时序配置](decoder.yaml)，平滑会使用后续查询，属于离线处理。[收集与双路解码](joint_decode.py#L33-L60)

| 任务 | 默认区间生成规则 |
|---|---|
| Stage | 在 ±1 秒内按置信度给各查询的首选类别投票。平滑后标签改变时，前段止于两查询帧中点向下取整，后段从下一帧开始。**默认切点不使用 Stage 回归值**，`original` 和 `hybrid` 可使用回归端点。[投票](temporal_decode.py#L120-L139) · [切分](temporal_decode.py#L156-L193) |
| Event | 每类分别对当前查询和前后各一个查询的 Y 概率取平均，达到 0.5 即激活。将回归区间限制在视频内并包含查询帧，连续且重叠的同类区间按平滑概率加权融合起止帧。负查询或区间断开会分段，不同事件可重叠，空白补 `unknown`。[概率平滑](temporal_decode.py#L142-L153) · [端点融合与补空](temporal_decode.py#L10-L66) |

以同一条录像的左手 All 为例，`reach ring` 的标注起点是 **687**。第 758 帧的[回归起点约为 589](../output/joint_sft_v5/p02a/prediction_details/recording_20261204T042210309Z_35892_1/window_answers.json#L3286-L3373)。投票后，标签在第 743 和 758 帧之间从 `unknown` 变为 `reach ring`，因此[最终导出起点为 **751**](../output/joint_sft_v5/p02a/recording_20261204T042210309Z_35892_1/stage_vlm_all.json#L2-L20)，即 `⌊(743 + 758) / 2⌋ + 1`。
