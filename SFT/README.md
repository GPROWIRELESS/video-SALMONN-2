# Joint SFT：双手 Stage、Event 与源帧区间

从仓库根目录运行。默认使用本地 Video-SALMONN-2 Pro-8B、PyTorch SDPA、BF16 和语言模型 Q/K/V LoRA。启动器使用仓库的 Python 3.11 虚拟环境，依赖见 [requirements.txt](requirements.txt)。训练、单步检查和模型推理需要支持 BF16 的 CUDA GPU。用 `CUDA_VISIBLE_DEVICES` 选择设备，模型在单个进程内跨卡放置。

`train` 只执行 Joint Training。`--joint-timing` 作为旧命令的兼容参数保留。整段视频 SFT 已弃用，旧版适配器可用于历史推理，但不能恢复新版训练。新版文件默认保存在 `output/joint_sft/`。

## 准备与检查

```bash
bash SFT/run.sh prepare_data
bash SFT/run.sh check_data
bash SFT/run.sh check_data --decode --output output/joint_sft/decode_check.json
.venv/bin/python SFT/test_joint_frames.py -v
bash SFT/run.sh smoke
```

每条录制使用同一目录下的 `left.mp4`、`stage_vlm_all.json` 和 `stage_vlm_combined.json`。`left` 和 `right` 是同一视角中的两个器械。标注采用全局源帧号，从 1 开始，包含两个端点。每条记录有 `frame_number` 和一个标签数组 `stage` 或 `events`。

- **All Stage** 包含 reach ring、grab ring、transfer ring、place ring 和 unknown。
- **Combined Stage** 包含 reach and grab ring、transfer and place ring 和 unknown。
- **Event** 包含 drop ring、handover_l_r、handover_r_l、PSM out of view、PSM hit spikes、PSM hit PSM、PSM hit ECM、wrong spikes 和 ring bounce。两个方向的 handover 分开计分。

每只手的两条 Stage 轨道各自完整覆盖视频，同一轨道不能重叠。两份文件的 Event 必须一致。不同具名 Event 可以嵌套、重叠、跨越 Stage 或发生在 unknown Stage 上。没有具名 Event 的帧用独立的 `["unknown"]` Event 区间覆盖。两种 Stage 直接读取，映射不一致的区间记录在 `stage_differences`，不会自动改写。数据准备不依赖旧版 JSON 和 CSV。

默认清单为 `manifest.json`。当前 12 条有成对标注的录制来自同一操作者，训练集、测试集和验证集按 8/2/2 划分。以下三条随机分到 `train`、`test`、`val`，每个集合各一条。其余录制随机填充剩余名额。两个 JSON、左右手和所有窗口始终跟随同一条录制。

- `recording_20261204T055153422Z_26856_1`
- `recording_20261204T060040506Z_26856_2`
- `recording_20261204T061715161Z_16404_0`

`--seed` 控制两次随机分配，默认值为 2025。复现某次训练时优先使用该次保存的清单。`--group-map` 可传入录制名到分组 ID 的 JSON 映射，上述三条必须分属不同组。`bash SFT/run.sh prepare_data --all-train` 显式取消留出，另存为 `manifest_all12.json`。全部训练时只有训练损失可用于选模，不提供留出分数。

`check_data` 统计常规查询、训练补充窗口、漏掉的区间和 token 预算。`--decode` 还解码所有窗口并检查视觉网格。`smoke` 在一个含有效 Event 的训练窗口上执行一次更新，检查 LoRA 和每个回归头的梯度，并验证临时 checkpoint 重载前后的分类和帧号输出。结果写入 `smoke.json`，不保留临时权重。

## 训练与恢复

```bash
bash SFT/run.sh train
# 等价的显式训练配置
bash SFT/run.sh train --model 8B --stage-mode both --fps 10 --resolution 256 192 \
  --window-seconds 4 --window-step 2 --prediction-stride 0.5 \
  --rank 16 --alpha 32 --lr 2e-5 --frame-lr 1e-3 --grad-clip 1 --epochs 10 \
  --manifest output/joint_sft/manifest.json --out output/joint_sft/pro8b
```

上面两条命令任选其一。使用 Pro-32B 时传入 `--model 32B --out output/joint_sft/pro32b`。继续训练时使用原命令加 `--resume`，`--epochs` 指定总轮数。配置、清单哈希和 GPU 数量必须匹配，从最后一个完整 epoch 恢复优化器和随机数状态。

### 每个窗口怎样训练

1. 用视频时间戳安排观察窗口和查询点。默认观察 4 秒，每次移动 2 秒，按 10 FPS 采样。每个完整的 2 秒区段在第 0.25、0.75、1.25 和 1.75 秒查询，视频首尾移动上下文并处理残余区段。训练时为常规查询没有覆盖的具名 Event 补充区间内随机查询。验证和推理只用常规网格。
2. 视觉帧和问题都标记为全局源帧号。`--stage-mode both` 每个查询点每只手回答一个 All Stage、一个 Combined Stage 和九个独立 Y/N 问题。单粒度模式为 `all` 和 `combined`。所有查询共享一次前向，每个窗口更新一次。分类使用固定前缀后的单 token 交叉熵，Stage 保持普通全词表交叉熵。Event 只在 N、Y 两个候选 token 上计算加权交叉熵。
3. 两个 Stage 头各自回归起止帧号。九种 Event 使用各自问题的隐藏状态，共享一个线性输出的 Event 帧偏移头。Stage 继续使用 Softplus。训练时允许 Event 偏移为负，解码时将区间约束为包含查询帧。全局预测为查询帧加上有方向的残差，远端边界可以超出窗口。Stage 包括 unknown 均计算帧回归，Event 只对正样本计算。对每个有效起止帧计算 Smooth L1，β 为 1 帧，取平均后除以该窗口的源帧数。
4. 总损失为 Stage CE 均值、Event CE、Stage 帧损失均值和 Event 帧损失之和。默认各系数为 1。可用 `--event-ce-weight`、`--stage-frame-weight` 和 `--event-frame-weight` 调整任务权重。`--timing-weight` 同时缩放两类帧损失，`--timing-lr` 是 `--frame-lr` 的别名。基座冻结，LoRA dropout 为 0.05，优化器为 AdamW。

### Event 训练与诊断

`PSM hit spikes` 保留原始标签。模型对左右手分别回答 `Does the {hand} PSM make a spike bend or wobble?`，关注 PSM 引起的弯曲或抖动。问题模板随 checkpoint 保存，旧 checkpoint 沿用训练时的问法。

每轮先保留所有常规窗口，并为未覆盖事件补充查询。随后在当前训练集内随机打乱含正例窗口，按轮次重复抽取，直至至少一半的窗口含正例。通过 `--event-positive-fraction` 调整比例，设为 0 可关闭重复抽样。仅有负例或已达到目标时不追加窗口。常规验证和测试网格保持不变。

每类 Event 的统计单位为一个查询帧、一只手和一个类别。以本轮实际训练列表中所有查询为准，包含补充和重复窗口。负例权重为 1，正例权重为 `min(10, sqrt(负例数 / 正例数))`。无正例的类别保留负例监督，权重记为 1。每个窗口按样本权重之和归一化。只训练单条录制时只统计这条录制。当前配置未使用 Focal Loss。

优化器分别设置 LoRA、Stage 回归头、Event 回归头的学习率，默认值依次为 `2e-5`、`1e-3`、`1e-4`。用 `--event-frame-lr` 调整 Event 回归头学习率。旧 checkpoint 在推理时仍按原来的 Softplus 变换恢复，训练配置不同的实验需另建目录。

`sampling.json` 记录该轮实际窗口数、每类正负样本数及权重。`steps.json` 中的 `median_postclip_grad_norm` 记录各回归头的裁剪后梯度范数中位数，Event 仅统计含正例窗口。验证结果每条录制的 `event_queries` 单独报告查询级分类指标、正负样本平均 Y 概率，以及全部真实正例上的帧偏移、边界绝对误差中位数和单帧预测数。最终区间 F1 和选模标准保持不变。

### 训练产物

每个 epoch 保存 LoRA、`joint_frames.pt`、`input_config.json`、`state.pt`、按录制汇总的 `steps.json` 和验证结果。训练日志在 `output/joint_sft/logs/`。启动器训练完成后使用本轮 `best.json` 对 `../test/test.mp4` 做推理，结果目录与日志同名并以 `.prediction` 结尾。可用 `--test-video` 指定其他文件。这一步独立于 manifest 中留出的 test 集。

## 评估、选模和推理

```bash
best=$(.venv/bin/python -c 'import json; print(json.load(open("output/joint_sft/pro8b/best.json"))["checkpoint"])')
bash SFT/run.sh evaluate --adapter "$best" --split test --out output/joint_sft/test_metrics
bash SFT/run.sh predict --adapter "$best" --video test.mp4 --out output/joint_sft/example
bash SFT/run.sh test --adapter "$best" --video test.mp4 --output output/joint_sft/annotations
```

新版适配器恢复保存的采样设置、提示词和问题词表。每只手、每个 Stage 粒度和每种 Event 分开解码。预测帧号取整，并限制在视频范围内。相邻查询的同类提议有交集时按置信度汇总，分离的提议保留为不同实例。Event 的 Y 概率在 Y/N 两个候选中计算，阈值为 0.5。输出补全未覆盖帧的 unknown 区间。handover 左右手一致性单独报告，左右手结果互不覆盖。

`test` 的 `--output` 指向新目录，按启用粒度生成 `stage_vlm_all.json` 和/或 `stage_vlm_combined.json`。若指定 `-`，标准输出为按模式索引的 JSON。`predict` 还写入 `window_answers.json`、`generation.json` 和 `input_config.json`。旧版适配器沿用原单文件格式及历史解码。

每条录制按手和类别做一对一时间区间匹配。默认 IoU ≥ 0.5。Stage 主指标含 unknown，另报具名 Stage、每类指标和帧准确率。Event 不要求 Stage 命中，统计具名 Event 的 micro/macro F1 和各类指标，额外报告 IoU 0.1、0.3。边界和持续长度误差按匹配对计算绝对误差中位数，单位为源帧。无定义指标保存为 null。

无效录制更少的 checkpoint 优先。其余按以下验证分数选取 `best.json`。

| 模式 | All Stage F1 | Combined Stage F1 | Event micro-F1 |
|---|---:|---:|---:|
| both | 40% | 40% | 20% |
| all | 80% | — | 20% |
| combined | — | 80% | 20% |

有验证集时还保存 `best_stage.json` 和 `best_event.json`。最后一轮记录在 `final.json`。

## 单条过拟合检查和参数搜索

```bash
bash SFT/run.sh joint_overfit
bash SFT/run.sh joint_search --ablation --dry-run
bash SFT/run.sh joint_search --ablation --out output/joint_sft/ablation
bash SFT/run.sh joint_search --lr 2e-5 5e-5 --grad-clip 1 0.5 --out output/joint_sft/grid
```

`joint_overfit` 默认选择训练集中具名 Event 最多的录制，也可用 `--recording-id` 指定。每个启用的 Stage 任务和 Event 都须 F1 ≥ 0.9，起止帧误差中位数各自 ≤ 60 帧，且没有无效输出。可以用 `--min-f1`、`--max-error-frames` 调整。

`--ablation` 顺序比较 combined / 10 FPS / 0.5 秒、all / 10 / 0.5、both / 10 / 0.5、both / 4 / 0.5 和 both / 10 / 0.25。其他参数取各轴首值。常规搜索对所有轴取笛卡尔积。搜索复用训练的选模规则，保存 `leaderboard.json` 和 `winner.json`，仅对胜出模型执行外部视频推理。改变配置时使用新目录。
