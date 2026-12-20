# V5 时序解码与验证

本分支的原生 Qwen4 模型加载和单窗口视频前向请看 [Linux HPC 上的 P01 和 P02](QWEN4.md)。入口为 `bash SFT_v5/run.sh runtime --backbone qwen4`，下文的训练、评估命令仍对应之前的实验。

P0-1 把每个窗口的模型输出保留下来，用同一份预测比较原解码和时序解码。训练、验证、预测和 CPU 回放都使用本目录的实现。模型仍由仓库内的 `video_SALMONN2_pro` 提供。保留现有训练损失、窗口采样和选分公式。

## 先看固定权重的回放结果

以下结果来自同两条验证录像，固定各自的 v4 权重、查询和历史 prompt。Stage 是 All 和 Combined 的区间 F1 均值，计入 unknown。Event 是排除 unknown 的实例微平均 F1。两者均按手和标签做 IoU ≥ 0.5 的一对一匹配。

| 验证结果 | 原解码 F1 | 默认时序 F1 | 需要同时检查的变化 |
| --- | ---: | ---: | --- |
| [C1，30 FPS，第 8 轮](../output/joint_sft_v5/replay/v4c1_stage_30fps_epoch8/metrics.json) | 34.74% | 48.23% | All 预测段从 521 降至 272，真值 294 |
| [C2，60 FPS，第 4 轮](../output/joint_sft_v5/replay/v4c2_stage_60fps_epoch4/metrics.json) | 35.26% | 47.90% | All 预测段从 437 降至 241，真值 294 |
| [A，第 3 轮](../output/joint_sft_v5/replay/v4a_ddp_1epoch_epoch3/metrics.json) | 7.11% | 9.79% | 误报从 91 降至 37，命中仍为 7/99 |
| [B，第 2 轮](../output/joint_sft_v5/replay/v4b_ddp_epoch2/metrics.json) | 3.80% | 4.88% | 误报从 56 降至 21，命中仍为 3/99 |

**1 秒半径会吞掉一部分短阶段。** 表内每格为 Stage F1 和 All 中短阶段的命中数。分母为 59 个真实的非 unknown 段，按首尾帧都计入的长度除以源视频 FPS，持续时间不超过 1 秒。先在全部区间上进行匹配，再统计短段命中。

| 录像组 | 原解码 | ±0.25 秒 | ±0.50 秒 | ±0.75 秒 | ±1.00 秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [C1](../output/joint_sft_v5/replay/v4c1_stage_30fps_epoch8/stage_sweep.json) | 34.74% · 4 | 43.36% · 5 | 46.21% · 6 | 47.04% · 3 | 48.23% · 3 |
| [C2](../output/joint_sft_v5/replay/v4c2_stage_60fps_epoch4/stage_sweep.json) | 35.26% · 6 | 43.96% · 6 | 44.19% · 3 | 46.86% · 2 | 47.90% · 2 |

如需保留两组的短段命中，优先复核 ±0.25 秒。当前默认值保留 ±1 秒作为计划中的对照。两组 Event 的召回都没有提高。上述增益只反映离线解码变化，不能用来判断新 prompt 或重新训练的效果。

## CPU 回放

从仓库根目录执行。入口默认使用 `.venv/bin/python`，可以用 `PYTHON` 指定其他解释器。所有输出示例使用新目录。当前工作区已有 [主清单](../output/joint_sft_v5/manifest.json)，在新环境可用 `bash SFT_v5/run.sh prepare_data` 从原始数据重建相同划分。

```bash
bash SFT_v5/run.sh test
bash SFT_v5/run.sh replay \
  --source output/joint_sft_v5/replay/v4c1_stage_30fps_epoch8 \
  --out output/joint_sft_v5/replay/example_c1 \
  --verify-original --sweep
```

- `--source` 支持 epoch 目录、`best*.json`、验证目录、预测目录和单条 `window_answers.json`。同目录或上级需保留 `input_config.json`，原始查询旁需有 `generation.json`。
- `--verify-original` 逐段检查原解码是否复现已保存的导出。回放保留原始查询副本和配置，可直接把新目录作为下一次回放的输入。
- `--sweep` 用于有标签且查询步长为 0.25 秒的 Stage 验证或训练数据，写入 `stage_sweep.json`。禁止用测试集选半径。
- `--decoder temporal` 默认把时序结果放在主路径。`--decoder original` 将原解码设为主结果。两种模式都只推理一次。每条录像的另一套 JSON 在 `original/` 或 `temporal/` 子目录中。
- `metrics.json` 保存主结果及 `comparison` 对照摘要，另一套完整指标在 `metrics_original.json` 或 `metrics_temporal.json`。查看 `stages.<粒度>.named.f1` 可排除 unknown，查看 `short_segments` 可按类别检查短段召回。`event_queries` 始终统计未经平滑且阈值为 0.5 的原始查询。选优、早停和学习率调度使用主结果，TensorBoard 同时记录两套指标。

## 配置与 prompt

[decoder.yaml](decoder.yaml) 可复制并通过 `--decoder-file` 指定。推理和回放依次采用显式覆盖、checkpoint 快照、默认文件。原解码固定使用逐查询最高分、原始回归边界和 0.5 事件阈值。

- Stage 按手、粒度和整条录像独立处理。`vote` 将相邻查询的最高分类别按置信度累加，半径取 `round(stage_radius_seconds / prediction_stride)`，默认左右各 4 点。`probability` 对完整分类分布求均值，`none` 关闭平滑。新生成的 `window_answers.json` 含每项的 `probabilities`。只有最高分类别和置信度的旧输出可以用 `vote`，缺失完整概率时选择 `probability` 会报错。
- `stage_boundary` 的 `midpoint` 在相邻标签变化处取查询中点，`original` 复用回归区间融合，`hybrid` 在两侧原始分类与平滑标签一致且两个端点均落在合法间隙时，按置信度融合端点和中点。其他情况回退到中点。
- Event 按手和事件类别独立计算三点均值，首尾使用实际存在的点。默认 `event_radius=1`，单位为查询点。`event_on` 和 `event_off` 控制进入和保持阈值，默认均为 0.5。`event_thresholds` 支持按类别设置两个值，须满足 `0 < off <= on <= 1`。默认按原始端点融合，`event_boundary=midpoint` 可改为中点分界。允许多种事件重叠。
- 两个平滑器都会读取后续查询，适用于离线时间线。它们不会跨录像处理。
- Event 和 Joint 明确要求放置用力过大，环被柱子弹飞才标为 `ring bounce`。正常放置或仅柱子晃动均不满足该条件。

### 编辑与核对模型输入

新训练和预览按 `--model` 和 `--task-mode` 选择默认模板。模型默认为 8B。本地 Pro 快照按文本模型配置识别。可用 `--prompt-file` 显式覆盖模板。

| 模型 | Stage | Event | Joint |
| --- | --- | --- | --- |
| 8B | [stage.yaml](prompts/v5_8b/stage.yaml) | [event.yaml](prompts/v5_8b/event.yaml) | [joint.yaml](prompts/v5_8b/joint.yaml) |
| 32B | [stage.yaml](prompts/v5_32b/stage.yaml) | [event.yaml](prompts/v5_32b/event.yaml) | [joint.yaml](prompts/v5_32b/joint.yaml) |

所有任务使用同一套 YAML 加载和校验逻辑。Stage 和 Joint 的 `stage_choices` 列出每组的 `title`、答案符号、`label` 和 `description`。`label` 对应数据集中的固定类别，修改动作定义请编辑 `description`。可以修改答案符号和 `stage_format`。每个答案必须编码成一个非特殊 token，同一组内不能重复。模型按标签对齐类别索引，重排 YAML 条目不会交换训练目标。

Event 和 Joint 将每个事件的 `label`、`description`、`exclude` 和 `question` 放在同一个 `events` 条目中。事件键和 `label` 必须与数据集一致。`event_format` 决定定义和排除条件的显示方式。`{events}` 在窗口开头按数据集顺序展开一次。每个查询帧对每只手分别提问，各事件可同时成立。`event_choices` 定义的 `inactive` 和 `active` 同时用于主提示词和二分类。

`hands` 定义 `{hand}` 的替换文本，默认使用 `left` 和 `right`。Stage 用 `questions` 定义问题，Event 使用各自的 `question`。两者共用 `query_prompt` 和 `answer_prompt`。视觉占位符和对话控制符由模型编码器和 tokenizer 处理。

使用训练时的参数可以先在 CPU 上检查实际输入。以下命令从清单中的第一条训练录像读取首个常规窗口的帧号，跳过像素解码和模型权重加载。

```bash
bash SFT_v5/run.sh preview --task-mode stage --fps 8 --window-seconds 15 \
  --window-step 2 --model 8B \
  --out output/joint_sft_v5/example_preview
```

新训练和预览均保存三份文件。训练目录名为 `checkpoints` 时，文件保存在父目录。

| 文件 | 内容 |
| --- | --- |
| `prompt.yaml` | 完整配置快照 |
| `prompt_rendered.txt` | 展开答案选项后的系统提示词和主提示词 |
| `prompt_example.txt` | 通过训练编码器生成并反解的真实窗口输入，包括视觉占位符、帧号和两手问题 |

每轮的 `input_config.json` 保存完整模板、SHA-256、主提示词和解码参数。续训时省略 `--prompt-file`，程序从实验配置恢复。显式传入时必须与实验快照匹配。修改默认模板只影响新实验。历史 V5 快照已经一次性迁移至结构化格式，原来没有动作描述的选项保留空描述。代码不再解析旧格式或自动补写旧提示词。回放 v4 数据请使用已经迁移的 V5 回放目录。

### 继续已有的双卡实验

下列示例各续训一轮，`--epochs` 表示总轮数。仅在确实需要训练时运行。P02a 的已有全量预测仍对应第 4 轮。

```bash
EPOCHS=4 bash output/joint_sft_v5/v5_0_event_ddp/run.sh --resume

NPROC_PER_NODE=2 bash SFT_v5/run.sh train --resume --epochs 6 \
  --task-mode stage --fps 8 --window-seconds 15 --window-step 2 \
  --checkpoint-layers 14 --vision-batch-size 2 --lr-scheduler plateau \
  --out output/joint_sft_v5/p02a/stage_15s_8fps_retry/checkpoints
```

## 训练与推理入口

以下是新实验的示例命令。训练需要本地模型和支持 BF16 的 GPU。多卡数据并行可在训练命令前加 `NPROC_PER_NODE=2`。续训在同一 V5 输出目录加 `--resume`，保持训练配置一致。沿用旧 LoRA 初始化新实验可指定 `--init-adapter`，回归头和优化器会重新初始化。

```bash
root=output/joint_sft_v5
bash SFT_v5/run.sh train --task-mode stage --fps 30 --window-step 2 \
  --model 8B --decoder-file SFT_v5/decoder.yaml \
  --out "$root/stage30/checkpoints"

bash SFT_v5/run.sh evaluate --adapter "$root/stage30/checkpoints/best_stage.json" \
  --split val --out "$root/stage30/eval"
bash SFT_v5/run.sh predict --adapter "$root/stage30/checkpoints/best_stage.json" \
  --video Error_dataset/recording_20261204T042210309Z_35892_1/left.mp4 \
  --out "$root/stage30/prediction"
```

当恰好两张 GPU 可见且输入嵌入与输出权重独立时，`predict` 和独立运行的 `evaluate` 自动启用双卡流水线。单进程预取视频窗口，GPU 0 处理下一窗口的视觉编码和前段语言层时，GPU 1 可继续计算上一窗口的后段语言层和预测头。结果按原窗口顺序写入。首尾窗口及视频读取期间的利用率可能较低。

## 仅用训练录像校准 Event 阈值

当前工作区已有 [四折清单](../output/joint_sft_v5/folds/)，每折 6 条训练、2 条留出。在新工作区用 `bash SFT_v5/run.sh make_folds --count 4` 生成。每折从相同基础模型独立训练，避免使用看过折内留出视频的适配器。预先固定轮数，示例取第 3 轮。四折预测齐全后再执行校准。

```bash
root=output/joint_sft_v5
for fold in 1 2 3 4; do
  bash SFT_v5/run.sh train --task-mode event --fps 60 --window-step 1 --epochs 3 \
    --manifest "$root/folds/fold-$fold.json" \
    --out "$root/oof/fold-$fold/checkpoints"
done
bash SFT_v5/run.sh calibrate \
  --folds "$root"/oof/fold-{1,2,3,4}/checkpoints/epoch-3 \
  --out "$root/calibrated"
```

校准检查折内训练清单哈希、分组、视频、标注、模型输入和每条训练录像恰好留出一次。按类别汇总左右手的实例 F1，在当前阈值和 0.1、0.25、0.5、0.75 之间搜索，并列时保留原值。校准使用原始回归边界。输出 `calibration.json` 和新 `decoder.yaml`，可通过 `--decoder-file` 加载。主验证集和测试集不参与校准。当前尚无真实的四折预测，工作区保留默认阈值。
