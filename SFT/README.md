# Joint SFT：双手 Stage、Event 与源帧区间

从仓库根目录运行。默认使用本地 Video-SALMONN-2 Pro-8B、PyTorch SDPA、BF16 和语言模型 Q/K/V LoRA。启动器使用仓库的 Python 3.11 虚拟环境，依赖见 [requirements.txt](requirements.txt)。训练、单步检查和模型推理需要支持 BF16 的 CUDA GPU。用 `CUDA_VISIBLE_DEVICES` 选择设备，模型在单个进程内跨卡放置。

`train` 支持联合训练和单任务训练。`--joint-timing` 作为旧命令的兼容参数保留。整段视频 SFT 已弃用，旧版适配器可用于历史推理，但不能恢复新版训练。新版文件默认保存在 `output/joint_sft/`。

## 选择训练任务

`--task-mode` 决定训练哪些任务。`--stage-mode` 只决定 Stage 的粒度。两个参数的默认值分别为 `joint` 和 `both`。所有模式都读取同一份完整配对清单，每只手单独预测。未启用的任务不生成提示词、问题、监督标签、回归头、优化器参数组或评估指标。

| `--task-mode` | `--stage-mode` | 每只手每个查询帧的问题数 | 监督内容 | 验证选模分数 |
|---|---|---:|---|---|
| `joint` | `both` / `all` / `combined` | 11 / 10 / 10 | Stage 和 Event 分类及起止帧 | 80% Stage 平均 F1 + 20% Event micro-F1 |
| `stage` | `both` / `all` / `combined` | 2 / 1 / 1 | Stage 分类及起止帧 | 启用的 Stage 平均 F1 |
| `event` | 忽略 | 9 | 各类 Event 的 Y/N 分类及正例起止帧 | Event micro-F1 |

以上 F1 均按时间区间 IoU ≥ 0.5 计算。`stage` 只使用打乱后的常规窗口，跳过 Event 补充查询、正例重复抽样和类别加权。`event` 保留联合训练的全部 Event 采样和损失设置。单任务训练的默认目录名追加 `_stage` 或 `_event`。

以下命令使用 v2 实验实际保存的 8/2/2 划分，分别从同一基座开始训练。将 `model=8B` 改为 `model=32B` 可运行 32B 对照。已有 v2 联合实验可直接用其 `best_event.json` 和 `best_stage.json` 作相应任务的基线。

```bash
model=8B
manifest=output/joint_sft_v2/joint_sft_8b_train/checkpoints/manifest.json
run=output/joint_sft_v3/pro${model,,}
bash SFT/run.sh train --model "$model" --manifest "$manifest" --task-mode event --out "$run/event"
bash SFT/run.sh train --model "$model" --manifest "$manifest" --task-mode stage --stage-mode both --out "$run/stage"
bash SFT/run.sh train --model "$model" --manifest "$manifest" --task-mode joint --stage-mode both --out "$run/joint"
```

自定义清单时，可用以下命令检查数据、测试保存和重载，并评估训练产物。

```bash
bash SFT/run.sh check_data --manifest "$manifest" --task-mode event --output "$run/event_check.json"
bash SFT/run.sh smoke --model "$model" --manifest "$manifest" --task-mode event --output "$run/event_smoke.json"
best=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$run/event/best.json")
bash SFT/run.sh evaluate --adapter "$best" --manifest "$manifest" --split test --out "$run/event_test"
bash SFT/run.sh predict --adapter "$best" --video test.mp4 --out "$run/event_predictions"
```

`evaluate`、`predict` 和 `test` 从 checkpoint 自动恢复任务。联合模式保留原输出格式。Stage 单任务的 `stage_vlm_all.json` 和 / 或 `stage_vlm_combined.json` 只含 Stage 区间。Event 单任务写入 `events.json`，左右手各自包含带 `frame_number` 和 `events` 的区间列表，`test --output -` 使用 `events` 作为顶层模式键。未保存 `task_mode` 的 v2 checkpoint 按联合模式加载。恢复训练必须使用原任务模式。

## TensorBoard 训练监控

`SFT/train.py` 默认将事件写到 `<out>/tensorboard/`。可用 `--tensorboard-dir 路径` 指定单次实验的日志目录，或用 `--no-tensorboard` 关闭。V4 每个实验独立写入 `output/joint_sft_v4/<实验名>/tensorboard/`，与本次实验的 `checkpoints/` 目录并列。双卡训练仅由 rank 0 写入，横轴为累计优化器更新次数。通过 `--resume` 继续训练时保留已完成轮次的数据，清除中断轮次留下的过期曲线。

每个面板只读取一个实验目录。分别在对应节点启动服务，服务只监听本机，无需 GPU。已有服务在运行时直接转发相应端口即可。

```bash
# gput070，默认端口 6006
bash SFT/run_v4.sh v4c1 tensorboard
# gput067，默认端口 6007
bash SFT/run_v4.sh v4c2 tensorboard
# 其他实验，指定单个实验目录和端口
TB_PORT=6008 bash SFT/run.sh tensorboard output/joint_sft_v4/v4a_ddp_1epoch/tensorboard
```

使用 VS Code Remote 时，在对应节点分别转发端口 6006 和 6007。若能通过 SSH 连接两个节点，也可在本地分别执行以下命令，打开 [V4-C1](http://127.0.0.1:6006/) 或 [V4-C2](http://127.0.0.1:6007/)。

```bash
ssh -N -L 6006:127.0.0.1:6006 yxl3527@gput070
ssh -N -L 6007:127.0.0.1:6007 yxl3527@gput067
```

| 指标 | 读法 |
|---|---|
| `live/rank0_loss`、`live/windows_per_second`、`live/rank0_peak_vram_gib` | 每条录制的第 1、5、10、16 步及每 25 步采样。loss 和峰值显存来自主卡，吞吐量按所有有效窗口计算 |
| `train/loss`、`train/*_ce`、`train/*_frame_loss`、`gradients/*` | 每条录制结束后聚合全部 GPU 的有效窗口，排除 DDP 补齐的样本 |
| `epoch/loss`、`epoch/number` | 本轮各录制 loss 按优化器更新次数加权的平均值，以及完成的轮数 |
| `val/score`、`val/stage_f1`、`val/event_f1` | 验证选模分数和对应任务的 F1，0.25 代表 25%。分项指标在 `stage/`、`event/`、`event_class_f1/` |
| `lr/*`、`performance/*`、`cache/*` | 本轮实际学习率、训练与验证耗时、吞吐量和训练缓存命中率 |

对于接入 TensorBoard 之前启动的 V4 实验，每次只同步一个实验。脚本读取该实验的 `run.log`、`status.txt` 和检查点，跳过已有原生事件的实验。去掉 `--watch` 只导入一次。实时模式每 15 秒检查一次，该实验结束后退出。以下为 V4-C1 的示例，V4-C2 使用独立进程并指定 `v4c2_stage_60fps` 目录。

```bash
CUDA_VISIBLE_DEVICES='' TMPDIR=/scratch/pioneer/users/yxl3527/.cache/video-SALMONN-2 \
  .venv/bin/python -u SFT/sync_tensorboard.py --watch \
  output/joint_sft_v4/v4c1_stage_30fps
```

## v4 高帧率训练

[run_v4.sh](run_v4.sh) 默认只预览参数。查看 [V4 实验说明](../output/joint_sft_v4/README.md)。从仓库根目录执行以下命令不会加载模型、启动 tmux 或更新权重。

```bash
bash SFT/run_v4.sh event plan
```

| 实验参数 | 任务 | 初始权重 | 输出目录（相对于 `output/joint_sft_v4/`） |
|---|---|---|---|
| `event` | Event 60 FPS | v3 Stage 第 10 轮 LoRA | `v4a_queue/` |
| `event-base` | Event 60 FPS | 原始 8B 基座 | `event-base/` |
| `stage` | 两种 Stage，20 FPS | 原始 8B 基座 | `stage/` |
| `v4c1` | 两种 Stage，30 FPS，双卡 DDP | 原始 8B 基座 | `v4c1_stage_30fps/` |
| `v4c2` | 两种 Stage，60 FPS，双卡 DDP | 原始 8B 基座 | `v4c2_stage_60fps/` |
| `event-from-stage` | Event 60 FPS | v4 Stage 验证最优 LoRA | `event-from-stage/` |

各组均采用 256 × 192、4 秒窗口、0.25 秒查询间隔。V4-C1 和 V4-C2 的步长为 2 秒，每个完整窗口有 8 个查询点。其他配置的步长为 1 秒，每个完整窗口有 4 个查询点。使用 v3 原始清单和当前仓库代码，直接读取原模型及已有适配器。每个实验目录下的 `checkpoints/` 保存新训练产物，清单通过符号链接共享。启动器将训练日志集中到 `run.log`。

`train` 启动训练，已有配置时自动恢复。`resume` 要求已有配置。默认用 GPU 0 和 1 进行单进程分层训练，恢复时 GPU 数量和原配置必须一致。若 V4-A 只有配置且没有完整 epoch，恢复时会校验并载入 v3 LoRA，从第 1 轮开始。之后恢复最近的完整 epoch。仅显式执行 `smoke` 才会做一次临时更新。训练结束后可单独执行 `export`，复用 v3 导出程序预测 15 条录制并分组评分。

直接运行 `SFT/train.py` 或 `SFT/smoke.py` 时，`--init-adapter` 可指定 epoch 目录或 `best_stage.json`。基座、LoRA 目标模块、秩和缩放需匹配。新训练只载入 LoRA 权重，按目标任务新建回归头和优化器。训练目录的 `config.json` 和每轮的 `input_config.json` 记录来源、任务、FPS 及权重 SHA-256。恢复训练用 `--resume`，保持原有训练配置。

V4 的 Event 实验最多训练 10 轮，默认 `EARLY_STOP_PATIENCE=3`。若连续 3 轮验证未刷新最佳成绩，启动器记录 `EARLY_STOPPED` 并正常退出。选模优先考虑无效录制数更少的轮次，其次比较 IoU 0.5 下的 Event micro-F1。平分保留更早的检查点。恢复时从已保存的验证结果计算连续未改善的轮数，满足条件时无需再训练。可用 `EARLY_STOP_PATIENCE=0` 关闭早停。直接运行 `SFT/train.py` 时用 `--early-stop-patience N` 启用，默认关闭，需要独立的验证集。

`checkpoints/best_event.json` 指向验证最优轮次，推理时使用该检查点。`final.json` 记录最后保存的检查点、最佳检查点和停止原因。早停不会改变 AdamW 的学习率，V4 Event 的 LoRA 和事件回归头分别保持 `2e-5` 和 `1e-4`。

### V4 提示词

V4-A、V4-B 和 `event-from-stage` 使用 [event.yaml](prompts/v4/event.yaml)，V4-C1、V4-C2 和 `stage` 使用 [stage.yaml](prompts/v4/stage.yaml)。直接运行 `SFT/train.py --task-mode joint` 时使用 [joint.yaml](prompts/v4/joint.yaml)。

在 `user_prompt` 中可添加事件定义、判断依据、正反例和消歧规则。YAML 的 `>-` 将相邻行合并为空格并去掉末尾换行，`|-` 保留内部换行。默认文件沿用原训练文本。修改问题措辞时保留 `questions` 的键和模板中的占位符。程序按标签顺序填入 `{stage_choices}`、`{choices}`、`{hand}`、`{frame}` 和 `{ids}`，问题顺序与 YAML 键的排列无关。

例如，先复制一份配置，编辑后检查新实验的参数和提示词哈希。

```bash
cp SFT/prompts/v4/stage.yaml SFT/prompts/v4/stage_v2.yaml
bash SFT/run_v4.sh v4c1 plan --prompt-file SFT/prompts/v4/stage_v2.yaml --run-name v4c1_prompt_v2
```

将 `plan` 换成 `train` 可启动新实验。新实验将 `prompt.yaml` 保存到实验目录。训练配置 `checkpoints/config.json` 和每轮的 `input_config.json` 都内嵌完整模板和 SHA-256。续训和推理从这些配置恢复，编辑源 YAML 不会改变已有实验。续训时若显式指定了不同内容会报错。旧检查点缺失的模板由 [legacy_joint.yaml](prompts/legacy_joint.yaml) 补齐，请保留该文件原样。

### V4-C1 与 V4-C2 双卡 Stage 训练

在各自已分配两张 GPU 的节点上，从仓库根目录执行对应命令。将 `train` 换成 `plan` 可预览，换成 `resume` 可要求从已有配置恢复。

```bash
# gput070
tmux new-session -d -s v4c1_stage_30fps -c "$PWD" \
  'CUDA_VISIBLE_DEVICES=0,1 bash SFT/run_v4.sh v4c1 train'

# gput067
tmux new-session -d -s v4c2_stage_60fps -c "$PWD" \
  'CUDA_VISIBLE_DEVICES=0,1 bash SFT/run_v4.sh v4c2 train'
```

两组均从原始 8B 基座新建 LoRA，最多 10 轮。按验证集上的 All Stage 和 Combined Stage 区间 F1 均值选模，优先选择无效录制数较少的轮次。LoRA 和回归头的初始学习率分别为 `2e-5` 和 `1e-3`。`--lr-scheduler plateau` 在连续 2 轮验证未改善后将两组学习率减半，默认连续 3 轮未改善时早停。每轮的 `timing.json` 记录本轮和下一轮的学习率，`state.pt` 保存调度器和优化器状态。各自的 `checkpoints/best_stage.json` 指向验证最优轮次。旧的 `event-from-stage` 仍指向 20 FPS 的 `stage/`，使用 V4-C1 或 V4-C2 初始化新实验时需显式选择对应的 `best_stage.json`。

V4-C1 和 V4-C2 分别对前 14 和 25 个解码层启用梯度检查点。Stage 训练没有正例重复抽样，因此每个进程保留最多 12 GiB 的验证集视觉特征供后续轮次复用。两组与 V4-A、V4-B 共用 1080 GiB 的磁盘缓存上限，已保存的特征计入总量。按完整窗口 30 FPS 约 90 MiB、60 FPS 约 180 MiB 估算，两个 Stage 实验的训练和验证窗口合计约需 454 GiB。

双卡启动器用 `--scratch-reserve-gib 300` 为检查点和组内其他工作预留空间。写入前同时检查文件系统可用空间和 Pioneer 的 `quotagrp` 所用组配额快照。各节点通过同一把文件锁计入快照期间的新预留量。若写入会使可用空间低于 300 GiB、配额数据不可读或快照超过 75 分钟，当前录制暂停写缓存，仍可读取已有特征，未命中时按需计算。下一条录制重新检查。配额快照有延迟，其他作业的用量可能尚未计入。

### V4-A 与 V4-B 双卡训练

```bash
# 单轮测试和十轮训练使用独立的输出目录
V4A_ONE_EPOCH=1 bash SFT/run_v4.sh event plan
V4A_DDP=1 bash SFT/run_v4.sh event plan
tmux new-session -d -s v4a_event_60fps -c "$PWD" \
  'CUDA_VISIBLE_DEVICES=0,1 V4A_ONE_EPOCH=1 bash SFT/run_v4.sh event train'
tail -f output/joint_sft_v4/v4a_ddp_1epoch/run.log
```

`V4A_ONE_EPOCH=1` 指定单轮测试，输出在 `v4a_ddp_1epoch/`。从该测试继续训练（总计最多 10 轮）使用下面的 `V4A_CONTINUE=1` 命令。可在第 1 轮仍运行时提交，启动器等待运行锁释放。只有第 1 轮已保存优化器状态和验证指标，才会从最近的完整检查点恢复，输出仍在原目录。另起独立的 V4-A 实验使用 `V4A_DDP=1 bash SFT/run_v4.sh event train`，输出在 `v4a_ddp/`。

```bash
# gput070，接续已有的 V4-A 第 1 轮
tmux new-session -d -s v4a_resume_10 -c "$PWD" \
  'CUDA_VISIBLE_DEVICES=0,1 V4A_CONTINUE=1 bash SFT/run_v4.sh event resume'

# gput067，V4-B 从原始 8B 基座开始
tmux new-session -d -s v4b_event_60fps -c "$PWD" \
  'CUDA_VISIBLE_DEVICES=0,1 V4B_DDP=1 bash SFT/run_v4.sh event-base train'
```

V4-B 使用独立目录 `v4b_ddp/`。已有配置时重启命令会恢复训练。两组实验共享冻结视觉特征和磁盘容量上限，每个节点有独立的 RAM 缓存。两组均为单节点双卡 DDP，每卡一份完整模型，每次更新通常使用两个窗口。每条录制末尾不足两个窗口时，按实际窗口数计算平均梯度。比较吞吐量时使用每秒窗口数。

- **视觉注意力**。V4-A 双卡模式使用 `--vision-batch-size 2`，每次 SDPA 调用独立处理两个时间块（每块两帧）。在 L40S 上测试的 120 和 121 个时间块的窗口中，视觉输出与逐块计算逐位一致。更大的批量可能改变 BF16 舍入结果。多视频输入保留原有路径。
- **内存与预取**。双卡启动器使用 `--ram-cache-gib 24`，每个进程最多保留 12 GiB CPU 张量。只缓存当前进程在该录制中会重复处理的窗口。达到上限时按 LRU 淘汰，切换录制后释放。每个进程还会预取下一个窗口，异步写入冻结的视觉特征和 DeepStack 张量。预取缓冲、正在写入的张量、模型和解码器会占用额外内存。
- **共享缓存**。先查内存，再查 `/scratch/pioneer/users/yxl3527/.cache/video-SALMONN-2/visual-v1/`。相同视频和帧区间的特征可跨轮次、跨运行复用，问题和标签每次重新生成。按模型文件信息、视觉批大小、视频文件信息、采样和预处理配置隔离缓存。修改视觉计算或预处理逻辑时需升级缓存版本。
- **容量与计时**。60 FPS 完整窗口约 180 MiB。双卡启动器使用 `--disk-cache-gib 1080 --scratch-reserve-gib 300`，通过共享的 `.reserved_bytes` 文件在写入前预留空间。达到上限后继续读缓存，未命中的窗口按需计算。预留量包含序列化余量，重复写入或中断可能使预留量高于实际用量。每轮的 `timing.json` 记录训练、验证和整轮耗时，以及训练窗口的内存和磁盘命中数。首次训练从空缓存开始，之后的轮次可复用已有特征。
- **验证**。各进程分配整条录制并分别写出预测。第 0 个进程按清单顺序合并所有预测，计算总体 F1，验证完成后发布检查点。
- **显存**。两张 L40S 上默认仅对前 26 个解码层启用梯度检查点。直接使用 `train.py` 时，`--checkpoint-layers 0` 可完全关闭梯度检查点，需要足够的显存。

## 准备与检查

```bash
bash SFT/run.sh prepare_data
bash SFT/run.sh check_data
bash SFT/run.sh check_data --decode --output output/joint_sft/decode_check.json
.venv/bin/python SFT/test_joint_frames.py -v
TMPDIR=/scratch/pioneer/users/yxl3527/.cache/video-SALMONN-2 \
  .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=2 SFT/check_ddp.py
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

`check_data` 统计常规查询、训练补充窗口、漏掉的区间和 token 预算。`--decode` 还解码所有窗口并检查视觉网格。`smoke` 在一个训练窗口上执行一次更新，启用 Event 时选择含正例的窗口。它检查 LoRA 和每个启用的回归头的梯度，并验证临时 checkpoint 重载前后的分类和帧号输出。结果写入 `smoke.json`，不保留临时权重。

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

### 默认联合模式下每个窗口怎样训练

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

无效录制更少的 checkpoint 优先。联合模式其余按以下验证分数选取 `best.json`。

| 模式 | All Stage F1 | Combined Stage F1 | Event micro-F1 |
|---|---:|---:|---:|
| both | 40% | 40% | 20% |
| all | 80% | — | 20% |
| combined | — | 80% | 20% |

有验证集时按启用的任务额外保存 `best_stage.json` 和 / 或 `best_event.json`。最后一轮记录在 `final.json`。

## 单条过拟合检查和参数搜索

```bash
bash SFT/run.sh joint_overfit
bash SFT/run.sh joint_search --ablation --dry-run
bash SFT/run.sh joint_search --ablation --out output/joint_sft/ablation
bash SFT/run.sh joint_search --lr 2e-5 5e-5 --grad-clip 1 0.5 --out output/joint_sft/grid
```

`joint_overfit` 和 `joint_search` 都接受 `--task-mode`。每次搜索只比较同一任务模式，忽略未启用任务的搜索参数。Event 单任务的 `--ablation` 只比较 10 FPS / 0.5 秒、4 FPS / 0.5 秒和 10 FPS / 0.25 秒。

`joint_overfit` 默认选择训练集中具名 Event 最多的录制，Stage 单任务选择具名 Stage 最多的录制，也可用 `--recording-id` 指定。每个启用的任务都须 F1 ≥ 0.9，起止帧误差中位数各自 ≤ 60 帧，且没有无效输出。可以用 `--min-f1`、`--max-error-frames` 调整。

`--ablation` 顺序比较 combined / 10 FPS / 0.5 秒、all / 10 / 0.5、both / 10 / 0.5、both / 4 / 0.5 和 both / 10 / 0.25。其他参数取各轴首值。常规搜索对所有轴取笛卡尔积。搜索复用训练的选模规则，保存 `leaderboard.json` 和 `winner.json`，仅对胜出模型执行外部视频推理。改变配置时使用新目录。
