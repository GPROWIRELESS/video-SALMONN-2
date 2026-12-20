# 在 Linux HPC 上运行 Qwen4 P01 和 P02

P01 加载官方原生 BF16 权重，检查处理器与 Stage 的单 token 答案。P02 复用同一次加载，对一条训练录像的第一个窗口做一次视频前向。两个步骤都不加载 SALMONN、LoRA 或边界回归头，也不生成文本。

选用 [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)。该版本有 33 个权重分片，约 114 GB，包含约 41 GB 的 n-gram 嵌入表。官方当前没有约 8B 的独立 Qwen4 视频模型，小档暂留空。FP8 是同一大模型的另一种精度。

## 1. 在共享文件系统准备环境和权重

从仓库根目录执行。使用 Linux x86_64、Python 3.11 和兼容 CUDA 12.8 的 GPU 驱动。单独的虚拟环境沿用 v5 的 PyTorch 与 torchvision 版本，Transformers 升为 5.27.1。依赖见 [requirements_qwen4.txt](requirements_qwen4.txt)。

```bash
python3.11 -m venv .venv_qwen4
.venv_qwen4/bin/python -m pip install -r SFT_v5/requirements_qwen4.txt
.venv_qwen4/bin/python -m pip check
```

若集群没有该快照，在可联网的 Linux 节点预下载一次。将 `QWEN4_MODEL` 设在计算节点也可见且空间足够的目录。已有快照可直接设置目录并跳过下载。

```bash
export QWEN4_MODEL="$PWD/output/models/Qwen4-35B-A3B"
.venv_qwen4/bin/hf download Qwen/Qwen4-35B-A3B \
    --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 \
    --local-dir "$QWEN4_MODEL" --exclude 'tokenizer-compat/*'
```

运行时仅从磁盘读取。如果传入模型 ID，会在 Hugging Face 本地缓存中查找上述提交。官方 [Qwen4 tokenizer 和 processor](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README-tokenizer.md) 需要加载快照中的 Python 实现。程序先校验处理器代码、配置和词表的摘要，再启用该处理器。模型类来自 Transformers。自备目录中的权重需来自同一提交，加载时检查分片是否齐全和张量是否匹配。

## 2. 在四张 L40S 上运行

使用一个进程，保留调度器设置的可见 GPU。四卡时 GPU 0 放视觉编码器、词嵌入和第 1 层，GPU 1 放含 n-gram 表的第 2 层，GPU 2、3 各放后续 19 层，输出头在 GPU 3。其他卡数交给 Transformers 自动分配。运行入口默认使用 `.venv_qwen4/bin/python`，也可以用 `PYTHON` 覆盖。

仅检查 P01 时可省略视频。需要同时检查 P01、P02 时直接运行下一条命令，避免重复加载模型。

```bash
bash SFT_v5/run.sh runtime --backbone qwen4 --model "$QWEN4_MODEL" \
    --out output/joint_sft_v5_qwen4/p01_load.json
```

下面从 v5 清单中选第一条训练录像。也可以直接把 `LEFT_VIDEO` 设为训练录像的 `left.mp4` 路径。每次运行使用新的输出文件名。

```bash
LEFT_VIDEO=$(.venv_qwen4/bin/python -c '
from SFT_v5.timeline import read_json
rows = read_json("output/joint_sft_v5/manifest.json")["recordings"]
print(next(r["video"] for r in rows if r["split"] == "train"))')

bash SFT_v5/run.sh runtime --backbone qwen4 --model "$QWEN4_MODEL" \
    --video "$LEFT_VIDEO" --task-mode stage --stage-mode both \
    --fps 8 --resolution 256 192 --window-seconds 15 \
    --window-step 2 --prediction-stride 0.25 \
    --prompt-file SFT_v5/prompts/v5_32b/stage.yaml \
    --out output/joint_sft_v5_qwen4/p02_video_forward.json
```

## 3. 判读结果

- P01 报告包含包版本、模型和处理器类名、BF16 精度、设备分配、两组答案 token ID 和每卡峰值分配显存。遇到不匹配的权重、量化配置或不合法的候选 token 会报错。
- P02 用 Decord 读取 RGB 帧，沿用 v5 的时间窗和采样索引，关闭二次采样与缩放。官方处理器负责视频归一化、视觉占位符和模态标记，模型负责 M-RoPE。报告的源帧区间从 1 开始，含首尾。
- 当实际采到 120 帧时，预期 `video_grid_thw` 为 `[60, 12, 16]`，视觉特征为 `[2880, 2048]`，最后一个位置的 logits 为 `[1, 1, 248320]`。程序检查形状和有限值。短录像或时间戳取整可能改变帧数。
- P02 只检查视频窗口和 Stage 主提示词的前向。逐组源帧映射、各个 `Answer:` 的分类、解码、评估与训练留给后续步骤。本步骤没有 Stage 分数。

不依赖权重的 Linux 单元检查可用 `.venv_qwen4/bin/python -m unittest SFT_v5.test.test_qwen4` 运行。
