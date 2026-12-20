# SFT_v6（第六版监督微调）· P1 基线与 Stage 上下文

[研究计划](plan/README.md) 中的 P1 包含 Event 基线审计、按录像分折、Stage 预测检查和上下文接口。**本轮仅检查已有预测，未创建 Stage 缓存，未训练或调用模型。** 三种帧率通过参数显式选择，没有默认的 Stage checkpoint（模型检查点）。

## 本轮结果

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

## 在项目根目录运行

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
|`held_out`|Stage 未用于训练的验证录像，可能参与过选模|
|`oof`（Out-of-Fold，折外预测）|指定 `--splits train --fold N --stage-run <该折实验目录>`，仅接受训练清单与第 N 折一致的模型，仅处理该折留出的录像。每折独立目录|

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
