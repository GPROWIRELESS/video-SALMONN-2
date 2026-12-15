# Whole-video timeline SFT

Each example pairs a complete `recording_*/left.mp4` with the adjacent `stage_vlm.json`. The two JSON tracks refer to instruments in this single camera view. One forward pass receives the frames sampled across the full recording and learns the complete answer in source-frame coordinates. Frame numbers start at 1 and include both endpoints. Use `unknown` for periods outside the named stages and `["unknown"]` when no named event is identified. The training target includes these periods for each hand, simultaneous actions, and shared transition endpoints. SFT rejects the legacy `none` label in stages, events, and saved timeline prompts.

Run the commands below from the repository root. The launcher uses the repository Python 3.11 virtual environment, and loads the FFmpeg and compiler modules on the project cluster. The implementation uses the Pro model, PyTorch SDPA, PEFT, Transformers and Decord. The tested Python package versions are in `SFT/requirements.txt`. Results default to `output/whole_video_sft/`.

## Prepare and inspect

```bash
bash SFT/run.sh prepare_data
bash SFT/run.sh check_data --decode
```

The manifest snapshots the targets, video paths, frame counts, split assignments and event counts. Preparation validates each annotation, and training validates every recording in the manifest before loading the model. When the annotations include `unknown`, preparation uses the adjacent `stage.csv` to verify and fill gaps in sparse tracks. Both labels must be `unknown` on every corresponding frame in that hand’s CSV columns. Discovery uses the exact reference filename. With eight recordings, the default split uses six for training, one for validation, and one for testing. Seeded selection prefers holdouts that retain examples of each event in training. If operator identities are available, pass `--group-map groups.json` to preparation. Its keys are recording directory names and its values are operator IDs. All recordings for a given ID stay in the same split. With the default grouping, performance measures generalization to held-out recordings. Operator identity is unverified.

The input check counts prompt and supervised tokens, verifies the assistant answer round trip, and records the number of sampled frames for each recording. The `--decode` option checks every visual grid. The decoder reads small resized batches and preserves aligned temporal patches. Prediction and training share the frame sampler, timestamp tags and chat formatting.

## Verify memory and train

### Joint Pro-8B LoRA and numeric timing

```bash
bash SFT/run.sh train --joint-timing --model 8B --epochs 10 \
  --manifest output/whole_video_sft/manifest.json \
  --out output/whole_video_sft/pro8b_joint_10ep --test-video ../test/test.mp4
```

This mode reads the manifest's training videos directly in windows. The default is two seconds. Set `--window-seconds` to change the duration. Each window produces one optimizer update. At its midpoint, fixed next-token questions supervise each hand's stage and the events listed for its annotated interval. Those event annotations give interval-level supervision. A separate head on the same language hidden states predicts the elapsed and remaining seconds within the annotated interval, capped at one window duration in each direction. Language cross-entropy and numeric Smooth L1 loss are added before backpropagation. The language Q/K/V LoRA uses the configured learning rate and the boundary head uses 0.001. The frozen base weights supply the backbone. Window-center sampling can miss intervals shorter than the window.

Each epoch checkpoint contains both `adapter_model.safetensors` and `joint_timing.pt`. Use the epoch directory as `--adapter` for `test`, `predict`, or `evaluate`. These commands use the saved window length and the joint decoder, which merges consecutive matching stages and maps predicted times to inclusive source-frame ranges. Validation and the launcher's final test use this same decoder. To continue a run, repeat the training command with `--resume` and the desired total epoch count.

To run the single-recording memorization check at 10 FPS, use a fresh output directory:

```bash
bash SFT/run.sh joint_overfit --fps 10 --out output/whole_video_sft/joint_overfit_10fps
```

At 10 FPS a full two-second window supplies about 20 frames during training and validation. The adapter saves this rate for prediction. Repeat the same FPS when resuming a run.

#### Search joint training parameters

```bash
bash SFT/run.sh joint_search
```

Pass `--fps 10` to run every trial at 10 FPS, or `--fps 4 10` to compare both rates. Use a separate output directory for the new grid. For example:

```bash
bash SFT/run.sh joint_search --fps 10 --out output/whole_video_sft/joint_search_10fps
```

The default grid runs four sequential 10-epoch trials. It combines LoRA learning rates 2e-5 and 5e-5 with gradient norm limits 1.0 and 0.5. Each trial starts from Pro-8B with the same seed and training split. Pass `--model 32B` to start each trial from Pro-32B. The timing head learning rate defaults to 0.001 and the timing loss weight to 1.0. Use `--dry-run` to preview the grid. Each axis accepts one or more values, for example `--lr 2e-5 --grad-clip 1 0.5 --timing-weight 0.5 1 --out output/timing_weight_search`.

Use `--window-seconds 4 6 8 10` to sweep four window lengths. Supply a single value for each other axis to vary only window length.

The search ranks each trial's best epoch on the validation split by fewest invalid recordings, highest stage segment F1, then highest event micro-F1. The leaderboard also records matched boundary errors in seconds. The selected checkpoint then predicts on `../test/test.mp4` once (override with `--test-video`). Find `leaderboard.json`, `winner.json` and `test_prediction.json` under `output/whole_video_sft/joint_search/`. Each epoch's `steps.json` reports the mean gradient norm before clipping and the fraction of window updates clipped, by recording. Repeating the same command resumes an interrupted trial at the last completed epoch and skips completed trials. Use a different output directory when changing the grid.

### Whole-video language training

Every invocation of the trainer, including a resume, prints its log path and writes a fresh `output/train-<run-name>-<timestamp>-*.log` in the top-level output directory. The log updates after every optimizer step with the recording ID, loss, gradient norm, and peak GPU memory. It also records checkpoint saves, validation scores when available, and training errors.

After training finishes, `bash SFT/run.sh train` automatically runs the JSON-only test on `../test/test.mp4` (relative to the repository root). Pass `--test-video /path/to/another.mp4` to choose another video. The launcher uses this run's `best.json`: validation timeline metrics select the checkpoint when available, and the lowest mean per-recording training loss selects it for all-training runs. The prediction appears beside that invocation's log as `output/train-<run-name>-<timestamp>-*.stage_vlm.json`. The log records the selected adapter and the exact prediction path.

```bash
bash SFT/run.sh smoke
bash SFT/run.sh train --out output/whole_video_sft/pro8b --epochs 3
```

The smoke command runs a disposable update on the longest tokenized sequence and writes `smoke.json`. The trainer starts from the local Pro-8B snapshot. Defaults are 4 FPS, 256 × 192, BF16, rank 16, alpha 32, dropout 0.05 and learning rate 2e-5. Targets train the language attention Q/K/V LoRA parameters with the native causal loss. Each optimizer step processes one whole recording. The training and generation prompts omit all annotated intervals. Prompt tokens and visual placeholders are masked from the loss.

Launch a single Python process. The model places contiguous decoder layers on the visible GPUs and keeps the vision encoder intact. Control the GPUs with `CUDA_VISIBLE_DEVICES`. The same commands accept `--model 32B` and a separate `--out` directory. Run `smoke --model 32B --output output/whole_video_sft/smoke32b.json` on the intended hardware first. To change visual density, pass matching `--fps` and `--resolution WIDTH HEIGHT` to check, smoke and train.

Each epoch writes an adapter, optimizer and RNG state, per-recording training steps, and full generation results on validation. `best.json` names the checkpoint selected by fewest malformed recordings, then stage F1, then event micro-F1. Resume from the last completed epoch with the same settings and output directory. An interrupted epoch restarts from the previous complete checkpoint.

```bash
bash SFT/run.sh train --resume --out output/whole_video_sft/pro8b --epochs 3
```

For a memorization check, pass `--overfit-id RECORDING_ID` with a training ID from the manifest and a new output directory. The saved validation outputs in that run are generated from the same recording. Follow the loss, stage F1 and event scores across epochs to evaluate memorization.

To train on all eight recordings, create a separate manifest with every recording assigned to training. This run saves each epoch and writes the last checkpoint path to `final.json`. Measuring held-out segmentation accuracy requires independently labeled recordings.

```bash
bash SFT/run.sh prepare_data --all-train --output output/whole_video_sft/manifest_all8.json
bash SFT/run.sh train --manifest output/whole_video_sft/manifest_all8.json --out output/whole_video_sft/pro8b_all8 --epochs 3
```

## Predict and score

To test a video using the final all-eight-recording adapter and write a single annotation file:

```bash
bash SFT/run.sh test --video /path/to/video.mp4 --output output/my_video/stage_vlm.json
```

The `test`, `predict`, and standalone `evaluate` commands restore the adapter’s sampling FPS, resolution and prompt. Base-model inference defaults to 4 FPS. For the base model and whole-video adapters, windowed inference defaults to two seconds. It checks each window for a visible task, classifies each instrument’s stage independently, then completes its event list in compact JSON format. Window boundaries follow the video’s presentation times. Adjacent windows with the same active stage form one inclusive source-frame interval. Use `--window-seconds N` to change this inference duration. Joint adapters use the duration saved at training time.

The default test destination is `output/stage_vlm.json`. Use a new path for each prediction, or pass `--output -` to stream JSON to standard output. Model messages go to standard error. Use `--whole-video` to reproduce in-epoch validation, which generates the frame numbers directly using the training prompt.

```bash
best=$(.venv/bin/python -c 'import json; print(json.load(open("output/whole_video_sft/pro8b/best.json"))["checkpoint"])')
bash SFT/run.sh predict --adapter "$best" --video /path/to/video.mp4 --out output/whole_video_sft/example
bash SFT/run.sh evaluate --model 8B --split test --out output/whole_video_sft/base_test
bash SFT/run.sh evaluate --adapter "$best" --split test --out output/whole_video_sft/adapter_test
```

The `predict` command saves the validated `timeline.json`, checkpoint settings in `input_config.json`, per-window decisions in `window_answers.json`, and timing and question metadata in `generation.json`. Whole-video mode retains the generated text in `raw.txt`. Use a new output directory for each invocation.

The evaluator matches intervals one-to-one in chronological order for each hand and stage at temporal IoU ≥ 0.5. It maximizes the number of matches and breaks ties by total IoU. Segment F1 covers the two active stages. Median start and end errors use matched active segments, divided by the source video FPS. Event precision, recall, F1 and support include event-only intervals and penalize missed and spurious intervals. A correct event must match the hand and stage. An undefined precision or recall is recorded as JSON null. The report includes per-recording and aggregate metrics.
