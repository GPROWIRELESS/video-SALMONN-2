# SALMONN Pro-32B whole-video ring timeline

All task code and the prompt live in this directory. The Python environment is
`../.venv` at the repository root. The script uses the local SALMONN Pro model
and saves the timeline in a JSON `answer` string. Videos up to and including
90 seconds use one generation request. Longer videos are processed in
consecutive 60-second clips, including the final partial clip. The model
loads once and processes one clip at a time. Splitting happens during frame
sampling and requires no intermediate MP4 files.

For a split run, `clip-001/`, `clip-002/`, and so on contain the exact prompts
and raw predictions in clip-local coordinates. The top-level `raw_response.txt`
and output JSON contain the combined timeline. The default prompt's maneuver
and action times are converted to original-video seconds and maneuvers are
renumbered across clips. The frame-number prompt's left/right intervals are
combined using 1-based original-video frames. Free-form answers are grouped
under each clip's source time range. Times mentioned in prose stay as generated.
An action crossing a cut can appear as two partial predictions. Clip ranges
and token counts are in `config.json`.

Defaults:

- Input: `/home/yxl3527/github_project/test/test.mp4`
- Output: `/home/yxl3527/github_project/test/video-SALMONN-2-Pro-32B.json`
- Model: `tsinghua-ee/video-SALMONN-2-Pro-32B`, BF16, split over two GPUs
- Sampling: 4 FPS, 61,250 pixels per sampled frame budget
- Generation: greedy decoding, up to 8,192 new tokens, SDPA attention
- Audio: disabled for this visual task

The previous whole-video run used **30 FPS** with **160 x 128** model input.
To use those sampling settings and overwrite the JSON at the default path:

```bash
CUDA_VISIBLE_DEVICES=0,1 bash test/run_salmonn32b.sh \
  --fps 30 --resolution 160 128 --mlp-chunk-tokens 4096 --overwrite
```

`--run-dir` can select a separate directory for settings, prompt, and logs.

For repeated tests on the same GPU allocation, add `--interactive` to the
first invocation. For example, from the repository root:

```bash
bash test/run_salmonn32b.sh --interactive --fps 10 \
  --run-dir output/trial1 --output output/trial1/answer.json
```

After the first prediction, enter options at the `timeline>` prompt:

```text
--fps 4 --run-dir output/trial2
```

Each line starts from the launch settings. A new run directory defaults to
writing `answer.json` there. You can change the input video, prompt file,
sampling and generation options for each test. Prompt files are reread each
time. The checkpoint and its loading options stay fixed in GPU memory for the
session. Type `exit` or press Ctrl-D to release it.

For longer inputs, `--mlp-chunk-tokens 4096` reduces temporary memory in the
text model's feed-forward layers. Each layer processes its token-independent
MLP in batches while attention retains the context of the current clip.
The option defaults to 0 (disabled); the run configuration records its value.

From the repository root:

```bash
CUDA_VISIBLE_DEVICES=0,1 bash test/run_salmonn32b.sh
```

Select your allocated physical GPU IDs in `CUDA_VISIBLE_DEVICES`. The script
requires exactly two visible GPUs and places one model across them; it does
not create separate model copies. The weight budget defaults to 38 GiB per GPU
to reserve room for input activations and KV cache. Actual runtime memory can
exceed that placement budget.

The launcher loads this HPC's FFmpeg module for TorchCodec and suppresses
packages from other Python environments. Dependencies are listed in
`requirements.txt`. They are installed with `.venv/bin/python -m pip install
-r test/requirements.txt`.

To preprocess without loading model weights or generating predictions:

```bash
CUDA_VISIBLE_DEVICES=0,1 bash test/run_salmonn32b.sh --prepare-only
```

Override inputs, generation length, or video sampling using `--video`,
`--output`, `--prompts`, `--fps`, `--max-pixels`, and `--max-new-tokens`.
Existing final JSON files are preserved unless `--overwrite` is explicit.
Timestamps are requested in original-video seconds and are approximate given
the sampled input.

The prompt follows the action definitions in the user's SurgVidLM prompt and
the presentation of `SurgVidLM.json`, without adopting SurgVidLM's multi-model
pipeline or using its predictions as input. The output keeps only the
`answer` key. Run settings, the expanded prompt, and the raw response are
stored separately in `results/pro32b_timeline/`.

## Explicit resolution downsampling

Use `--resolution WIDTH HEIGHT` to decode the sampled frames directly at a
smaller size and keep that size through model patch encoding. Both dimensions
must be multiples of 32 and must not exceed the source dimensions. This option
replaces automatic pixel-budget resizing and cannot be combined with
`--max-pixels`. Frame selection and original-video timestamps are retained;
the source MP4 is not modified.

For example, check 640 x 512 without loading model weights or running prediction:

```bash
CUDA_VISIBLE_DEVICES=0,1 bash test/run_salmonn32b.sh \
  --fps 10 --resolution 640 512 --prepare-only \
  --run-dir test/results/resolution_check_640x512
```

For lower memory use, choose smaller dimensions, such as 160 x 128:

```bash
CUDA_VISIBLE_DEVICES=0,1 bash test/run_salmonn32b.sh \
  --fps 10 --resolution 160 128 --overwrite
```

The previous automatic 10 FPS run used an effective model size of **256 x 192**,
despite the source being 1280 x 1024. An explicit 640 x 512 input is larger than
that previous model input and increases token count and memory use. Smaller
spatial dimensions trade detail for fewer visual tokens. The console and
`config.json` report source, requested, and effective model dimensions and
the actual input token count. A preprocessing-only check does not establish
whether prediction will fit GPU memory.

## Generate the timeline video

From the repository root:

```bash
module load FFmpeg/6.0-GCCcore-13.2.0
env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/python test/generate_timeline_video.py
```

The renderer reads the source video, `test.csv`, and the SALMONN answer from
the shared `/home/yxl3527/github_project/test` directory and writes
`video-SALMONN-2-Pro-32B_timeline.mp4` there. It preserves the original image
dimensions above an added timeline panel, shows the reference CSV stages,
predicted actions and maneuvers, live action labels, and a moving playhead.
It displays the original reference/prediction stage vocabularies without
accuracy scoring. Both decimal-second and clock-format model timestamps are
supported. Encoding is lossy. Optional paths are `--video`, `--csv`, `--answer`,
and `--output`. Re-running replaces the selected rendered video atomically.

## Second-pass per-stage skill assessment (Pro-32B)

```bash
CUDA_VISIBLE_DEVICES=0,1 bash test/run_stage_skills.sh
```

This reads `results/pro32b_timeline_10fps/raw_response.txt` directly (including
its clock-format timestamps). It does **not** read the shared first-pass JSON,
which was overwritten by the subsequent 30 FPS run. Each of the 24 predicted
actions is reassessed from its source-video clip with 1 second of surrounding
context on each side. One BF16 Pro-32B model stays loaded across the two GPUs.
Defaults are 10 FPS, 640 x 512, no audio, greedy decoding and 4096-token MLP
batches. The prompt receives only predicted stage/times/manipulator, not prior
quality ratings, outcomes, ring colors, observations or reference CSV labels.

The four 1-5 rubric dimensions are accuracy, economy, stability and completion
quality. Evidence is timestamped in original-video seconds. Stage mismatch or
insufficient visibility produces null scores; the mean is calculated only when
all four dimensions have scores. This is an uncalibrated video-based rubric,
not a validated expertise classification. The assessment text is English to
match the original video's labels and the installed rendering fonts.

Outputs in `/home/yxl3527/github_project/test`:

- `video-SALMONN-2-Pro-32B_10fps_skills.json`: per-stage assessment and provenance.
- `video-SALMONN-2-Pro-32B_10fps_skills_timeline.mp4`: original image, original
  reference/prediction timeline style, and a new bottom panel with the current
  stage's scores, evidence, assessment, feedback and limitations. Outside
  predicted stages, no assessment is displayed. Encoding is lossy.

Each completed stage is checkpointed. Re-run the same command to resume after
interruption. Different inputs/settings require a separate `--output` path.
Per-stage clips, prompts, raw responses and settings are saved under
`test/results/pro32b_skills_10fps/`. Malformed responses are retried once;
validation failure then stops the run without inventing an assessment.

Useful options: `--prepare-only` (manifest only, no weights), `--render-only`
(render a completed JSON, no weights), `--no-render`, `--source-run`,
`--output`, `--output-video`, `--run-dir`, `--resolution WIDTH HEIGHT`, `--fps`.
Rendering reuses the original source-run stages and CSV reference labels;
CSV labels are never supplied to the skill assessor.

CPU checks: `.venv/bin/python -m unittest discover -s test -p test_stage_skills.py -v`.

### Reassess with the two user-supplied metric tables

```bash
CUDA_VISIBLE_DEVICES=0,1 bash test/run_stage_skills.sh --rubric supplied-tables
```

The table anchors and scope rules are stored in `skill_rubric_tables.json`;
`skill_prompt_tables.txt` asks Pro-32B to reassess each of the same 24 first-pass
stages from video. It uses the tables' original integer 1-5 scale (2 and 4
interpolate the displayed anchors). This is a stage-level adaptation of the
user's images, not a validated full-procedure assessment. No cross-table total
is calculated.

All 12 criteria appear in the JSON and rendered panel. Seven criteria are sent
to the model: depth perception (visible targeting proxy only), bimanual
dexterity, efficiency, robotic control, time and motion, instrument handling,
and flow of operation. Each score needs a reason and explicit references to
video evidence. The model may mark any criterion N/E; appropriate single-tool
work is not automatically poor bimanual dexterity. Camera independence and true
3D depth are not assumed from a fixed monocular view.

Five criteria are explicitly N/E for this silent ring-transfer exercise: force
sensitivity, respect for tissue, knowledge of instruments, use of assistants,
and knowledge of the specific procedure. Their exclusion reasons are recorded
with `origin: scope_policy`; model ratings have `origin: model`. No tissue,
suture, force, instrument-request or assistant evidence is fabricated.

This mode uses separate defaults, preserving the previous assessment:

- `/home/yxl3527/github_project/test/video-SALMONN-2-Pro-32B_10fps_skills_tables_v1.json`
- `/home/yxl3527/github_project/test/video-SALMONN-2-Pro-32B_10fps_skills_tables_v1_timeline.mp4`
- Run artifacts: `test/results/pro32b_skills_tables_v1/`.

The bottom panel displays both tables' per-criterion scores/N/E plus the current
stage's assessment, timestamped evidence, feedback and limitations. Detailed
per-criterion reasons and evidence references are retained in JSON. Generation
allows up to 1536 new tokens per response in this mode. Re-run the same command
to resume, or add `--render-only` to render an already completed JSON.

## Rebuilt V2: additive V1 prompts and identical stage/table format

```bash
.venv/bin/python test/generate_prompts_v2.py
CUDA_VISIBLE_DEVICES=0,1 bash test/run_stage_skills_v2.sh
```

The previous episode/eight-score V2 implementation has been removed. This
replacement preserves the original `prompts.txt`, `skill_prompt.txt`,
`skill_prompt_tables.txt` and every existing rubric value. The pasted observer
text supplies additional detail only. `generate_prompts_v2.py` creates:

- `prompts_v2.txt`: original whole-video reach-ring/transfer-ring segmentation
  requirements and plain-text answer format, with additional observation detail.
- `skill_prompt_v2.txt`: complete original four-criterion skill prompt plus the
  complete pasted text and an explicit requirement to preserve the original contract.
- `skill_prompt_tables_v2.txt`: complete original table prompt and regenerated
  core skill prompt, with compatible additional qualitative fields.
- `skill_rubric_tables_v2.json`: all original criteria, anchors, applicability and
  fixed N/E rules unchanged, plus descriptive guidance and source mappings.
- `skill_details_v2.txt`: the full pasted observer text.
- `prompt_manifest_v2.json`: hashes of preserved sources and generated files.

Preservation checks verify that each original prompt and the full pasted text
remain in the generated prompt, and recursively compare all original rubric
values. Supplemental eight-dimension behavioral lenses do not replace the
original seven model-rated table criteria, five fixed N/E criteria, four base
criteria, score anchors, stage definitions, timestamp/evidence constraints or
short display-text requirements. Visible contact can be described qualitatively;
the original force/tissue exclusions remain N/E.

The pipeline runs Pro-32B whole-video segmentation afresh at 10 FPS, 256 x 192,
then FFmpeg cuts each predicted action with the original 1-second context. Each
action is assessed at 10 FPS, 640 x 512 using the regenerated table prompt.
Predicted actions remain reach-ring and transfer-ring. The source CSV is used
only to render the reference track, never for model assessment.

The primary result and video retain the V1 two-table format, with all twelve
criteria and no combined table score. Additional JSON fields preserve the
original four-score contract under `base_skill_assessment`, and add
`task_identification`, `behavioral_observations` (factual observation,
interpretation, valence, confidence and evidence references), and
`detailed_summary` (strengths, improvements, patterns, coaching, limitations).
Original evidence/summary fields and limits remain in effect. Unsupported
numeric scores are rejected and retried; they are not automatically replaced.
All final timestamps are in original-video seconds.

Results:

- Fresh segmentation: `test/results/pro32b_timeline_v2/`.
- V1-style assessment run: `test/results/pro32b_skills_tables_v2/`, including
  `manifest.json`, `run.log`, `stage-*/clip.mp4`, prompts, raw replies and assessments.
- **Complete video:** `test/results/pro32b_skills_tables_v2/FULL_VIDEO_tables_v2.mp4`.
- Local JSON: `test/results/pro32b_skills_tables_v2/ASSESSMENT_tables_v2.json`.
- Shared JSON/video: `/home/yxl3527/github_project/test/video-SALMONN-2-Pro-32B_10fps_skills_tables_v2.json`
  and the same stem with `_timeline.mp4`.

The full video uses the same renderer/layout as `pro32b_skills_tables_v1`.
The complete source remains above its reference and predicted-stage timelines,
with the original two-table assessment panel at the bottom. Richer qualitative
fields remain available in JSON. Re-run the command to resume completed stages;
add `--render-only` to render a complete report without loading weights.
Changed input/prompt hashes cannot be mixed into an existing run. Previous
outputs are protected by checksum verification. Judgments remain provisional.

Tests: `.venv/bin/python -m unittest discover -s test -p 'test_*skills*.py' -v`.
