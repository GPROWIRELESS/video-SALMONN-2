#!/usr/bin/env python3
"""V2: V1-compatible per-stage table assessment with additive observer detail."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import time

from infer_ring_timeline import ROOT, DATA, install_mlp_chunking, write_json, prepare_resized_inputs
import generate_timeline_video as timeline
from skill_contract_v2 import validate_v2_response

DIMENSIONS = ('accuracy', 'economy', 'stability', 'completion_quality')


def stages_from_answer(answer, duration):
    stages = []
    headers = list(timeline.MANEUVER_PATTERN.finditer(answer))
    if not headers:
        raise ValueError('No maneuvers found in first-pass output')
    for i, header in enumerate(headers):
        stop = headers[i + 1].start() if i + 1 < len(headers) else len(answer)
        matches = list(timeline.ACTION_PATTERN.finditer(answer, header.end(), stop))
        if not matches:
            raise ValueError(f'No actions found for maneuver {header["number"]}')
        for j, match in enumerate(matches, 1):
            if match['stage'] not in ('reach-ring', 'transfer-ring'):
                raise ValueError(f'Unsupported stage: {match["stage"]}')
            if 'unknown' in (match['start'], match['end']):
                raise ValueError('Cannot extract a clip for unknown stage boundaries')
            start, end = map(timeline.parse_timestamp, (match['start'], match['end']))
            if not 0 <= start < end <= duration + 0.1:
                raise ValueError(f'Invalid stage interval: {start}, {end}')
            stages.append(dict(action_id=f'maneuver-{header["number"]}/action-{j:02d}',
                               stage=match['stage'], start_seconds=start,
                               end_seconds=min(end, duration), manipulator=match['manipulator'] or 'unknown'))
    return stages


def validate_response(raw, stage, clip_start, dimensions=DIMENSIONS):
    text = raw.strip()
    if text.startswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    value = json.loads(text)
    status = value['status']
    if status not in ('scorable', 'stage_mismatch', 'insufficient_evidence'):
        raise ValueError('Invalid assessment status')
    scores = value['scores']
    if set(scores) != set(dimensions):
        raise ValueError('Incorrect score dimensions')
    for score in scores.values():
        if score is not None and (type(score) is not int or not 1 <= score <= 5):
            raise ValueError('Scores must be integers 1-5 or null')
        if status != 'scorable' and score is not None:
            raise ValueError('Non-scorable stages must have null scores')
    if status == 'scorable' and not any(v is not None for v in scores.values()):
        raise ValueError('Scorable response has no scores')
    evidence = value['evidence']
    if not isinstance(evidence, list) or len(evidence) > 3 or (status == 'scorable' and not evidence):
        raise ValueError('Scorable responses need 1-3 evidence entries')
    converted = []
    for item in evidence:
        a, b = item['start_seconds'], item['end_seconds']
        if any(type(t) not in (int, float) or not math.isfinite(t) for t in (a, b)):
            raise ValueError('Invalid evidence timestamps')
        a, b = a + clip_start, b + clip_start
        if not stage['start_seconds'] - 0.03 <= a <= b <= stage['end_seconds'] + 0.03:
            raise ValueError('Evidence outside assessed interval')
        if not isinstance(item['observation'], str) or not item['observation'].strip():
            raise ValueError('Missing evidence observation')
        converted.append(dict(start_seconds=round(a, 3), end_seconds=round(b, 3), observation=item['observation']))
    for name in ('summary', 'feedback', 'limitations'):
        if not isinstance(value[name], str) or not value[name].strip():
            raise ValueError(f'Missing {name}')
    return dict(status=status, scores=scores, evidence=converted,
                overall_score=round(sum(scores.values()) / len(dimensions), 2) if all(v is not None for v in scores.values()) else None,
                **{k: value[k] for k in ('summary', 'feedback', 'limitations')})


def validate_table_response(raw, stage, clip_start, rubric):
    text = raw.strip()
    if text.startswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    value = json.loads(text)
    metrics = [metric for group in rubric['groups'] for metric in group['metrics']]
    active = [metric['id'] for metric in metrics if 'not_evaluable_reason' not in metric]
    ratings = value['metric_assessments']
    if not isinstance(ratings, dict) or set(ratings) != set(active):
        raise ValueError('Return exactly the seven evaluable table metric IDs')
    normalized = {**value, 'scores': {key: rating['score'] for key, rating in ratings.items()}}
    result = validate_response(json.dumps(normalized), stage, clip_start, tuple(active))
    for key, rating in ratings.items():
        if not isinstance(rating['reason'], str) or not rating['reason'].strip():
            raise ValueError(f'Missing reason for {key}')
        ids = rating['evidence_ids']
        if not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < len(value['evidence']) for i in ids):
            raise ValueError(f'Invalid evidence references for {key}')
        if (rating['score'] is None and ids) or (rating['score'] is not None and not ids):
            raise ValueError(f'Evidence required only for non-null {key}')
    # These are scope exclusions, not fabricated model scores.
    for metric in metrics:
        key = metric['id']
        if 'not_evaluable_reason' in metric:
            ratings[key] = dict(score=None, reason=metric['not_evaluable_reason'], evidence_ids=[], origin='scope_policy')
        else:
            ratings[key]['origin'] = 'model'
    result['scores'] = {metric['id']: ratings[metric['id']]['score'] for metric in metrics}
    result['metric_assessments'] = {metric['id']: ratings[metric['id']] for metric in metrics}
    result['overall_score'] = None  # The supplied tables do not define a combined total.
    result['rubric_groups'] = rubric['groups']
    return result


def render_result(args, report, answer):
    width, height, fps, duration = timeline.probe_video(args.video)
    with args.csv.open(newline='', encoding='utf-8-sig') as handle:
        first_frame = int(next(csv.DictReader(handle))['Frame_Number'])
    reference = timeline.read_csv_intervals(args.csv, first_frame, fps)
    maneuvers, actions = timeline.read_model_intervals(answer, duration)
    timeline.render(args.video, args.output_video, width, height, fps, duration, first_frame,
                    reference, actions, maneuvers, answer_label='SALMONN Pro-32B',
                    skill_assessments=report['assessments'])
    import shutil
    local_video = args.run_dir / 'FULL_VIDEO_tables_v2.mp4'
    with args.output_video.open('rb') as src, local_video.open('wb') as dst:
        shutil.copyfileobj(src, dst)
    write_json(args.run_dir / 'ASSESSMENT_tables_v2.json', report)
    print(f'Saved full video: {local_video}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rubric', choices=('supplied-tables',), default='supplied-tables')
    parser.add_argument('--source-run', type=Path, default=ROOT / 'test/results/pro32b_timeline_v2')
    parser.add_argument('--video', type=Path, default=DATA / 'test.mp4')
    parser.add_argument('--csv', type=Path, default=DATA / 'test.csv')
    parser.add_argument('--output', type=Path, default=DATA / 'video-SALMONN-2-Pro-32B_10fps_skills_tables_v2.json')
    parser.add_argument('--output-video', type=Path, default=DATA / 'video-SALMONN-2-Pro-32B_10fps_skills_tables_v2_timeline.mp4')
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'test/results/pro32b_skills_tables_v2')
    parser.add_argument('--model', default='tsinghua-ee/video-SALMONN-2-Pro-32B')
    parser.add_argument('--fps', type=float, default=10)
    parser.add_argument('--resolution', type=int, nargs=2, default=[640, 512])
    parser.add_argument('--context-seconds', type=float, default=1)
    parser.add_argument('--max-new-tokens', type=int, default=None)
    parser.add_argument('--gpu-weight-memory', type=int, default=38)
    parser.add_argument('--mlp-chunk-tokens', type=int, default=4096)
    parser.add_argument('--prepare-only', action='store_true', help='Save stage manifest without loading model')
    parser.add_argument('--render-only', action='store_true', help='Render a completed assessment JSON without loading model')
    parser.add_argument('--no-render', action='store_true')
    args = parser.parse_args()
    table_rubric = None
    if args.rubric == 'supplied-tables':
        table_rubric = json.loads((ROOT / 'test/skill_rubric_tables_v2.json').read_text())
    if args.max_new_tokens is None:
        args.max_new_tokens = 3072 if table_rubric else 768
    if not math.isfinite(args.fps) or args.fps <= 0 or not math.isfinite(args.context_seconds) or args.context_seconds < 0:
        parser.error('Invalid sampling FPS or context duration')
    if any(d < 32 or d % 32 for d in args.resolution) or args.max_new_tokens < 1 or args.gpu_weight_memory < 1 or args.mlp_chunk_tokens < 0:
        parser.error('Invalid resolution or generation/memory settings')
    answer_path = args.source_run / 'raw_response.txt'
    protected = {p.resolve() for p in (args.video, args.csv, answer_path, args.source_run / 'config.json')}
    if args.output.resolve() in protected or args.output_video.resolve() in protected or args.output.resolve() == args.output_video.resolve():
        parser.error('Outputs must differ from all inputs and each other')
    answer = answer_path.read_text(encoding='utf-8')
    width, height, _, duration = timeline.probe_video(args.video)
    if args.resolution[0] > width or args.resolution[1] > height:
        parser.error('Resolution exceeds source size')
    stages = stages_from_answer(answer, duration)
    prompt_file = 'skill_prompt_tables_v2.txt' if table_rubric else 'skill_prompt_v2.txt'
    prompt_template = (ROOT / 'test' / prompt_file).read_text(encoding='utf-8')
    if table_rubric:
        prompt_template = prompt_template.replace('{rubric_json}', json.dumps(table_rubric, ensure_ascii=False))
    settings = dict(model=args.model, fps=args.fps, resolution=args.resolution,
                    context_seconds=args.context_seconds, max_new_tokens=args.max_new_tokens,
                    gpu_weight_memory=args.gpu_weight_memory, mlp_chunk_tokens=args.mlp_chunk_tokens, seed=2025)
    signature = hashlib.sha256((answer + prompt_template + json.dumps(settings, sort_keys=True) +
                                str(args.video.resolve()) + str(args.video.stat().st_size) +
                                str(args.video.stat().st_mtime_ns)).encode()).hexdigest()
    report = dict(schema_version=1, signature=signature, source_run=str(args.source_run.resolve()),
                  source_answer_sha256=hashlib.sha256(answer.encode()).hexdigest(),
                  video=str(args.video.resolve()), settings=settings,
                  score_description='Uncalibrated video-based rubric, 1-5; null means not assessable. No expertise classification.',
                  stages=stages, assessments=[], complete=False)
    if table_rubric:
        report.update(schema_version=2, rubric=table_rubric,
                      score_description='Two supplied tables, original 1-5 anchors; null=N/E. Stage-level adaptation; no combined total.')
    report['v2_compatibility'] = {'base_skill_contract': 'skill_prompt_v2.txt; original four criteria under base_skill_assessment', 'table_contract': 'skill_prompt_tables_v2.txt; original seven model-rated / five fixed N/E criteria', 'supplement': 'skill_details_v2.txt; additive observation guidance only'}
    for path in (args.run_dir, args.output.parent, args.output_video.parent):
        path.mkdir(parents=True, exist_ok=True)
    # Never use the shared first-pass JSON: a later run has overwritten it.
    if args.output.exists():
        report = json.loads(args.output.read_text())
        if report['signature'] != signature:
            raise ValueError('Existing output has different inputs/settings; choose a new --output')
    if args.render_only:
        if not report['complete'] or len(report['assessments']) != len(stages):
            raise ValueError('Render-only requires a complete assessment')
        render_result(args, report, answer)
        return
    write_json(args.run_dir / 'manifest.json', {**report, 'prompt_template': prompt_template})
    if args.prepare_only:
        print(f'Prepared {len(stages)} stage intervals; no model loaded.', flush=True)
        return
    if not report['complete']:
        import torch
        from decord import VideoReader, cpu
        torch.set_num_threads(8)
        torch.manual_seed(2025)
        if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
            raise RuntimeError('Expose exactly two allocated GPUs via CUDA_VISIBLE_DEVICES')
        torch.cuda.set_device(0)
        torch.cuda.manual_seed_all(2025)
        spec = importlib.util.spec_from_file_location('salmonn_skill_runtime', ROOT / 'video_SALMONN2_pro/scripts/inference.py')
        runtime = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runtime)
        processor = runtime.Qwen3VLProcessor.from_pretrained(args.model)
        tokenizer = runtime.AutoTokenizer.from_pretrained(args.model, model_max_length=262144, padding_side='right', use_fast=False)
        data_args = argparse.Namespace(video_min_frames=4, video_max_frames=4096, base_interval=1 / args.fps,
                                       min_pixels=3136, max_pixels=math.prod(args.resolution),
                                       video_min_frame_pixels=3136, video_max_frame_pixels=math.prod(args.resolution))
        dataset = runtime.build_dataset(data_args, tokenizer, processor)
        cls = runtime.Qwen3VLForConditionalGeneration
        cls._no_split_modules = list(dict.fromkeys(cls._no_split_modules + ['Qwen3VLVisionModel', 'WhisperEncoder']))
        print('Loading one BF16 Pro-32B model across two GPUs...', flush=True)
        model = cls.from_pretrained(args.model, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
                                    device_map='auto', max_memory={0: f'{args.gpu_weight_memory}GiB', 1: f'{args.gpu_weight_memory}GiB', 'cpu': 0}).eval()
        if any(str(d) in ('cpu', 'disk') for d in model.hf_device_map.values()):
            raise RuntimeError('CPU/disk offload is disabled')
        if args.mlp_chunk_tokens:
            install_mlp_chunking(model, args.mlp_chunk_tokens)
        device = model.get_input_embeddings().weight.device
        for index, stage in enumerate(stages):
            if index < len(report['assessments']):
                if report['assessments'][index]['action_id'] != stage['action_id']:
                    raise ValueError('Resume stage order mismatch')
                continue
            started = time.perf_counter()
            folder = args.run_dir / f'stage-{index + 1:03d}'
            folder.mkdir(exist_ok=True)
            clip_start = max(0, stage['start_seconds'] - args.context_seconds)
            clip_end = min(duration, stage['end_seconds'] + args.context_seconds)
            clip = folder / 'clip.mp4'
            subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-ss', str(clip_start),
                            '-i', str(args.video.resolve()), '-t', str(clip_end - clip_start), '-an',
                            '-c:v', 'libx264', '-crf', '16', '-preset', 'fast', '-threads', '4',
                            '-pix_fmt', 'yuv420p', str(clip)], check=True)
            reader = VideoReader(str(clip), ctx=cpu(0), num_threads=1, width=args.resolution[0], height=args.resolution[1])
            clip_duration = len(reader) / float(reader.get_avg_fps())
            frame_count = min(len(reader), max(4, round(clip_duration * args.fps)))
            prompt = prompt_template
            for key, value in dict(clip_start=f'{clip_start:.3f}', local_start=f'{stage["start_seconds"] - clip_start:.3f}',
                                   local_end=f'{stage["end_seconds"] - clip_start:.3f}',
                                   stage_start=stage['start_seconds'], stage_end=stage['end_seconds'],
                                   stage=stage['stage'], manipulator=stage['manipulator']).items():
                prompt = prompt.replace('{' + key + '}', str(value))
            print(f'[{index + 1}/{len(stages)}] {stage["action_id"]} {stage["stage"]} {stage["start_seconds"]}-{stage["end_seconds"]}s', flush=True)
            assessment = None
            previous_raw = ""
            error = ""
            saved_attempts=sorted(folder.glob('raw_response-*.txt'),key=lambda p:int(p.stem.rsplit('-',1)[1]))
            next_attempt=max((int(p.stem.rsplit('-',1)[1])+1 for p in saved_attempts),default=0)
            if saved_attempts:
                previous_raw=saved_attempts[-1].read_text(encoding='utf-8')
                try:
                    validate_v2_response(previous_raw,stage,clip_start,table_rubric)
                    error='Return a complete freshly verified response, preserving all required fields.'
                except (ValueError,KeyError,TypeError) as exc:
                    error=str(exc)
            for attempt in range(4):
                number=next_attempt+attempt
                attempt_prompt = prompt if not previous_raw else prompt + '\nCORRECTION: ' + error + '\nEarlier response to correct:\n' + previous_raw + '\nReassess the video. Preserve every original field, both scoring contracts, and all additive fields. Unsupported scores must be null/N/E, not numeric placeholders. Return complete corrected JSON.'
                (folder / f'prompt-{number}.txt').write_text(attempt_prompt)
                inputs = prepare_resized_inputs(dataset, reader, frame_count, clip_duration, float(reader.get_avg_fps()), args.resolution, attempt_prompt)
                inputs = {k: v.to(device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
                length = inputs['input_ids'].shape[1]
                if length + args.max_new_tokens > model.config.text_config.max_position_embeddings:
                    raise ValueError('Stage exceeds model context; lower FPS/resolution')
                with torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                               temperature=None, top_p=None, top_k=None, use_cache=True, logits_to_keep=1)
                ids = generated[0, length:]
                raw = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
                (folder / f'raw_response-{number}.txt').write_text(raw + '\n')
                try:
                    if len(ids) >= args.max_new_tokens:
                        raise ValueError('Response reached generation token limit')
                    assessment = (validate_v2_response(raw, stage, clip_start, table_rubric)
                                  if table_rubric else validate_response(raw, stage, clip_start))
                except (ValueError, KeyError, TypeError) as exc:
                    error = str(exc)
                    previous_raw = raw
                    print(f'Validation retry: {error}', flush=True)
                del generated, ids, inputs
                torch.cuda.empty_cache()
                if assessment is not None:
                    break
            if assessment is None:
                # Stop with previous stages checkpointed; never fabricate an assessment.
                raise RuntimeError(f'{stage["action_id"]}: response failed validation four times; inspect {folder}')
            result = dict(**stage, **assessment, clip_start_seconds=clip_start, clip_end_seconds=clip_end,
                          sampled_frames=frame_count, input_tokens=length, elapsed_seconds=round(time.perf_counter() - started, 2))
            report['assessments'].append(result)
            write_json(folder / 'assessment.json', result)
            write_json(args.output, report)
            print(f'  {result["status"]}, score={result["overall_score"]}; saved checkpoint ({result["elapsed_seconds"]}s)', flush=True)
        report['complete'] = True
        write_json(args.output, report)
        write_json(args.run_dir / 'manifest.json', {**report, 'prompt_template': prompt_template})
        del model
        torch.cuda.empty_cache()
    if not args.no_render:
        render_result(args, report, answer)
    print(f'Saved assessment: {args.output}', flush=True)


if __name__ == '__main__':
    main()
