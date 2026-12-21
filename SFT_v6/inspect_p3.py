"""CPU preflight of local assets and P2/P3 contracts without loading base weights."""
import argparse
import json
from pathlib import Path

from safetensors import safe_open

from .event_dataset import open_video
from .joint_data import OUTPUT, load_manifest
from .prompt_loader import load_prompt
from .timeline import HERE, read_json, write_json
from .train import configuration, dataset, load_contexts
from .video_processor import VideoProcessor


def inspect_adapter(config):
    init = config['init_adapter']
    if not init:
        return 0
    text = read_json(Path(config['model'])/'config.json')['text_config']
    rank, width = config['rank'], text['hidden_size']
    expected = {}
    for i in range(text['num_hidden_layers']):
        for key in 'qkv':
            heads = text['num_attention_heads' if key == 'q' else 'num_key_value_heads']
            prefix = f'base_model.model.model.language_model.layers.{i}.self_attn.{key}_proj.lora_'
            expected[prefix+'A.weight'] = [rank, width]
            expected[prefix+'B.weight'] = [heads*text['head_dim'], rank]
    with safe_open(Path(init['checkpoint'])/'adapter_model.safetensors', framework='pt', device='cpu') as f:
        actual = {k: f.get_slice(k).get_shape() for k in f.keys()}
    if actual != expected:
        raise ValueError('Stage LoRA tensor name or shape mismatch')
    return len(actual)


def inspect(config, manifest):
    records = [r for r in load_manifest(manifest)['recordings'] if r['split'] == 'train']
    if config['fixed_windows']:
        records = records[:1]
    contexts = load_contexts(records, config['stage'])
    ds = dataset(config, records, contexts, 0)
    prompt = load_prompt(HERE/'prompts'/('v5_32b' if config['legacy'] else 'v6_32b')/'event.yaml')
    processor = VideoProcessor(config['model'], config['resolution'], prompt, config['legacy'])
    samples = []
    readers = {}
    from .context_encoder import condition
    for i in range(config['fixed_windows'] or 1):
        item = ds[i]
        inputs, rid = item['inputs'], item['recording_id']
        if rid not in readers:
            readers[rid] = open_video(ds.videos[rid], config['resolution'])
        views = {**inputs.get('views', {}), 'local': inputs['visual']}
        text, _ = condition(contexts.get(rid), inputs['queries']['timestamps'],
                            **{k: v for k, v in config['stage'].items() if k != 'caches'})
        encoded, positions = processor.inputs(views, inputs['queries'], text)
        patches = [len(processor.pixels(readers[rid], v)) for v in views.values()]
        if patches != encoded['video_grid_thw'].prod(1).tolist():
            raise ValueError('Visual patch count mismatch')
        samples.append(dict(recording=rid, positive=int(item['targets']['is_query_inside_event'].sum()),
                            readouts=len(positions), tokens=encoded['input_ids'].numel(),
                            grid=encoded['video_grid_thw'].tolist(), patches=patches))
    return dict(device='cpu', base_weights_loaded=False, adapter_tensors=inspect_adapter(config),
                windows=len(ds), examples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE/'configs/p3_smoke.yaml')
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    report = inspect(configuration(args.config), args.manifest)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out/'report.json', report)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
