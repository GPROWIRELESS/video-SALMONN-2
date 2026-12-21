"""CPU preflight of local assets and P2/P3 contracts without loading base weights."""
import argparse
import json
from pathlib import Path

from safetensors import safe_open

from .event_dataset import open_video
from .joint_data import OUTPUT
from .prompt_loader import load_prompt
from .timeline import HERE, read_json, write_json
from .preflight import prepare
from .train import configuration, dataset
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


def inspect(config, manifest, recording=None, prompt_path=None):
    _, records, contexts = prepare(config, manifest, recording)
    ds = dataset(config, records, contexts, 0)
    prompt = load_prompt(prompt_path or HERE/'prompts'/('v5_32b' if config['legacy'] else 'v6_32b')/'event.yaml')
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
    parser.add_argument('--experiment')
    parser.add_argument('--max-updates', type=int)
    parser.add_argument('--manifest', type=Path, default=OUTPUT/'manifest.json')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--recording')
    parser.add_argument('--prompt', type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--base', action='store_true')
    source.add_argument('--init-adapter', type=Path)
    args = parser.parse_args()
    config = configuration(args.config, base=args.base, init_adapter=args.init_adapter,
                           experiment=args.experiment, max_updates=args.max_updates)
    report = inspect(config, args.manifest, args.recording, args.prompt)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out/'report.json', report)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
