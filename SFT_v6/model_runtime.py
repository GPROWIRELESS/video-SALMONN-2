"""Event-only SALMONN and validated Stage LoRA initialization."""
import hashlib
import os
from pathlib import Path
import sys

import torch
from peft import (LoraConfig, get_peft_model, get_peft_model_state_dict,
                  set_peft_model_state_dict)
from safetensors.torch import load as load_safetensors
from .timeline import ROOT, read_json


def resolve_model(model):
    if model in ('8B', '32B'):
        repo = ROOT / 'model' / f'models--tsinghua-ee--video-SALMONN-2-Pro-{model}'
        model = repo / 'snapshots' / (repo/'refs/main').read_text().strip()
    path = Path(model).resolve()
    if not (path/'config.json').is_file():
        raise ValueError(f'Missing SALMONN snapshot {path}')
    return str(path)


def model_class():
    pro = str(ROOT / 'video_SALMONN2_pro')
    if pro not in sys.path:
        sys.path.insert(0, pro)
    from qwenvl.model.modeling_qwen3_vl import Qwen3VLForConditionalGeneration
    return Qwen3VLForConditionalGeneration


LORA_TARGETS = r'model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj)'


def init_adapter_info(source, base, rank=16, alpha=32):
    """Resolve a selection once so later changes to best_stage.json cannot redirect a run."""
    path = Path(source).resolve()
    if path.is_file() and path.suffix == '.json':
        path = (path.parent / read_json(path)['checkpoint']).resolve()
    inputs = read_json(path/'input_config.json')
    if inputs.get("task_mode") != "stage":
        raise ValueError("Expected a Stage-only adapter")
    adapter = read_json(path/'adapter_config.json')
    if (Path(inputs['model']).resolve() != Path(base).resolve() or
            Path(adapter['base_model_name_or_path']).resolve() != Path(base).resolve()):
        raise ValueError('Initialization adapter and target must use the same base model')
    expected = dict(peft_type='LORA', task_type='CAUSAL_LM', r=rank, lora_alpha=alpha,
                    target_modules=LORA_TARGETS, bias='none')
    for key, value in expected.items():
        if adapter.get(key) != value:
            raise ValueError(f'Incompatible initialization adapter: expected {key}={value!r}')
    if any(adapter.get(k) for k in ('use_rslora', 'use_dora', 'rank_pattern', 'alpha_pattern')):
        raise ValueError('Initialization requires uniform standard LoRA scaling')
    digest = hashlib.sha256((path/'adapter_model.safetensors').read_bytes()).hexdigest()
    return dict(checkpoint=str(path), sha256=digest, task_mode=inputs.get('task_mode', 'joint'),
                fps=inputs['fps'])


def initialize_lora(model, info):
    """Copy only PEFT weights into a fresh trainable model, preserving its new task heads."""
    raw = (Path(info['checkpoint'])/'adapter_model.safetensors').read_bytes()
    if hashlib.sha256(raw).hexdigest() != info['sha256']:
        raise ValueError('Initialization adapter weights changed')
    weights = load_safetensors(raw)
    expected = get_peft_model_state_dict(model, save_embedding_layers=False)
    if weights.keys() != expected.keys() or any(weights[k].shape != v.shape for k, v in expected.items()):
        raise ValueError('Initialization adapter tensor names or shapes do not match the target LoRA')
    set_peft_model_state_dict(model, weights)
    loaded = get_peft_model_state_dict(model, save_embedding_layers=False)
    if any(not torch.equal(loaded[k].detach().cpu(), tensor) for k, tensor in weights.items()):
        raise RuntimeError('Stage LoRA values changed during initialization')
    print(f'Verified {len(weights)} Stage LoRA tensors', flush=True)


def attach_lora(base, rank, alpha, checkpointing):
    base.requires_grad_(False)
    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=.05, bias='none',
                        task_type='CAUSAL_LM', target_modules=LORA_TARGETS)
    model = get_peft_model(base, config)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    if not trainable or any('.language_model.' not in n or '.lora_' not in n for n in trainable):
        raise ValueError('Only language LoRA weights may be trained in the backbone')
    model.config.use_cache = False
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    base.model.visual.eval()
    return model


def placement(config, device):
    """Keep visual features, deepstack injection, final norm and readouts on the input GPU."""
    count = config.get('model_parallel_gpus', 1)
    if count == 1:
        return {'': device.index}
    if count != 2 or device.index != 0 or torch.cuda.device_count() != 2:
        raise ValueError('Dual GPU mode requires exactly two visible GPUs and cuda:0 as input')
    if config.get('world_size', 1) != 1 or int(os.getenv('WORLD_SIZE', 1)) != 1:
        raise ValueError('Use a single process for two-GPU model parallelism, not torchrun DDP')
    layers = read_json(Path(config['model'])/'config.json')['text_config']['num_hidden_layers']
    split = max(1, layers // 2 - 3)
    mapping = dict.fromkeys(('model.visual', 'model.audio', 'model.language_model.embed_tokens',
                             'model.language_model.norm', 'model.language_model.rotary_emb', 'lm_head'), 0)
    mapping.update({f'model.language_model.layers.{i}': int(i >= split) for i in range(layers)})
    return mapping


def load_backbone(config, device, init=None):
    if device.type != 'cuda' or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Full SALMONN training requires a BF16 capable CUDA device')
    mapping = placement(config, device)
    source = Path(config['model'])
    local = Path(os.environ.get('SFT_V6_LOCAL_MODEL', source))
    if local != source:
        index = 'model.safetensors.index.json'
        if any((local/f).read_bytes() != (source/f).read_bytes() for f in ('config.json', index)):
            raise ValueError('Local snapshot metadata differs from training model')
    base = model_class().from_pretrained(str(local), dtype=torch.bfloat16, local_files_only=True,
                                         attn_implementation='sdpa', device_map=mapping)
    base.name_or_path = base.config._name_or_path = str(source)
    layers = base.model.language_model.layers
    actual = [next(layer.parameters()).device.index for layer in layers]
    expected = [mapping.get(f'model.language_model.layers.{i}', device.index) for i in range(len(layers))]
    if actual != expected:
        raise RuntimeError('Decoder layers are not on the requested GPUs')
    print('Decoder layers per GPU:', {i: actual.count(i) for i in set(actual)}, flush=True)
    model = attach_lora(base, config['rank'], config['alpha'], config['gradient_checkpointing'])
    if init:
        initialize_lora(model, init)
    return model
