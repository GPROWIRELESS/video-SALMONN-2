"""Event-only SALMONN and validated Stage LoRA initialization."""
import hashlib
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


def load_backbone(config, device, init=None):
    if device.type != 'cuda' or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Full SALMONN training requires a BF16 capable CUDA device')
    base = model_class().from_pretrained(config['model'], dtype=torch.bfloat16, local_files_only=True,
                                         attn_implementation='sdpa', device_map={'': device.index})
    model = attach_lora(base, config['rank'], config['alpha'], config['gradient_checkpointing'])
    if init:
        initialize_lora(model, init)
    return model
