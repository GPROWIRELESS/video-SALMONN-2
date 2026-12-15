"""Single-process GPU layer sharding for the local Pro model and language LoRA."""
from pathlib import Path
import sys

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from joint_timing import WINDOW_SECONDS, attach_head
from joint_frames import attach_heads
from joint_windows import Settings

from timeline import ROOT, read_json
from timeline_data import resolve_model

sys.path.insert(0, str(ROOT / 'video_SALMONN2_pro'))
from qwenvl.model.modeling_qwen3_vl import Qwen3VLForConditionalGeneration


def load_model(base, adapter=None, training=False, rank=16, alpha=32, settings=None):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 CUDA GPU required for model execution')
    base = resolve_model(base)
    layers = read_json(Path(base)/'config.json')['text_config']['num_hidden_layers']
    devices = torch.cuda.device_count()
    # Keep embeddings, the output head and norm together for the native fused loss.
    # Place fewer decoder blocks on GPU 0 to leave room for the visual encoder.
    first = max(1, layers // devices - 3) if devices > 1 else layers
    placement = {'model.visual': 0, 'model.audio': 0, 'model.language_model.embed_tokens': 0,
                 'model.language_model.norm': 0, 'model.language_model.rotary_emb': 0, 'lm_head': 0}
    for i in range(layers):
        gpu = 0 if i < first else 1 + (i-first)*(devices-1)//(layers-first)
        placement[f'model.language_model.layers.{i}'] = gpu
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        base, dtype=torch.bfloat16, attn_implementation='sdpa', device_map=placement)
    model.requires_grad_(False)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=training)
    elif training:
        config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.05, bias='none',
                            task_type='CAUSAL_LM',
                            target_modules=r'model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj)')
        model = get_peft_model(model, config)
    config_path = Path(adapter)/'input_config.json' if adapter else None
    input_config = read_json(config_path) if config_path and config_path.is_file() else {}
    if input_config.get('joint_frames'):
        saved = Settings.from_config(input_config)
        if settings is not None and saved != settings:
            raise ValueError('Joint frame window settings changed')
        settings = saved
    elif adapter and (training or settings is not None):
        raise ValueError('Cannot resume a legacy adapter with joint frame training')
    if training:
        trainable = [name for name, p in model.named_parameters() if p.requires_grad]
        if not trainable or any('.language_model.' not in name or '.lora_' not in name
                                for name in trainable):
            raise RuntimeError('Expected only language-model LoRA parameters to be trainable')
        attach_heads(model, settings or Settings(), adapter)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.train()
        model.get_base_model().model.visual.eval()
    else:
        if settings:
            attach_heads(model, settings, adapter)
        elif input_config.get('joint_timing'):
            attach_head(model, adapter, window_seconds=input_config.get('window_seconds', WINDOW_SECONDS))
        model.eval()
    return model


def gpu_inputs(inputs, model):
    device = model.get_input_embeddings().weight.device
    return {key: value.to(device) for key, value in inputs.items()}


def train_step(model, optimizer, inputs):
    optimizer.zero_grad(set_to_none=True)
    inputs = gpu_inputs(inputs, model)
    loss = model(**inputs, use_cache=False).loss
    if not torch.isfinite(loss).item():
        raise FloatingPointError('Nonfinite training loss')
    loss.backward()
    params = [p for p in model.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
    if not norm:
        raise RuntimeError('Zero adapter gradient')
    optimizer.step()
    return dict(loss=loss.detach().item(), grad_norm=norm,
                peak_gpu_gib=[round(torch.cuda.max_memory_allocated(i)/2**30, 2)
                              for i in range(torch.cuda.device_count())])
