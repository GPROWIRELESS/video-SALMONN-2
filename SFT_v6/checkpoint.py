"""Epoch-boundary Event-only snapshots. Store one random state per worker."""
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file

from .timeline import read_json, write_json


def rng_state(device, model_parallel_gpus=1):
    state = dict(python=random.getstate(), cpu=torch.get_rng_state())
    if device.type == 'cuda':
        state['gpu'] = torch.cuda.get_rng_state(device)
        if model_parallel_gpus == 2:
            state['gpu1'] = torch.cuda.get_rng_state(1)
    return state


def latest(root):
    return max(Path(root).glob('epoch-[0-9]*'), key=lambda p: int(p.name.split('-')[1]), default=None)


def save(root, model, optimizer, scheduler, epoch, step, states):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    final = root/f'epoch-{epoch}'
    if final.exists():
        raise FileExistsError(final)
    with TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)/'event'
        model.backbone.save_pretrained(work, safe_serialization=True, save_embedding_layers=False)
        torch.save(model.heads.state_dict(), work/'event_heads.pt')
        if model.context is not None:
            torch.save(model.context.state_dict(), work/'context_encoder.pt')
        torch.save(optimizer.state_dict(), work/'optimizer.pt')
        torch.save(scheduler.state_dict(), work/'scheduler.pt')
        torch.save(states, work/'rng_state.pt')
        write_json(work/'training_state.json', dict(epoch=epoch, step=step, world_size=len(states)))
        os.rename(work, final)
    return final


def restore(path, model, optimizer, scheduler, device, rank, world_size):
    state = read_json(path/'training_state.json')
    if state['world_size'] != world_size or (path/'context_encoder.pt').exists() != (model.context is not None):
        raise ValueError('Incompatible world size or Stage configuration')
    _load_weights(path, model)
    optimizer.load_state_dict(_read_state(path, 'optimizer'))
    scheduler.load_state_dict(_read_state(path, 'scheduler'))
    rng = _read_state(path, 'rng_state')[rank]
    random.setstate(rng['python'])
    torch.set_rng_state(rng['cpu'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(rng['gpu'], device)
        if 'gpu1' in rng:
            torch.cuda.set_rng_state(rng['gpu1'], 1)
    return state['epoch'], state['step']


def _read_state(path, name):
    return torch.load(path/(name+'.pt'), map_location='cpu', weights_only=True)


def _load_weights(path, model):
    weights = load_file(path/'adapter_model.safetensors')
    expected = get_peft_model_state_dict(model.backbone, save_embedding_layers=False)
    if weights.keys() != expected.keys() or any(weights[k].shape != v.shape for k, v in expected.items()):
        raise ValueError('Incompatible Event LoRA')
    set_peft_model_state_dict(model.backbone, weights)

    model.heads.load_state_dict(_read_state(path, 'event_heads'))
    if model.context is not None:
        model.context.load_state_dict(_read_state(path, 'context_encoder'))


def load_for_inference(path, model):
    """Load only Event weights. No Stage adapter, optimizer, RNG or worker state."""
    path = Path(path)
    if (path/'context_encoder.pt').exists() != (model.context is not None):
        raise ValueError('Incompatible Stage context encoder')
    _load_weights(path, model)
    return model.requires_grad_(False).eval()
