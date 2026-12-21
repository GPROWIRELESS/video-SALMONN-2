"""One unpadded window per forward. Only label-free inputs enter the backbone."""
import torch
from torch import nn

from .context_encoder import ContextEncoder
from .event_heads import EventHeads
from .legacy_event import LegacyHeads
from .visual_cache import VisualCache, cache_key


class EventModel(nn.Module):
    def __init__(self, backbone, processor, *, numeric=True, independent_handover=False, cache=None, local_radius=0.):
        super().__init__()
        self.backbone = backbone
        self.processor = processor
        self.cache = cache or VisualCache()
        self.independent_handover = independent_handover
        base = backbone.get_base_model()
        width = base.config.text_config.hidden_size
        device = base.lm_head.weight.device
        self.heads = (LegacyHeads(width, processor.choices) if processor.legacy else EventHeads(width)).to(device)
        self.context = ContextEncoder(width, local_radius=local_radius).to(device) if numeric and not processor.legacy else None
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.get_base_model().model.visual.eval()
        return self

    def forward(self, inputs, reader, video_id, stage_text='', stage_values=None):
        base = self.backbone.get_base_model()
        device = base.lm_head.weight.device
        views = {**inputs.get('views', {}), 'local': inputs['visual']}
        queries = inputs['queries']
        encoded, positions = self.processor.inputs(views, queries, stage_text)
        encoded = {k: v.to(device) for k, v in encoded.items()}
        if self.cache.root or self.cache.capacity:
            features = []
            for index, (name, view) in enumerate(views.items()):
                key = cache_key(self.processor.version, video_id, name, view)

                def compute():
                    pixels = self.processor.pixels(reader, view).to(device)
                    return base.model.get_video_features(pixels, encoded['video_grid_thw'][index:index+1])

                features.append(self.cache.get(key, base.model.visual, device, compute))
            embeds = tuple(f[0][0] for f in features)
            deep = [torch.cat(group) for group in zip(*(f[1] for f in features), strict=True)]
            encoded['cached_video_features'] = embeds, deep
        else:
            encoded['pixel_values_videos'] = torch.cat([self.processor.pixels(reader, v)
                                                       for v in views.values()]).to(device)
        hidden = base.model(**encoded, use_cache=False).last_hidden_state
        states = hidden[0, positions].view(len(queries['frame_ids']), -1, hidden.size(-1))
        if self.processor.legacy:
            return self.heads(states, base.lm_head, queries['frame_ids'], inputs['window']['frame_count'])
        states = states.float()
        if self.context is not None:
            states = self.context(states, stage_values)
        return self.heads(states, independent_handover=self.independent_handover)
