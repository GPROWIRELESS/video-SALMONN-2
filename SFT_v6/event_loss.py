"""Event objectives. Each call contributes a sum to fixed, global denominators."""
import torch
from torch.nn import functional as F

from .event_heads import PAIRED, SINGLE
from .loss_normalization import EpochNormalization


def event_loss(out, targets, queries, *, independent_handover=False, normalization=None, recording_id=None,
               localization=None):
    device = out['non_handover_event_logits'].device
    valid = queries['valid_mask']
    if normalization is None:
        # Standalone single-window probes. Training always passes the epoch plan.
        normalization = EpochNormalization([(recording_id, targets, valid)], independent=independent_handover)
    if normalization.independent != independent_handover:
        raise ValueError('Handover policy differs from normalization plan')
    weights = normalization.weights(recording_id, targets, valid)

    def tensor(x):
        return torch.as_tensor(x, device=device)

    def weighted(name, values):
        return (values * tensor(weights[name])).sum()

    def bce(logits, label):
        return F.binary_cross_entropy_with_logits(logits, label.float(), reduction='none')

    active = tensor(targets['is_query_inside_event']).float()
    single = weighted('single', bce(out['non_handover_event_logits'], active[..., SINGLE]))
    direction = tensor(targets['handover_direction']).long()
    pair = weighted('direction', F.cross_entropy(out['shared_handover_direction_logits'], direction,
                                                 reduction='none'))
    fallback = weighted('fallback', bce(out['per_hand_handover_direction_logits'], active[..., PAIRED]))
    boundary = sum(weighted(side+'_heat', bce(out[f'event_{side}_proximity_logits'],
                                              tensor(targets[f'event_{side}_proximity_score'])))
                   for side in ('start', 'end')) / 2
    continued = (bce(out['event_continues_before_visual_window_logits'], tensor(targets['event_continues_before_window'])) +
                 bce(out['event_continues_after_visual_window_logits'], tensor(targets['event_continues_after_window']))) / 2
    continuation = weighted('continuation', continued)
    x, y = out['seconds_since_start'], out['seconds_until_end']
    a, b = tensor(targets['seconds_since_event_start']), tensor(targets['seconds_until_event_end'])
    distance = (weighted('start_distance', F.smooth_l1_loss(x, a, reduction='none')) +
                weighted('end_distance', F.smooth_l1_loss(y, b, reduction='none'))) / 2
    # Both intervals contain the query. Add one frame for inclusive endpoints.
    width = tensor(queries['frame_seconds']).float()[:, None, None].clamp_min(1e-8)
    intersection = torch.minimum(x, a) + torch.minimum(y, b) + width
    union = torch.maximum(x, a) + torch.maximum(y, b) + width
    iou = weighted('temporal_iou', 1 - intersection / union)
    policy = localization or {}
    # Keep the same graph on all ranks even when a head is ablated.
    boundary = boundary * float(policy.get('heatmap', True))
    continuation = continuation * float(policy.get('continuation', True))
    iou = iou * float(policy.get('temporal_iou', True))
    total = single + pair + fallback + .5*(boundary+distance) + .25*(continuation+iou)
    return dict(total=total, single=single, direction=pair, fallback=fallback, boundary=boundary,
                continuation=continuation, distance=distance, temporal_iou=iou)
