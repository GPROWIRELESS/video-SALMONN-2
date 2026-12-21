"""P2 masked Event objectives. Only this module receives ground truth."""
import torch
from torch.nn import functional as F

from .event_heads import PAIRED, SINGLE


def mean(values, mask, weight=None):
    selected = mask.to(values.dtype)
    if weight is not None:
        selected = selected * weight
    return (values * selected).sum() / selected.sum().clamp_min(1e-8)


def event_loss(out, targets, queries, *, independent_handover=False, instance_scale=1.):
    device = out['non_handover_event_logits'].device

    def tensor(x):
        return torch.as_tensor(x, device=device)

    valid = tensor(queries['valid_mask']).bool()
    masks = {name: tensor(v).bool() & (valid if name == 'handover_direction' else valid[:, None, None])
             for name, v in targets['loss_mask'].items()}
    active = tensor(targets['is_query_inside_event']).float()
    positive = tensor(targets['instance_positive_weight']).float() * instance_scale
    weight = torch.where(active.bool(), positive, 1.)

    def bce(logits, label):
        return F.binary_cross_entropy_with_logits(logits, label.float(), reduction='none')

    cls = masks['classification']
    single = mean(bce(out['non_handover_event_logits'], active[..., SINGLE]), cls[..., SINGLE], weight[..., SINGLE])
    shared = masks['handover_direction'] & cls[..., PAIRED].all(dim=(1, 2))
    if independent_handover:
        shared = torch.zeros_like(shared)
    direction = tensor(targets['handover_direction']).long()
    # A paired instance contributes once, with both hands' share of its weight.
    pair_weight = torch.where(direction > 0, (active * positive)[..., PAIRED].sum((1, 2)), 1.)
    pair = mean(F.cross_entropy(out['shared_handover_direction_logits'], direction, reduction='none'), shared, pair_weight)
    fallback = mean(bce(out['per_hand_handover_direction_logits'], active[..., PAIRED]),
                    cls[..., PAIRED] & ~shared[:, None, None], weight[..., PAIRED])
    heat = (bce(out['event_start_proximity_logits'], tensor(targets['event_start_proximity_score'])) +
            bce(out['event_end_proximity_logits'], tensor(targets['event_end_proximity_score']))) / 2
    boundary = mean(heat, masks['boundary_proximity'])
    continued = (bce(out['event_continues_before_visual_window_logits'], tensor(targets['event_continues_before_window'])) +
                 bce(out['event_continues_after_visual_window_logits'], tensor(targets['event_continues_after_window']))) / 2
    continuation = mean(continued, masks['continuation'], positive)

    x, y = out['seconds_since_start'], out['seconds_until_end']
    a, b = tensor(targets['seconds_since_event_start']), tensor(targets['seconds_until_event_end'])
    errors = torch.stack([F.smooth_l1_loss(x, a, reduction='none'),
                          F.smooth_l1_loss(y, b, reduction='none')])
    distance = mean(errors, torch.stack([masks['start_distance'], masks['end_distance']]), positive)
    # Both intervals contain the query. Add one frame for inclusive endpoints.
    width = tensor(queries['frame_seconds']).float()[:, None, None].clamp_min(1e-8)
    intersection = torch.minimum(x, a) + torch.minimum(y, b) + width
    union = torch.maximum(x, a) + torch.maximum(y, b) + width
    iou = mean(1 - intersection / union, masks['temporal_iou'], positive)
    total = single + pair + fallback + .5*(boundary+distance) + .25*(continuation+iou)
    return dict(total=total, single=single, direction=pair, fallback=fallback, boundary=boundary,
                continuation=continuation, distance=distance, temporal_iou=iou)
