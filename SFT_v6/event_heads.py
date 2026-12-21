"""Three readouts per time step. Tensor layout is [queries, hands, EVENTS]."""
import torch
from torch import nn
from torch.nn import functional as F

from .joint_data import EVENTS
from .targets import HANDOVERS

PAIRED = tuple(EVENTS.index(label) for label in HANDOVERS)
SINGLE = tuple(i for i in range(len(EVENTS)) if i not in PAIRED)


class EventHeads(nn.Module):
    def __init__(self, width, hidden=128):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.GELU())
        self.independent = nn.Linear(hidden, len(SINGLE))
        self.direction = nn.Linear(hidden, 3)
        self.fallback = nn.Linear(hidden, 2)
        self.temporal = nn.Linear(hidden, len(EVENTS)*6)

    def forward(self, states, *, independent_handover=False):
        if states.ndim != 3 or states.shape[1] != 3:
            raise ValueError('Expected left, right and bimanual readouts')
        z = self.project(states.float())
        hand, both = z[:, :2], z[:, 2]
        non_handover_event_logits = self.independent(hand)
        shared_handover_direction_logits = self.direction(both)
        per_hand_handover_direction_logits = self.fallback(hand)
        # The training configuration determines the policy for the entire run.
        if independent_handover:
            handover_probabilities = per_hand_handover_direction_logits.sigmoid()
        else:
            handover_probabilities = shared_handover_direction_logits.softmax(-1)[:, None, 1:].expand(-1, 2, -1)
        probabilities = non_handover_event_logits.new_empty((*hand.shape[:2], len(EVENTS)))
        probabilities[..., list(SINGLE)] = non_handover_event_logits.sigmoid()
        probabilities[..., list(PAIRED)] = handover_probabilities
        (event_start_proximity_logits, event_end_proximity_logits,
         start_distance_raw, end_distance_raw,
         event_continues_before_visual_window_logits,
         event_continues_after_visual_window_logits) = self.temporal(hand).unflatten(-1, (len(EVENTS), 6)).unbind(-1)
        return dict(
            probabilities=probabilities,
            non_handover_event_logits=non_handover_event_logits,
            shared_handover_direction_logits=shared_handover_direction_logits,
            per_hand_handover_direction_logits=per_hand_handover_direction_logits,
            event_start_proximity_logits=event_start_proximity_logits,
            event_end_proximity_logits=event_end_proximity_logits,
            seconds_since_start=F.softplus(start_distance_raw),
            seconds_until_end=F.softplus(end_distance_raw),
            event_continues_before_visual_window_logits=event_continues_before_visual_window_logits,
            event_continues_after_visual_window_logits=event_continues_after_visual_window_logits,
        )
