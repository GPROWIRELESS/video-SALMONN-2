"""Validate the offline decoder configuration, including flat per-label overrides."""
from dataclasses import dataclass
import math

from .joint_data import EVENTS
from .prompt_loader import load_prompt
from .timeline import HERE

DEFAULT = HERE/'configs/p4_decoder.yaml'
GROUPS = {
    'classification': ('on_threshold', 'off_threshold', 'smoothing', 'allow_single_peak'),
    'linking': ('enabled', 'max_gap_seconds', 'continuation_threshold', 'prevent_boundary_conflict'),
    'boundary': ('method', 'search_radius_seconds', 'peak_threshold', 'regression_fusion', 'fallback'),
}
FIXED = {'handover': dict(policy='checkpoint', shared_boundaries=True),
         'stage': dict(hard_gate=False, snap_to_transition=False)}


@dataclass(frozen=True)
class Rules:
    on_threshold: float
    off_threshold: float
    smoothing: str
    allow_single_peak: bool
    enabled: bool
    max_gap_seconds: float
    continuation_threshold: float
    prevent_boundary_conflict: bool
    method: str
    search_radius_seconds: float
    peak_threshold: float
    regression_fusion: str
    fallback: str

    def __post_init__(self):
        for k, v in vars(self).items():
            if k.endswith(('_seconds', '_threshold')):
                if (type(v) not in (int, float) or not math.isfinite(v) or v < 0
                        or (k.endswith('_threshold') and not 0 < v <= 1)):
                    raise ValueError(f'Invalid {k}: {v}')
        if self.off_threshold > self.on_threshold:
            raise ValueError('off_threshold must not exceed on_threshold')
        if any(type(v) is not bool for v in (self.enabled, self.prevent_boundary_conflict,
                                             self.allow_single_peak)):
            raise ValueError('Expected boolean switches')
        if (self.method not in ('midpoint', 'regression', 'hybrid')
                or self.smoothing not in ('none', 'mean3')
                or self.regression_fusion != 'weighted_median' or self.fallback != 'midpoint'):
            raise ValueError('Unsupported boundary or smoothing method')


def rules(config):
    if (set(config) != {'version', 'per_class', *GROUPS, *FIXED}
            or type(config['version']) is not int or config['version'] != 1):
        raise ValueError('Expected decoder schema version 1')
    common = {}
    for group, keys in GROUPS.items():
        if not isinstance(config[group], dict) or set(config[group]) != set(keys):
            raise ValueError(f'Invalid {group} settings')
        common.update(config[group])
    Rules(**common)
    for group, fixed in FIXED.items():
        options = config[group]
        extra = {'save_context_metadata'} if group == 'stage' else set()
        if (not isinstance(options, dict) or set(options) != set(fixed) | extra
                or any(options[k] != v or type(options[k]) != type(v) for k, v in fixed.items())
                or any(type(options[k]) is not bool for k in extra)):
            raise ValueError(f'Unsupported {group} policy')
    overrides = config['per_class']
    if not isinstance(overrides, dict) or set(overrides)-set(EVENTS):
        raise ValueError('Unknown Event label')
    result = {}
    for label in EVENTS:
        changes = overrides.get(label, {})
        if not isinstance(changes, dict) or set(changes)-set(common):
            raise ValueError(f'Invalid overrides for {label}')
        result[label] = Rules(**(common | changes))
    return result


def load_config(path=DEFAULT):
    config = load_prompt(path)
    rules(config)
    return config
