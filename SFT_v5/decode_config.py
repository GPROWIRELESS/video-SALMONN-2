"""Serializable offline decoders. The reference path is fixed for every comparison."""
from dataclasses import asdict, dataclass, field
from math import isfinite
from pathlib import Path

import yaml

from .joint_data import EVENTS
from .prompt_loader import PromptLoader
from .timeline import HERE

MODES = ('original', 'temporal')
DEFAULT_FILE = HERE / 'decoder.yaml'


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _check_thresholds(on, off):
    if not (_number(on) and _number(off) and 0 < off <= on <= 1):
        raise ValueError('Expected 0 < event_off <= event_on <= 1')


@dataclass(frozen=True)
class DecodeConfig:
    stage_method: str = 'vote'
    stage_radius_seconds: float = 1.
    stage_boundary: str = 'midpoint'
    event_radius: int = 1
    event_on: float = .5
    event_off: float = .5
    event_boundary: str = 'original'
    event_thresholds: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.stage_method not in ('none', 'vote', 'probability'):
            raise ValueError('Expected stage_method none, vote or probability')
        if not _number(self.stage_radius_seconds) or self.stage_radius_seconds < 0:
            raise ValueError('Stage radius must be finite and nonnegative')
        if self.stage_boundary not in ('original', 'midpoint', 'hybrid'):
            raise ValueError('Unknown stage_boundary')
        if self.event_boundary not in ('original', 'midpoint'):
            raise ValueError('Unknown event_boundary')
        if type(self.event_radius) is not int or self.event_radius < 0:
            raise ValueError('Event radius must be a nonnegative query count')
        _check_thresholds(self.event_on, self.event_off)
        if not isinstance(self.event_thresholds, dict):
            raise ValueError('Expected an event_thresholds mapping')
        overrides = {}
        for name, pair in self.event_thresholds.items():
            if name not in EVENTS or not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f'Expected an event label and [on, off] pair for {name!r}')
            _check_thresholds(*pair)
            overrides[name] = list(pair)
        object.__setattr__(self, 'event_thresholds', overrides)

    def thresholds(self, label):
        return tuple(self.event_thresholds.get(label, (self.event_on, self.event_off)))

    @classmethod
    def original(cls):
        return cls(stage_method='none', stage_radius_seconds=0, stage_boundary='original',
                   event_radius=0, event_on=.5, event_off=.5, event_boundary='original')

    @classmethod
    def from_mapping(cls, obj):
        if not isinstance(obj, dict) or set(obj) - set(cls.__dataclass_fields__):
            raise ValueError('Expected a mapping of known decoder fields')
        return cls(**obj)

    @classmethod
    def load(cls, path):
        with Path(path).open(encoding='utf-8') as stream:
            return cls.from_mapping(yaml.load(stream, Loader=PromptLoader))

    def save(self, path):
        with Path(path).open('x', encoding='utf-8') as stream:
            yaml.safe_dump(asdict(self), stream, sort_keys=False)


@dataclass(frozen=True)
class Decoding:
    """Mode chooses the primary export and ranking. Always evaluate both paths."""
    mode: str = 'temporal'
    temporal: DecodeConfig = field(default_factory=DecodeConfig)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f'Unknown decoder mode {self.mode!r}')

    def metadata(self):
        return dict(decoder_mode=self.mode, decode_config=asdict(self.temporal))

    @classmethod
    def from_args(cls, args, previous=None):
        saved = previous or {}
        if args.decoder_file is not None:
            config = DecodeConfig.load(args.decoder_file)
        elif 'decode_config' in saved:
            config = DecodeConfig.from_mapping(saved['decode_config'])
        else:
            config = DecodeConfig.load(DEFAULT_FILE)
        return cls(args.decoder or saved.get('decoder_mode', 'temporal'), config)


def decoder_arguments(parser):
    parser.add_argument('--decoder', choices=MODES, help='Primary export and ranking mode (default temporal or saved)')
    parser.add_argument('--decoder-file', type=Path, help='Temporal decoder YAML (default saved or SFT_v5/decoder.yaml)')
