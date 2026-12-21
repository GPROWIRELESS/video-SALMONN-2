"""Time-aligned views of Stage predictions. All returned times refer to the target video."""
from collections import Counter
from functools import cached_property

import numpy as np

from .joint_data import STAGES
from .timeline import TRACKS


class StageView:
    def __init__(self, ctx, duration, offset=0., circular=False):
        self.ctx = ctx
        self.duration = duration
        self.scale = ctx.duration / duration
        self.offset = offset
        self.circular = circular

    def source(self, t):
        shifted = t + self.offset
        if self.circular:
            shifted %= self.duration
        return np.clip(shifted*self.scale, 0, self.ctx.duration)

    def at(self, t):
        index = self.ctx.times.searchsorted(self.source(t), side='right')
        result = self.ctx.at_frame(min(len(self.ctx.times)-1, int(index)), 'both')
        if self.scale != 1.:
            for track in result.values():
                for mode in STAGES:
                    stage = track[mode]
                    for key in ('duration_seconds', 'elapsed_seconds', 'remaining_seconds',
                                'nearest_transition_seconds'):
                        if stage[key] is not None:
                            stage[key] /= self.scale
        return result

    def probabilities(self, timestamps, radius):
        """Quarter-second posterior vectors and availability, distinct from unknown."""
        offsets = np.arange(-round(radius*4), round(radius*4)+1)/4
        points = np.asarray(timestamps)[:, None] + offsets
        valid = (points >= 0) & (points < self.duration)
        source = self.source(points)
        columns = [np.interp(source, self.ctx.query_times, col) for h in TRACKS
                   for mode in STAGES for col in self.ctx.arrays[f'{h}_{mode}'].T]
        block = np.stack([*columns, valid], axis=-1) * valid[..., None]
        return block.reshape(len(timestamps), -1)

    def segments(self, hand, mode):
        # Derive clipped intervals from the transformed cut points, including the wrap.
        cuts = [0., self.duration]
        for start in self.ctx.starts[f'{hand}_{mode}']:
            t = self.ctx.times[start-1]/self.scale - self.offset
            if self.circular:
                t %= self.duration
            if 0 < t < self.duration:
                cuts.append(t)
        cuts.sort()
        rows = self.ctx.timeline[hand][mode]
        starts = self.ctx.starts[f'{hand}_{mode}']
        frames = self.ctx.times.searchsorted(self.source((np.array(cuts[1:])+cuts[:-1])/2), side='right')
        indices = np.searchsorted(starts, frames, side='right')-1
        return [(a, b, rows[i]['label']) for a,b,i in zip(cuts, cuts[1:], indices)]

    def text(self, center, radius, global_summary):
        lines = []
        for h in TRACKS:
            for mode in STAGES:
                spans = self.segments(h, mode)
                if radius:
                    lo, hi = max(0., center-radius), min(self.duration, center+radius)
                    local = []
                    for a, b, label in spans:
                        if a >= hi or b <= lo:
                            continue
                        left, right = max(a, lo), min(b, hi)
                        p = self.ctx.arrays[f'{h}_{mode}'][:, STAGES[mode].index(label)]
                        score = np.interp(self.source((left+right)/2), self.ctx.query_times, p)
                        local.append(f'{left-center:+.2f} to {right-center:+.2f}s {label} ({score:.2f})')
                    lines.append(f'Local {h} {mode} relative to {center:.2f}s: '+', '.join(local))
                if global_summary and mode == 'all':
                    counts = Counter(c for _,_,c in spans)
                    # Keep counts for the whole video and a bounded chronological overview.
                    ids = np.linspace(0, len(spans)-1, min(12, len(spans)), dtype=int)
                    sequence = ', '.join(f'{spans[i][0]:.1f}s {spans[i][2]}' for i in ids)
                    totals = ', '.join(f'{k}={v}' for k,v in counts.items())
                    lines.append(f'Global {h} {center:.1f}/{self.duration:.1f}s: {totals}. Samples: {sequence}')
        return '\n'.join(lines)

    @cached_property
    def transition_times(self):
        ranked = []
        for row in self.ctx.transitions:
            if row['mode'] != 'all':
                continue
            t = row['seconds']/self.scale - self.offset
            if self.circular:
                t %= self.duration
            if 0 < t < self.duration:
                h = row['hand']
                p = self.ctx.arrays[h+'_all']
                i = int(self.ctx.query_times.searchsorted(row['seconds']))
                left = p[max(0,i-1), STAGES['all'].index(row['previous'])]
                right = p[min(i,len(p)-1), STAGES['all'].index(row['current'])]
                ranked.append((-min(float(left),float(right)), t))
        return [t for _,t in sorted(ranked)]
