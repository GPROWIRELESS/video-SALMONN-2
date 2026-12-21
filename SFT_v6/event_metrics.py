"""P5 diagnostics on P4 predictions. Hand-level scores exclude unknown."""
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from .audit import average_precision, best_iou, diagnose
from .decode import decode
from .decode_config import rules
from .error_analysis import bucket, miss_reason, overlaps, stage_context
from .joint_data import EVENTS
from .metrics import iou, match_intervals, scores
from .timeline import TRACKS, UNKNOWN


def metrics(tp, predicted, support, seconds):
    return dict(**scores(tp, predicted, support), fp=predicted-tp, fn=support-tp,
                fp_per_minute=(predicted-tp)*60/seconds)


def timing(ref, pred, axis):
    a, b = ref['frame_number']
    x, y = pred['frame_number']
    return dict(start_frames=x-a, end_frames=y-b, duration_frames=(y-x)-(b-a),
                start_ms=1000*(axis[x-1]-axis[a-1]), end_ms=1000*(axis[y]-axis[b]),
                duration_ms=1000*((axis[y]-axis[x-1])-(axis[b]-axis[a-1])))


def timing_summary(rows):
    out = dict(matches=len(rows))
    for field in ('start', 'end', 'duration'):
        for unit in ('frames', 'ms'):
            key = field+'_'+unit
            values = [r[key] for r in rows]
            out[key] = dict(bias=float(np.mean(values)), median_absolute=float(np.median(np.abs(values))),
                            p90_absolute=float(np.percentile(np.abs(values), 90))) if values else None
    return out


def query_stats(data):
    if not data:
        return {}
    queries = np.concatenate(data)
    tp = int((queries[:, 1]*queries[:, 2]).sum())
    positive = int(queries[:, 1].sum())
    pred = int(queries[:, 2].sum())
    return dict(**scores(tp, pred, positive), count=len(queries),
                positive_fraction=positive/len(queries), negative_fraction=1-positive/len(queries),
                ap=average_precision(queries[:, :2].tolist()))


def funnel(rows):
    n = len(rows)
    counts = {k: sum(int(r[k]) for r in rows) for k in ('covered', 'triggered', 'candidate', 'matched')}
    return dict(support=n, **counts, coverage=counts['covered']/n if n else None,
                trigger_rate=counts['triggered']/n if n else None, recall=counts['matched']/n if n else None,
                fragments=sum(r['fragments'] for r in rows),
                over_segmented=sum(r['fragments'] > 1 for r in rows))


def stage_report(instances, predictions):
    groups = defaultdict(lambda: ([], []))
    for index, rows in enumerate((instances, predictions)):
        for row in rows:
            if 'stage' not in row:
                continue
            for key in ('stage', 'stage_correct', 'confidence_bin', 'transition_bin',
                        'crosses_transition', 'stage_sequence'):
                groups[row['label'], key, row[key]][index].append(row)
    return [dict(label=c, dimension=k, value=v, **funnel(refs),
                 fp=sum(p['reason'] != 'TP' for p in preds))
            for (c, k, v), (refs, preds) in groups.items()]


class EventMetrics:
    def __init__(self, decoder, config):
        self.decoder = decoder
        self.rules = rules(decoder)
        self.config = config
        self.thresholds = config['iou_thresholds']
        self.durations = {}
        self.queries = defaultdict(list)
        self.instances, self.predictions, self.errors = [], [], []

    def add(self, record, raw):
        from .refinement import fused
        raw = fused(raw)
        rid = record['id']
        if rid in self.durations:
            raise ValueError('Duplicate recording')
        axis = raw.times
        self.durations[rid] = float(axis[-1])
        details, _, _ = decode(raw, self.decoder)
        frames = raw.arrays['query_frames']
        for h, hand in enumerate(TRACKS):
            opposite = TRACKS[1-h]
            truth = record['target'][hand]
            refs, preds = truth['events'], details[hand]
            matches = {}
            for k, label in enumerate(EVENTS):
                actual = [r for r in refs if r['label'] == label]
                guesses = [r for r in preds if r['label'] == label]
                probabilities = raw.arrays['probabilities'][:, h, k].astype(float)
                threshold = self.rules[label].on_threshold
                mask = np.zeros(len(frames), bool)
                for ref in actual:
                    a, b = ref['frame_number']
                    mask |= (frames >= a) & (frames <= b)
                self.queries[label].append(np.column_stack((probabilities, mask, probabilities >= threshold)))
                for level in self.thresholds:
                    for ref, pred in match_intervals(actual, guesses, level):
                        if level == .5:
                            matches[id(pred)] = ref
                        self.errors.append(dict(recording=rid, hand=hand, label=label, threshold=level,
                                                iou=iou(ref['frame_number'], pred['frame_number']),
                                                start=ref['frame_number'][0], end=ref['frame_number'][1],
                                                predicted_start=pred['frame_number'][0],
                                                predicted_end=pred['frame_number'][1],
                                                **timing(ref, pred, axis)))
            found = {id(r) for r in matches.values()}

            def description(row):
                a, b = row['frame_number']
                seconds = float(axis[b]-axis[a-1])
                return dict(recording=rid, hand=hand, label=row['label'], start=a, end=b,
                            seconds=seconds, duration_bin=bucket(seconds, self.config['duration_edges']),
                            **stage_context(raw, hand, row, truth['all'], self.config['transition_edges']))

            for ref in refs:
                c = ref['label']
                if c == UNKNOWN:
                    continue
                a, b = ref['frame_number']
                lo, hi = frames.searchsorted([a, b+1])
                values = raw.arrays['probabilities'][lo:hi, h, EVENTS.index(c)]
                peak = float(values.max()) if len(values) else None
                triggered = peak is not None and peak >= self.rules[c].on_threshold
                same = [p['label'] for p in overlaps(ref, preds)]
                other = [p['label'] for p in overlaps(ref, details[opposite])]
                matched = id(ref) in found
                reason = 'TP' if matched else miss_reason(ref, same, other, lo < hi, triggered)
                self.instances.append(dict(**description(ref), covered=bool(lo < hi), peak=peak,
                                           triggered=triggered, candidate=c in same, matched=matched,
                                           fragments=same.count(c), best_iou=best_iou(ref, preds),
                                           overlaps='|'.join(same), opposite='|'.join(other), reason=reason))
            for p in preds:
                reason = diagnose(p, refs, record['target'][opposite]['events'], matches)
                self.predictions.append(dict(**description(p), confidence=p['confidence'],
                                             best_iou=best_iou(p, refs), reason=reason,
                                             joined=sum(r['label'] == p['label'] for r in overlaps(p, refs))))

    def summary(self, label=None, recording=None):
        def keep(r):
            return (label is None or label == r['label']) and (recording is None or recording == r['recording'])
        refs = [r for r in self.instances if keep(r)]
        preds = [p for p in self.predictions if keep(p)]
        seconds = self.durations[recording] if recording else sum(self.durations.values())
        tp = sum(r['matched'] for r in refs)
        return dict(**metrics(tp, len(preds), len(refs), seconds), video_seconds=seconds,
                    under_segmented=sum(p['joined'] > 1 for p in preds))

    def results(self):
        classes = {c: self.summary(label=c) for c in EVENTS}
        defined = [r['f1'] for r in classes.values() if r['f1'] is not None]
        levels, temporal = {}, {}
        for level in self.thresholds:
            rows = [r for r in self.errors if r['threshold'] == level]
            levels[str(level)] = metrics(len(rows), len(self.predictions), len(self.instances),
                                         sum(self.durations.values()))
            temporal[str(level)] = timing_summary(rows)
            for c in EVENTS:
                classes[c][f'f1@{level}'] = scores(sum(r['label'] == c for r in rows),
                                                   classes[c]['predicted'], classes[c]['support'])['f1']
        short = [r for r in self.instances if r['seconds'] <= self.config['short_seconds']+1e-9]
        return dict(event_micro=self.summary(), macro_f1=mean(defined) if defined else None,
                    thresholds=levels, timing=temporal, per_class=classes,
                    per_recording={rid: self.summary(recording=rid) for rid in self.durations},
                    query_micro=query_stats([part for parts in self.queries.values() for part in parts]),
                    queries={c: query_stats(self.queries[c]) for c in EVENTS},
                    funnel=funnel(self.instances), short=funnel(short),
                    short_per_class={c: funnel([r for r in short if r['label'] == c]) for c in EVENTS},
                    false_negatives=Counter(r['reason'] for r in self.instances if not r['matched']),
                    false_positives=Counter(r['reason'] for r in self.predictions if r['reason'] != 'TP'))

    def duration_rows(self):
        bins = self.config['duration_edges']
        rows = []
        for name in [bucket(x, bins) for x in [*bins, bins[-1]+1]]:
            refs = [r for r in self.instances if r['duration_bin'] == name]
            keys = {(r['recording'], r['hand'], r['label'], r['start']) for r in refs}
            times = [r for r in self.errors if r['threshold'] == .5 and
                     (r['recording'], r['hand'], r['label'], r['start']) in keys]
            row = dict(duration_bin=name, **funnel(refs))
            for k, v in timing_summary(times).items():
                if k != 'matches':
                    for field in ('median_absolute', 'p90_absolute', 'bias'):
                        row[k+'_'+field] = v[field] if v else None
            rows.append(row)
        return rows
