"""CPU Event dataset. Only 'inputs' should be forwarded to the model."""
import numpy as np

from . import joint_windows
from .sampler import Sample, SamplingConfig, legacy_schedule, positive_query_counts, training_schedule
from .targets import event_instances, event_targets
from .timeline import read_json
from .windows import WindowConfig, regular_windows, time_axis, window_inputs


def open_video(path, resolution=(256, 192)):
    from decord import VideoReader
    return VideoReader(str(path), width=resolution[0], height=resolution[1], num_threads=1)


def read_frames(reader, frame_ids):
    """Decode the exact input IDs (including any marked pair padding) as NHWC RGB."""
    ids = np.asarray(frame_ids)
    if (ids.ndim != 1 or not len(ids) or not np.issubdtype(ids.dtype, np.integer)
            or ids.min() < 1 or ids.max() > len(reader)):
        raise ValueError('Expected valid 1-based frame IDs')
    return reader.get_batch((ids-1).tolist()).asnumpy()


def video_times(reader, expected=None):
    spans = joint_windows.source_spans(reader, expected)
    return time_axis(np.r_[spans[:, 0], spans[-1, 1]])


class EventDataset:
    """Modes: train (sampled), validation, grid (labeled train audit), inference (no GT)."""

    def __init__(self, records, mode, config=WindowConfig(), *, times_by_id=None, sampling=SamplingConfig(),
                 seed=0, epoch=0, boundary_sigma=.05, stage_contexts=None, legacy=False, visual_context=None,
                 localization=None, refinement=None):
        if mode not in ('train', 'validation', 'grid', 'inference'):
            raise ValueError('Unsupported dataset mode')
        records = list(records)
        if not records or len({r['id'] for r in records}) != len(records):
            raise ValueError('Expected unique recordings')
        self.times, self.instances, self.videos = {}, {}, {}
        self.mode, self.config, self.boundary_sigma = mode, config, boundary_sigma
        self.visual_context = visual_context
        self.localization = localization or {}
        self.refinement = refinement
        self.sampling = sampling
        self.stage_contexts = stage_contexts or {}
        if self.stage_contexts and set(self.stage_contexts) != {r['id'] for r in records}:
            raise ValueError('Stage contexts must cover exactly the selected recordings')
        self.legacy = None
        if legacy:
            self.legacy = joint_windows.Settings(task_mode='event', window_seconds=config.window_seconds,
                                                 window_step=config.core_seconds,
                                                 prediction_stride=config.prediction_stride)
        for record in records:
            rid = record['id']
            if mode != 'inference' and record['split'] != ('val' if mode == 'validation' else 'train'):
                raise ValueError(f'{rid}: incompatible split for {mode}')
            self.videos[rid] = record.get('video')
            if times_by_id is None:
                axis = video_times(open_video(record['video']), record.get('frames'))
            else:
                axis = time_axis(times_by_id[rid])
            if len(axis)-1 != record.get('frames', len(axis)-1):
                raise ValueError(f'{rid}: frame count mismatch')
            self.times[rid] = axis
            if mode != 'inference':
                self.instances[rid] = event_instances(record['target'])
                if any(not 1 <= e.start_frame <= e.end_frame < len(axis) for e in self.instances[rid]):
                    raise ValueError(f'{rid}: invalid event bounds')
            if rid in self.stage_contexts:
                ctx = self.stage_contexts[rid]
                if ctx.metadata['recording_id'] != rid or not np.array_equal(ctx.times, axis):
                    raise ValueError(f'{rid}: Stage context ID or time axis mismatch')
                if mode in ('train', 'grid') and record.get('video'):
                    ctx.verify_video(record['video'])
                if mode in ('train', 'grid') and ctx.metadata['prediction_source'] != 'oof':
                    raise ValueError('Training requires out-of-fold Stage predictions')
                if mode == 'validation' and ctx.metadata['prediction_source'] != 'held_out':
                    raise ValueError('Validation requires held-out Stage predictions')
        self.legacy_targets = ({r['id']: r['target'] for r in records}
                               if legacy and mode != 'inference' else {})
        self.counts = {}
        if legacy and sampling.strategy != 'instance':
            if sampling != SamplingConfig(positive_fraction=sampling.positive_fraction, strategy=sampling.strategy):
                raise ValueError('Legacy sampling only accepts positive_fraction')
            self.samples = legacy_schedule(records, self.times, config, self.legacy, seed, epoch,
                                           sampling.positive_fraction, train=mode == 'train')
        elif mode == 'train':
            negatives = read_json(sampling.hard_negative_manifest) if sampling.hard_negative_fraction else None
            self.samples = training_schedule(records, self.times, self.instances, config,
                                             sampling, seed=seed, epoch=epoch, negatives=negatives)
            if refinement and refinement['enabled']:
                from .refinement import mix_training
                mix_training(self.samples, self.times, self.instances, refinement, seed, epoch)
            self.counts = positive_query_counts(self.samples, self.instances)
        else:
            self.samples = [Sample(rid, w, 'regular') for rid, t in self.times.items()
                            for w in regular_windows(t, config)]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        rid, window = sample.recording_id, sample.window
        axis = self.times[rid]
        inputs = window_inputs(axis, window)
        inputs["window"]["frame_count"] = window.last_frame-window.first_frame+1
        ids = inputs["queries"]["frame_ids"]
        inputs["queries"]["frame_seconds"] = axis[ids] - axis[ids-1]
        if self.visual_context:
            from .multiscale import views
            inputs["views"] = views(axis, window, self.visual_context)
        if rid in self.stage_contexts:
            ctx = self.stage_contexts[rid]
            inputs['stage'] = dict(local=ctx.get_window(window.start_seconds, window.end_seconds),
                                   queries=[ctx.at_frame(q, hand='both') for q in window.query_frames])
        item = dict(recording_id=rid, inputs=inputs)
        if self.mode == 'train':
            item['sampling'] = dict(sample_type=sample.sample_type, instance_id=sample.instance_id,
                                    anchor_type=sample.anchor_type, supplemented=sample.supplemented)
        if self.mode != 'inference':
            if self.legacy:
                labels, bounds, mask = joint_windows.targets(self.legacy_targets[rid], window.query_frames,
                                                            self.legacy)
                item['targets'] = dict(is_query_inside_event=labels.astype(bool),
                                       source_frame_bounds=bounds, boundary_mask=mask)
            else:
                item['targets'] = self.targets_for(sample)
        return item

    def targets_for(self, sample):
        """Label-only pass for epoch counts, without reading pixels or Stage features."""
        rid = sample.recording_id
        targets = event_targets(self.times[rid], sample.window, self.instances[rid], self.boundary_sigma,
                                self.counts.get(rid), full=self.localization.get('mode') == 'full')
        if sample.hard_label:
            from .joint_data import EVENTS
            from .timeline import TRACKS
            active = targets['is_query_inside_event']
            mask = np.zeros_like(active, dtype=bool)
            mask[:, TRACKS.index(sample.hard_hand), EVENTS.index(sample.hard_label)] = True
            if active[mask].any():
                raise ValueError('Hard negative overlaps a true positive')
            targets['loss_mask']['classification'] &= active | mask
            targets['negative_multiplier'] = np.where(mask, self.sampling.hard_negative_weight, 1.).astype('f')
        return targets

    def decode(self, index, reader=None):
        """Lazy CPU decode, optionally reusing a reader opened for this recording."""
        sample = self.samples[index]
        if reader is None:
            reader = open_video(self.videos[sample.recording_id])
        if len(reader) != len(self.times[sample.recording_id])-1:
            raise ValueError('Reader frame count mismatch')
        inputs = window_inputs(self.times[sample.recording_id], sample.window)
        return read_frames(reader, inputs['visual']['frame_ids'])
