"""Greedy token constraints for the compact JSON used in full-video SFT."""

from timeline import EVENTS, STAGES


ROW = '{"frame_number":['
RIGHT = '],"right":['


class TimelineDecoder:
    """One stateful decoder per video. Requires single-sequence greedy generation."""

    def __init__(self, tokenizer, frames, include_unknown=False):
        self.tokenizer = tokenizer
        self.frames = frames
        self.no_event = 'unknown' if include_unknown else 'none'
        self.stages = tuple(self.no_event if s == 'none' else s for s in STAGES)
        self.events = tuple(self.no_event if e == 'none' else e for e in EVENTS)
        self.tokens = {}
        self.digits = {}
        for n in range(10):
            token, = self.encode(str(n))  # Pro's tokenizer isolates each digit.
            self.digits[token] = n
        self.sequence = self.timeline()
        self.started = False

    def encode(self, text):
        if text not in self.tokens:
            self.tokens[text] = tuple(self.tokenizer.encode(text, add_special_tokens=False))
        return self.tokens[text]

    def choice(self, alternatives):
        """Walk prefix-free token paths and return the action for the chosen text."""
        paths = [(self.encode(text), action) for text, action in alternatives.items()]
        offset = 0
        while True:
            selected = yield sorted({ids[offset] for ids, _ in paths})
            paths = [(ids, action) for ids, action in paths if ids[offset] == selected]
            offset += 1
            if offset == len(paths[0][0]):
                return paths[0][1]

    def number(self, minimum, suffix):
        """Emit an in-bounds number and the punctuation following its final digit."""
        end, *tail = self.encode(suffix)
        value = 0
        while True:
            allowed = [end] if minimum <= value <= self.frames else []
            for token, digit in self.digits.items():
                prefix = 10 * value + digit
                if prefix == 0:
                    continue
                lo = hi = prefix
                while hi < minimum:
                    lo, hi = 10 * lo, 10 * hi + 9
                if lo <= self.frames:
                    allowed.append(token)
            selected = yield allowed
            if selected == end:
                for token in tail:
                    yield [token]
                return value
            value = 10 * value + self.digits[selected]

    def timeline(self):
        # Only split at Qwen pre-tokenization boundaries (digits or ends of words).
        # In particular, adjacent JSON punctuation can be a single learned token.
        opening = '{"left":['
        hand = yield from self.choice({opening + ROW: 'left', opening + RIGHT + ROW: 'right',
                                       opening + RIGHT + ']}': None})
        previous = None
        while hand is not None:
            first = yield from self.number(previous[1] if previous else 1, ',')
            minimum = first + 1 if previous == (first, first) else first
            last = yield from self.number(minimum, '],"stage')
            previous = (first, last)
            stage = yield from self.choice({'":"' + s + '","events': s for s in self.stages})
            remaining = set(self.events)
            if stage == 'none':
                remaining.remove('none')  # Idle gaps have no row in the timeline.
            event = yield from self.choice({'":["' + e: e for e in remaining})
            while True:
                # Close the current event and row, then continue, switch hands or finish.
                close = '"]}'
                options = {}
                if previous != (self.frames, self.frames):
                    options[close + ',' + ROW] = ('row', hand)
                if hand == 'left':
                    options[close + RIGHT + ROW] = ('row', 'right')
                    options[close + RIGHT + ']}'] = ('done', None)
                else:
                    options[close + ']}'] = ('done', None)
                remaining.difference_update((event, self.no_event))
                if event != self.no_event:
                    options.update({'","' + e: ('event', e) for e in remaining})
                action, value = yield from self.choice(options)
                if action != 'event':
                    if value != hand:
                        previous = None
                    hand = value
                    break
                event = value
        yield [self.tokenizer.convert_tokens_to_ids('<|im_end|>')]

    def __call__(self, batch_id, input_ids):
        if not self.started:
            self.started = True
            return next(self.sequence)
        return self.sequence.send(input_ids[-1].item())


class WindowEventDecoder(TimelineDecoder):
    """Complete the events field of a row whose hand, frame range and stage are known."""

    def timeline(self):
        remaining = set(self.events)
        event = yield from self.choice({'":["' + e: e for e in remaining})
        while True:
            remaining.difference_update((event, self.no_event))
            options = {'"]': None}
            if event != self.no_event:
                options.update({'","' + e: e for e in remaining})
            event = yield from self.choice(options)
            if event is None:
                break
        yield [self.tokenizer.convert_tokens_to_ids('<|im_end|>')]
