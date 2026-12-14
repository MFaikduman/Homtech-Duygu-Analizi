"""Stabilize per-frame expression predictions before displaying them."""

from collections import deque
from dataclasses import replace

import numpy as np

from homtech.ml.predict import Expression, rank_scores


class LiveConsensus:
    frame_interval = 0.5
    window = 2.0
    minimum_span = 1.0
    minimum_frames = 3

    def __init__(self):
        self._samples: deque[float] = deque()
        self._scores: deque[tuple[float, tuple[float, ...]]] = deque(maxlen=3)
        self.reset()

    def reset(self):
        self.label: str | None = None
        self._candidate: str | None = None
        self._confirmed_at: float | None = None
        self._samples.clear()
        self._scores.clear()

    def smooth(self, result: Expression, captured_at: float) -> Expression:
        """Smooth the displayed ranking. Keep recommendation eligibility on raw frames."""
        if not result.scores:
            self._scores.clear()
            return result
        while self._scores and captured_at - self._scores[0][0] > self.window:
            self._scores.popleft()
        self._scores.append((captured_at, result.scores))
        weights = (2, 3, 4)[-len(self._scores):]
        scores = np.average([row for _, row in self._scores], axis=0, weights=weights)
        first, second, _ = rank_scores(scores, range(len(scores)))
        return replace(result, label=first, second_label=second, uncertain=result.uncertain or first != result.label)

    def observe(self, label: str | None, captured_at: float) -> str | None:
        if label != self._candidate or label is None:
            self._samples.clear()
            self._candidate = label
        if label is not None:
            self._samples.append(captured_at)
            while captured_at - self._samples[0] > self.window:
                self._samples.popleft()
            if (len(self._samples) >= self.minimum_frames
                    and captured_at - self._samples[0] >= self.minimum_span):
                self.label = label
                self._confirmed_at = captured_at
        return self.label

    def expire(self, now: float) -> bool:
        if self._confirmed_at is None or now - self._confirmed_at <= self.window:
            return False
        self.label = None
        self._confirmed_at = None
        return True
