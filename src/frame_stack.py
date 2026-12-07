from collections import deque
import numpy as np


class FrameStack:
    """Four chronological uint8 H x W frames, oldest first."""
    def __init__(self, size=4, shape=(84, 84)):
        if size < 1:
            raise ValueError("size must be positive")
        self.size = size
        self.shape = tuple(shape)
        self.frames = deque(maxlen=size)

    def _validate(self, frame):
        frame = np.asarray(frame)
        if frame.shape != self.shape or frame.dtype != np.uint8:
            raise ValueError(f"Expected uint8 {self.shape}, got {frame.shape} {frame.dtype}")
        return frame.copy()

    def reset(self, frame):
        first = self._validate(frame)
        self.frames.clear()
        self.frames.extend(first.copy() for _ in range(self.size))
        return self.state()

    def append(self, frame):
        if len(self.frames) != self.size:
            raise RuntimeError("Call reset before append")
        self.frames.append(self._validate(frame))
        return self.state()

    def state(self):
        if len(self.frames) != self.size:
            raise RuntimeError("Incomplete frame history")
        return np.stack(self.frames, axis=0)
