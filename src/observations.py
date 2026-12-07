import numpy as np


def native_to_frame(obs):
    """Highway-env grayscale observation uses (1, W, H)."""
    obs = np.asarray(obs)
    if obs.shape != (1, 84, 84) or obs.dtype != np.uint8:
        raise ValueError(f"Unexpected grayscale observation {obs.shape}, {obs.dtype}")
    return obs[0].T.copy()


def _validate_stack(stack):
    stack = np.asarray(stack)
    if stack.shape[-3:] != (4, 84, 84) or stack.dtype != np.uint8:
        raise ValueError("Expected uint8 (..., 4, 84, 84)")
    return stack


def dqn_input(stack):
    """(..., T, H, W) -> (..., H, W, T), float32 [0, 1]."""
    return np.moveaxis(_validate_stack(stack), -3, -1).astype(np.float32) / 255.0


def recurrent_input(stack):
    """(..., T, H, W) -> (..., T, H, W, 1), float32 [0, 1]."""
    return _validate_stack(stack)[..., None].astype(np.float32) / 255.0
