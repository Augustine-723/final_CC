"""Ensure image-based tools can render meaningful HighwayEnv observations."""
import os
import sys

import numpy as np


def prepare_display():
    if sys.platform.startswith("linux") and (
        os.environ.get("SDL_VIDEODRIVER") == "dummy"
        or not any(os.environ.get(name) for name in ("SDL_VIDEODRIVER", "DISPLAY", "WAYLAND_DISPLAY"))
    ):
        os.environ["SDL_VIDEODRIVER"] = "offscreen"
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


def check_frame(observation):
    latest = np.asarray(observation)[-1]
    if latest.min() == latest.max():
        raise RuntimeError(
            "HighwayEnv returned a uniform grayscale frame. On headless Linux, "
            "use SDL_VIDEODRIVER=offscreen; the dummy driver disables rendering."
        )
