import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from pathlib import Path
import gymnasium as gym
import highway_env  # registers environment IDs
import numpy as np
import yaml

from src.frame_stack import FrameStack
from src.observations import native_to_frame


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "environment.yaml"


class VisualIntersection(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.history = FrameStack()
        self.observation_space = gym.spaces.Box(0, 255, (4, 84, 84), dtype=np.uint8)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if len(self.unwrapped.controlled_vehicles) != 1:
            raise RuntimeError("Single agent required")
        return self.history.reset(native_to_frame(obs)), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self.history.append(native_to_frame(obs)), reward, terminated, truncated, info


def make_env(config_path=DEFAULT_CONFIG):
    with open(config_path, encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    config = spec["config"]
    config["observation"]["observation_shape"] = tuple(config["observation"]["observation_shape"])
    env = gym.make(spec["env_id"], config=config, render_mode="rgb_array")
    if not isinstance(env.action_space, gym.spaces.Discrete):
        env.close()
        raise RuntimeError("Discrete action space required")
    return VisualIntersection(env)


def episode_outcome(env, terminated, truncated):
    """Diagnostic only: privileged simulator state is never policy input."""
    base = env.unwrapped
    ego = base.vehicle
    if ego.crashed:
        return "collision"
    if not ego.on_road:
        return "offroad"
    if base.has_arrived(ego) and ego.lane_index[1] == base.config["destination"]:
        return "success"
    if truncated:
        return "timeout"
    if terminated:
        return "other_termination"
    return "running"
