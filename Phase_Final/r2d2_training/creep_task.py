"""Training-only approach geometry and rewards for the original Intersection task."""

import numpy as np


def approach_distance(base):
    incoming = base.road.network.get_lane(("o0", "ir0", 0))
    longitudinal, _ = incoming.local_coordinates(base.vehicle.position)
    return incoming.length - longitudinal


def probe_reward(base, finished, crashed):
    """Reward progress, with a slower approach before entering the junction."""
    ego = base.vehicle
    if finished:
        if crashed or ego.crashed or not ego.on_road:
            return -9.0
        return 10.0 if base.has_arrived(ego) else -12.0
    speed = max(0.0, ego.speed)
    reward = 0.028 * speed - 0.12
    if ego.lane_index[:2] == ("o0", "ir0") and 4.0 < approach_distance(base) < 19.0:
        reward -= 0.09 * max(0.0, speed - 5.0)
    return reward


def pace_action(base):
    """Select the existing discrete action that targets 4.5 m/s."""
    current = base.vehicle.speed_index
    return int(np.sign(1 - current)) + 1
