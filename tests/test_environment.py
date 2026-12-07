import unittest
import numpy as np
from src.environment import make_env, episode_outcome


class TestEnvironment(unittest.TestCase):
    def test_reset_step_render(self):
        env = make_env()
        try:
            obs, _ = env.reset(seed=42)
            self.assertEqual(len(env.unwrapped.controlled_vehicles), 1)
            self.assertEqual(env.action_space.n, 3)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertTrue(np.all(obs == obs[0]))
            old = obs.copy()
            idle = env.unwrapped.action_type.actions_indexes["IDLE"]
            obs, reward, terminated, truncated, info = env.step(idle)
            self.assertTrue(env.observation_space.contains(obs))
            np.testing.assert_array_equal(obs[:-1], old[1:])
            rgb = env.render()
            self.assertEqual(rgb.ndim, 3)
            self.assertEqual(rgb.shape[-1], 3)
            self.assertIn(episode_outcome(env, terminated, truncated),
                          {"success", "collision", "timeout", "offroad", "other_termination", "running"})
            obs, _ = env.reset(seed=43)
            self.assertTrue(np.all(obs == obs[0]))
        finally:
            env.close()
