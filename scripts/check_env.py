import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from src.environment import make_env, DEFAULT_CONFIG, episode_outcome
from src.observations import dqn_input, recurrent_input


def run(episodes, seed, output, config):
    if episodes < 1:
        raise ValueError("episodes must be positive")
    output.mkdir(parents=True, exist_ok=True)
    env = make_env(config)
    rows = []
    try:
        print("Observation:", env.observation_space)
        print("Action:", env.action_space, env.unwrapped.action_type.actions)
        print("DQN input:", (84, 84, 4), "Recurrent input:", (4, 84, 84, 1))
        for i in range(episodes):
            s = seed + i
            obs, _ = env.reset(seed=s)
            env.action_space.seed(s)
            assert env.observation_space.contains(obs)
            assert np.all(obs == obs[0])
            assert dqn_input(obs).shape == (84, 84, 4)
            assert recurrent_input(obs).shape == (4, 84, 84, 1)
            frames = [env.render().copy()] if i == 0 else []
            total = 0.0
            steps = 0
            while True:
                action = env.action_space.sample()
                previous = obs.copy()
                obs, reward, terminated, truncated, _ = env.step(action)
                assert env.observation_space.contains(obs)
                assert np.array_equal(obs[:-1], previous[1:])
                total += float(reward)
                steps += 1
                if i == 0:
                    frames.append(env.render().copy())
                if terminated or truncated:
                    break
                if steps > 10000:
                    raise RuntimeError("Episode failed to terminate")
            row = dict(seed=s, outcome=episode_outcome(env, terminated, truncated),
                       reward=total, steps=steps, sim_seconds=steps / env.unwrapped.config["policy_frequency"])
            rows.append(row)
            print(row)
            if i == 0:
                imageio.imwrite(output / "frame_stack.png", np.concatenate(list(obs), axis=1))
                imageio.mimsave(output / "intersection.gif", frames,
                                duration=1000 / env.unwrapped.config["policy_frequency"], loop=0)
        with (output / "episodes.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary = {"policy": "random", "episodes": episodes,
                   "outcomes": dict(Counter(r["outcome"] for r in rows))}
        (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("SMOKE PASS:", summary)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/smoke"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    run(args.episodes, args.seed, args.output, args.config)


if __name__ == "__main__":
    main()
