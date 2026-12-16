"""Train the course Double DQN baseline with four grayscale frames."""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import gymnasium as gym
import highway_env  # Registers highway-env environments.
import numpy as np
import tensorflow as tf

from submission.agent import build_q_network, prepare_observation
from scripts.metrics import evaluate, write_results, selection_key
from scripts.observations import check_frame, prepare_display


ENV_ID = "intersection-v0"
ENV_CONFIG = {
    "observation": {
        "type": "GrayscaleObservation",
        "observation_shape": (64, 64),
        "stack_size": 4,
        "weights": [0.2989, 0.5870, 0.1140],
    },
    "screen_width": 600,
    "screen_height": 600,
    "policy_frequency": 5,
    "duration": 40,
    "destination": None,  # Sample different routes during training.
}


class ReplayBuffer:
    """Fixed-size replay buffer storing uint8 images to reduce RAM use."""

    def __init__(self, capacity=5000, observation_shape=(64, 64, 4)):
        self.capacity = int(capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be positive")
        self.states = np.empty((capacity, *observation_shape), dtype=np.uint8)
        self.next_states = np.empty((capacity, *observation_shape), dtype=np.uint8)
        self.actions = np.empty((capacity,), dtype=np.int32)
        self.rewards = np.empty((capacity,), dtype=np.float32)
        self.dones = np.empty((capacity,), dtype=np.float32)
        self.position = 0
        self.size = 0

    @staticmethod
    def _to_channel_last_uint8(obs):
        x = np.asarray(obs)
        if x.shape == (4, 64, 64):
            x = np.transpose(x, (1, 2, 0))
        elif x.shape != (64, 64, 4):
            raise ValueError(f"Expected (4,64,64) or (64,64,4), got {x.shape}")
        return np.asarray(x, dtype=np.uint8)

    def add(self, state, action, reward, next_state, done):
        i = self.position
        self.states[i] = self._to_channel_last_uint8(state)
        self.next_states[i] = self._to_channel_last_uint8(next_state)
        self.actions[i] = int(action)
        self.rewards[i] = float(reward)
        self.dones[i] = float(done)
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        if not 0 < batch_size <= self.size:
            raise ValueError("batch_size must be between 1 and replay size")
        indices = np.random.choice(self.size, size=batch_size, replace=False)
        return (self.states[indices].astype(np.float32) / 255.0,
                self.actions[indices], self.rewards[indices],
                self.next_states[indices].astype(np.float32) / 255.0,
                self.dones[indices])

    def __len__(self):
        return self.size


def make_env(observation_scaling=None):
    prepare_display()
    if observation_scaling is None:
        return gym.make(ENV_ID, config=ENV_CONFIG)
    observation = dict(ENV_CONFIG["observation"], scaling=observation_scaling)
    return gym.make(ENV_ID, config=dict(ENV_CONFIG, observation=observation))


@tf.function
def train_step(online_net, target_net, optimizer, states, actions,
               rewards, next_states, dones, gamma):
    # Double DQN: online selects the next action; target evaluates it.
    next_actions = tf.argmax(online_net(next_states, training=False), axis=1,
                             output_type=tf.int32)
    next_q = tf.gather(target_net(next_states, training=False), next_actions,
                       axis=1, batch_dims=1)
    targets = tf.stop_gradient(rewards + gamma * (1.0 - dones) * next_q)
    with tf.GradientTape() as tape:
        q = tf.gather(online_net(states, training=True), actions,
                      axis=1, batch_dims=1)
        error = tf.abs(targets - q)
        loss = tf.reduce_mean(tf.where(error <= 1.0, 0.5 * tf.square(error), error - 0.5))
    grads = tape.gradient(loss, online_net.trainable_variables)
    grads, _ = tf.clip_by_global_norm(grads, 10.0)
    optimizer.apply_gradients(zip(grads, online_net.trainable_variables))
    return loss


def train(args):
    if min(args.episodes, args.val_every, args.val_episodes, args.train_every,
           args.target_update, args.save_every, args.batch_size) < 1:
        raise ValueError("Counts must be positive")
    if args.buffer_size < args.batch_size:
        raise ValueError("Replay capacity must cover batch size")
    # Reserve public, validation and independent test seed ranges.
    if not (10000 <= args.seed and args.seed + args.episodes < 20000):
        raise ValueError("Training seeds must stay in 10000–19999")
    if not (20000 <= args.val_seed and args.val_seed + args.val_episodes <= 30000):
        raise ValueError("Validation seeds must stay in 20000–29999")
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    print("TensorFlow:", tf.__version__)
    print("Visible GPUs:", tf.config.list_physical_devices("GPU"))

    env = make_env()
    env.action_space.seed(args.seed)
    val_env = None
    try:
        val_env = make_env()
        obs, info = env.reset(seed=args.seed)
        check_frame(obs)
        print("Observation shape:", np.asarray(obs).shape)
        print("Observation dtype:", np.asarray(obs).dtype)
        print("Action space:", env.action_space)

        action_dim = int(env.action_space.n)
        online_net = build_q_network(action_dim)
        target_net = build_q_network(action_dim)
        # Build both networks and synchronize initial weights.
        dummy = np.zeros((1, 64, 64, 4), dtype=np.float32)
        online_net(dummy)
        target_net(dummy)
        target_net.set_weights(online_net.get_weights())

        optimizer = tf.keras.optimizers.Adam(learning_rate=args.lr)
        replay = ReplayBuffer(capacity=args.buffer_size)

        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        log_path = Path(args.log)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        epsilon = args.epsilon_start
        global_step = 0
        best_reward = -float("inf")
        best_key = None
        validation_dir = log_path.parent / (log_path.stem + "_validation")
        optimizer.build(online_net.trainable_variables)
        @tf.function
        def greedy(x):
            return tf.argmax(online_net(x, training=False)[0], output_type=tf.int32)
        def policy(obs):
            return int(greedy(tf.convert_to_tensor(prepare_observation(obs))).numpy())

        with log_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["episode", "episode_reward", "episode_steps", "epsilon", "mean_loss"]
            )

            for episode in range(1, args.episodes + 1):
                obs, info = env.reset(seed=args.seed + episode)
                state = np.asarray(obs).copy()
                episode_reward = 0.0
                losses = []
                done = False
                steps = 0

                while not done:
                    global_step += 1

                    if global_step <= args.learning_starts or random.random() < epsilon:
                        action = int(env.action_space.sample())
                    else:
                        action = policy(state)

                    next_obs, reward, terminated, truncated, info = env.step(action)
                    done = bool(terminated or truncated)
                    next_state = np.asarray(next_obs).copy()

                    replay.add(state, action, float(reward), next_state, done)
                    state = next_state
                    episode_reward += float(reward)
                    steps += 1

                    if (len(replay) >= args.batch_size and global_step >= args.learning_starts
                            and global_step % args.train_every == 0):
                        s, a, r, ns, d = replay.sample(args.batch_size)
                        loss = train_step(
                            online_net,
                            target_net,
                            optimizer,
                            tf.convert_to_tensor(s, dtype=tf.float32),
                            tf.convert_to_tensor(a, dtype=tf.int32),
                            tf.convert_to_tensor(r, dtype=tf.float32),
                            tf.convert_to_tensor(ns, dtype=tf.float32),
                            tf.convert_to_tensor(d, dtype=tf.float32),
                            tf.constant(args.gamma, dtype=tf.float32),
                        )
                        losses.append(float(loss.numpy()))

                    if global_step % args.target_update == 0:
                        target_net.set_weights(online_net.get_weights())

                    if global_step > args.learning_starts:
                        epsilon = max(args.epsilon_end, epsilon * args.epsilon_decay)

                mean_loss = float(np.mean(losses)) if losses else 0.0
                writer.writerow([episode, episode_reward, steps, epsilon, mean_loss])
                f.flush()

                best_reward = max(best_reward, episode_reward)
                if episode % args.val_every == 0 or episode == args.episodes:
                    rows = evaluate(val_env, policy,
                                    range(args.val_seed, args.val_seed + args.val_episodes))
                    summary = write_results(rows, validation_dir / f"episode_{episode:05d}")
                    key = selection_key(summary)
                    if best_key is None or key > best_key:
                        best_key = key
                        online_net.save(output_dir / "best_model.keras")
                        (output_dir / "best_validation.json").write_text(
                            json.dumps(dict(training_episode=episode, **summary), indent=2), encoding="utf-8")
                    print(f"Validation ep={episode} success={summary['success_rate']:.1%} "
                          f"collision={summary['collision_rate']:.1%} best={best_key[0]:.1%}")

                if episode % args.save_every == 0 or episode == args.episodes:
                    online_net.save(output_dir / "last_model.keras")

                if episode == 1 or episode % 10 == 0:
                    print(
                        f"Episode {episode:4d}/{args.episodes} | "
                        f"reward={episode_reward:8.3f} | steps={steps:3d} | "
                        f"epsilon={epsilon:.3f} | loss={mean_loss:.5f} | "
                        f"best={best_reward:.3f}"
                    )

        print("Training complete.")
        print("Models:", output_dir.resolve())
        print("Training log:", log_path.resolve())
    finally:
        if val_env is not None:
            val_env.close()
        env.close()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=1500)
    p.add_argument("--seed", type=int, default=10000)
    p.add_argument("--output", default="submission/models")
    p.add_argument("--log", default="logs/training_log.csv")
    p.add_argument("--buffer-size", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-starts", type=int, default=500)
    p.add_argument("--target-update", type=int, default=500)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epsilon-start", type=float, default=1.0)
    p.add_argument("--epsilon-end", type=float, default=0.05)
    p.add_argument("--epsilon-decay", type=float, default=0.9995)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--val-every", type=int, default=50)
    p.add_argument("--val-episodes", type=int, default=30)
    p.add_argument("--val-seed", type=int, default=20000)
    p.add_argument("--train-every", type=int, default=4)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
