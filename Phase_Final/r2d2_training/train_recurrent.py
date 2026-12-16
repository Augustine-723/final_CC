"""Train a single image policy with DRQN or a four-actor R2D2 implementation."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from creep_task import probe_reward
from scripts.metrics import evaluate, selection_key, write_results
from scripts.observations import check_frame
from sequence_replay import SequenceReplay, Trajectory
from submission.agent import RECURRENT_UNITS, build_recurrent_network
from train import ReplayBuffer, make_env


def squash(value):
    return tf.sign(value) * (tf.sqrt(tf.abs(value) + 1.0) - 1.0) + 0.001 * value


def unsquash(value):
    absolute = tf.abs(value)
    root = tf.sqrt(1.0 + 0.004 * (absolute + 1.001))
    return tf.sign(value) * (tf.square(2.0 * (absolute + 1.001) / (root + 1.0)) - 1.0)


def make_update(online, target, optimizer, n_step, burn_in, rescale, auxiliary=False,
                demo_weight=0.0):
    """Reconstruct model-specific recurrent state, then update only the unroll."""
    optimizer.build(online.trainable_variables)

    def burn(model, frames, lengths, state):
        if not burn_in:
            return state
        mask = tf.sequence_mask(tf.maximum(lengths, 1), maxlen=burn_in)
        encoded = model.get_layer("encode_frames")(frames)
        _, hidden, cell = model.get_layer("memory")(
            encoded, initial_state=state, mask=mask, training=False
        )
        has_prefix = lengths[:, None] > 0
        return [
            tf.stop_gradient(tf.where(has_prefix, hidden, state[0])),
            tf.stop_gradient(tf.where(has_prefix, cell, state[1])),
        ]

    def td_errors(online_q, target_q, lookahead, actions, rewards, discounts, transformed):
        future_actions = tf.argmax(online_q[:, lookahead:], axis=-1)
        future = tf.gather(target_q[:, lookahead:], future_actions, axis=2, batch_dims=2)
        targets = rewards + discounts * (unsquash(future) if transformed else future)
        targets = tf.stop_gradient(squash(targets) if transformed else targets)
        chosen = tf.gather(online_q[:, :-lookahead], actions, axis=2, batch_dims=2)
        return tf.abs(targets - chosen)

    def sequence_loss(errors, mask, weights, counts):
        huber = tf.where(errors <= 1.0, 0.5 * tf.square(errors), errors - 0.5)
        return tf.reduce_mean(weights * tf.reduce_sum(huber * mask, axis=1) / counts)

    @tf.function
    def update(prefix, lengths, initial, frames, actions, returns, discounts, mask, weights,
               one_step_rewards=None, one_step_discounts=None, expert=None):
        prefix = tf.cast(prefix, tf.float32) / 255.0
        frames = tf.cast(frames, tf.float32) / 255.0
        initial_state = [initial[:, 0], initial[:, 1]]
        online_state = burn(online, prefix, lengths, initial_state)
        target_state = burn(target, prefix, lengths, initial_state)
        target_outputs = target([frames, *target_state], training=False)
        counts = tf.reduce_sum(mask, axis=1)
        with tf.GradientTape() as tape:
            online_outputs = online([frames, *online_state], training=True)
            errors = td_errors(
                online_outputs[0], target_outputs[0], n_step, actions, returns, discounts, rescale
            )
            loss = sequence_loss(errors, mask, weights, counts)
            if auxiliary:
                single_step_length = tf.shape(actions)[1] + 1
                auxiliary_errors = td_errors(
                    online_outputs[3][:, :single_step_length],
                    target_outputs[3][:, :single_step_length],
                    1, actions, one_step_rewards, one_step_discounts, False,
                )
                loss += 0.25 * sequence_loss(auxiliary_errors, mask, weights, counts)
            if expert is not None:
                values = online_outputs[0][:, :-n_step]
                chosen = tf.gather(values, actions, axis=2, batch_dims=2)
                labels = tf.one_hot(actions, tf.shape(values)[-1], dtype=values.dtype)
                margin = tf.reduce_max(values + 0.12 * (1.0 - labels), axis=-1) - chosen
                # The change to the lower target speed is a short event in a long rollout.
                label_weight = expert * tf.where(actions == 0, 3.0, 1.0)
                imitation = tf.math.divide_no_nan(
                    tf.reduce_sum(label_weight * margin), tf.reduce_sum(label_weight)
                )
                loss += demo_weight * imitation
        gradients = tape.gradient(loss, online.trainable_variables)
        gradients, _ = tf.clip_by_global_norm(gradients, 10.0)
        optimizer.apply_gradients(zip(gradients, online.trainable_variables))
        errors *= mask
        priorities = 1e-4 + 0.9 * tf.reduce_max(errors, axis=1) + 0.1 * tf.reduce_sum(errors, axis=1) / counts
        return loss, priorities

    return update


class Actor:
    def __init__(self, env):
        self.env = env
        self.active = False

    def reset(self, seed):
        observation, _ = self.env.reset(seed=seed)
        check_frame(observation)
        self.frames = [ReplayBuffer._to_channel_last_uint8(observation).copy()]
        self.actions, self.rewards, self.states = [], [], []
        self.state = np.zeros((2, RECURRENT_UNITS), dtype=np.float32)
        self.total = 0.0
        self.active = True
        self.explore_remaining = 0

    def choose_action(self, greedy, rng, action_dim, epsilon, explore_hold):
        if self.explore_remaining == 0:
            if rng.random() >= epsilon:
                return int(greedy)
            self.explore_action = int(rng.integers(action_dim))
            self.explore_remaining = explore_hold
        self.explore_remaining -= 1
        return self.explore_action

    def step(self, action, next_state, reward_mode, speed_reward_scale):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(ReplayBuffer._to_channel_last_uint8(obs).copy())
        self.states.append(self.state)
        self.state = next_state
        self.actions.append(action)
        self.total += float(reward)
        finished = terminated or truncated
        if reward_mode == "arrival":
            # Keep the task and observations fixed while prioritizing collision-free arrival.
            reward = speed_reward_scale * float(reward) - 0.015
            if finished:
                ego = self.env.unwrapped.vehicle
                if ego.crashed or info.get("crashed", False) or not ego.on_road:
                    reward = -5.0
                elif self.env.unwrapped.has_arrived(ego):
                    reward = 4.0
                else:
                    reward = -2.0
        if reward_mode == "safety":
            ego = self.env.unwrapped.vehicle
            # A small progress reward makes waiting costly without rewarding speed over arrival.
            reward = 0.025 * max(0.0, ego.speed) - 0.09
            if finished:
                if ego.crashed or info.get("crashed", False) or not ego.on_road:
                    reward = -12.0
                elif self.env.unwrapped.has_arrived(ego):
                    reward = 8.0
                else:
                    reward = -8.0
        if reward_mode == "clearance":
            base = self.env.unwrapped
            ego = base.vehicle
            heading = np.array([np.cos(ego.heading), np.sin(ego.heading)])
            nearest = 8.0
            for vehicle in base.road.vehicles:
                if vehicle is not ego:
                    displacement = vehicle.position - ego.position
                    if np.dot(displacement, heading) > 0:
                        nearest = min(nearest, np.linalg.norm(displacement))
            reward = 0.03 * max(0.0, ego.speed) - 0.14 - 0.08 * (8.0 - nearest)
            if finished:
                if ego.crashed or info.get("crashed", False) or not ego.on_road:
                    reward = -10.0
                elif base.has_arrived(ego):
                    reward = 8.0
                else:
                    reward = -14.0
        if reward_mode == "probe":
            reward = probe_reward(self.env.unwrapped, finished, info.get("crashed", False))
        self.rewards.append(reward)
        return finished

    def trajectory(self):
        return Trajectory(
            np.asarray(self.frames), np.asarray(self.actions, dtype=np.int32),
            np.asarray(self.rewards, dtype=np.float32), np.asarray(self.states),
        )


def make_step(model):
    @tf.function(reduce_retracing=True)
    def step(frames, states):
        q, hidden, cell, *_ = model(
            [tf.cast(frames[:, None], tf.float32) / 255.0, states[:, 0], states[:, 1]],
            training=False,
        )
        return tf.argmax(q[:, 0], axis=-1), tf.stack([hidden, cell], axis=1)

    return step


def load_demonstrations(path, scaling, replay, demos):
    with np.load(path, allow_pickle=False) as data:
        data_scaling = float(data["scaling"])
        if not (np.isnan(data_scaling) if scaling is None else np.isclose(data_scaling, scaling)):
            raise ValueError("Demonstration scaling must match the actor environment")
        if not np.all((10000 <= data["seeds"]) & (data["seeds"] < 20000)):
            raise ValueError("Demonstrations must come exclusively from training seeds")
        frames, actions, rewards, states, expert = (
            data[name] for name in ("frames", "actions", "rewards", "states", "expert")
        )
        starts, stops = data["offsets"][:-1], data["offsets"][1:]
        for index, (start, stop) in enumerate(zip(starts, stops, strict=True)):
            trajectory = Trajectory(
                frames[start + index:stop + index + 1],
                actions[start:stop], rewards[start:stop], states[start:stop], expert[start:stop],
            )
            if trajectory.expert.any():
                demos.add(trajectory, expert_only=True)
            else:
                replay.add(trajectory)


def train(args):
    auxiliary = args.method == "hybrid"
    is_r2d2 = args.method != "drqn"
    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    n_step = 5 if is_r2d2 else 1
    actor_count = min(args.actors, args.episodes)
    actors = [Actor(make_env(args.scaling)) for _ in range(actor_count)]
    validation = make_env(args.scaling)
    try:
        action_dim = validation.action_space.n
        online = build_recurrent_network(action_dim, dueling=is_r2d2, auxiliary=auxiliary)
        target = build_recurrent_network(action_dim, dueling=is_r2d2, auxiliary=auxiliary)
        behavior = (
            build_recurrent_network(action_dim, dueling=True, auxiliary=auxiliary)
            if is_r2d2 else online
        )
        if args.initial_model:
            initial_model = tf.keras.models.load_model(args.initial_model, compile=False)
            if auxiliary and initial_model.name == "intersection_r2d2":
                source_layers = [layer for layer in initial_model.layers if layer.weights]
                destination_layers = [
                    layer for layer in online.layers
                    if layer.weights and layer.name != "drqn_q_values"
                ]
                for source, destination in zip(source_layers, destination_layers, strict=True):
                    destination.set_weights(source.get_weights())
            else:
                online.set_weights(initial_model.get_weights())
        target.set_weights(online.get_weights())
        if is_r2d2:
            behavior.set_weights(online.get_weights())
        actor_step = make_step(behavior)
        learner_step = make_step(online)
        update = make_update(
            online, target, tf.keras.optimizers.Adam(args.lr), n_step, args.burn_in,
            is_r2d2, auxiliary, args.demo_weight,
        )
        replay = SequenceReplay(
            args.replay_size, args.burn_in, args.unroll, n_step, args.gamma, rng, is_r2d2
        )
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        (output / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

        demos = None
        demo_updates = 0
        if args.demonstrations:
            demos = SequenceReplay(
                args.replay_size, args.burn_in, args.unroll, n_step, args.gamma, rng, True
            )
            load_demonstrations(args.demonstrations, args.scaling, replay, demos)
            if not len(demos):
                raise ValueError("Demonstration data contains no expert sequence")
            print(f"Replay prefill: online={len(replay)} windows, demonstrations={len(demos)} windows")
            for _ in range(args.demo_pretrain):
                ids, batch = demos.sample(args.batch_size, 0.4, one_step=True, include_expert=True)
                _, priorities = update(*batch)
                demos.update_priorities(ids, priorities.numpy())
                demo_updates += 1
                if demo_updates % args.target_update == 0:
                    target.set_weights(online.get_weights())
            target.set_weights(online.get_weights())
            behavior.set_weights(online.get_weights())
            online.save(output / "after_demo_pretrain.keras")

        state = np.zeros((1, 2, RECURRENT_UNITS), dtype=np.float32)
        policy_step = 0

        def reset_policy():
            nonlocal state, policy_step
            state = np.zeros_like(state)
            policy_step = 0

        def policy(observation):
            nonlocal state, policy_step
            frame = ReplayBuffer._to_channel_last_uint8(observation)
            action, states = learner_step(frame[None], state)
            state = states.numpy()
            policy_step += 1
            return 0 if policy_step <= args.launch_pause else int(action.numpy()[0])

        for index, actor in enumerate(actors, start=1):
            actor.reset(args.seed + index)
        launched, completed, steps, updates = actor_count, 0, 0, 0
        next_update = args.learning_starts
        best = None
        losses = []
        print(f"{args.method}: {actor_count} actor(s), seed={args.seed}, reward={args.reward}")
        with (output / "training.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["episode", "environment_steps", "episode_steps", "reward", "updates",
                             "mean_loss", "demo_updates"])
            while completed < args.episodes:
                active = [actor for actor in actors if actor.active]
                actions, states = actor_step(
                    np.stack([a.frames[-1] for a in active]),
                    np.stack([a.state for a in active]),
                )
                for actor, action, next_state in zip(active, actions.numpy(), states.numpy()):
                    steps += 1
                    fraction = min(1.0, max(0, steps - args.learning_starts) / args.epsilon_steps)
                    epsilon = args.epsilon_start + fraction * (args.epsilon_end - args.epsilon_start)
                    action = (
                        0 if len(actor.actions) < args.launch_pause else
                        actor.choose_action(action, rng, action_dim, epsilon, args.explore_hold)
                    )
                    if actor.step(action, next_state, args.reward, args.speed_reward_scale):
                        replay.add(actor.trajectory())
                        completed += 1
                        mean = float(np.mean(losses)) if losses else ""
                        writer.writerow([completed, steps, len(actor.actions), actor.total, updates,
                                         mean, demo_updates])
                        losses.clear()
                        file.flush()
                        if completed == 1 or completed % 10 == 0:
                            print(f"episode={completed} steps={steps} updates={updates} loss={mean}")
                        if completed % args.val_every == 0 or completed == args.episodes:
                            if args.keep_checkpoints:
                                checkpoints = output / "checkpoints"
                                checkpoints.mkdir(exist_ok=True)
                                online.save(checkpoints / f"episode_{completed:05d}.keras")
                            rows = evaluate(
                                validation, policy, range(args.val_seed, args.val_seed + args.val_episodes),
                                reset_policy,
                            )
                            summary = write_results(rows, output / "validation" / f"episode_{completed:05d}")
                            key = selection_key(summary)
                            if args.reward in ("safety", "clearance", "probe"):
                                key = (key[0], summary["turn_success_rate"] or 0.0, *key[1:])
                            if best is None or key > best:
                                best = key
                                online.save(output / "best_model.keras")
                                (output / "best_validation.json").write_text(
                                    json.dumps(dict(training_episode=completed, **summary), indent=2),
                                    encoding="utf-8",
                                )
                            online.save(output / "last_model.keras")
                            print(
                                f"validation episode={completed} "
                                f"success={summary['success_rate']:.1%} "
                                f"collision={summary['collision_rate']:.1%} "
                                f"turn={summary['turn_success_rate'] or 0.0:.1%}"
                            )
                        if launched < args.episodes:
                            launched += 1
                            actor.reset(args.seed + launched)
                        else:
                            actor.active = False

                if steps >= next_update and len(replay) >= args.batch_size:
                    next_update = steps + args.train_every
                    beta = min(1.0, 0.4 + 0.6 * steps / args.epsilon_steps)
                    source = demos if demos is not None and rng.random() < args.demo_ratio else replay
                    if source is demos:
                        demo_updates += 1
                    indices, batch = source.sample(
                        args.batch_size, beta, one_step=auxiliary, include_expert=demos is not None
                    )
                    loss, priorities = update(*batch)
                    losses.append(float(loss.numpy()))
                    if is_r2d2:
                        source.update_priorities(indices, priorities.numpy())
                    updates += 1
                    if updates % args.target_update == 0:
                        target.set_weights(online.get_weights())
                    if is_r2d2 and updates % args.actor_sync == 0:
                        behavior.set_weights(online.get_weights())
        (output / "update_counts.json").write_text(json.dumps({
            "environment_steps": steps, "online_training_updates": updates,
            "demo_pretraining_updates": args.demo_pretrain if demos is not None else 0,
            "demo_updates_total": demo_updates,
        }, indent=2), encoding="utf-8")
    finally:
        validation.close()
        for actor in actors:
            actor.env.close()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("drqn", "r2d2", "hybrid"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--episodes", type=int, default=1500)
    parser.add_argument("--actors", type=int)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--val-seed", type=int, default=20000)
    parser.add_argument("--val-every", type=int, default=50)
    parser.add_argument("--val-episodes", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--replay-size", type=int, default=1500)
    parser.add_argument("--burn-in", type=int)
    parser.add_argument("--unroll", type=int, default=12)
    parser.add_argument("--learning-starts", type=int, default=500)
    parser.add_argument("--train-every", type=int, default=12)
    parser.add_argument("--target-update", type=int, default=100, help="learner updates per target sync")
    parser.add_argument("--actor-sync", type=int, default=25, help="learner updates per actor sync")
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.08)
    parser.add_argument("--epsilon-steps", type=int, default=10000)
    parser.add_argument("--explore-hold", type=int, default=1,
                        help="consecutive steps for each sampled exploratory action")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--reward", choices=("course", "arrival", "safety", "clearance", "probe"), default="course")
    parser.add_argument("--scaling", type=float)
    parser.add_argument("--demonstrations")
    parser.add_argument("--demo-pretrain", type=int, default=100)
    parser.add_argument("--demo-ratio", type=float, default=0.35)
    parser.add_argument("--demo-weight", type=float, default=0.9)
    parser.add_argument("--speed-reward-scale", type=float, default=0.05,
                        help="weight on the course reward during nonterminal arrival training")
    parser.add_argument("--initial-model", help="initialize from a compatible Keras checkpoint")
    parser.add_argument("--keep-checkpoints", action="store_true")
    parser.add_argument("--launch-pause", type=int, default=0,
                        help="fixed braking decisions at episode start in the launch curriculum")
    args = parser.parse_args()
    if args.actors is None:
        args.actors = 1 if args.method == "drqn" else 4
    if args.burn_in is None:
        args.burn_in = 4 if args.method == "drqn" else 10
    if args.demonstrations and args.method != "hybrid":
        parser.error("Demonstration replay uses the hybrid DRQN–R2D2 model")
    if (args.demo_pretrain < 0 or not 0 <= args.demo_ratio <= 1 or args.demo_weight < 0
            or (args.scaling is not None and (not np.isfinite(args.scaling) or args.scaling <= 0))):
        parser.error("Invalid demonstration replay or observation scale")
    if min(args.episodes, args.val_every, args.val_episodes, args.batch_size, args.unroll,
           args.train_every, args.target_update, args.actor_sync, args.actors, args.epsilon_steps,
           args.explore_hold) < 1:
        parser.error("counts must be positive")
    if (args.replay_size < args.batch_size or args.burn_in < 0 or args.learning_starts < 0
            or not 0 <= args.epsilon_end <= args.epsilon_start <= 1 or not 0 < args.gamma <= 1 or args.lr <= 0
            or args.speed_reward_scale < 0 or not 0 <= args.launch_pause <= 25):
        parser.error("invalid replay, exploration, or learning parameter")
    if not (10000 <= args.seed and args.seed + args.episodes < 20000
            and 20000 <= args.val_seed and args.val_seed + args.val_episodes <= 30000):
        parser.error("use training seeds 10000–19999 and validation seeds 20000–29999")
    return args


if __name__ == "__main__":
    train(parse_args())
