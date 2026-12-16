"""Episode-local replay windows for recurrent Q-learning."""

from dataclasses import dataclass

import numpy as np

from submission.agent import RECURRENT_UNITS


@dataclass
class Trajectory:
    # Frames include the final observation. Actor states precede each action.
    frames: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    states: np.ndarray
    expert: np.ndarray | None = None


class SequenceReplay:
    def __init__(self, capacity, burn_in, unroll, n_step, gamma, rng, prioritized):
        self.slots = [None] * capacity
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = self.size = 0
        self.burn_in, self.unroll, self.n_step = burn_in, unroll, n_step
        self.gamma, self.rng, self.prioritized = gamma, rng, prioritized

    def __len__(self):
        return self.size

    def add(self, trajectory, *, expert_only=False):
        # Keep one copy of each episode. Each window refers back to that copy.
        stride = max(1, self.unroll // 2)
        initial_priority = max(1.0, float(self.priorities.max()))
        for start in range(0, len(trajectory.actions), stride):
            if expert_only and not trajectory.expert[start:start + self.unroll].any():
                continue
            self.slots[self.position] = (trajectory, start)
            self.priorities[self.position] = initial_priority
            self.position = (self.position + 1) % len(self.slots)
            self.size = min(self.size + 1, len(self.slots))

    def sample(self, batch_size, beta, *, one_step=False, include_expert=False):
        probabilities = None
        weights = np.ones(batch_size, dtype=np.float32)
        if self.prioritized:
            probabilities = self.priorities[:self.size].astype(np.float64) ** 0.6
            probabilities /= probabilities.sum()
        indices = self.rng.choice(
            self.size, batch_size, replace=self.prioritized, p=probabilities
        )
        if self.prioritized:
            weights = (probabilities.min() / probabilities[indices]) ** beta
            weights = weights.astype(np.float32)

        frame_shape = (64, 64, 4)
        prefix = np.zeros((batch_size, self.burn_in, *frame_shape), dtype=np.uint8)
        prefix_lengths = np.zeros(batch_size, dtype=np.int32)
        frames = np.zeros((batch_size, self.unroll + self.n_step, *frame_shape), dtype=np.uint8)
        initial = np.zeros((batch_size, 2, RECURRENT_UNITS), dtype=np.float32)
        actions = np.zeros((batch_size, self.unroll), dtype=np.int32)
        returns = np.zeros((batch_size, self.unroll), dtype=np.float32)
        discounts = np.zeros_like(returns)
        mask = np.zeros_like(returns)
        if one_step:
            one_step_rewards = np.zeros_like(returns)
            one_step_discounts = np.zeros_like(returns)
        if include_expert:
            expert = np.zeros_like(returns)
        discount_powers = self.gamma ** np.arange(self.n_step)

        for row, index in enumerate(indices):
            episode, start = self.slots[index]
            prefix_start = max(0, start - self.burn_in)
            prefix_lengths[row] = start - prefix_start
            prefix[row, :prefix_lengths[row]] = episode.frames[prefix_start:start]
            if self.prioritized:
                initial[row] = episode.states[prefix_start]

            length = len(episode.actions)
            window = episode.frames[start:start + self.unroll + self.n_step]
            frames[row, :len(window)] = window
            count = min(self.unroll, length - start)
            actions[row, :count] = episode.actions[start:start + count]
            mask[row, :count] = 1.0
            if include_expert and episode.expert is not None:
                expert[row, :count] = episode.expert[start:start + count]
            if one_step:
                one_step_rewards[row, :count] = episode.rewards[start:start + count]
                one_step_discounts[row, :min(count, length - start - 1)] = self.gamma
            for offset in range(count):
                position = start + offset
                rewards = episode.rewards[position:position + self.n_step]
                returns[row, offset] = np.dot(rewards, discount_powers[:len(rewards)])
                # The fixed-horizon course timeout is treated as the episode end.
                if position + self.n_step < length:
                    discounts[row, offset] = self.gamma ** self.n_step

        batch = (prefix, prefix_lengths, initial, frames,
                 actions, returns, discounts, mask, weights)
        if one_step:
            batch += (one_step_rewards, one_step_discounts)
        if include_expert:
            batch += (expert,)
        return indices, batch

    def update_priorities(self, indices, priorities):
        unique, inverse = np.unique(indices, return_inverse=True)
        combined = np.zeros(len(unique), dtype=np.float32)
        np.maximum.at(combined, inverse, priorities)
        self.priorities[unique] = combined
