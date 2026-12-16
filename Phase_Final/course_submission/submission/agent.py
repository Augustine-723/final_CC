"""TensorFlow/Keras inference interface for the Intersection DQN assignment."""
from pathlib import Path
import numpy as np
import tensorflow as tf

BRAKE_PLANS = ((0, 1, 1, 1, 1, 1), (0, 0, 1, 1, 1, 1, 1, 1, 1, 1))


def prepare_observation(observation):
    """Convert highway-env (4, 64, 64) uint8 to (1, 64, 64, 4) float32."""
    x = np.asarray(observation)
    is_integer = np.issubdtype(x.dtype, np.integer)

    if x.ndim != 3:
        raise ValueError(f"Expected 3-D observation, got shape {x.shape}")

    if x.shape[0] == 4:
        # highway-env GrayscaleObservation stack: (4, H, W)
        x = np.transpose(x, (1, 2, 0))
    elif x.shape[-1] == 4:
        # Also accept channel-last input.
        pass
    else:
        raise ValueError(f"Expected four stacked frames, got shape {x.shape}")

    x = x.astype(np.float32)
    if is_integer or x.max(initial=0) > 1.0:
        x /= 255.0

    return np.expand_dims(x, axis=0)


def build_q_network(action_dim: int) -> tf.keras.Model:
    """CNN that maps four stacked grayscale frames to one Q-value per action."""
    inputs = tf.keras.Input(shape=(64, 64, 4), name="image")
    x = tf.keras.layers.Conv2D(32, 8, strides=4, activation="relu")(inputs)
    x = tf.keras.layers.Conv2D(64, 4, strides=2, activation="relu")(x)
    x = tf.keras.layers.Conv2D(64, 3, strides=1, activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    outputs = tf.keras.layers.Dense(action_dim, name="q_values")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="intersection_dqn")


class Agent:
    """Common interface expected by the TA evaluation program."""

    def __init__(self, action_space, observation_space, device=None):
        del observation_space, device
        self.action_dim = int(action_space.n)
        self.model = None
        self._predict = None
        self._state = None

    def load(self, model_path):
        path = Path(model_path)
        if path.is_dir():
            candidates = [path / "best_model.keras", path / "last_model.keras"]
            model_file = next((p for p in candidates if p.is_file()), None)
            if model_file is None:
                raise FileNotFoundError(
                    f"No best_model.keras or last_model.keras found in {path}"
                )
        else:
            model_file = path
            if not model_file.is_file():
                raise FileNotFoundError(f"Model file not found: {model_file}")

        model = tf.keras.models.load_model(model_file, compile=False)
        recurrent = len(model.inputs) == 3
        q_shape = model.output_shape[0] if recurrent else model.output_shape
        if int(q_shape[-1]) != self.action_dim:
            raise ValueError(
                f"Model outputs {q_shape[-1]} actions, "
                f"but environment has {self.action_dim}"
            )
        self.model = model
        self._launch_actions = next(
            (layer.actions for layer in model.layers if isinstance(layer, LaunchTiming)), ()
        )
        self._uses_probe_head = any(isinstance(layer, ProbeDecision) for layer in model.layers)
        self._visual_control = next(
            (layer for layer in model.layers if isinstance(layer, VisualControlSettings)), None
        )
        self._predict = tf.function(
            lambda inputs: model(inputs, training=False), reduce_retracing=True
        )
        self.reset()
        return True

    def reset(self):
        self._state = (
            [tf.zeros((1, int(tensor.shape[-1]))) for tensor in self.model.inputs[1:]]
            if self.model is not None and len(self.model.inputs) == 3 else None
        )
        self._plan = ()
        self._plan_step = 0
        self._brake_cooldown = 0
        self._launch_step = 0
        self._probe_speed_index = self.action_dim - 1
        self._slow_steps = 0
        self._slow_cooldown = 0
        self._slow_budget = 18
        self.control_stats = {"risk_changes": 0, "pace_changes": 0}

    def act(self, observation):
        if self.model is None:
            raise RuntimeError("Call Agent.load(model_path) before act().")
        x = tf.convert_to_tensor(prepare_observation(observation))
        if self._state is None:
            q_values = self._predict(x)[0]
        else:
            values, hidden, cell, *heads = self._predict([x[:, None], *self._state])
            self._state = [hidden, cell]
            q_values = values[0, 0]
            if self._launch_step < len(self._launch_actions):
                action = self._launch_actions[self._launch_step]
                self._launch_step += 1
                if self._uses_probe_head:
                    self._update_probe_speed(action)
                return action
            if self._visual_control is not None:
                action = self._controlled_action(q_values.numpy(), heads[-1][0, 0].numpy())
                self._update_probe_speed(action)
                return action
            if self._uses_probe_head:
                action = int(tf.argmax(q_values).numpy())
                decision = int(heads[-1][0, 0])
                if decision:
                    target = 1 if decision == 1 else 0
                    action = int(np.sign(target - self._probe_speed_index)) + 1
                self._update_probe_speed(action)
                return action
            if len(heads) == 2:
                if self._plan_step < len(self._plan):
                    action = self._plan[self._plan_step]
                    self._plan_step += 1
                    return action
                if self._brake_cooldown:
                    self._brake_cooldown -= 1
                else:
                    decision = int(heads[1][0, 0])
                    if decision:
                        self._plan = BRAKE_PLANS[decision - 1]
                        self._plan_step = 1
                        self._brake_cooldown = 5
                        return self._plan[0]
        return int(tf.argmax(q_values).numpy())

    def _controlled_action(self, values, prediction):
        settings = self._visual_control
        action = int(np.argmax(values))
        risks, pace = prediction[:3], prediction[3]
        if settings.risk_threshold < 1 and risks[action] >= settings.risk_threshold:
            safest = int(np.argmin(risks))
            if risks[action] - risks[safest] >= settings.risk_margin:
                safe = risks <= risks[safest] + 0.035
                corrected = int(np.argmax(np.where(safe, values, -np.inf)))
                self.control_stats["risk_changes"] += int(corrected != action)
                action = corrected

        if self._slow_cooldown:
            self._slow_cooldown -= 1
            return action
        if settings.pace_threshold >= 1 or pace < settings.pace_threshold or not self._slow_budget:
            self._slow_steps = 0
            return action

        # Hold a moving speed for a bounded burst and decide again from new frames.
        slow_action = int(np.sign(1 - self._probe_speed_index)) + 1
        if action >= slow_action and (settings.risk_threshold >= 1
                                     or risks[slow_action] <= risks[action] + 0.05):
            self.control_stats["pace_changes"] += int(slow_action != action)
            action = slow_action
            self._slow_budget -= 1
            self._slow_steps += 1
            if self._slow_steps >= 6:
                self._slow_steps = 0
                self._slow_cooldown = 2
        return action

    def _update_probe_speed(self, action):
        new_index = self._probe_speed_index + action - 1
        self._probe_speed_index = min(self.action_dim - 1, max(0, new_index))


@tf.keras.utils.register_keras_serializable(package="Intersection")
class VisualControlSettings(tf.keras.layers.Layer):
    """Persist the entry thresholds with the auxiliary output."""

    def __init__(self, risk_threshold, pace_threshold, risk_margin, **kwargs):
        super().__init__(**kwargs)
        self.risk_threshold = risk_threshold
        self.pace_threshold = pace_threshold
        self.risk_margin = risk_margin

    def call(self, inputs):
        return tf.identity(inputs)

    def get_config(self):
        return {**super().get_config(), "risk_threshold": self.risk_threshold,
                "pace_threshold": self.pace_threshold, "risk_margin": self.risk_margin}


@tf.keras.utils.register_keras_serializable(package="Intersection")
class DuelingValues(tf.keras.layers.Layer):
    def call(self, inputs):
        value, advantages = inputs
        return value + advantages - tf.reduce_mean(advantages, axis=-1, keepdims=True)


@tf.keras.utils.register_keras_serializable(package="Intersection")
class LaunchTiming(tf.keras.layers.Layer):
    """Serialize the rollout-selected launch option alongside the recurrent model."""

    def __init__(self, actions, **kwargs):
        super().__init__(**kwargs)
        self.actions = tuple(actions)

    def call(self, values):
        return tf.identity(values)

    def get_config(self):
        return {**super().get_config(), "actions": list(self.actions)}


@tf.keras.utils.register_keras_serializable(package="Intersection")
class ProbeFeatures(tf.keras.layers.Layer):
    """Summarize lane markings and visible traffic without simulator state."""

    def call(self, stacks):
        shape = tf.shape(stacks)
        frames = tf.reshape(tf.round(stacks * 255.0), (-1, 64, 64, 4))
        lanes = tf.cast(frames[..., -1:] >= 240, stacks.dtype)
        traffic = tf.cast(frames[..., -2:] == 176, stacks.dtype)
        pools = tf.nn.avg_pool2d(tf.concat((lanes, traffic), axis=-1), 8, 8, "VALID")
        return tf.reshape(pools, (shape[0], shape[1], 192))


@tf.keras.utils.register_keras_serializable(package="Intersection")
class ProbeDecision(tf.keras.layers.Layer):
    def __init__(self, threshold=0.55, **kwargs):
        super().__init__(**kwargs)
        self.threshold = threshold

    def call(self, probabilities):
        pace_mode = tf.argmax(probabilities[..., 1:], axis=-1, output_type=tf.int32) + 1
        return tf.where(1 - probabilities[..., 0] >= self.threshold, pace_mode, 0)

    def get_config(self):
        return {**super().get_config(), "threshold": self.threshold}


@tf.keras.utils.register_keras_serializable(package="Intersection")
class TrafficFeatures(tf.keras.layers.Layer):
    """Spatially pool neighboring vehicle pixels and the ego's heading."""

    def call(self, stacks):
        shape = tf.shape(stacks)
        frames = tf.reshape(tf.round(stacks * 255.0), (-1, 64, 64, 4))
        traffic = tf.cast(frames == 176, stacks.dtype)
        pooled = tf.nn.avg_pool2d(traffic, ksize=8, strides=8, padding="VALID")
        headlights = tf.cast(frames == 171, stacks.dtype)
        x = (tf.range(64, dtype=stacks.dtype) - 32) / 32
        y = (tf.range(64, dtype=stacks.dtype) - 38) / 32
        count = tf.reduce_sum(headlights, axis=(1, 2))
        heading_x = tf.math.divide_no_nan(
            tf.einsum("bxyf,x->bf", headlights, x), count
        )
        heading_y = tf.math.divide_no_nan(
            tf.einsum("bxyf,y->bf", headlights, y), count
        )
        features = tf.concat([tf.reshape(pooled, (-1, 256)), heading_x, heading_y], axis=-1)
        return tf.reshape(features, (shape[0], shape[1], 264))


@tf.keras.utils.register_keras_serializable(package="Intersection")
class BrakeDecision(tf.keras.layers.Layer):
    def __init__(self, threshold=0.55, **kwargs):
        super().__init__(**kwargs)
        self.threshold = threshold

    def call(self, inputs):
        stacks, probabilities = inputs
        nearby = tf.math.count_nonzero(tf.round(stacks[..., -1] * 255.0) == 176, axis=(2, 3)) >= 8
        best_brake = tf.argmax(probabilities[..., 1:], axis=-1, output_type=tf.int32) + 1
        worth_braking = 1 - probabilities[..., 0] >= self.threshold
        return tf.where(nearby & worth_braking, best_brake, 0)

    def get_config(self):
        return {**super().get_config(), "threshold": self.threshold}


@tf.keras.utils.register_keras_serializable(package="Intersection")
class VisualBrake(tf.keras.layers.Layer):
    """Use visible forward traffic to reduce speed in the course renderer."""

    def __init__(self, corridor_width=17, forward_gap=36, **kwargs):
        super().__init__(**kwargs)
        self.corridor_width = corridor_width
        self.forward_gap = forward_gap

    def call(self, inputs):
        frames, values = inputs
        # HighwayEnv uses (x, y) image axes and a fixed camera centered on the ego.
        pixels = tf.round(frames[..., -2:] * 255.0)
        x = tf.reshape(tf.range(64, dtype=pixels.dtype) - 32, (1, 1, 64, 1, 1))
        y = tf.reshape(tf.range(64, dtype=pixels.dtype) - 38, (1, 1, 1, 64, 1))
        headlights = tf.cast(pixels == 171, pixels.dtype)
        center_x = tf.reduce_sum(x * headlights, axis=(2, 3), keepdims=True)
        center_y = tf.reduce_sum(y * headlights, axis=(2, 3), keepdims=True)
        count = tf.reduce_sum(headlights, axis=(2, 3), keepdims=True)
        norm = tf.sqrt(tf.square(center_x) + tf.square(center_y))
        valid_heading = norm >= 6 * tf.maximum(count, 1)
        nx = tf.math.divide_no_nan(center_x, norm)
        ny = tf.math.divide_no_nan(center_y, norm)
        ahead = x * nx + y * ny
        across = x * ny - y * nx
        traffic = (pixels == 176) & (ahead > 8) & (ahead < self.forward_gap)
        traffic &= (tf.abs(across) < self.corridor_width) & valid_heading
        previous, current = tf.unstack(tf.reduce_any(traffic, axis=(2, 3)), axis=-1)
        action = tf.one_hot(tf.cast(previous, tf.int32), tf.shape(values)[-1], dtype=values.dtype)
        span = tf.reduce_max(values, axis=-1) - tf.reduce_min(values, axis=-1) + 1
        return values + action * tf.where(current, span, 0)[..., None]

    def get_config(self):
        return {
            **super().get_config(),
            "corridor_width": self.corridor_width,
            "forward_gap": self.forward_gap,
        }


RECURRENT_UNITS = 100


@tf.keras.utils.register_keras_serializable(package="Intersection")
class StackEncoder(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        image = tf.keras.Input(shape=(64, 64, 4))
        x = tf.keras.layers.Conv2D(16, 8, strides=4, activation="relu")(image)
        x = tf.keras.layers.Conv2D(32, 4, strides=2, activation="relu")(x)
        x = tf.keras.layers.Conv2D(32, 3, activation="relu")(x)
        x = tf.keras.layers.Flatten()(x)
        features = tf.keras.layers.Dense(64, activation="relu")(x)
        self.encoder = tf.keras.Model(image, features, name="encoder")

    def build(self, input_shape):
        super().build(input_shape)

    def call(self, frames):
        shape = tf.shape(frames)
        features = self.encoder(tf.reshape(frames, (-1, 64, 64, 4)))
        return tf.reshape(features, (shape[0], shape[1], 64))


def build_recurrent_network(action_dim, dueling=False, auxiliary=False):
    """The three inputs are stacked frames and the previous LSTM h/c."""
    frames = tf.keras.Input(shape=(None, 64, 64, 4), name="frames")
    hidden = tf.keras.Input(shape=(RECURRENT_UNITS,), name="hidden")
    cell = tf.keras.Input(shape=(RECURRENT_UNITS,), name="cell")
    encoded = StackEncoder(name="encode_frames")(frames)
    memory, next_hidden, next_cell = tf.keras.layers.LSTM(
        RECURRENT_UNITS, return_sequences=True, return_state=True, name="memory"
    )(encoded, initial_state=[hidden, cell])
    advantages = tf.keras.layers.Dense(action_dim)(memory)
    q_values = advantages
    if dueling:
        value = tf.keras.layers.Dense(1)(memory)
        q_values = DuelingValues()([value, advantages])
    outputs = [q_values, next_hidden, next_cell]
    name = "intersection_r2d2" if dueling else "intersection_drqn"
    if auxiliary:
        outputs.append(tf.keras.layers.Dense(action_dim, name="drqn_q_values")(memory))
        name = "intersection_drqn_r2d2"
    return tf.keras.Model([frames, hidden, cell], outputs, name=name)
