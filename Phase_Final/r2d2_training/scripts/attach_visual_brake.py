"""Build a checkpoint with a visual traffic brake on a recurrent DRL policy."""

import argparse
from pathlib import Path

import tensorflow as tf

from submission.agent import VisualBrake


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--corridor-width", type=int, default=17)
    parser.add_argument("--forward-gap", type=int, default=36)
    args = parser.parse_args()
    model = tf.keras.models.load_model(args.model, compile=False)
    if len(model.inputs) != 3 or len(model.outputs) < 3:
        parser.error("expected a recurrent policy with Q values and two LSTM state outputs")
    values, *outputs = model.outputs
    adapted_values = VisualBrake(args.corridor_width, args.forward_gap, name="visual_brake")(
        [model.inputs[0], values]
    )
    adapted = tf.keras.Model(
        model.inputs, [adapted_values, *outputs], name=f"{model.name}_visual_brake"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    adapted.save(args.output)


if __name__ == "__main__":
    main()
