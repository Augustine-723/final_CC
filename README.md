# final_CC

Vision-Based Autonomous Driving at Intersections Using DRQN and R2D2.

## Scope
Single-agent Highway-env Intersection, four consecutive grayscale frames, CNN-DQN baseline, DRQN and R2D2. Grading target: 60 + 20 + 10 + 10. Course starter/evaluator settings have not yet been verified; current configuration is provisional.

## Phase 1–2: environment smoke test
Run from the repository root (Python 3.11 recommended):
```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m scripts.check_env --episodes 5 --seed 42
```
Or Docker:
```sh
docker build -t final-cc:phase2 .
docker run --rm final-cc:phase2 python -m unittest discover -s tests -v
docker run --rm -v "$PWD/results:/app/results" final-cc:phase2 python -m scripts.check_env --episodes 5 --seed 42
```

Outputs: results/smoke/episodes.csv, frame_stack.png, intersection.gif (first episode), summary.json.
The random policy is a smoke-test policy, not a trained model. A fixed route o0 -> o1 and speed-only meta-actions are used initially; the simulator tracks steering. Traffic is not disabled. Confirm these choices against the official grader before training. Frame history repeats the first image on reset; thereafter one new image per policy step. Replay should store uint8; normalize only in model preprocessing. No kinematic data is exposed to the policy.

For local TensorFlow development: `python -m pip install -r requirements-train.txt`. GPU support requires a compatible CUDA setup; Docker here is for CPU environment verification only.

## Status
- Phase 1–2: initial implementation committed; runtime verification pending.
- Phase 3–9: planned, no trained models or scores claimed.
See docs/workflow.md.
