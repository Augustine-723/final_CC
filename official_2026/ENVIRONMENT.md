# Official 2026 fixed environment — from user-supplied final_student.zip

```python
ENV_ID = 'intersection-v0'
ENV_CONFIG = {
    'observation': {
        'type': 'GrayscaleObservation',
        'observation_shape': (64, 64),
        'stack_size': 4,
        'weights': [0.2989, 0.5870, 0.1140],
        'scaling': 0.76,
    },
    'screen_width': 600,
    'screen_height': 600,
    'policy_frequency': 5,
    'duration': 40,
    'destination': 'o1',
}
```

- Agent interface: Agent(action_space, observation_space, device=None), load(model_path) returning True, reset(), act(observation) returning Python/NumPy integer 0–2.
- Use genuine four environment-produced uint8 images, shape (4,64,64); action 0 brake, 1 idle, 2 accelerate.
- Only stdlib, TensorFlow, NumPy and candidate-local relative imports allowed in inference. CPU without GPU or runtime downloads. Models loaded from provided model_path, no hardcoded paths.
- Teacher test_model.py and requirements.txt are immutable; public test default=30 episodes validates compatibility separately from 30-episode task success.
- Formal second item: 4 left-turn episodes per candidate, 1 candidate: 0=0, 1=6.67, 2=13.33, >=3=20 points. At most 3 candidates, take highest group. No requirement for three consecutive victories across 30 episodes.
- Total possible: single agent 60 + grouped left turns 20 + DRQN 10 + R2D2 10, implementation review required.
- Submission is ONE complete project ZIP containing root README, train.py, unmodified test_model.py, requirements.txt, training logs and self-contained submission/model1...model3 candidate folders. Not weights only.
- The teacher starter has no weight files. Its train.py TODOs are unfinished and not an executable training solution.

```text
tensorflow==2.21.0
gymnasium==1.4.0
highway-env==1.12.1
numpy==2.4.2
```
