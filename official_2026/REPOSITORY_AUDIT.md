# Repo-wide file inventory + critical compatibility audit

Source: latest GitHub main 38ea5b53b955cfef1e9ea0b880f2ce36ac3f6031, Git tree 133 tracked blobs (non-truncated), compared with uploaded final_student.zip (16 regular files, plus directories). Critical source/config files inspected; NOT all 133 files were executed or individually line-reviewed.

| Group | Findings |
| --- | --- |
| Root README, configs/, src/, tests/, scripts/check_env.py | Legacy 84x84 and manually repeated frame stacks; duration 13, policy frequency 3, scaling 1.2, extra custom action/configs. Not official. Existing smoke tests assert 84x84 and are now historical. |
| Root requirements.txt / Dockerfile | NumPy 1.26.4, Gymnasium 1.0.0, highway-env 1.10.1 and additional packages; Dockerfile installs these. Not official 2026 environment. |
| Phase_Final/course_submission | Baseline Agent + recurrent/custom Keras layers, .keras models, old testing. Historical destination=None; new left-turn+scaling differs. Do not copy old metric claims. |
| Phase_Final/r2d2_training | DRQN/R2D2 sequence replay, 4-actor training, checkpoints and smoke evidence. Training source includes destination=None / optional scaling. Needs exact environment and CPU-compatibility validation before new grading. |
| Phase_Final/evidence and reports | Historical experiment CSV/JSON, prior course smoke and all-left diagnostics, report and slide. Retained for reproducibility, not official new left-turn grading. |
| Teacher final_student.zip | Original README, pinned requirements, unmodified public test, six-TODO DQN training template, 3 identical candidate Agent skeletons, NO trained .keras files. Canonical new source. |

## Priority issues (Ponytail: smallest COMPLETE change first)

1. P0: Use the unmodified teacher starter test_model.py and pinned requirements; destination o1, scaling 0.76. Keep historical files intact.
2. P0: Each candidate must be self-contained and independently loadable as renamed submission/ on CPU, using only allowed inference dependencies.
3. P0: Compare 4-episode left-turn success per model (3 of 4), not the former 30-episode consecutive-streak heuristic. Never cherry-pick seeds.
4. P1: Teacher's train.py contains six NotImplementedError TODOs; use an actual completed trainer and evidence rather than claiming skeleton trained.
5. P1: Validate previous weights under new observation setting; retrain under fixed left turn if mismatch causes failure. No extrapolation of old 70% / 51%.
6. P1: Bundle README, train source, original public test, original requirements, logs and 1–3 self-contained model folders into one submission ZIP.

Static inspection complete; runtime TF 2.21.0 / highway-env 1.12.1 CPU grading not run in assistant container. Source ZIP itself is not yet mirrored into GitHub by this documentation commit. No existing checkpoint was overwritten.
