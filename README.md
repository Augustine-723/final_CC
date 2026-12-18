# final_CC — 2026 official intersection assignment

**The uploaded final_student.zip (2026-12-18) supersedes the previous experiment environment and grading assumptions.**

## Current authoritative task

- Fixed left turn: intersection-v0 with destination o1, GrayscaleObservation (4,64,64), scaling 0.76, 5 Hz, duration 40 seconds.
- Python 3.11, TensorFlow 2.21.0, Gymnasium 1.4.0, highway-env 1.12.1, NumPy 2.4.2; CPU inference.
- Official 20-point task: **up to three candidate models, four episodes per candidate, 3/4 successful left turns in one candidate gets 20 points**. The highest group's score counts; the 30-episode public test is not the four-episode grade.
- +60 single agent from four frames, +10 DRQN, +10 R2D2, contingent on teacher review.
- Submit **one complete project ZIP** containing training source, unmodified teacher test_model.py, requirements.txt, README, logs and 1–3 self-contained submission/modelN/ Agent+best_model.keras folders. Submitting only a trained weight file is insufficient per new README.

## Documentation

- [Fixed official setup and grading](official_2026/ENVIRONMENT.md)
- [133-file GitHub inventory and compatibility findings](official_2026/REPOSITORY_AUDIT.md)
- [Exact official Python package pins](official_2026/requirements.txt)

## Legacy status (do not discard)

Root configs/src/tests and requirements represent an **older 84×84** smoke-test implementation. The Phase_Final directory contains previous 64×64 recurrent training and archived results, much of it using destination=None. **Neither previous success rates nor the original checkpoint are verified on the new scaling=0.76 fixed-left-turn environment.** Preserve all code/evidence; do not present historical 70% or 10/10 grouped performance as the new teacher score.

The teacher starter final_student.zip has no trained models and its train.py has six TODOs. Copy the unmodified starter to final_student/ before attempting grading; do not change the official test or environment. A CPU public compatibility PASS is distinct from actual task success. Reassess all candidates under new rules.
