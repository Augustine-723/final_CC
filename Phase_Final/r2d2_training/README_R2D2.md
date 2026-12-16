# R2D2 course verification bundle

This is an isolated copy of the recovered original training files and historic evidence. The official checkpoint is unchanged (SHA-256 5f78f930283df28affc3fa0c26d6b8b597de7ee9e129c3ce1aad630cd56a6051). The archived raw hybrid checkpoint used to initialize the new learner is a different file (118f423935564c5b40990e428fd7fe4b4e61025117f5cd456c4c24103bdff863). The new candidate does not automatically replace the official checkpoint.

Original train_recurrent.py implements four environments in one process, prioritized sequence replay, burn-in, 5-step Double DQN, value rescaling, target and behavior synchronization. Historical evidence is not proof of the exact ancestry of the official checkpoint.

r2d2_parallel.py adds independent CPU actor processes, each holding a local model and collecting one trajectory per synchronized wave. The learner updates the shared prioritized sequence replay, broadcasts weights at the next wave, and uses a distinct target network. This is a synchronous single-machine R2D2-style implementation, not the original fully asynchronous distributed algorithm. Four-frame image observations and LSTM states are the only inference inputs. Simulator information is used for training rewards and evaluation only. The original environment is unchanged.

Use the existing final_cc Python 3.11 environment with requirements.txt. Check that training seeds 66000–66015 and validation seeds 67000–67029 are not reserved independent holdout seeds or previously used if novelty is required. Then run:

    SDL_VIDEODRIVER=offscreen SDL_AUDIODRIVER=dummy python -u r2d2_parallel.py --episodes 16 --actors 4 --confirm-development-seeds --output runs/r2d2_smoke 2>&1 | tee r2d2_smoke.log

Do not precreate the output directory. For retries choose a new directory. Proof is in runs/r2d2_smoke/proof.json; actors.csv, learner.csv, manifest.json, checkpoints, validation summaries, and logs supply supporting evidence. A PASS verifies observed core execution, not performance or grading. The run is a smoke test, not an independent generalization test. Do not deploy candidate.keras merely because the architecture smoke test passes.

Local build checks: Python compilation, CLI help, NumPy replay unit test (prefix, n-step, terminal masking, priority update). TensorFlow/Gymnasium/Highway-env unavailable in build container; actual parallel rollouts and gradients remain to be verified in the target environment. The recovered historical files remain unchanged.
