# Development gates

- [ ] Phase 1: reset/step/render; seeded random smoke episodes; inspect RGB GIF.
- [ ] Phase 2: four chronological grayscale frames; unit/integration tests pass; inspect frame strip and field of view.
- [ ] Phase 3: lock success/collision/timeout rules, official environment compatibility, baseline reward, validation/test seeds.
- [ ] Phase 4: CNN-DQN, target network, replay, epsilon-greedy, GradientTape, checkpoint, independent greedy evaluation.
- [ ] Phase 5: CNN + LSTM DRQN, contiguous episode sequences and explicit hidden-state/reset semantics.
- [ ] Phase 6: R2D2-style independent actors, prioritized recurrent sequence replay, stored hidden state, burn-in, n-step Double DQN, learner/actor synchronization.
- [ ] Phase 7: smoke/pilot/main training, multiple seeds, replay memory budget, best validation checkpoint.
- [ ] Phase 8: at least 100 held-out episodes per model; success, collision, timeout, reward and time.
- [ ] Phase 9: CPU-compatible inference, three consecutive official tests, package code/config/model and instructions.

A phase is complete only after verification. No scores are guaranteed. Default route-following is a provisional engineering choice pending course examples. The visual input at reset uses repeated first frame; after three steps the window contains four actual observations. For recurrent models, avoid feeding overlapping stacks into a persistent LSTM as though all frames were new; define the recurrent update and replay alignment explicitly. Do not tune on held-out test seeds.

References:
- https://highway-env.farama.org/v1.10.1/environments/intersection/
- https://highway-env.farama.org/v1.10.1/observations/
