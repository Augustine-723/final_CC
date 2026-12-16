#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
python verify_package.py
OUT="$ROOT/final_local_$(date +%Y%m%d_%H%M%S)"
mkdir "$OUT"
SEEDS="$ROOT/evidence/all_left/runs/e52_left/seeds.json"
export SDL_VIDEODRIVER=offscreen SDL_AUDIODRIVER=dummy TF_FORCE_GPU_ALLOW_GROWTH=true
run_eval() { local dir="$1" model="$2" label="$3"; (cd "$ROOT/$dir"; python -u final_eval.py --model "$model" --seeds "$SEEDS" --output "$OUT/$label") 2>&1 | tee "$OUT/$label.log"; }
run_eval course_submission submission/models/best_model.keras course_baseline
run_eval course_submission research_candidates/historical_round3.keras historical_candidate
run_eval r2d2_training submission/models/best_model.keras r2d2_baseline
run_eval r2d2_training evidence/smoke/runs/r2d2_smoke/candidate.keras r2d2_smoke_candidate
python decide.py "$OUT"
zip -qr "$HOME/Downloads/Phase_Final_local_results_$(basename "$OUT").zip" "$(basename "$OUT")"
