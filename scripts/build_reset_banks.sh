#!/usr/bin/env bash
# Build the grasp banks and all reset banks into OUT (CPU, MuJoCo). Needs assets/scene_g1/scene_g1_convex.xml
# (python -m g1_utter.robot convex, see docs/reset-banks.md).
#   OUT=runs/reset/v1 N=10000 WORKERS=4 bash scripts/build_reset_banks.sh
set -euo pipefail
OUT=${OUT:-runs/reset/v1}; N=${N:-10000}; WORKERS=${WORKERS:-4}; TLIMIT=${TLIMIT:-9000}
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/code_commit.txt"; git diff HEAD > "$OUT/code.diff"
[ -f "$OUT/grasps_leg_right.npz" ] || python -m fad_sim.gen.grasps --part leg --side right --n 1000 --seed 11 --out "$OUT/grasps_leg_right.npz"
[ -f "$OUT/grasps_leg_left.npz" ] || python -m fad_sim.gen.grasps --part leg --side left --n 600 --seed 12 --out "$OUT/grasps_leg_left.npz"
export FAD_GRASP_DIR="$OUT"
for b in reaching grasped near_goal regrasp assembly_progress near_object support_hand; do
  python -m fad_sim.gen.banks --bank "$b" --n "$N" --workers "$WORKERS" --tlimit "$TLIMIT" --out "$OUT/$b.npz" 2>&1 \
    | grep -v -i "attach conflict\|parent has\|spec.compile" | tee -a "$OUT/banks.log"
done
