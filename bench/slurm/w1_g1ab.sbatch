#!/bin/bash
# W1 G1 (hand drive, 4 start-yaw offsets) on three collision backends, one GPU, short check.
# Submit from a clean checkout of the commit to test, with the partition of a 24 GB GPU:
#   sbatch -p <24GB partition> --qos=base_qos --account=ys_ms bench/slurm/w1_g1ab.sbatch      # Yonsei
#   sbatch -p <L40S partition> bench/slurm/w1_g1ab.sbatch                                     # RLLab fallback
# Needs PYTHON (an env with newton 1.6.1, warp-lang 1.17.0, mujoco(-warp) 3.12.0) and OUT_ROOT (results dir).
#SBATCH --job-name=w1-g1ab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
PYTHON=${PYTHON:?set PYTHON to the env python}
OUT=${OUT_ROOT:?set OUT_ROOT}/w1_g1ab_${SLURM_JOB_ID}
mkdir -p "$OUT"
cd "${SLURM_SUBMIT_DIR}"
git rev-parse HEAD > "$OUT/code_commit.txt"
git diff HEAD > "$OUT/code.diff"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$OUT/gpu.txt"
"$PYTHON" -c "import warp; warp.init()" > "$OUT/warp_init.txt" 2>&1
# 1) the gate: convex pieces on MJWarp, hand drive, 576 cases
"$PYTHON" -m fad_sim.thread.gates g1 --device cuda:0 --out "$OUT/g1_mujoco.json" 2>&1 | tee "$OUT/g1_mujoco.log"
# 2) the A/B on the same 576 cases: convex (MuJoCo contacts), convex (Newton contacts), Newton SDF point contacts
"$PYTHON" -m fad_sim.thread.gates g1ab --device cuda:0 --backends mujoco,newton,newton_sdf \
  --out "$OUT/g1ab.json" 2>&1 | tee "$OUT/g1ab.log"
# 3) SDF hydroelastic at kh 1e10, 1e11 (default), 1e12; 36 worlds per batch (144 runs out of memory on 24 GB)
for KH in 1e10 1e11 1e12; do
  "$PYTHON" -m fad_sim.thread.gates g1ab --device cuda:0 --backends newton_hydro --kh $KH --max-worlds 36 \
    --out "$OUT/g1ab_hydro_kh$KH.json" 2>&1 | tee "$OUT/g1ab_hydro_kh$KH.log"
done
# 4) the old torque drive on the convex pieces, for the record (README test)
"$PYTHON" -m fad_sim.thread.gates g1 --device cuda:0 --ctrl torque --offsets 0 --seconds 8 \
  --out "$OUT/g1_torque.json" 2>&1 | tee "$OUT/g1_torque.log"
echo done > "$OUT/DONE"
