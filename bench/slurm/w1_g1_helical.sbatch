#!/bin/bash
# W1 G1 (hand drive, 576 cases) on the helical primitive mode next to convex and SDF, one GPU, short check.
# Submit from a clean checkout of the commit to test, with the partition of a 24 GB GPU:
#   sbatch -p <24GB partition> --qos=base_qos --account=ys_ms bench/slurm/w1_g1_helical.sbatch   # Yonsei
#   sbatch -p <L40S partition> bench/slurm/w1_g1_helical.sbatch                                  # RLLab fallback
# Needs PYTHON (an env with newton 1.6.1, warp-lang 1.17.0, mujoco(-warp) 3.12.0) and OUT_ROOT (results dir).
#SBATCH --job-name=w1-g1hel
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
PYTHON=${PYTHON:?set PYTHON to the env python}
OUT=${OUT_ROOT:?set OUT_ROOT}/w1_g1hel_${SLURM_JOB_ID}
mkdir -p "$OUT"
cd "${SLURM_SUBMIT_DIR}"
git rev-parse HEAD > "$OUT/code_commit.txt"
git diff HEAD > "$OUT/code.diff"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$OUT/gpu.txt"
"$PYTHON" -c "import warp; warp.init()" > "$OUT/warp_init.txt" 2>&1
G="$PYTHON -m fad_sim.thread.gates"
# 1) helical primitive, dt 1 ms (same fixture as convex / SDF)
$G g1 --device cuda:0 --backend helical --out "$OUT/g1_helical.json" 2>&1 | tee "$OUT/g1_helical.log"
# 2) helical without the phase gate (g1_utter behaviour: catch at any yaw)
$G g1 --device cuda:0 --backend helical --no-phase-gate --out "$OUT/g1_helical_nophase.json" 2>&1 | tee "$OUT/g1_helical_nophase.log"
# 3) helical at dt 2.5 ms (controller still every 5 ms); CPU showed slow hunting at larger steps
$G g1 --device cuda:0 --backend helical --dt 0.0025 --out "$OUT/g1_helical_dt2p5.json" 2>&1 | tee "$OUT/g1_helical_dt2p5.log"
# 4) convex (MuJoCo contacts) and SDF at the same commit, for speed and seated yaw (final_yaw_deg per case)
$G g1ab --device cuda:0 --backends mujoco,newton_sdf --out "$OUT/g1ab.json" 2>&1 | tee "$OUT/g1ab.log"
# 5) throughput at 1024 worlds, same fixture: G1 cases are 144 worlds per batch
for BE in helical mujoco; do
  $G g1 --device cuda:0 --backend $BE --offsets 0,1,2,3,4,5,6,7 --max-worlds 288 --seconds 3 \
    --out "$OUT/g1_${BE}_288w.json" 2>&1 | tee "$OUT/g1_${BE}_288w.log"
done
echo done > "$OUT/DONE"
