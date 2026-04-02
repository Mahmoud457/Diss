#!/bin/bash
#
#SBATCH --job-name=entropic-eps-sweep
#SBATCH --partition=falcon,gecko
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#
#SBATCH --mail-type=END,FAIL,TIME_LIMIT_80
#SBATCH --output=/dcs/large/u5502794/entropic_sweep_logs/eps_sweep_%A_%a.out
#SBATCH --error=/dcs/large/u5502794/entropic_sweep_logs/eps_sweep_%A_%a.err
#SBATCH --array=0-11        # 12 jobs = 3 constraints × 4 epsilon values

# ============================================================================
# Sweep configuration: 3 constraints × 4 epsilon values = 12 jobs
# ============================================================================
CONSTRAINTS=("uab" "ua" "u1")
EPSILONS=(0.1 0.2 0.5 1.0)

NUM_EPS=${#EPSILONS[@]}

CONSTRAINT_IDX=$(( SLURM_ARRAY_TASK_ID / NUM_EPS ))
EPS_IDX=$(( SLURM_ARRAY_TASK_ID % NUM_EPS ))

CONSTRAINT=${CONSTRAINTS[$CONSTRAINT_IDX]}
EPS=${EPSILONS[$EPS_IDX]}

# ============================================================================
# Environment setup
# NOTE: do NOT load the CUDA module — it conflicts with conda-bundled CUDA
# ============================================================================
source /etc/profile.d/conda.sh
conda activate iot-cl

# ============================================================================
# Paths
# ============================================================================
WORK_DIR="/dcs/23/u5502794/Diss"
OUTPUT_DIR="/dcs/large/u5502794/entropic_sweep_results"
LOG_DIR="/dcs/large/u5502794/entropic_sweep_logs"
DATA_DIR="${WORK_DIR}/data"

mkdir -p "${OUTPUT_DIR}"
mkdir -p "${LOG_DIR}"

cd "${WORK_DIR}"

echo "============================================"
echo "SLURM Job ID:    ${SLURM_JOB_ID}"
echo "Array Task ID:   ${SLURM_ARRAY_TASK_ID}"
echo "Constraint:      ${CONSTRAINT}"
echo "Epsilon:         ${EPS}"
echo "Node:            $(hostname)"
echo "GPU:             $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "Output dir:      ${OUTPUT_DIR}"
echo "============================================"

# ============================================================================
# Run training + evaluation
# ============================================================================
python3 sweep_train_entropic.py \
    --constraint "${CONSTRAINT}" \
    --eps        "${EPS}" \
    --epochs     150 \
    --seed       42 \
    --output-dir "${OUTPUT_DIR}" \
    --data-dir   "${DATA_DIR}" \
    --num-workers 4

echo "Job ${SLURM_ARRAY_TASK_ID} finished: entropic ${CONSTRAINT} eps=${EPS}"
