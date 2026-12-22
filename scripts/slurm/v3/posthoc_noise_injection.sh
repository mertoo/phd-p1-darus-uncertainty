#!/bin/bash
# Post hoc noise-injection check. Reads stored predictions only; CPU.
#SBATCH --job-name=darus_v3_noise_injection
#SBATCH --output=logs/slurm/v3/%x_%j.out
#SBATCH --error=logs/slurm/v3/%x_%j.err
#SBATCH --partition=common
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --no-requeue
set -euo pipefail
cd ~/phd-p1-darus-uncertainty
ENV="${DARUS_ENV:-$HOME/envs/darus-v3}"
[ -x "$ENV/bin/python" ] || { echo "ERROR: environment $ENV missing"; exit 1; }
export PATH="$ENV/bin:$PATH"
export PYTHONPATH=$PWD
echo "commit $(git rev-parse HEAD) node=$SLURMD_NODENAME start=$(date -Is)"
sha256sum scripts/posthoc_noise_injection.py experiments/analysis/v3/posthoc_noise_injection/PROTOCOL.md
python -u scripts/posthoc_noise_injection.py --out experiments/analysis/v3/posthoc_noise_injection
echo "done $(date -Is)"
