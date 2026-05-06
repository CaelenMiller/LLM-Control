#!/bin/bash
#SBATCH --job-name=gemma-control-lab
#SBATCH --output=runs/slurm-%j.out
#SBATCH --error=runs/slurm-%j.err
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

# Placeholder BYU SLURM script.
# Real jobs should invoke CLI commands that call the same service-layer logic used by the frontend.

set -euo pipefail

source .venv/bin/activate
python -m cli.main status
python -m cli.main model-info --model-id gemma-3-4b
