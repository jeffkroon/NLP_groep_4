#!/bin/bash
# Dien alle jobs tegelijk in (vanuit de repo-root):  bash scripts/snellius/submit_all.sh
# Volg ze met:  squeue -u $USER       Logs staan in logs/
set -euo pipefail
cd "${HOME}/NLP_groep_4"
for job in zero_shot few_shot fine_tune ood; do
  sbatch "scripts/snellius/${job}.sh"
done
