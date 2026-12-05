#!/bin/bash
# Dien alle jobs in (vanuit de repo-root):  bash scripts/snellius/submit_all.sh
# Volg ze met:  squeue -u $USER       Logs staan in logs/
set -euo pipefail
cd "${HOME}/NLP_groep_4"
sbatch scripts/snellius/zero_shot.sh
sbatch scripts/snellius/few_shot.sh
sbatch scripts/snellius/ood.sh
FT=$(sbatch --parsable scripts/snellius/fine_tune.sh)
echo "fine_tune: job ${FT}"
# robustness heeft de fine-tuned adapters nodig: pas starten als fine_tune gelukt is
sbatch --dependency=afterok:${FT} scripts/snellius/robustness.sh
