#!/bin/bash
# Eenmalig op de login-node draaien (NIET met sbatch):  bash scripts/snellius/setup.sh
# Zet de omgeving klaar, maakt de data en downloadt Qwen alvast (compute-nodes hebben vaak geen internet).
set -euo pipefail
PROJECT_HOME=${HOME}/NLP_groep_4
cd "${PROJECT_HOME}"

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="${HOME}/.local/bin:${PATH}"

uv sync
mkdir -p logs results/llm/ood
uv run python -m src.llm.export_data
uv run python -c "from transformers import AutoModelForCausalLM, AutoTokenizer; m='Qwen/Qwen2.5-0.5B-Instruct'; AutoTokenizer.from_pretrained(m); AutoModelForCausalLM.from_pretrained(m); print('Qwen gedownload')"
echo "Klaar. Dien de jobs in met: bash scripts/snellius/submit_all.sh"
