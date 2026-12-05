#!/bin/bash
#SBATCH --job-name=few-shot
#SBATCH --time=00:20:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
PROJECT_HOME=${HOME}/NLP_groep_4
cd "${PROJECT_HOME}"
source .venv/bin/activate
export HF_HUB_OFFLINE=1  # Qwen is al gedownload door setup.sh
date '+[%H:%M:%S-%d/%m/%y]'

# Few-shot: 1 voorbeeld per klasse uit de trainingsdata van de fold in de prompt
python -m src.llm.generate --instruction_type few-shot --model_name qwen-0.5b-instruct \
  --input_path part3/data/cross_validation_sets.pkl --output_path results/llm

date '+[%H:%M:%S-%d/%m/%y]'
