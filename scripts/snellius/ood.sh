#!/bin/bash
#SBATCH --job-name=ood
#SBATCH --time=00:40:00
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

# Robuustheid: leave-one-topic-out (ood_set.pkl). Trainen op 4 topics, testen op het 5e.
OOD=part3/data/ood_set.pkl

python -m src.llm.generate --instruction_type 0-shot --model_name qwen-0.5b-instruct \
  --input_path "${OOD}" --output_path results/llm/ood
python -m src.llm.generate --instruction_type few-shot --model_name qwen-0.5b-instruct \
  --input_path "${OOD}" --output_path results/llm/ood

# Eigen adapter op de 4 trainingstopics (aparte map, zodat de gewone adapters blijven staan)
python -m src.llm.fine_tuning --model_name qwen-0.5b-instruct --fold 0 \
  --input_path "${OOD}" --output_dir data/lora-models-ood \
  --use_bf16 --per_device_train_batch_size 64 --per_device_eval_batch_size 64
python -m src.llm.generate --instruction_type 0-shot --model_name qwen-0.5b-instruct-ft-lora --fold 0 \
  --input_path "${OOD}" --output_path results/llm/ood --adapter_path data/lora-models-ood

date '+[%H:%M:%S-%d/%m/%y]'
