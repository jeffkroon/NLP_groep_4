#!/bin/bash
#SBATCH --job-name=fine-tune
#SBATCH --time=01:00:00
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

# LoRA fine-tunen: één adapter per fold (5 folds)
python -m src.llm.fine_tuning --model_name qwen-0.5b-instruct \
  --input_path part3/data/cross_validation_sets.pkl --output_dir data/lora-models \
  --use_bf16 --per_device_train_batch_size 64 --per_device_eval_batch_size 64

# Daarna met de fine-tuned adapters voorspellen (zero-shot prompt)
python -m src.llm.generate --instruction_type 0-shot --model_name qwen-0.5b-instruct-ft-lora \
  --input_path part3/data/cross_validation_sets.pkl --output_path results/llm \
  --adapter_path data/lora-models

date '+[%H:%M:%S-%d/%m/%y]'
