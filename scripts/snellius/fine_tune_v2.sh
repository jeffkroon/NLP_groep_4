#!/bin/bash
#SBATCH --job-name=fine-tune-v2
#SBATCH --time=00:45:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=logs/%x-%j.out

# Verbeterde LoRA: loss alleen over het antwoord (--completion_only) en 3 epochs i.p.v. 1.
# Daarna dezelfde evaluaties als bij de eerste fine-tune: 5 folds, OOD en robuustheid.
set -eo pipefail
PROJECT_HOME=${HOME}/NLP_groep_4
cd "${PROJECT_HOME}"
source .venv/bin/activate
export HF_HUB_OFFLINE=1
date '+[%H:%M:%S-%d/%m/%y]'
FT="--model_name qwen-0.5b-instruct --completion_only --num_train_epochs 3 --use_bf16
    --per_device_train_batch_size 64 --per_device_eval_batch_size 64 --logging_steps 5 --eval_steps 20"
GEN="--instruction_type 0-shot --model_name qwen-0.5b-instruct-ft-lora"
CV=part3/data/cross_validation_sets.pkl
OOD=part3/data/ood_set.pkl

# 5 folds
python -m src.llm.fine_tuning ${FT} --input_path "${CV}" --output_dir data/lora-models-v2
python -m src.llm.generate ${GEN} --input_path "${CV}" --output_path results/llm/ft-v2 --adapter_path data/lora-models-v2

# OOD: trainen op 4 topics, testen op hillary
python -m src.llm.fine_tuning ${FT} --fold 0 --input_path "${OOD}" --output_dir data/lora-models-ood-v2
python -m src.llm.generate ${GEN} --fold 0 --input_path "${OOD}" --output_path results/llm/ood-v2 --adapter_path data/lora-models-ood-v2

# robuustheid (sets zijn al gemaakt door robustness.sh)
for SET in paraphrased no_hashtags; do
  python -m src.llm.generate ${GEN} --fold 0 --input_path "part3/data/robustness/${SET}.pkl" \
    --output_path "results/llm/${SET}-v2" --adapter_path data/lora-models-v2
done

# trainings- en validatieloss per fold bewaren (voor de overfitting-vraag)
mkdir -p results/llm/ft-v2/loss
for d in data/lora-models-v2/*-fold-*; do cp "${d}/trainer_log_history.json" "results/llm/ft-v2/loss/$(basename ${d}).json"; done
date '+[%H:%M:%S-%d/%m/%y]'
