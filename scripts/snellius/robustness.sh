#!/bin/bash
#SBATCH --job-name=robustness
#SBATCH --time=00:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=logs/%x-%j.out

# Parafrasen + stress-test (hashtags weg) op fold 0.
# Gebruikt de adapters uit fine_tune.sh, dus submit_all.sh start deze pas als die klaar is.
set -eo pipefail
PROJECT_HOME=${HOME}/NLP_groep_4
cd "${PROJECT_HOME}"
source .venv/bin/activate
export HF_HUB_OFFLINE=1
date '+[%H:%M:%S-%d/%m/%y]'

python -m src.llm.robustness

for SET in paraphrased no_hashtags; do
  python -m src.llm.generate --instruction_type 0-shot --model_name qwen-0.5b-instruct --fold 0 \
    --input_path "part3/data/robustness/${SET}.pkl" --output_path "results/llm/${SET}"
  python -m src.llm.generate --instruction_type 0-shot --model_name qwen-0.5b-instruct-ft-lora --fold 0 \
    --input_path "part3/data/robustness/${SET}.pkl" --output_path "results/llm/${SET}" --adapter_path data/lora-models
done

# de parafrasen zelf ook bewaren, om ze met de hand te checken
cp part3/data/robustness/examples.json results/llm/robustness_examples.json
date '+[%H:%M:%S-%d/%m/%y]'
