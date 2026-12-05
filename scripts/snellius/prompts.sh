#!/bin/bash
#SBATCH --job-name=prompts
#SBATCH --time=00:15:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=logs/%x-%j.out

# Vraag 1 van project 3: maakt de prompt uit?
# - andere letters (shuffled): kiest het model nog steeds B?  -> letter-voorkeur i.p.v. inhoud
# - woorden i.p.v. letters
# - few-shot met 3 voorbeelden per klasse i.p.v. 1
set -eo pipefail
PROJECT_HOME=${HOME}/NLP_groep_4
cd "${PROJECT_HOME}"
source .venv/bin/activate
export HF_HUB_OFFLINE=1
date '+[%H:%M:%S-%d/%m/%y]'
CV=part3/data/cross_validation_sets.pkl

for PROMPT in shuffled words; do
  python -m src.llm.generate --instruction_type 0-shot --model_name qwen-0.5b-instruct --prompt "${PROMPT}" \
    --input_path "${CV}" --output_path "results/llm/prompts/${PROMPT}"
done

for PROMPT in letters words; do
  python -m src.llm.generate --instruction_type few-shot --num_examples_per_class 3 --model_name qwen-0.5b-instruct \
    --prompt "${PROMPT}" --input_path "${CV}" --output_path "results/llm/prompts/${PROMPT}-3shot"
done

date '+[%H:%M:%S-%d/%m/%y]'
