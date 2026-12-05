#!/bin/bash
#SBATCH --job-name=smoke-test
#SBATCH --time=00:15:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --output=logs/%x-%j.out

# Goedkope test VOOR de echte jobs: elke stap uit de jobs, maar op een paar tweets.
# Op Snellius:  sbatch scripts/snellius/smoke_test.sh     Lokaal:  DEVICE=cpu bash scripts/snellius/smoke_test.sh
# Eindigt met "SMOKE TEST GESLAAGD" als alles werkt.
set -eo pipefail
PROJECT_HOME=${PROJECT_HOME:-${HOME}/NLP_groep_4}
DEVICE=${DEVICE:-cuda}
cd "${PROJECT_HOME}"
source .venv/bin/activate
export HF_HUB_OFFLINE=1
BF16=$([ "${DEVICE}" = "cuda" ] && echo "--use_bf16" || echo "--no-use_bf16")
# Op de GPU dezelfde batchgroottes als de echte jobs, zodat we ook zien of het geheugen genoeg is
TRAIN_BATCH=$([ "${DEVICE}" = "cuda" ] && echo 64 || echo 8)
GEN_BATCH=16
SMOKE=data/smoke
rm -rf "${SMOKE}" && mkdir -p "${SMOKE}"

echo "== 1. GPU en CUDA"
[ "${DEVICE}" = "cuda" ] && nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available()); assert torch.cuda.is_available() or '${DEVICE}' != 'cuda', 'GEEN GPU'"

echo "== 2. Mini-data (2 folds, 64 train / 8 validation; OOD 64 / 8)"
python - <<PY
import pickle
cv = pickle.load(open("part3/data/cross_validation_sets.pkl", "rb"))
ood = pickle.load(open("part3/data/ood_set.pkl", "rb"))
tiny = lambda f: {"training": f["training"][:64], "validation": f["validation"][:8]}
pickle.dump([{k: tiny(cv[0][k]) for k in (0, 1)}], open("${SMOKE}/cv.pkl", "wb"))
pickle.dump([{0: tiny(ood[0][0])}], open("${SMOKE}/ood.pkl", "wb"))
PY

echo "== 3. zero-shot en few-shot (zoals zero_shot.sh / few_shot.sh)"
for TYPE in 0-shot few-shot; do
  python -m src.llm.generate --device "${DEVICE}" --instruction_type "${TYPE}" --model_name qwen-0.5b-instruct \
    --input_path "${SMOKE}/cv.pkl" --output_path "${SMOKE}/preds" --batch_size "${GEN_BATCH}"
done

echo "== 4. fine-tunen + voorspellen met adapter (zoals fine_tune.sh)"
python -m src.llm.fine_tuning --device "${DEVICE}" ${BF16} --model_name qwen-0.5b-instruct \
  --input_path "${SMOKE}/cv.pkl" --output_dir "${SMOKE}/lora" \
  --per_device_train_batch_size "${TRAIN_BATCH}" --per_device_eval_batch_size "${TRAIN_BATCH}"
python -m src.llm.generate --device "${DEVICE}" --instruction_type 0-shot --model_name qwen-0.5b-instruct-ft-lora \
  --input_path "${SMOKE}/cv.pkl" --output_path "${SMOKE}/preds" --adapter_path "${SMOKE}/lora" --batch_size "${GEN_BATCH}"

echo "== 5. OOD met --fold 0 (zoals ood.sh)"
python -m src.llm.fine_tuning --device "${DEVICE}" ${BF16} --model_name qwen-0.5b-instruct --fold 0 \
  --input_path "${SMOKE}/ood.pkl" --output_dir "${SMOKE}/lora-ood" \
  --per_device_train_batch_size "${TRAIN_BATCH}" --per_device_eval_batch_size "${TRAIN_BATCH}"
python -m src.llm.generate --device "${DEVICE}" --instruction_type 0-shot --model_name qwen-0.5b-instruct-ft-lora --fold 0 \
  --input_path "${SMOKE}/ood.pkl" --output_path "${SMOKE}/preds/ood" --adapter_path "${SMOKE}/lora-ood" --batch_size "${GEN_BATCH}"

echo "== 6. Controle van de uitvoer"
python - <<PY
import json, glob
files = sorted(glob.glob("${SMOKE}/preds/**/*.json", recursive=True))
expected = 2 + 2 + 2 + 1  # 0-shot, few-shot, ft (2 folds elk) + ood
assert len(files) == expected, f"{len(files)} van {expected} voorspellingsbestanden: {files}"
for f in files:
    preds = json.load(open(f)).values()
    unreadable = sum(p["predicted_label"] == -1 for p in preds)
    print(f"{f.split('/')[-1]:45s} {len(preds)} tweets, {unreadable} onleesbaar")
PY
echo "SMOKE TEST GESLAAGD"
