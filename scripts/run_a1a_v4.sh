#!/usr/bin/env bash
# Assignment 1A v4 rerun (submission-guideline fixes to Part B1). Run from a lab terminal:
#   cd /home/jovyan/data && nohup bash ./run_a1a_v4.sh > run_a1a_v4.log 2>&1 &
# Re-uses the cached PDF extraction and the CPT checkpoint (Part A is NOT retrained). Regenerates the teacher pairs with the
# new prompt (factual / procedural / comparative, required 1–3 sentence line), retrains QLoRA Adapter B and re-runs B3.
set -u
cd /home/jovyan/data
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=/home/jovyan/data/hf-cache
IN=Assignment_1A_CPT_QLoRA_AWS_Troubleshooting_v4.ipynb
OUT=Assignment_1A_CPT_QLoRA_AWS_Troubleshooting.ipynb
[ -f "$IN" ] || { echo "Upload $IN to /home/jovyan/data first"; exit 1; }
[ -d a1a_aws_troubleshooting/models/qwen2.5-1.5b-aws-cpt ] || echo "WARNING: CPT checkpoint missing, Part A will retrain (~1h)"
# keep the 5 Dec (v3) results
B=run_2026-12-05_backup; mkdir -p "$B"
[ -f "$OUT" ] && cp -n "$OUT" "$B/"
for f in instruction_dataset.jsonl data/sft_train.jsonl data/sft_eval.jsonl data/qlora_logs.json data/b3_metrics.csv \
         data/b3_domain_comparison.json data/b3_decoding_comparison.json data/results_summary.json; do
  [ -f "a1a_aws_troubleshooting/$f" ] && cp -n "a1a_aws_troubleshooting/$f" "$B/" 2>/dev/null
done
[ -d a1a_aws_troubleshooting/models/qlora-adapter-B ] && [ ! -d "$B/qlora-adapter-B" ] && cp -r a1a_aws_troubleshooting/models/qlora-adapter-B "$B/"
echo "=== GPU ($(date -u)) ==="; nvidia-smi
# the notebook deletes model weights from the HF cache after use: download them again first
./venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
for m in ["Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B-Instruct"]:
    print("downloading", m, snapshot_download(m), flush=True)
PY
./venv/bin/pip install --quiet papermill
./venv/bin/papermill "$IN" "$OUT" -k llm-venv --log-output --request-save-on-cell-execute --autosave-cell-every 60 --cwd /home/jovyan/data
echo "EXIT CODE: $? ($(date -u))"
