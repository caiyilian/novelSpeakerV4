#!/usr/bin/env bash
# Model comparison: run the same slice with different models.
#   bash scripts/run_model_matrix.sh            # default: vol4 D90-199, 3 models x2
#   SPAN=60 VOL=2 bash scripts/run_model_matrix.sh
set -u
cd /e/projects/novelSpeakerV4/annotator || exit 1
PY=/c/Users/Administrator/.workbuddy/binaries/python/envs/default/Scripts/python.exe
LOG=/e/projects/novelSpeakerV4/work
mkdir -p "$LOG"

VOL=${VOL:-4}
START=${START:-90}
SPAN=${SPAN:-60}
END=$((START + SPAN - 1))
SHORT=${SHORT:-1}

MODELS="deepseek-flash sensenova-6.9-flash sensenova-6.8-flash-lite"

for model in $MODELS; do
  key=$(echo "$model" | tr '.' '_')
  for rep in a b; do
    tag="m_${key}_${rep}"
    NOVEL_MODEL="$model" "$PY" cont_agent.py --volume "$VOL" --tag "$tag" \
        --start "$START" --end "$END" > "$LOG/_ab_${tag}.log" 2>&1 &
  done
  wait
  echo "--- $model done ---"
  for rep in a b; do
    printf "%s: " "m_${key}_${rep}"
    grep -E "连续多轮" "$LOG/_ab_m_${key}_${rep}.log" || echo "(no result)"
  done
done
echo ALL_DONE
