#!/usr/bin/env bash
# Prompt A/B across volumes: guard on/off, 2 repeats each, same batch.
#   bash scripts/run_prompt_ab_vols.sh 1 2 3 5
set -u
cd /e/projects/novelSpeakerV4/annotator || exit 1
PY=/c/Users/Administrator/.workbuddy/binaries/python/envs/default/Scripts/python.exe
LOG=/e/projects/novelSpeakerV4/work
mkdir -p "$LOG"

# slice: first 110 quotes of each volume (keeps cost per run ~7 min)
START=${START:-1}
SPAN=${SPAN:-110}

run_one() {
  local guard=$1 vol=$2 tag=$3
  local end=$((START + SPAN - 1))
  NOVEL_GUARD=$guard "$PY" cont_agent.py --volume "$vol" --tag "$tag" \
      --start "$START" --end "$end" > "$LOG/_ab_${tag}.log" 2>&1
  echo "done $tag (vol=$vol guard=$guard)"
}

for vol in "$@"; do
  run_one 1 "${vol}" "g_${vol}_a" &
  P1=$!
  run_one 1 "${vol}" "g_${vol}_b" &
  P2=$!
  run_one 0 "${vol}" "ng_${vol}_a" &
  P3=$!
  run_one 0 "${vol}" "ng_${vol}_b" &
  P4=$!
  wait $P1 $P2 $P3 $P4
  for t in "g_${vol}_a" "g_${vol}_b" "ng_${vol}_a" "ng_${vol}_b"; do
    printf "%s: " "$t"
    grep -E "连续多轮" "$LOG/_ab_${t}.log" || echo "(no result)"
  done
  echo "--- volume $vol done ---"
done
echo ALL_DONE
