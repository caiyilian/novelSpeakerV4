#!/usr/bin/env bash
# Guard A/B on a mid/late slice (the first slice of a volume can be 100% and
# tell us nothing).  Uses the fast default model unless NOVEL_MODEL is set.
#   bash scripts/run_ab_slice.sh 3 600 120
set -u
cd /e/projects/novelSpeakerV4/annotator || exit 1
PY=/c/Users/Administrator/.workbuddy/binaries/python/envs/default/Scripts/python.exe
LOG=/e/projects/novelSpeakerV4/work
mkdir -p "$LOG"

VOL=${1:?volume}
START=${2:?start}
SPAN=${3:?span}
END=$((START + SPAN - 1))
TAGBASE="s${START}"

run_one() {
  local guard=$1 tag=$2
  NOVEL_GUARD=$guard "$PY" cont_agent.py --volume "$VOL" --tag "$tag" \
      --start "$START" --end "$END" > "$LOG/_ab_${tag}.log" 2>&1
  echo "done $tag (guard=$guard)"
}

run_one 1 "vg_${VOL}_${TAGBASE}_a" &
P1=$!
run_one 1 "vg_${VOL}_${TAGBASE}_b" &
P2=$!
run_one 0 "vng_${VOL}_${TAGBASE}_a" &
P3=$!
run_one 0 "vng_${VOL}_${TAGBASE}_b" &
P4=$!
wait $P1 $P2 $P3 $P4
echo ALL_DONE
for t in "vg_${VOL}_${TAGBASE}_a" "vg_${VOL}_${TAGBASE}_b" \
         "vng_${VOL}_${TAGBASE}_a" "vng_${VOL}_${TAGBASE}_b"; do
  printf "%s: " "$t"
  grep -E "连续多轮" "$LOG/_ab_${t}.log" || echo "(no result)"
done
