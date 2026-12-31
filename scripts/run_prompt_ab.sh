#!/usr/bin/env bash
# Prompt A/B: guard on vs off, same model, same slice, N repeats each.
set -u
cd /e/projects/novelSpeakerV4/annotator || exit 1
PY=/c/Users/Administrator/.workbuddy/binaries/python/envs/default/Scripts/python.exe
LOG=/e/projects/novelSpeakerV4/work
mkdir -p "$LOG"

run_one() {
  local guard=$1 tag=$2
  NOVEL_GUARD=$guard "$PY" cont_agent.py --volume 4 --tag "$tag" \
      --start 90 --end 200 > "$LOG/_ab_${tag}.log" 2>&1
  echo "done $tag (guard=$guard) rc=$?"
}

run_one 1 ab_on_a &
P1=$!
run_one 1 ab_on_b &
P2=$!
run_one 0 ab_off_a &
P3=$!
run_one 0 ab_off_b &
P4=$!
wait $P1 $P2 $P3 $P4
echo ALL_DONE
for t in ab_on_a ab_on_b ab_off_a ab_off_b; do
  printf "%s: " "$t"
  grep -E "连续多轮" "$LOG/_ab_${t}.log" || echo "(no result line)"
done
