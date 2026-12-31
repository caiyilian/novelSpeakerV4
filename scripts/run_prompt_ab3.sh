#!/usr/bin/env bash
# Prompt A/B round 3: guarded prompt (v3) vs no-guard, 2 repeats each, same model.
set -u
cd /e/projects/novelSpeakerV4/annotator || exit 1
PY=/c/Users/Administrator/.workbuddy/binaries/python/envs/default/Scripts/python.exe
LOG=/e/projects/novelSpeakerV4/work
mkdir -p "$LOG"

run_one() {
  NOVEL_GUARD=$1 "$PY" cont_agent.py --volume 4 --tag "$2" \
      --start 90 --end 200 > "$LOG/_ab_$2.log" 2>&1
  echo "done $2 (guard=$1)"
}

run_one 1 ab_g3_a &
P1=$!
run_one 1 ab_g3_b &
P2=$!
run_one 0 ab_ng3_a &
P3=$!
run_one 0 ab_ng3_b &
P4=$!
wait $P1 $P2 $P3 $P4
echo ALL_DONE
for t in ab_g3_a ab_g3_b ab_ng3_a ab_ng3_b; do
  printf "%s: " "$t"
  grep -E "连续多轮" "$LOG/_ab_$t.log" || echo "(no result)"
done
