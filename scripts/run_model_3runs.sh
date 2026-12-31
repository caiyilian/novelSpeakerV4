#!/usr/bin/env bash
# One model, N repeats, for majority-vote experiments.
set -u
cd /e/projects/novelSpeakerV4/annotator || exit 1
PY=/c/Users/Administrator/.workbuddy/binaries/python/envs/default/Scripts/python.exe
LOG=/e/projects/novelSpeakerV4/work
MODEL=${MODEL:-sensenova-6.9-flash}
VOL=${VOL:-4}
START=${START:-90}
SPAN=${SPAN:-100}
END=$((START + SPAN - 1))
KEY=$(echo "$MODEL" | tr '.' '_')

for r in a b c; do
  NOVEL_MODEL="$MODEL" "$PY" cont_agent.py --volume "$VOL" --tag "v3_${KEY}_${r}" \
      --start "$START" --end "$END" > "$LOG/_v3_${KEY}_${r}.log" 2>&1 &
done
wait
echo ALL_DONE
for r in a b c; do
  printf "v3_%s_%s: " "$KEY" "$r"
  grep -E "连续多轮" "$LOG/_v3_${KEY}_${r}.log" || echo "(no result)"
done
