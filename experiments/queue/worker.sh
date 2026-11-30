#!/bin/bash
# Usage: setsid nohup bash experiments/queue/worker.sh <GPU> > runs/queue/worker<GPU>.log 2>&1 &
# Runs the jobs in runs/queue/gpu<GPU>.txt one at a time, top line first. A job is one shell command run from the repo
# root with $GPU set (e.g. "bash experiments/12_advtest_ablation/run.sh ft_temp005_s43 $GPU > runs/.../x.driver.log 2>&1").
# Edit the queue file any time (under flock, see qadd below) to add, reorder or drop jobs; an empty queue is polled every
# 2 min. Finished jobs (with exit code) are appended to runs/queue/done.txt. Stop: kill the worker (the running job keeps
# going unless killed too).
#   qadd: flock runs/queue/gpu0.lock -c 'echo "<cmd>" >> runs/queue/gpu0.txt'   (or sed -i '1i <cmd>' to put it first)
SANTA="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$SANTA"
export GPU=${1:?GPU}
Q=runs/queue/gpu$GPU.txt; LOCK=runs/queue/gpu$GPU.lock; touch $Q
while true; do
  job=$(flock $LOCK -c "head -1 $Q; sed -i '1d' $Q")
  if [[ -z ${job// } ]]; then sleep 120; continue; fi
  echo "[$(date)] GPU $GPU start: $job" | tee -a runs/queue/done.txt
  bash -c "$job"; rc=$?
  echo "[$(date)] GPU $GPU end rc=$rc: $job" | tee -a runs/queue/done.txt
done
