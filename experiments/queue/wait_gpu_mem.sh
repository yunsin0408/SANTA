#!/bin/bash
# Usage: bash experiments/queue/wait_gpu_mem.sh <GPU> <GB>
# Blocks until GPU <GPU> has at least <GB> GiB free (checked every 2 min), so a queued job does not start while
# another (possibly foreign) process holds the memory it needs. Logs each wait to stderr.
GPU=${1:?GPU}; NEED=$(( ${2:?GB} * 1024 ))
while true; do
  free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  [[ $free -ge $NEED ]] && exit 0
  echo "[$(date)] GPU $GPU: ${free} MiB free < ${NEED} MiB, waiting" >&2
  sleep 120
done
