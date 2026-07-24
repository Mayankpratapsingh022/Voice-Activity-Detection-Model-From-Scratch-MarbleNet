#!/usr/bin/env bash
set -o pipefail

ACTION="${ACTION:-pipeline}"
PROFILE="${PROFILE:-starter}"
DATA_DIR="${DATA_DIR:-/workspace/vad-data}"
RUNS_DIR="${RUNS_DIR:-/workspace/vad-runs}"
ARTIFACT_DIR="${ARTIFACT_DIR:-/workspace/vad-artifacts}"
LOG_DIR="${LOG_DIR:-logs/runpod}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

mkdir -p "$LOG_DIR"
timestamp="$(date +"%Y%m%d-%H%M%S")"
log_file="$LOG_DIR/${ACTION}-${PROFILE}-${timestamp}.log"

echo "Writing log to: $log_file"
echo "Command: python3 runpod_train.py --action $ACTION --profile $PROFILE --data-dir $DATA_DIR --runs-dir $RUNS_DIR --artifact-dir $ARTIFACT_DIR $EXTRA_ARGS"
echo

python3 runpod_train.py \
  --action "$ACTION" \
  --profile "$PROFILE" \
  --data-dir "$DATA_DIR" \
  --runs-dir "$RUNS_DIR" \
  --artifact-dir "$ARTIFACT_DIR" \
  $EXTRA_ARGS 2>&1 | tee "$log_file"

status="${PIPESTATUS[0]}"
echo
echo "RunPod command exit code: $status" | tee -a "$log_file"
echo "Log saved at: $log_file" | tee -a "$log_file"

if [[ -n "${TMUX:-}" ]]; then
  echo
  read -r -p "Press Enter to close this tmux pane..."
fi

exit "$status"

