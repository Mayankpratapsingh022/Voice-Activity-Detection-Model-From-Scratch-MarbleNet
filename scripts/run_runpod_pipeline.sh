#!/usr/bin/env bash
set -o pipefail

ACTION="${ACTION:-pipeline}"
PROFILE="${PROFILE:-starter}"
DATA_DIR="${DATA_DIR:-/workspace/vad-data}"
RUNS_DIR="${RUNS_DIR:-/workspace/vad-runs}"
ARTIFACT_DIR="${ARTIFACT_DIR:-/workspace/vad-artifacts}"
LOG_DIR="${LOG_DIR:-logs/runpod}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
REQUIRE_WANDB="${REQUIRE_WANDB:-1}"

pause_if_tmux() {
  if [[ -n "${TMUX:-}" ]]; then
    echo
    read -r -p "Press Enter to close this tmux pane..."
  fi
}

if [[ "$REQUIRE_WANDB" == "1" && -z "${WANDB_API_KEY:-}" ]]; then
  echo "WANDB_API_KEY is not set."
  echo "Set it in the RunPod pod environment or run:"
  echo "  export WANDB_API_KEY=your_key_here"
  echo
  echo "To intentionally run without W&B, use:"
  echo "  REQUIRE_WANDB=0 ./scripts/run_runpod_pipeline.sh"
  pause_if_tmux
  exit 2
fi

if [[ "$REQUIRE_WANDB" != "1" ]]; then
  export TINY_VAD_DISABLE_WANDB=1
fi

export PYTHONUNBUFFERED=1

mkdir -p "$LOG_DIR"
timestamp="$(date +"%Y%m%d-%H%M%S")"
log_file="$LOG_DIR/${ACTION}-${PROFILE}-${timestamp}.log"

echo "Writing log to: $log_file"
echo "Command: python3 runpod_train.py --action $ACTION --profile $PROFILE --data-dir $DATA_DIR --runs-dir $RUNS_DIR --artifact-dir $ARTIFACT_DIR $EXTRA_ARGS"
echo

python3 -u runpod_train.py \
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

pause_if_tmux

exit "$status"
