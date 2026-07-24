#!/usr/bin/env bash
set -o pipefail

ACTION="${ACTION:-pipeline}"
PROFILE="${PROFILE:-starter}"
GPU="${GPU:-A100}"
LOG_DIR="${LOG_DIR:-logs/modal}"
LOCAL_OUTPUT="${LOCAL_OUTPUT:-artifacts}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

mkdir -p "$LOG_DIR"
timestamp="$(date +"%Y%m%d-%H%M%S")"
log_file="$LOG_DIR/${ACTION}-${PROFILE}-${timestamp}.log"

echo "Writing log to: $log_file"
echo "Command: modal run modal_train.py --action $ACTION --profile $PROFILE --gpu $GPU --local-output $LOCAL_OUTPUT $EXTRA_ARGS"
echo

modal run modal_train.py \
  --action "$ACTION" \
  --profile "$PROFILE" \
  --gpu "$GPU" \
  --local-output "$LOCAL_OUTPUT" \
  $EXTRA_ARGS 2>&1 | tee "$log_file"

status="${PIPESTATUS[0]}"
echo
echo "Modal command exit code: $status" | tee -a "$log_file"
echo "Log saved at: $log_file" | tee -a "$log_file"

if [[ -n "${TMUX:-}" ]]; then
  echo
  read -r -p "Press Enter to close this tmux pane..."
fi

exit "$status"

