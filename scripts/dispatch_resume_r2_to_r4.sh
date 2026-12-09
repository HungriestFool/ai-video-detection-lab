#!/bin/bash
set -euo pipefail
TASK_LAUNCH=/mnt/AI_Video_Lab_20261209/launch_resume_r4_20261209.sh
TASK_EXPECTED=6aeb295f7e33ba939acdb2469c19b52b2b388da6e696ce96b8b0395db018bd92
TASK_ACTUAL=$(sha256sum "$TASK_LAUNCH")
[[ "${TASK_ACTUAL%% *}" == "$TASK_EXPECTED" ]]
exec bash "$TASK_LAUNCH"
