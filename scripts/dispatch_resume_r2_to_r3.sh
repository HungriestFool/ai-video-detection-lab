#!/bin/bash
set -euo pipefail
TASK_LAUNCH=/mnt/AI_Video_Lab_20261209/launch_resume_r3_20261209.sh
TASK_EXPECTED=38e456b3a37f8c721edaf222afe0e6732e9e03518399fdd08a26b784df8a6120
TASK_ACTUAL=$(sha256sum "$TASK_LAUNCH")
[[ "${TASK_ACTUAL%% *}" == "$TASK_EXPECTED" ]]
exec bash "$TASK_LAUNCH"
