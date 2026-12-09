#!/usr/bin/env bash
# Continue the explicitly authorized expanded evaluation in the existing runtime.
set -euo pipefail
set +x
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec /root/miniconda3/envs/myconda/bin/python \
  "${project_root}/scripts/run_expanded_evaluation.py" \
  --storage "${1:?persistent project root required}" \
  --submission "${2:?existing submission required}"
