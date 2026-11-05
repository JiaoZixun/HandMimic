#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
TASK_PYTHON="${HANDMIMIC_PYTHON:-/data1/jiaozx/DexEffect/.venv/bin/python}"
"$TASK_PYTHON" -c 'import torch,mujoco,mujoco_warp,warp,mjlab,dex_retargeting; print("Existing runtime ready; no packages installed")'
if [[ ! -d "$TASK_ROOT/third_party/supermimic-upstream/.git" ]]; then
  git clone --filter=blob:none https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real.git "$TASK_ROOT/third_party/supermimic-upstream"
fi
git -C "$TASK_ROOT/third_party/supermimic-upstream" checkout f8f60d7bbdba68468c050ef100af02d752ca238e
"$TASK_ROOT/scripts/hm" doctor
