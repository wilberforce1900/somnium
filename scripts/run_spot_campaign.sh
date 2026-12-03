#!/usr/bin/env bash
# Idempotent Spot-safe campaign runner for ai-somnium-trainer.
#
# Manifest format (one entry per line, '#' comments and blank lines ignored):
#   <expected_final_json>|<command>
# Example:
#   experiments/openloop/iter16_base_s0.final.json|experiments/openloop/pilot_openloop.py --seed 0 --device cuda
#
# Commands may be either:
#   - "<script.py> [args...]" (executed with $PYTHON_BIN)
#   - or a full command starting with "$PYTHON_BIN" / "python" / "bash"
#
# Optional env vars:
#   PYTHON_BIN     Absolute path to Python (default: $HOME/venvs/torch/bin/python)
#   MIN_FREE_GB    Minimum free disk on / before starting (default: 10)
#   PRUNE_CKPT_DIR Optional directory to remove *.pt files from after a run writes final.json
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <manifest_file>" >&2
  exit 2
fi

MANIFEST="$1"
if [[ ! -f "$MANIFEST" ]]; then
  echo "ERROR: Manifest not found: $MANIFEST" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$HOME/venvs/torch/bin/python}"
MIN_FREE_GB="${MIN_FREE_GB:-10}"
PRUNE_CKPT_DIR="${PRUNE_CKPT_DIR:-}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "ERROR: PYTHON_BIN not executable: $PYTHON_BIN" >&2
  exit 1
fi

cd "$REPO_ROOT"

FREE_GB="$(df -BG --output=avail / | tail -n 1 | tr -dc '0-9')"
echo "[spot-runner] repo=$REPO_ROOT"
echo "[spot-runner] git_sha=$(git rev-parse --short HEAD)"
echo "[spot-runner] python=$PYTHON_BIN ($("$PYTHON_BIN" -c 'import torch; print(torch.__version__, "cuda=" + str(torch.cuda.is_available()))'))"
echo "[spot-runner] free_disk=${FREE_GB}GB (min=${MIN_FREE_GB}GB)"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
fi

if [[ "$FREE_GB" -lt "$MIN_FREE_GB" ]]; then
  echo "ERROR: Free disk ${FREE_GB}GB is below MIN_FREE_GB=${MIN_FREE_GB}GB." >&2
  exit 1
fi

TOTAL=0
SKIPPED=0
RAN=0

while IFS= read -r raw_line || [[ -n "$raw_line" ]]; do
  line="${raw_line%$'\r'}"
  [[ -z "$line" || "$line" == \#* ]] && continue

  if [[ "$line" != *"|"* ]]; then
    echo "ERROR: Invalid manifest line (expected '<final_json>|<cmd>'): $line" >&2
    exit 2
  fi

  FINAL_JSON="${line%%|*}"
  CMD="${line#*|}"
  TOTAL=$((TOTAL + 1))

  if [[ -f "$FINAL_JSON" ]]; then
    echo "[spot-runner] SKIP (exists): $FINAL_JSON"
    SKIPPED=$((SKIPPED + 1))
    continue
  fi

  echo "[spot-runner] RUN: $CMD"
  if [[ "$CMD" == *.py* && "$CMD" != python* && "$CMD" != "$PYTHON_BIN"* && "$CMD" != bash* ]]; then
    "$PYTHON_BIN" $CMD
  else
    eval "$CMD"
  fi

  if [[ ! -f "$FINAL_JSON" ]]; then
    echo "ERROR: Command finished but expected output missing: $FINAL_JSON" >&2
    exit 1
  fi

  RAN=$((RAN + 1))
  if [[ -n "$PRUNE_CKPT_DIR" && -d "$PRUNE_CKPT_DIR" ]]; then
    find "$PRUNE_CKPT_DIR" -maxdepth 1 -type f -name '*.pt' -delete
    echo "[spot-runner] Pruned *.pt in $PRUNE_CKPT_DIR"
  fi
done < "$MANIFEST"

echo "[spot-runner] DONE: total=$TOTAL ran=$RAN skipped=$SKIPPED"
