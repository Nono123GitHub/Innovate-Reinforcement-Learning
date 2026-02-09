#!/bin/bash
# Training wrapper - sets PYTHONPATH correctly

cd "$(dirname "$0")"
export PYTHONPATH="$(pwd):$PYTHONPATH"

echo "Starting training from: $(pwd)"
echo "PYTHONPATH: $PYTHONPATH"
echo ""

python tools/train_ppo.py "$@"
