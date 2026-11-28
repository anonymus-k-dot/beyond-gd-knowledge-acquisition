#!/bin/bash
# Runs the GD off-schema leakage diagnostic once the n=300 main chain has finished (GPU memory).
cd "$(dirname "$0")"
until grep -q CHAIN2_DONE ../results/exp2/main_chain.log 2>/dev/null; do sleep 120; done
for cfg in "4 1e-4" "8 3e-5"; do
  GPU_FRAC=0.6 python -u diag_offschema_gd.py $cfg >> ../results/exp2/diag_offschema_gd.log 2>> ../results/exp2/diag_offschema_gd.err
done
echo DIAG_DONE >> ../results/exp2/diag_offschema_gd.log
