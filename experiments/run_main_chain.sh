#!/bin/bash
# Exp-2 main runs, resumable; n=100 for all seeds first, then n=300.
cd "$(dirname "$0")"
for n in 100 300; do
  for seed in 0 1 2; do
    python -u exp2_main.py $seed $n >> ../results/exp2/main_seed${seed}_n${n}.log 2>> ../results/exp2/main_seed${seed}_n${n}.err
  done
done
echo CHAIN_DONE >> ../results/exp2/main_chain.log
