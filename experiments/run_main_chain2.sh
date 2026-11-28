#!/bin/bash
# n=300 phase (docs/03 amendment A7): wait for seed 2 n=100 to finish, then
# seed 0 with WTC (documents the capacity regime), seeds 1-2 GD-only (needed for the CFU comparison).
cd "$(dirname "$0")"
while powershell -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*exp2_main.py 2 100*' }) { exit 0 } else { exit 1 }"; do sleep 60; done
export LRS=1e-05,3e-05,0.0001,0.0003 MAX_EXT=1
python -u exp2_main.py 0 300 >> ../results/exp2/main_seed0_n300.log 2>> ../results/exp2/main_seed0_n300.err
SKIP_WTC=1 python -u exp2_main.py 1 300 >> ../results/exp2/main_seed1_n300.log 2>> ../results/exp2/main_seed1_n300.err
SKIP_WTC=1 python -u exp2_main.py 2 300 >> ../results/exp2/main_seed2_n300.log 2>> ../results/exp2/main_seed2_n300.err
echo CHAIN2_DONE >> ../results/exp2/main_chain.log
