#!/bin/bash
# CFU v2-pe frozen replications (docs/04 §10): fresh seeds 1,2 at n=300, then seeds 0,1,2 at n=100.
cd "$(dirname "$0")"
for job in "1 300" "2 300" "0 100" "1 100" "2 100"; do
  set -- $job
  CFU_PER_ENTITY=1 GPU_FRAC=0.4 python -u exp3_cfu_ptr.py $1 $2 >> ../results/exp2/cfu_ptr_pe_seed$1_n$2.log 2>> ../results/exp2/cfu_ptr_pe_seed$1_n$2.err
done
echo CFU_CHAIN_DONE >> ../results/exp2/cfu_chain.log
