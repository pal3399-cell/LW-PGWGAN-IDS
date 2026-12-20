#!/bin/bash
# Final confirmation runs. Phase A: fresh sample + split (SPLIT_SEED=1, SAMPLE_SEED=1), new seeds.
# Phase B: original split, five extra seeds (10 in total).  Every script skips runs whose result file exists.
cd "$(dirname "$0")"
NS=2027,3037,4049,5059,6067
A="env CACHE=./cache_fresh SEEDS=$NS"
$A SOTADIR=./fresh/sota python3 -I run_sota.py edge iot23 unsw ton
$A RESDIR=./fresh/v31 python3 -I run_v31.py edge iot23 unsw ton
$A RESDIR=./fresh/v32 python3 -I run_v32_zero.py edge iot23 unsw ton
$A RESDIR=./fresh/v31 python3 -I run_v31_zero_abl.py edge iot23 unsw ton
B="env SEEDS=$NS"
$B python3 -I run_sota.py edge iot23 unsw ton
$B python3 -I run_v31.py edge iot23 unsw ton
$B python3 -I run_v32_zero.py edge iot23 unsw ton
$B python3 -I run_v31_zero_abl.py edge iot23 unsw ton
echo ALLDONE
