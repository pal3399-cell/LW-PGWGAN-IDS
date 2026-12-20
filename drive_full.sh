#!/bin/bash
# Waits for drive_final.sh, then runs the full-size (capped at 200k records) closed-world comparison.
cd "$(dirname "$0")"
while ! grep -q ALLDONE drive_final.log; do sleep 60; done
F="env CACHE=./cache_full SEEDS=42,123,456"
for ds in ton edge unsw iot23; do
  $F SOTADIR=./full/sota python3 -I run_sota.py $ds
  $F RESDIR=./full/v31 python3 -I run_v31.py $ds
done
echo FULLDONE
