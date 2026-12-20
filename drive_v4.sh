#!/bin/bash
# Full re-run with the final service-aware pipeline. Every script skips runs whose result file exists.
cd "$(dirname "$0")"
while pgrep -f "run_v31.py" > /dev/null; do sleep 30; done
S10=42,123,456,789,1024,2027,3037,4049,5059,6067; S5=2027,3037,4049,5059,6067; S3=42,123,456
run_set () {  # $1 cache  $2 outdir  $3 seeds  $4 zero(1/0)
  E="env CACHE=./$1 SEEDS=$3"
  mkdir -p v4/$2/sota v4/$2/v31 v4/$2/v32
  $E SOTADIR=./v4/$2/sota python3 -I run_sota.py edge iot23 unsw ton
  $E RESDIR=./v4/$2/v31 python3 -I run_v31.py edge iot23 unsw ton
  if [ "$4" = "1" ]; then
    $E RESDIR=./v4/$2/v32 python3 -I run_v32_zero.py edge iot23 unsw ton
    $E RESDIR=./v4/$2/v31 python3 -I run_v31_zero_abl.py edge iot23 unsw ton
  fi
}
run_set cache_v4 primary $S10 0
E0="env CACHE=./cache_v4 SEEDS=42,123,456,789,1024"
$E0 RESDIR=./v4/primary/v32 python3 -I run_v32_zero.py edge iot23 unsw ton
$E0 RESDIR=./v4/primary/v31 python3 -I run_v31_zero_abl.py edge iot23 unsw ton
run_set cache_v4_fresh confirm $S5 1
for s in 42 123 456; do python3 -I run_published_v4.py ton $s; python3 -I run_published_v4.py edge $s; done
run_set cache_v4_full large $S3 0
echo V4DONE
