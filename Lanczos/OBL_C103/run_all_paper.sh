#!/bin/bash
set -e
cd "$(dirname "$0")"

mkdir -p results/2_dineutron_exhaustive results/3_deuteron_2x2 results/4_deuteron_exhaustive

run_job() {
    NAME=$1; DIR=$2; NOUT=$3; NIN=$4; BOUNDS=$5; DIAG=$6
    echo ""
    echo "=== $NAME -> $DIR ==="
    CMD="python -u run_one.py --name $NAME --n_outer $NOUT --n_inner $NIN --workers 20 --out_dir $DIR"
    [ "$BOUNDS" = "no" ] && CMD="$CMD --no_bounds"
    [ -n "$DIAG" ] && CMD="$CMD --diag $DIAG"
    $CMD
}

# Priority 1 — finish the missing dineutron exhaustive
run_job dd_2_full  results/2_dineutron_exhaustive 100 100 no  ""

# Priority 2 — Joseph's front-shift control and 15x15 full
run_job dt_0_front results/3_deuteron_2x2        200 200 yes ""
run_job dt_0_full  results/4_deuteron_exhaustive  100 100 no  ""

# Priority 3 — remaining 9 deuteron exhaustive, small to large
for i in 8 6 1 3 9 7 2 4 5; do
    run_job dt_${i}_full results/4_deuteron_exhaustive 100 100 no ""
done

# Priority 4 — scalar runs for Figs. 20/21/23/24
run_job dt_0_r2 results/3_deuteron_2x2  200 200 yes 0
run_job dt_0_r2 results/3_deuteron_2x2  200 200 yes 1
run_job dd_0_r2 results/1_dineutron_2x2 200 200 yes 0
run_job dd_0_r2 results/1_dineutron_2x2 200 200 yes 1

echo ""
echo "All paper runs complete."
