#!/bin/sh
# Rerun a short docking case and print a hash of the output.
#
# The engine is a driver/engine pair that talks in files and stdout only (see
# PIPELINE.md), so the cheapest regression test is to run one fixed case and
# compare the whole output.  The case needs the agfr affinity maps and the
# transpoints list, which are tens of megabytes and do not belong in the
# repository, so ADCP_TESTDIR has to point at a prepared directory.
#
#   ADCP_TESTDIR=~/adcp-test/3NJG sh scripts/check.sh ./adcp_Linux-x86_64
#
# Nothing here is clever: it exists so that a change which alters the result
# cannot pass unnoticed, which is how goodEnergyDiff 5 -> 1.0 slipped through.
set -eu

TESTDIR=${ADCP_TESTDIR:-$HOME/adcp-test/3NJG}
BIN=${1:-./adcp_Linux-x86_64}
STEPS=${STEPS:-50000}
SEED=${SEED:-424242}
PARAMS=${PARAMS:-Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0}

[ -d "$TESTDIR" ] || { echo "ADCP_TESTDIR=$TESTDIR does not exist" >&2; exit 2; }
[ -f "$TESTDIR/seq.txt" ] || { echo "$TESTDIR/seq.txt missing" >&2; exit 2; }
[ -x "$BIN" ] || { echo "$BIN is not executable" >&2; exit 2; }

# the run happens inside TESTDIR so the maps are found; the binary may be
# relative to where we started
BIN=$(cd "$(dirname "$BIN")" && pwd)/$(basename "$BIN")

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

( cd "$TESTDIR" && exec "$BIN" -t 2 -s "$SEED" "$(cat seq.txt)" \
    -r 1x"$STEPS" -p "$PARAMS" -o "$tmp/out.pdb" ) >"$tmp/out.log" 2>&1 \
    || { echo "engine failed; see $tmp/out.log" >&2; tail -5 "$tmp/out.log" >&2; exit 1; }

[ -s "$tmp/out.pdb" ] || { echo "no output produced" >&2; exit 1; }

# outfile_name records the path we passed, which varies with $tmp
grep -v '^outfile_name' "$tmp/out.pdb" | sha256sum | cut -d' ' -f1
