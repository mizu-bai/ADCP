#!/bin/bash
# Advisor survey of the current native build: where the CPU time goes now, after
# v2 pruning and the AVX2 clash rewrite.  The profile in docs/throughput.md
# predates both.
#
# setvars.sh must be sourced with set +u: Intel's script references unset
# variables and aborts silently under set -u (docs/device-chain.md), which is
# why this failed the first time with no output at all.
set -u
set +u
source /opt/hpc4you/apps/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
set -u
ADV=/opt/hpc4you/apps/intel/oneapi/advisor/2023.2.0/bin64/advisor
D=$HOME/MetaNovas/bench_cpu
cd "$D" || { echo "no $D"; exit 1; }
SEQ=$(cat seq.txt)
P='Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0'
BIN=$HOME/MetaNovas/ADCP-vibe/adcp_native
[ -x "$BIN" ] || BIN=$HOME/MetaNovas/ADCP-vibe/adcp_Linux-x86_64
echo "=== binary $(md5sum "$BIN" | cut -c1-10)  $(stat -c%s "$BIN") bytes ==="
echo "=== Advisor survey (30000 steps, single thread) ==="
rm -rf adv_res
timeout 1800 "$ADV" --collect survey -project-dir adv_res \
    -- "$BIN" -t 3NJG.trg "$SEQ" -r 1x30000 -p "$P" -s 660001 -o adv.pdb > adv.log 2>&1
echo "  collect rc=$?"
timeout 900 "$ADV" --report=survey --format=text --report-output=adv_res/report.txt \
    -project-dir adv_res > /dev/null 2>&1
echo "  report rc=$?"
if [ -f adv_res/report.txt ]; then
	sed -n '1,80p' adv_res/report.txt
else
	tail -15 adv.log
fi
exit 0
