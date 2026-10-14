#!/bin/bash
# Clean rebuild of both GPU arms, asserting via the stamp files which defines
# each build actually carried.  Running the binaries to read their fingerprints
# does not work on the login node (no GPU, no output), which produced a false
# failure earlier.
set -u
for l in g0 g1; do rm -f $HOME/MetaNovas/bench_aot/$l/source.md5 $HOME/MetaNovas/bench_aot/$l/adcp_$l; done
cd $HOME/MetaNovas/ADCP-vibe || exit 1
export PATH=$HOME/.conda/envs/acpp-env/bin:$PATH
ADCP_EXTRA="-DADCP_STATS" bash scripts/sycl/acpp_build.sh cuda:sm_89 g0 2>&1 | tail -1
ADCP_EXTRA="-DADCP_STATS -DADCP_F32_MAPS" bash scripts/sycl/acpp_build.sh cuda:sm_89 g1 2>&1 | tail -1
echo
rc=0
for pair in "g0:-g0" "g1:-g1"; do
	l=${pair%%:*}; need=${pair#*:}
	stamp=$(cat $HOME/MetaNovas/bench_aot/$l/source.md5 2>/dev/null || echo MISSING)
	bin=$HOME/MetaNovas/bench_aot/$l/adcp_$l
	printf "  %-3s stamp %-52s md5 %s  " "$l" "$stamp" "$(md5sum "$bin" 2>/dev/null | cut -c1-10)"
	case "$stamp" in *"$need"*) echo "carries $need" ;; *) echo "MISSING $need"; rc=1 ;; esac
done
if cmp -s $HOME/MetaNovas/bench_aot/g0/adcp_g0 $HOME/MetaNovas/bench_aot/g1/adcp_g1; then
	echo "  ASSERTION FAILED: same binary"; rc=1
else
	echo "  the two arms differ"
fi
exit $rc
