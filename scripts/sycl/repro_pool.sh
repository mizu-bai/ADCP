#!/bin/bash
# Does a stored pool reproduce byte for byte, with the corpus engine and with
# the current build?
#
# Each arm runs the ADFRsuite it names, and the engine comes from that suite's
# bin/.  It has to be that way: the suite's bin/adcp wrapper hardcodes
# ADS_ROOT to its own root as a *literal path* at install time and exports it,
# so (a) setting ADS_ROOT from outside has no effect, and (b) copying a suite --
# or hard-linking one, which is worse -- leaves a wrapper that still points at
# the original.  A run on 2026-10-14 spent 25 minutes reporting "the current
# build reproduces the corpus" when the driver had in fact loaded the old
# binary from ADFRsuite_w025, and only the build fingerprint caught it.  So:
# install a real suite per arm (scripts/sycl/install_suite.sh) and name it here.
#
# usage: repro_pool.sh [seedbase] [old|new|both]
set -u
T=3NJG
SB=${1:-700000}
ARMS=${2:-both}
W=$HOME/MetaNovas/repro_$SB
STORE=$HOME/MetaNovas/adcp-stat3/20x1000000_$SB

rm -rf "$W"; mkdir -p "$W"	# no leftovers: a stale arm once survived a rewrite

SUITE_OLD=$HOME/MetaNovas/ADFRsuite_w025		# what the corpus was made with
SUITE_NEW=$HOME/MetaNovas/suites/fp64			# the current build, installed

NC=$(nproc)
echo "=== pool 20x1000000 seed $SB, arms: $ARMS ==="
echo "  nproc=$NC (needs >= 20: srun needs --exclusive AND -c<cores>)"
[ "$NC" -ge 20 ] || { echo "ABORT: only $NC cores visible; resubmit with -c40"; exit 1; }
echo "  stored: $(ls "$STORE"/pl_*.pdb 2>/dev/null | wc -l) pl replicas"

run_arm() {   # $1 = tag, $2 = suite
	local tag=$1 suite=$2
	local D=$W/$tag
	local engine=$suite/bin/adcp_Linux-x86_64
	local t0

	[ -x "$suite/bin/adcp" ] || { echo "  $tag: no $suite/bin/adcp"; return 1; }
	mkdir -p "$D"; cd "$D" || return 1
	cp -a "$STORE"/. "$D"/ 2>/dev/null
	rm -f pl*.pdb pl*.out pl.log
	# the suite's wrapper sets ADS_ROOT itself; nothing to export here
	t0=$(date +%s)
	"$suite/bin/adcp" -t $T.trg -s "$(cat seq.txt)" -N 20 -n 1000000 -S "$SB" \
		-o pl -ref pepH.pdb > pl.log 2>&1
	echo "  $tag rc=$? wall=$(( $(date +%s) - t0 ))s  $(grep -o 'Docking performed in [0-9.]* seconds' pl.log | head -1)"
	echo "     engine md5 $(md5sum "$engine" | cut -c1-10)   wrapper: $(grep -m1 '^ADS_ROOT' "$suite/bin/adcp" | tr -d ' ')"
	echo "     build      $(grep -m1 'ADCP build' pl_1.out 2>/dev/null || echo '(none: this engine predates the fingerprint)')"
}

case "$ARMS" in
old)  run_arm old "$SUITE_OLD" ;;
new)  run_arm new "$SUITE_NEW" ;;
*)    run_arm old "$SUITE_OLD"; run_arm new "$SUITE_NEW" ;;
esac

echo "--- replicas against the stored pool ---"
for tag in old new; do
	[ -d "$W/$tag" ] || continue
	n=0; same=0; first=""
	for i in $(seq 1 20); do
		n=$((n + 1))
		if cmp -s "$W/$tag/pl_$i.pdb" "$STORE/pl_$i.pdb"; then
			same=$((same + 1))
		else
			[ -z "$first" ] && first=pl_$i.pdb
		fi
	done
	echo "  $tag: $same of $n identical${first:+  (first different: $first)}"
done
exit 0
