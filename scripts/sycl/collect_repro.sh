#!/bin/bash
# Collect the pool-reproduction result.
#
# Independent of the job that produced it: it checks the completion markers
# itself, compares every file that matters, and prints the provenance of each
# arm -- engine md5, the ADS_ROOT its own suite's wrapper sets, and the build
# fingerprint the engine printed -- so the three can be checked against each
# other instead of trusted.  (They disagreed once already: an arm that reported
# 20/20 identical was running the old engine, and only the missing fingerprint
# gave it away.)
#
# usage: collect_repro.sh [seedbase]
set -u
SB=${1:-700000}
STORE=$HOME/MetaNovas/adcp-stat3/20x1000000_$SB
W=$HOME/MetaNovas/repro_$SB
SUITE_OLD=$HOME/MetaNovas/ADFRsuite_w025
SUITE_NEW=$HOME/MetaNovas/suites/fp64

echo "pool 20x1000000 seed $SB"
echo "stored: $STORE"
echo

for arm in old new; do
	case "$arm" in
	old) suite=$SUITE_OLD ;;
	new) suite=$SUITE_NEW ;;
	esac
	D=$W/$arm
	engine=$suite/bin/adcp_Linux-x86_64
	echo "=== $arm ==="
	if [ ! -d "$D" ]; then echo "  not started"; echo; continue; fi
	printf "  engine md5    %s  (%s bytes)\n" "$(md5sum "$engine" 2>/dev/null | cut -c1-16)" "$(stat -c%s "$engine" 2>/dev/null)"
	printf "  suite ADS_ROOT %s\n" "$(grep -m1 '^ADS_ROOT' "$suite/bin/adcp" 2>/dev/null | cut -d= -f2 | tr -d '" ')"
	printf "  build printed  %s\n" "$(grep -m1 'ADCP build' "$D"/pl_1.out 2>/dev/null || echo '(none: this engine predates the fingerprint)')"
	fin=$(grep -l "successfully finished" "$D"/pl_*.out 2>/dev/null | wc -l)
	printf "  finished       %s/20 replicas" "$fin"
	if [ "$fin" -lt 20 ]; then
		echo "   <-- INCOMPLETE, comparison follows anyway"
	else
		echo
	fi

	# 1. the replicas, byte for byte
	same=0; diff=0; first=""
	for i in $(seq 1 20); do
		if cmp -s "$D/pl_$i.pdb" "$STORE/pl_$i.pdb"; then
			same=$((same + 1))
		else
			diff=$((diff + 1)); [ -z "$first" ] && first="pl_$i.pdb"
		fi
	done
	printf "  replica pdbs   %s identical, %s different%s\n" "$same" "$diff" "${first:+  (first: $first)}"

	# 2. the engine's stdout, minus the wall-clock line (which cannot match)
	osame=0; odiff=0; ofirst=""
	for i in $(seq 1 20); do
		grep -v "successfully finished" "$D/pl_$i.out"  > /tmp/cr_a.txt 2>/dev/null
		grep -v "successfully finished" "$STORE/pl_$i.out" > /tmp/cr_b.txt 2>/dev/null
		if cmp -s /tmp/cr_a.txt /tmp/cr_b.txt; then
			osame=$((osame + 1))
		else
			odiff=$((odiff + 1)); [ -z "$ofirst" ] && ofirst="pl_$i.out"
		fi
	done
	printf "  engine stdout  %s identical, %s different%s  (minus the wall-clock line)\n" "$osame" "$odiff" "${ofirst:+  (first: $ofirst)}"

	# 3. the pooled result and the driver's table
	cmp -s "$D/pl.pdb" "$STORE/pl.pdb" \
		&& echo "  pooled pl.pdb  identical" \
		|| echo "  pooled pl.pdb  DIFFERENT"
	if [ -f "$D/pl.log" ] && [ -f "$STORE/pl.log" ]; then
		# the stored pool ran on a 64-core node and this one on 40, so the
		# core count line is provenance, not result
		grep -v -e "Docking performed in" -e "^Detected" -e "^0%" -e "^|--" -e "^\*" 			"$D/pl.log"  > /tmp/cr_c.txt
		grep -v -e "Docking performed in" -e "^Detected" -e "^0%" -e "^|--" -e "^\*" 			"$STORE/pl.log" > /tmp/cr_d.txt
		cmp -s /tmp/cr_c.txt /tmp/cr_d.txt \
			&& echo "  driver table   identical (minus timing and progress bar)" \
			|| { echo "  driver table   DIFFERENT:"; diff /tmp/cr_c.txt /tmp/cr_d.txt | head -6 | sed 's/^/      /'; }
	fi
	echo
done

echo "=== what each line means ==="
cat <<'TXT'
  replica pdbs   the trajectory: 20 random seeds' worth of docking, byte for byte
  engine stdout  the same run's log, minus the one line that is a wall clock
  pooled pl.pdb  the driver's clustering over those replicas
  driver table   the ranked table the driver prints
  A single differing replica is a real difference in that seed's trajectory,
  not noise: the two arms share seeds, inputs and the pool directory layout.
TXT
exit 0
