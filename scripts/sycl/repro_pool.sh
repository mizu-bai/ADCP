#!/bin/bash
# Does a stored pool reproduce byte for byte?
#
# Runs the same pool twice -- once with the binary the corpus was made with
# (adcp-cluster/_bin/w025), once with the current build -- and compares every
# replica pdb with the stored pool.
#
# The pool directory holds two runs: pl_* came from -o pl -S <dir name> and
# matches the directory, cl_* came from a differently seeded invocation
# (seeds 100000+).  So the run to reproduce is the pl one.  If the current binary reproduces it, the
# whole existing corpus is a valid paired baseline for the precision
# calibration rather than just a reference distribution.
#
# The ADFRsuite tree is hard-linked so that swapping one binary cannot touch the
# original; PYTHONHOME points at it because that suite ships its own Python.
#
# usage: repro_pool.sh [seed base]   (default 700000)
set -u
T=3NJG
SB=${1:-700000}
W=$HOME/MetaNovas/repro_$SB
STORE=$HOME/MetaNovas/adcp-stat3/20x1000000_$SB
rm -rf "$W"; mkdir -p "$W"

prep_suite() {   # $1 = orig|cur
	local A=$HOME/MetaNovas/ADFRsuite_repro_$1

	rm -rf "$A"
	cp -al "$HOME/MetaNovas/ADFRsuite_w025" "$A"
	rm -f "$A/bin/adcp_Linux-x86_64"
	if [ "$1" = orig ]; then
		cp "$HOME/MetaNovas/adcp-cluster/_bin/w025" "$A/bin/adcp_Linux-x86_64"
	else
		cp "$HOME/MetaNovas/ADCP-vibe/adcp_native" "$A/bin/adcp_Linux-x86_64"
	fi
	echo "  suite $1: engine md5 $(md5sum "$A/bin/adcp_Linux-x86_64" | cut -c1-10)"
}
echo "=== pool 20x1000000 seed $SB ==="
echo "  stored: $(ls "$STORE"/pl_*.pdb 2>/dev/null | wc -l) pl replicas, seeds $(grep -h 'random seed' "$STORE"/pl_1.pdb 2>/dev/null | head -1 | awk '{print $3}').."
prep_suite orig
prep_suite cur

run() {
	local suite=$1 tag=$2
	local A=$HOME/MetaNovas/ADFRsuite_repro_$suite
	local D=$W/$tag
	local t0

	mkdir -p "$D"; cd "$D" || return 1
	cp -a "$STORE"/. "$D"/ 2>/dev/null
	rm -f pl*.pdb pl*.out pl.log
	export ADS_ROOT="$A"
	export PATH="$A/bin:$PATH"
	export LD_LIBRARY_PATH="$A/lib"
	export BABEL_LIBDIR="$A/lib/openbabel/2.4.1"
	export BABEL_DATADIR="$A/share/openbabel/2.4.1"
	export PYTHONHOME="$A"
	export PYTHONPATH="$A/CCSBpckgs"
	t0=$(date +%s)
	adcp -t $T.trg -s "$(cat seq.txt)" -N 20 -n 1000000 -S "$SB" -o pl -ref pepH.pdb > pl.log 2>&1
	echo "  $tag rc=$? wall=$(( $(date +%s) - t0 ))s  $(grep -o 'Docking performed in [0-9.]* seconds' pl.log | head -1)"
	# what did it actually run?  the engine prints its build fingerprint to stderr
	echo "     build: $(grep -m1 'ADCP build' pl_1.out 2>/dev/null)"
}
run orig old
run cur  new

echo "--- replicas against the stored pool ---"
for tag in old new; do
	n=0; same=0; first=
	for f in "$W/$tag"/pl_*.pdb "$W/$tag"/pl.pdb; do
		[ -e "$f" ] || continue
		b=$(basename "$f")
		n=$((n + 1))
		[ -s "$STORE/$b" ] || continue
		if cmp -s "$f" "$STORE/$b"; then
			same=$((same + 1))
		elif [ -z "$first" ]; then
			first=$b
		fi
	done
	echo "  $tag: $same of $n identical to the stored pool${first:+  (first different: $first)}"
done
echo "--- ranked pool table: top 3 rows of each pl.log ---"
for tag in old new; do
	echo "  [$tag]"; grep -A3 "^mode" "$W/$tag/pl.log" 2>/dev/null | sed 's/^/    /' | head -4
done
exit 0
