#!/bin/bash
# Reproduce stored pools with the fixed build and compare every replica.
#
#   poolcheck.sh <tag> <seedbase> [<seedbase> ...]
#
# Up to three pools at a time: 20 replicas each is 60 processes on a 64-core
# node, and only the bit-comparison matters, so concurrency costs nothing.
# Each pool gets its own directory (the shm key includes the cwd, so separate
# directories mean separate segments, as in production).
set -u
TAG=$1; shift
SUITE=$HOME/MetaNovas/suites/fp64
CUR=$HOME/MetaNovas/ADCP-vibe/adcp_native
STORE=$HOME/MetaNovas/adcp-stat3
R=$HOME/MetaNovas/poolcheck
L=$HOME/MetaNovas/poolcheck_$TAG.txt
mkdir -p "$R"
exec > "$L" 2>&1

# install atomically: several of these run at once, and a plain cp into a shared
# suite path lets one job execute a half-written binary (seen today: two jobs
# reported different md5 for the same installed engine)
cp -f "$CUR" "$SUITE/bin/.adcp_installing.$$"
mv -f "$SUITE/bin/.adcp_installing.$$" "$SUITE/bin/adcp_Linux-x86_64"
FP=$("$SUITE/bin/adcp_Linux-x86_64" -t 2 x -r 1x1 2>&1 | grep -m1 'ADCP build')
echo "[$TAG] $(hostname) nproc=$(nproc) engine=$(md5sum "$SUITE/bin/adcp_Linux-x86_64" | cut -c1-10)"
echo "[$TAG] $FP"
case "$FP" in *9ea31bc5*) ;; *) echo "[$TAG] NOT the fixed build; abort"; exit 1 ;; esac

runpool() {  # $1 = seed base
	local SB=$1 D=$R/$SB t0
	mkdir -p "$D"; cd "$D" || return 1
	cp -a "$STORE/20x1000000_$SB"/. "$D"/ 2>/dev/null
	rm -f "$D"/pl*.pdb "$D"/pl*.out "$D"/pl.log
	t0=$(date +%s)
	"$SUITE/bin/adcp" -t 3NJG.trg -s "$(cat seq.txt)" -N 20 -n 1000000 -S "$SB" \
		-o pl -ref pepH.pdb > "$D/pl.log" 2>&1
	local rc=$? wall=$(( $(date +%s) - t0 ))
	local same=0 diff=0 first=""
	for i in $(seq 1 20); do
		if cmp -s <(grep -v '^outfile_name' "$D/pl_$i.pdb") \
			  <(grep -v '^outfile_name' "$STORE/20x1000000_$SB/pl_$i.pdb"); then
			same=$((same+1))
		else
			diff=$((diff+1)); [ -z "$first" ] && first=pl_$i.pdb
		fi
	done
	echo "[$TAG] pool $SB rc=$rc wall=${wall}s  $same/20 identical${first:+  (first: $first)}"
}

n=0
for SB in "$@"; do
	runpool "$SB" &
	n=$((n+1))
	if [ $((n % 3)) = 0 ]; then wait; fi
done
wait
echo "[$TAG] done: $(grep -c 'identical' "$L") pools reported"
