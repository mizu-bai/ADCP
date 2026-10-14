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
SUITE=${ADCP_SUITE:-$HOME/MetaNovas/suites/fp64}
CUR=${ADCP_ENGINE:-$HOME/MetaNovas/ADCP-vibe/adcp_native}
STORE=$HOME/MetaNovas/adcp-stat3
R=$HOME/MetaNovas/poolcheck
L=$HOME/MetaNovas/poolcheck_$TAG.txt
mkdir -p "$R"
exec > "$L" 2>&1

# Install only when asked.  The suite already holds the engine for its arm, and
# an unconditional cp here destroyed a whole batch: both arms were silently
# overwritten with the default fp64 binary, and "20/20 identical" came out for
# both.  ADCP_ENGINE=... installs; ADCP_EXPECT_MD5=... asserts which engine this
# job is supposed to be running, which is the check that would have caught it.
if [ -n "${ADCP_ENGINE:-}" ]; then
	cp -f "${ADCP_ENGINE}" "$SUITE/bin/.adcp_installing.$$"
	mv -f "$SUITE/bin/.adcp_installing.$$" "$SUITE/bin/adcp_Linux-x86_64"
fi
ENG=$(md5sum "$SUITE/bin/adcp_Linux-x86_64" | cut -c1-10)
echo "[$TAG] $(hostname) nproc=$(nproc) engine=$ENG suite=$(basename "$SUITE")"
if [ -n "${ADCP_EXPECT_MD5:-}" ] && [ "$ENG" != "$ADCP_EXPECT_MD5" ]; then
	echo "[$TAG] ABORT: engine $ENG, expected $ADCP_EXPECT_MD5 -- this job would"
	echo "[$TAG]        otherwise run the wrong arm and look like a clean result"
	exit 1
fi

# The pool directory carries the arm's name.  Without it two arms of the same
# seed -- which the scheduler will happily run at the same time on different
# nodes -- write into one directory and compare each other's files: a batch of
# sixty pools was lost that way, reporting "20/20 identical" in its log while
# the directory on disk held the other arm's output.
ARM=$(basename "$SUITE")

runpool() {  # $1 = seed base
	local SB=$1 D=$R/${ARM}_$SB t0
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
	# the decision counters, summed over the pool: the low-variance observable
	local ct=""
	if grep -q "ADCP stats" "$D"/pl_1.out 2>/dev/null; then
		ct=$(grep -h "ADCP stats" "$D"/pl_*.out | awk '
			{ moves += $4; acc += $6; ta += $8; rej += $10;
			  tc += $15; ts += $17; cm += $19 }
			END { if (moves > 0)
				printf "  counters: moves %d acc %.4f transopt_calls %d transopt_steps %d commits %d",
				       moves, (acc + ta) / moves, tc, ts, cm }')
	fi
	echo "[$TAG] pool $SB rc=$rc wall=${wall}s  $same/20 identical${first:+  (first: $first)}$ct"
	echo "[$TAG] build: $(grep -m1 'ADCP build' "$D/pl_1.out" 2>/dev/null || echo '(none)')"
}

n=0
for SB in "$@"; do
	runpool "$SB" &
	n=$((n+1))
	if [ $((n % 3)) = 0 ]; then wait; fi
done
wait
echo "[$TAG] done: $(grep -c 'identical' "$L") pools reported"
