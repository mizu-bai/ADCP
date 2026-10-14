#!/bin/bash
# Interleaved A/B of two native binaries on the same node, same case, same
# seed: A B A B ... so drift cannot favour either.  Reports the best of N and
# compares the outputs byte for byte.
set -u
D=$HOME/MetaNovas/bench_cpu
cd "$D" || { echo "no $D"; exit 1; }
SEQ=$(cat seq.txt)
P='Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0'
A=$HOME/MetaNovas/ADCP-vibe/adcp_before
B=$HOME/MetaNovas/ADCP-vibe/adcp_after
STEPS=${1:-50000}
N=${2:-3}
echo "steps=$STEPS  reps=$N  host=$(hostname)"
echo "A md5 $(md5sum $A | cut -c1-10)  $(stat -c%s $A) bytes"
echo "B md5 $(md5sum $B | cut -c1-10)  $(stat -c%s $B) bytes"
for i in $(seq "$N"); do
	for x in A B; do
		bin=$A; [ "$x" = B ] && bin=$B
		t0=$(date +%s.%N)
		"$bin" -t 3NJG.trg "$SEQ" -r 1x$STEPS -p "$P" -s 660001 -o "/tmp/$x.pdb" > "/tmp/$x.log" 2>&1
		t1=$(date +%s.%N)
		printf "  %s rep%s  %8.3f s\n" "$x" "$i" "$(echo "$t1-$t0" | bc)"
	done
done
echo "--- outputs (outfile_name records the -o path, so it is dropped) ---"
if cmp -s <(grep -v '^outfile_name' /tmp/A.pdb) <(grep -v '^outfile_name' /tmp/B.pdb); then
	echo "  A and B produced the same PDB, byte for byte"
else
	echo "  A and B DIFFER"; diff <(grep -v outfile_name /tmp/A.pdb) <(grep -v outfile_name /tmp/B.pdb) | head -4
fi
grep -h "best target energy" /tmp/A.log /tmp/B.log | sed 's/^/  /'
