#!/bin/bash
# Rebuild the native engine on the cluster from the current tree, with the
# flags the Makefile uses, and say what it was built from.
set -u
cd "$HOME/MetaNovas/ADCP-vibe" || exit 1
rm -f adcp_Linux-x86_64 adcp_native
make adcp_Linux-x86_64 2>&1 | grep -E "^gcc|error" | head -2 || true
[ -x adcp_Linux-x86_64 ] || { echo "build failed"; exit 1; }
cp adcp_Linux-x86_64 adcp_native
echo "  adcp_native md5 $(md5sum adcp_native | cut -c1-16)  $(stat -c%s adcp_native) bytes"
cd "$HOME/MetaNovas/bench_cpu" || exit 1
SEQ=$(cat seq.txt)
"$HOME/MetaNovas/ADCP-vibe/adcp_native" -t 3NJG.trg "$SEQ" -r 1x10 \
	-p 'Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0' \
	-s 660001 -o /tmp/fp2.pdb 2>&1 | grep "ADCP build"
echo "  (the same line should appear in every run from now on)"
