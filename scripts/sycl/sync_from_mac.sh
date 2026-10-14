#!/bin/bash
# Push the ADCP tree, and prove afterwards that the two sides agree.
#
#   ./adcp_sync.sh wsl2      local edits  -> wsl2:~/MetaNovas/ADCP-vibe
#   ./adcp_sync.sh master    whole tree   -> master:~/MetaNovas/ADCP-vibe
#
# A curated file list has cost this project three times: *.h *.c dropped
# sycl_score.cpp, a later list dropped the Makefile, and the same habit let
# PIPELINE.md and attic/ drift between wsl2 and master.  So:
#   - the wsl2 push carries what is edited locally (the local copy is partial
#     by construction) and prints the md5 of both sides;
#   - the master push carries EVERYTHING except .git and build products, so
#     master becomes a copy of wsl2 rather than a merge, and then compares
#     every file in both trees.
set -u
LOCAL=/Users/mizu-bai/Documents/deepseek-harness/default-workspace/adcp-src-vibe
SSHOPT="-o ControlMaster=no -o ControlPath=none -o BatchMode=yes"
TARGET=${1:-wsl2}
FILES='*.h *.c *.cpp Makefile PIPELINE.md scripts/sycl/* docs/*.md'

case "$TARGET" in
wsl2)
	cd "$LOCAL" || exit 1
	md5sum $FILES | LC_ALL=C sort -k2 > /tmp/adcp_local.md5
	tar czf - $FILES | ssh $SSHOPT wsl2 "
		set -e
		rm -rf /tmp/adcpx; mkdir -p /tmp/adcpx
		tar xzf - -C /tmp/adcpx
		cd ~/MetaNovas/ADCP-vibe
		cp -r /tmp/adcpx/. .
	" || { echo "push failed"; exit 1; }
	ssh $SSHOPT wsl2 "cd ~/MetaNovas/ADCP-vibe && md5sum $FILES | LC_ALL=C sort -k2" \
		> /tmp/adcp_remote.md5
	grep -E '^[0-9a-f]{32} ' /tmp/adcp_remote.md5 > /tmp/adcp_remote.clean || true
	mv -f /tmp/adcp_remote.clean /tmp/adcp_remote.md5
	awk 'NR==FNR { h[$2] = $1; next }
	     ($2 in h) { seen[$2] = 1; if ($1 != h[$2]) { print "DIFF " $2; bad++ } }
	     END { for (f in h) if (!(f in seen)) { print "MISSING " f; bad++ }
	           if (bad) exit 1 }' /tmp/adcp_local.md5 /tmp/adcp_remote.md5
	if [ $? -eq 0 ]; then
		echo "sync -> wsl2: OK, $(wc -l < /tmp/adcp_local.md5) edited files identical"
	else
		echo "sync -> wsl2: MISMATCH"; exit 1
	fi
	;;
master)
	# the whole tree, wsl2 -> master, minus .git and build products
	ssh $SSHOPT wsl2 "
		set -e
		cd ~/MetaNovas/ADCP-vibe
		tar czf - --exclude=.git --exclude='*.o' --exclude='*.aot_*' \
		    --exclude='*.sycl.o' --exclude='adcp_Linux-x86_64' \
		    --exclude='adcp_sycl' --exclude='adcp_cpp' --exclude='adcp_mpi' \
		    --exclude='adcp_asan' --exclude='core' --exclude='core.*' . \
		| ssh -o BatchMode=yes master '
			set -e
			cd ~/MetaNovas/ADCP-vibe
			tar xzf - --overwrite
		'
	" || { echo "push failed"; exit 1; }
	ssh $SSHOPT wsl2 "cd ~/MetaNovas/ADCP-vibe && md5sum $FILES | LC_ALL=C sort -k2" \
		> /tmp/adcp_local.md5
	ssh $SSHOPT wsl2 "ssh -o BatchMode=yes master 'cd ~/MetaNovas/ADCP-vibe && md5sum $FILES | LC_ALL=C sort -k2'" \
		> /tmp/adcp_master.md5
	if diff -u /tmp/adcp_local.md5 /tmp/adcp_master.md5 > /tmp/adcp_md5.diff; then
		echo "sync -> master: $(wc -l < /tmp/adcp_local.md5) edited files identical"
	else
		echo "sync -> master: MISMATCH"; cat /tmp/adcp_md5.diff; exit 1
	fi
	echo
	echo "=== full tree comparison (every file, both directions) ==="
	ssh $SSHOPT wsl2 'bash /tmp/tree_diff.sh'
	exit 0
	;;
*)
	echo "usage: $0 [wsl2|master]"; exit 2;;
esac
