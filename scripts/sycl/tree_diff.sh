#!/bin/bash
# Verify that the tree on wsl2 and the tree on master are identical, file by
# file, over EVERY source file rather than a hand-written list.
#
# Run this ON wsl2 (it is the side that can reach master).  The list is the
# lesson: three mistakes in this project came from a curated sync pattern --
# *.h *.c dropped sycl_score.cpp, a later list dropped the Makefile, and a
# third comparison let stray files make the two trees disagree.  So this
# compares everything that is there, then filters build products by name.
#
# usage: tree_diff.sh
set -u
SRC=$HOME/MetaNovas/ADCP-vibe
# build products and run data, filtered by name after listing
FILTER='(\.o|\.aot_[^/]*|adcp_Linux-x86_64|adcp_native|adcp_sycl|adcp_cpp|adcp_mpi|adcp_asan|adcp_Darwin|adcp_Win-x86_64|adcp_[bcgsf][0-9a-z_]*|adcp_before|adcp_after|adcp_f32cpu|core|core\.[^/]*)$'

cmd="cd ~/MetaNovas/ADCP-vibe && find . -type f ! -path './.git/*' -print0 | xargs -0 md5sum | LC_ALL=C sort -k2 | grep -vE '$FILTER'"

cd "$SRC" || exit 1
eval "$cmd" > /tmp/tree_wsl2.md5
ssh -o BatchMode=yes -i "$HOME/.ssh/id_rsa" master "$cmd" > /tmp/tree_master.md5 2>/tmp/tree_master.err

if [ ! -s /tmp/tree_master.md5 ]; then
	echo "could not read the master tree:"; cat /tmp/tree_master.err; exit 1
fi

echo "wsl2: $(wc -l < /tmp/tree_wsl2.md5) files   master: $(wc -l < /tmp/tree_master.md5) files"
if diff -u /tmp/tree_wsl2.md5 /tmp/tree_master.md5 > /tmp/tree.diff; then
	echo "TREES IDENTICAL"
else
	echo "--- differences (< wsl2, > master) ---"
	head -30 /tmp/tree.diff
	echo "  differing files: $(grep -cE '^[-+][0-9a-f]{32}' /tmp/tree.diff)"
	echo "  only on wsl2:    $(grep -cE '^-[0-9a-f]{32}' /tmp/tree.diff)"
	echo "  only on master:  $(grep -cE '^\+[0-9a-f]{32}' /tmp/tree.diff)"
	exit 1
fi
exit 0
