#!/bin/bash
# Install a fresh ADFRsuite whose wrappers point at themselves, and drop our
# compiled engine into it.  The point: the wrapper's ADS_ROOT is written at
# install time as a literal path, so a copy of a suite keeps pointing at the
# original -- only a real install gives a tree that uses its own engine.
set -u
DEST=${1:-$HOME/MetaNovas/suites/fp64}
TAR=$HOME/MetaNovas/ADFRsuite_x86_64Linux_1.0.tar.gz
SRC=$HOME/MetaNovas/suite-src
ENGINE=${2:-$HOME/MetaNovas/ADCP-vibe/adcp_native}

[ -f "$TAR" ] || { echo "no $TAR"; exit 1; }
rm -rf "$SRC"; mkdir -p "$SRC"
tar xzf "$TAR" -C "$SRC" --strip-components=1 2>/dev/null || tar xzf "$TAR" -C "$SRC"
cd "$SRC" || exit 1
rm -rf "$DEST"
./install.sh -d "$DEST" -c 1 > /tmp/install_suite.log 2>&1
rc=$?
echo "  install rc=$rc  ($(du -sh "$DEST" 2>/dev/null | cut -f1))"
[ "$rc" = 0 ] || { tail -5 /tmp/install_suite.log; exit 1; }
echo "  wrapper ADS_ROOT: $(grep -m1 '^ADS_ROOT' "$DEST/bin/adcp")"
cp "$DEST/bin/adcp_Linux-x86_64" "$DEST/bin/adcp_Linux-x86_64.orig"
cp -f "$ENGINE" "$DEST/bin/adcp_Linux-x86_64"
echo "  engine installed: $(md5sum "$DEST/bin/adcp_Linux-x86_64" | cut -c1-10)  (was $(md5sum "$DEST/bin/adcp_Linux-x86_64.orig" | cut -c1-10))"
echo "  does it run and identify itself?"
cd "$HOME/MetaNovas/bench_cpu" || exit 1
"$DEST/bin/adcp_Linux-x86_64" -t 3NJG.trg "$(cat seq.txt)" -r 1x10 \
	-p 'Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0' -s 660001 -o /tmp/is.pdb 2>&1 | grep -m1 "ADCP build"
echo "  via the driver (1 replica x 20 steps, in a scratch dir):"
W=$(mktemp -d); cd "$W" || exit 1
cp $HOME/MetaNovas/adcp-stat3/20x1000000_700000/{3NJG.trg,seq.txt,pep.pdb,pepH.pdb,constrains,ramaprob.data} . 2>/dev/null
find $HOME/MetaNovas/adcp-stat3/20x1000000_700000 -name '*.map' -exec cp {} . \; 2>/dev/null
"$DEST/bin/adcp" -t 3NJG.trg -s "$(cat seq.txt)" -N 1 -n 20 -S 700000 -o pl -ref pepH.pdb > pl.log 2>&1
echo "    driver run rc=$?  pl_1.out first line: $(head -1 pl_1.out | cut -c1-60)"
rm -rf "$W"
