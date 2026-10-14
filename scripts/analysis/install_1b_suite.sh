#!/bin/bash
# One suite per engine, as always: the wrapper hardcodes its own path.
set -u
D=$HOME/MetaNovas/suites/fp32ge
[ -x "$D/bin/adcp" ] || bash $HOME/MetaNovas/scripts/install_suite.sh "$D" $HOME/MetaNovas/ADCP-vibe/adcp_native > /dev/null 2>&1
cp -f $HOME/MetaNovas/ADCP-vibe/adcp_c2 "$D/bin/.inst.$$"
mv -f "$D/bin/.inst.$$" "$D/bin/adcp_Linux-x86_64"
echo "  fp32ge: engine $(md5sum $D/bin/adcp_Linux-x86_64 | cut -c1-10)"
