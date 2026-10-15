#!/bin/bash
# Install a named arm's suite: install_suite.sh's pattern, but the engine comes
# from the caller instead of being adcp_c2.  One suite per arm, because the
# wrapper hardcodes its own path and two arms sharing a suite silently run one
# of them twice.
#
#   install_suite_arm.sh <arm> <engine-binary>
set -u
ARM=${1:?usage: install_suite_arm.sh <arm> <engine>}
ENGINE=${2:?usage: install_suite_arm.sh <arm> <engine>}
D=$HOME/MetaNovas/suites/$ARM
[ -x "$D/bin/adcp" ] || bash $HOME/MetaNovas/scripts/install_suite.sh "$D" "$HOME/MetaNovas/ADCP-vibe/adcp_native" > /dev/null 2>&1
[ -x "$D/bin/adcp" ] || { echo "no $D/bin/adcp (install_suite.sh failed)"; exit 1; }
[ -x "$ENGINE" ] || { echo "no engine $ENGINE"; exit 1; }
cp -f "$ENGINE" "$D/bin/.inst.$$"
mv -f "$D/bin/.inst.$$" "$D/bin/adcp_Linux-x86_64"
echo "  $ARM: engine $(md5sum "$D/bin/adcp_Linux-x86_64" | cut -c1-10)  from $ENGINE"
