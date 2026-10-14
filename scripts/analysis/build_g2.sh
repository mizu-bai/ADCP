#!/bin/bash
# Level 1b for the GPU: same sources, the interpolation's arithmetic in float too.
set -u
cd $HOME/MetaNovas/ADCP-vibe || exit 1
export PATH=$HOME/.conda/envs/acpp-env/bin:$PATH
rm -f $HOME/MetaNovas/bench_aot/g2/source.md5 $HOME/MetaNovas/bench_aot/g2/adcp_g2 2>/dev/null
ADCP_EXTRA="-DADCP_STATS -DADCP_F32_GE" bash scripts/sycl/acpp_build.sh cuda:sm_89 g2 2>&1 | tail -3
B=$HOME/MetaNovas/bench_aot/g2/adcp_g2
echo "  g2 $(md5sum $B 2>/dev/null | cut -c1-12)  stamp $(cat $HOME/MetaNovas/bench_aot/g2/source.md5 2>/dev/null)"
